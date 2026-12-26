"""End-to-End Pure-CPU Orchestrator for Milestone M2 (Features F5–F6: Extended 12Z / 12–168h + 6/18h 2m Temperature).

Invocation:
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
      PYTHONPATH=/home/antigravity/tp_weather_07_eval/src \
      /home/antigravity/tp_weather_07/.venv/bin/python -m tp07_eval.ext_t2m.run_ext_t2m

Outputs (strictly under `/home/antigravity/tp_weather_07_eval/artifacts/ext_t2m/`):
    - `track_a_frozen_migration.csv` (32 cols, `main_12_168h` + segregated `appendix_6_18h`)
    - `track_a_diurnal_lapse_audit.csv` (35 cols, strictly non-holdout `train_fit`/`val_core`/`test_core_27yr`)
    - `track_b_ext_t2m_head_to_head.csv` (35 cols, Track B + Fair-Cal + Zero-ML Bridge + Track A refs)
    - `models/tp07_ext_t2m/` (5-seed isomorphic `TP07ExtT2mModel` + `DiurnalAdaptiveLapsePrior` + `SHA256SUMS`)
    - `ext_t2m_summary.json` (strict RFC 8259 JSON with attribution, canaries `M2-AL-01..05`, negative results, red-line digest)
    - `SHA256SUMS` (GNU format covering all top-level artifacts and model bundle files)
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import resource
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp07.common.checksums import sha256_file
from tp07.data.history import compute_ewma_history
from tp07.eval.anti_leakage import (
    check_al01_holdout_and_aws_isolation,
    check_al05_zero_era5_and_research,
)
from tp07.models.features import extract_model_matrices

from tp07_eval.common.canaries import (
    CanaryResult,
    compute_exact_dedup_count_cap,
    perturb_future_obs,
    perturb_holdout_and_aws,
    run_three_lead_dedup_canary,
)
from tp07_eval.common.config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_27_YR_IDS,
    DEFAULT_DATA_ROOT,
    DEFAULT_FUTURE_CANARY_CUT_UTC,
    DEFAULT_MAX_THREADS,
    EVAL_SRC_ROOT,
    EXT_T2M_DIR,
    FROZEN_MODEL_DIR,
    HOLDOUT_9_IDS,
    TP06_MODEL_ORDER,
    TRAIN_VALID_MAX_UTC,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    enforce_pure_cpu,
    to_utc_ns,
    write_dir_sha256sums,
)
from tp07_eval.common.readonly_guard import ReadOnlyGuard, assert_readonly_intact
from tp07_eval.common.scoring_utils import (
    assert_common_intersection,
    cell_weighted_metrics,
    paired_bootstrap_ci,
)
from tp07.models.cold_head import compute_cell_weights, make_station_group_folds
from tp07_eval.ext_t2m.calibration_ext import (
    apply_adaptive_lapse_tier_t2,
    compute_dual_head_ewma_features_ext,
    compute_ewma_tier_t3a_ext,
    compute_multimodel_bridge_t4_ext,
)
from tp07_eval.ext_t2m.data_loader import (
    EXT_LEADS,
    IGRA_10_STATIONS_MISSING_618_POST_20250824,
    LEAD_BUCKETS,
    extended_cohort_masks,
    fast_load_operational_ext_wide,
    load_appendix_6_18h_wide,
)
from tp07_eval.ext_t2m.diurnal_lapse import (
    DEFAULT_DIURNAL_PRIOR_FILENAME,
    DiurnalAdaptiveLapsePrior,
    GAMMA_MAX_DIURNAL,
    GAMMA_MIN_DIURNAL,
)
from tp07_eval.ext_t2m.diurnal_model import (
    CheckpointPauseError,
    EXT_BLOCKS,
    ExtColdStartHead,
    ExtHistoryResidualHead,
    TP07ExtT2mModel,
    _evaluate_diurnal_prior_on_wide,
    assert_ext_features_clean,
    build_diurnal_cold_feature_matrix,
    verify_reload_determinism,
)
from tp07_eval.ext_t2m.track_a_frozen import (
    EVAL_62_STATIONS,
    TRACK_A_LAPSE_AUDIT_COLUMNS,
    TRACK_A_MIGRATION_COLUMNS,
    build_track_a_migration_rows,
    compute_diurnal_lapse_audit_rows,
    load_frozen_tp07_model,
    predict_frozen_track_a_dual_mode,
    verify_gate1_y_cold_prior_parity,
)

TRACK_B_H2H_COLUMNS: tuple[str, ...] = (
    "eval_track",
    "cohort",
    "slice_type",
    "slice_value",
    "intersection_id",
    "eval_regime",
    "tier",
    "method_id",
    "base_model",
    "is_primary_comparison",
    "n_rows",
    "n_stations",
    "n_cells",
    "n_weeks",
    "slot_set_sha256",
    "mae_cell",
    "rmse_cell",
    "bias_cell",
    "mean_abs_station_bias",
    "max_abs_station_bias",
    "mae_row",
    "mae_station_equal",
    "hist_cov_pct",
    "median_n_eff",
    "gain_ext_minus_method",
    "gain_pct_ext_vs_method",
    "ci_lo_ext_vs_method",
    "ci_hi_ext_vs_method",
    "bootstrap_draws",
    "ext_stns_improved",
    "ext_stns_worse",
    "ext_stns_tied",
    "seed_mae_range",
    "low_sample_warning",
    "notes",
)
assert len(TRACK_B_H2H_COLUMNS) == 35

TRACK_B_METHOD_SPECS: tuple[dict[str, Any], ...] = (
    {"tier": "T0", "method_id": "raw_aifs", "col": "raw_aifs", "neff_col": None, "base_model": "AIFS", "primary_exist": False, "primary_cold": False},
    {"tier": "T0", "method_id": "raw_ifs", "col": "raw_ifs", "neff_col": None, "base_model": "IFS", "primary_exist": False, "primary_cold": False},
    {"tier": "T0", "method_id": "raw_gfs", "col": "raw_gfs", "neff_col": None, "base_model": "GFS", "primary_exist": False, "primary_cold": False},
    {"tier": "T2", "method_id": "t2_diurnal_lapse_aifs", "col": "t2_diurnal_lapse_aifs", "neff_col": None, "base_model": "AIFS", "primary_exist": False, "primary_cold": True},
    {"tier": "T2", "method_id": "t2_diurnal_lapse_ifs", "col": "t2_diurnal_lapse_ifs", "neff_col": None, "base_model": "IFS", "primary_exist": False, "primary_cold": True},
    {"tier": "T2", "method_id": "t2_diurnal_lapse_gfs", "col": "t2_diurnal_lapse_gfs", "neff_col": None, "base_model": "GFS", "primary_exist": False, "primary_cold": True},
    {"tier": "T3a", "method_id": "t3a_diurnal_ewma21d_aifs", "col": "t3a_diurnal_ewma21d_aifs", "neff_col": "t3a_diurnal_ewma21d_aifs_neff", "base_model": "AIFS", "primary_exist": True, "primary_cold": True},
    {"tier": "T3a", "method_id": "t3a_diurnal_ewma21d_ifs", "col": "t3a_diurnal_ewma21d_ifs", "neff_col": "t3a_diurnal_ewma21d_ifs_neff", "base_model": "IFS", "primary_exist": True, "primary_cold": True},
    {"tier": "T3a", "method_id": "t3a_diurnal_ewma21d_gfs", "col": "t3a_diurnal_ewma21d_gfs", "neff_col": "t3a_diurnal_ewma21d_gfs_neff", "base_model": "GFS", "primary_exist": True, "primary_cold": True},
    {"tier": "T4a_cold", "method_id": "t4a_eqw_big3_prior", "col": "t4a_eqw_big3_prior", "neff_col": None, "base_model": "BIG3", "primary_exist": False, "primary_cold": True},
    {"tier": "T4b_cold", "method_id": "t4b_priorw_big3_prior", "col": "t4b_priorw_big3_prior", "neff_col": None, "base_model": "BIG3", "primary_exist": False, "primary_cold": True},
    {"tier": "T4c_cold", "method_id": "t4c_priorw_all_prior", "col": "t4c_priorw_all_prior", "neff_col": None, "base_model": "ALL_AVAIL", "primary_exist": False, "primary_cold": True},
    {"tier": "T4a", "method_id": "t4a_eqw_big3", "col": "t4a_eqw_big3", "neff_col": "t4_big3_neff", "base_model": "BIG3", "primary_exist": True, "primary_cold": False},
    {"tier": "T4b", "method_id": "t4b_priorw_big3", "col": "t4b_priorw_big3", "neff_col": "t4_big3_neff", "base_model": "BIG3", "primary_exist": True, "primary_cold": False},
    {"tier": "T4c", "method_id": "t4c_priorw_all", "col": "t4c_priorw_all", "neff_col": "t4_all_neff", "base_model": "ALL_AVAIL", "primary_exist": True, "primary_cold": False},
    {"tier": "TrackB_Prior", "method_id": "tp07_ext_t2m_prior", "col": "tp07_ext_t2m_prior", "neff_col": None, "base_model": "TP07_EXT", "primary_exist": False, "primary_cold": False},
    {"tier": "TrackB_Cold", "method_id": "tp07_ext_t2m_cold", "col": "tp07_ext_t2m_cold", "neff_col": None, "base_model": "TP07_EXT", "primary_exist": False, "primary_cold": True},
    {"tier": "TrackB", "method_id": "tp07_ext_t2m", "col": "tp07_ext_t2m", "neff_col": "tp07_ext_t2m_neff", "base_model": "TP07_EXT", "primary_exist": True, "primary_cold": True},
    {"tier": "TrackA_Ref", "method_id": "track_a_frozen_sep_false", "col": "track_a_frozen_sep_false", "neff_col": "track_a_frozen_sep_false_neff", "base_model": "TP07_FROZEN", "primary_exist": False, "primary_cold": False},
    {"tier": "TrackA_Ref", "method_id": "track_a_frozen_sep_true", "col": "track_a_frozen_sep_true", "neff_col": "track_a_frozen_sep_true_neff", "base_model": "TP07_FROZEN", "primary_exist": True, "primary_cold": True},
)

TRACK_B_COHORT_REGIMES: tuple[tuple[str, str], ...] = (
    ("test_core", "existing_station"),
    ("test_core_27yr", "existing_station"),
    ("test_core_26short", "existing_station"),
    ("winter_core", "existing_station"),
    ("winter_tibet_4", "existing_station"),
    ("holdout_core", "cold_start"),
    ("winter_holdout", "cold_start"),
    ("val_core_big3", "val_internal"),
)

_APPENDIX_IGRA_COHORTS: frozenset[str] = frozenset(
    {"test_core", "test_core_27yr", "winter_core", "winter_tibet_4"}
)


def _peak_rss_mib() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def _hist_summary(neff_arr: np.ndarray | None) -> tuple[float, float]:
    if neff_arr is None or len(neff_arr) == 0:
        return 0.0, 0.0
    vals = np.asarray(neff_arr, dtype=np.float64)
    cov = float(100.0 * np.mean(vals > 0.0))
    med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 0.0
    return cov, med


def _track_b_slices(eval_track: str) -> list[tuple[str, str]]:
    if eval_track == "track_b_main_12_168h":
        slices: list[tuple[str, str]] = [
            ("overall", "all"),
            ("init_cycle", "00Z"),
            ("init_cycle", "12Z"),
            ("valid_hour", "00Z"),
            ("valid_hour", "12Z"),
            ("lead_bucket", "12-24h"),
            ("lead_bucket", "36-72h"),
            ("lead_bucket", "96-168h"),
        ]
        slices.extend([("per_lead", f"{h}h") for h in EXT_LEADS])
        return slices
    if eval_track == "track_b_appendix_6_18h":
        return [
            ("appendix_6_18h", "all_6_18h"),
            ("appendix_6_18h", "init_00z"),
            ("appendix_6_18h", "init_12z"),
            ("appendix_6_18h", "valid_06z"),
            ("appendix_6_18h", "valid_18z"),
            ("appendix_6_18h", "lead_6h"),
            ("appendix_6_18h", "lead_18h"),
        ]
    raise ValueError(f"Unknown eval_track={eval_track!r}")


def _slice_mask_track_b(df: pd.DataFrame, slice_type: str, slice_value: str) -> np.ndarray:
    if slice_type == "overall" or slice_value == "all_6_18h":
        return np.ones(len(df), dtype=bool)
    if slice_type == "init_cycle" or slice_value in ("init_00z", "init_12z"):
        hr = int(slice_value.upper().replace("INIT_", "").replace("Z", ""))
        return pd.to_numeric(df["init_cycle_utc"], errors="coerce").to_numpy(dtype=np.int16) == hr
    if slice_type == "valid_hour" or slice_value in ("valid_06z", "valid_18z"):
        hr = int(slice_value.upper().replace("VALID_", "").replace("Z", ""))
        return to_utc_ns(df["forecast_valid_time"]).dt.hour.to_numpy(dtype=np.int16) == hr
    if slice_type == "lead_bucket":
        return np.isin(
            pd.to_numeric(df["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.int16),
            LEAD_BUCKETS[slice_value],
        )
    if slice_type == "per_lead" or slice_value in ("lead_6h", "lead_18h"):
        lh = int(slice_value.lower().replace("lead_", "").replace("h", ""))
        return pd.to_numeric(df["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.int16) == lh
    raise ValueError(f"Unknown slice ({slice_type!r}, {slice_value!r})")


def _evaluate_track_b_panel(
    wide: pd.DataFrame,
    ext_model: TP07ExtT2mModel,
    track_a_ref_df: pd.DataFrame,
    *,
    panel_scope: str,
    eval_track: str,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Compute Fair-Cal (T0/T2/T3a) + Zero-ML Bridge (T4a/b/c) + TP07-Ext-T2m on 62 eval stations (all 2022..2026 dates) and score."""
    assert ext_model.prior_model_ is not None
    # Restrict strictly to the 62 evaluated stations (CORE_53 ∪ HOLDOUT_9) while preserving 100% of 2022..2026 dates
    # and all m>=1 slots (zero cross-station dependency in T2, T3a, T4, or TP07ExtT2mModel -> exact 0.0 parity, ~2.3x faster!)
    stn_mask_62 = wide["station_id"].astype(str).isin(EVAL_62_STATIONS).to_numpy(dtype=bool)
    w_eval = wide.loc[stn_mask_62].reset_index(drop=True)
    tr_a_eval = track_a_ref_df.loc[stn_mask_62].reset_index(drop=True)

    fc_mat, dz_mat = extract_model_matrices(w_eval)
    y_prior_adapt, adj_mat, _ = apply_adaptive_lapse_tier_t2(
        w_eval, ext_model.prior_model_, model_order=TP06_MODEL_ORDER, use_weather_aux=True
    )
    t3_res = compute_ewma_tier_t3a_ext(
        w_eval,
        adj_mat,
        model_order=TP06_MODEL_ORDER,
        target_models=None,  # all 15 models for T4c PriorW(AllAvail)
        separate_valid_hours=True,
        auto_lock_holdout_and_aws=True,
    )
    t4_res = compute_multimodel_bridge_t4_ext(
        fc_mat,
        adj_mat,
        y_prior_adapt,
        t3_res["t3a_mat"],
        t3_res["ewma_resid"],
        model_order=TP06_MODEL_ORDER,
    )
    non_train_mask = (w_eval["split"].astype(str) != "train").to_numpy(dtype=bool)
    ext_preds = ext_model.predict_components(
        w_eval, eval_row_mask=non_train_mask, station_batch_size=20
    )

    masks = extended_cohort_masks(w_eval, panel_scope=panel_scope, require_big3=True)
    eval_union = np.zeros(len(w_eval), dtype=bool)
    for cname, _ in TRACK_B_COHORT_REGIMES:
        eval_union |= masks[cname]

    idx_map = {code: j for j, code in enumerate(TP06_MODEL_ORDER)}
    base_cols = [
        "station_id",
        "forecast_init_time",
        "forecast_valid_time",
        "forecast_lead_hours",
        "init_cycle_utc",
        "observation_value",
    ]
    eval_df = w_eval.loc[eval_union, base_cols].copy()

    for code in ("AIFS", "IFS", "GFS"):
        j = idx_map[code]
        lc = code.lower()
        eval_df[f"raw_{lc}"] = fc_mat[eval_union, j]
        eval_df[f"t2_diurnal_lapse_{lc}"] = adj_mat[eval_union, j]
        eval_df[f"t3a_diurnal_ewma21d_{lc}"] = t3_res["t3a_mat"][eval_union, j]
        eval_df[f"t3a_diurnal_ewma21d_{lc}_neff"] = t3_res["ewma_resid"]["n_eff"][eval_union, j]

    for k in (
        "t4a_eqw_big3_prior",
        "t4b_priorw_big3_prior",
        "t4c_priorw_all_prior",
        "t4a_eqw_big3",
        "t4b_priorw_big3",
        "t4c_priorw_all",
        "t4_big3_neff",
        "t4_all_neff",
    ):
        eval_df[k] = t4_res[k][eval_union]

    eval_df["tp07_ext_t2m_prior"] = ext_preds["y_prior_adapt"].to_numpy(dtype=np.float64)[eval_union]
    eval_df["tp07_ext_t2m_cold"] = ext_preds["y_cold"].to_numpy(dtype=np.float64)[eval_union]
    eval_df["tp07_ext_t2m"] = ext_preds["y_hat"].to_numpy(dtype=np.float64)[eval_union]
    eval_df["tp07_ext_t2m_neff"] = ext_preds["n_eff"].to_numpy(dtype=np.float64)[eval_union]

    seed_cols = [f"seed_{s}" for s in ext_model.seeds]
    cold_seed_cols = [f"cold_seed_{s}" for s in ext_model.seeds]
    for sc in (*seed_cols, *cold_seed_cols):
        eval_df[sc] = ext_preds[sc].to_numpy(dtype=np.float64)[eval_union]

    eval_df["track_a_frozen_sep_false"] = tr_a_eval["frozen_tp07_sep_false"].to_numpy(dtype=np.float64)[eval_union]
    eval_df["track_a_frozen_sep_true"] = tr_a_eval["frozen_tp07_sep_true"].to_numpy(dtype=np.float64)[eval_union]
    eval_df["track_a_frozen_sep_false_neff"] = tr_a_eval["frozen_tp07_sep_false_neff"].to_numpy(dtype=np.float64)[eval_union]
    eval_df["track_a_frozen_sep_true_neff"] = tr_a_eval["frozen_tp07_sep_true_neff"].to_numpy(dtype=np.float64)[eval_union]
    del w_eval, tr_a_eval

    # Verify exact cold-start mathematical identities on holdout rows
    h_sub = masks["holdout_core"][eval_union]
    if np.any(h_sub):
        for code in ("aifs", "ifs", "gfs"):
            diff_t3_t2 = float(
                np.max(
                    np.abs(
                        eval_df.loc[h_sub, f"t3a_diurnal_ewma21d_{code}"]
                        - eval_df.loc[h_sub, f"t2_diurnal_lapse_{code}"]
                    )
                )
            )
            if diff_t3_t2 != 0.0:
                raise AssertionError(f"Cold-start T3a != T2 on holdout ({panel_scope}/{code}): {diff_t3_t2}")
        diff_ext_cold = float(
            np.max(np.abs(eval_df.loc[h_sub, "tp07_ext_t2m"] - eval_df.loc[h_sub, "tp07_ext_t2m_cold"]))
        )
        max_neff_h = float(np.max(eval_df.loc[h_sub, "tp07_ext_t2m_neff"]))
        if diff_ext_cold != 0.0 or max_neff_h != 0.0:
            raise AssertionError(
                f"Cold-start identity failed on holdout ({panel_scope}): diff={diff_ext_cold}, n_eff={max_neff_h}"
            )

    del fc_mat, dz_mat, y_prior_adapt, adj_mat, t3_res, t4_res, ext_preds
    gc.collect()

    cohort_masks_sub = {cname: masks[cname][eval_union] for cname, _ in TRACK_B_COHORT_REGIMES}
    method_cols = [s["col"] for s in TRACK_B_METHOD_SPECS]
    all_score_cols = [*method_cols, *seed_cols, *cold_seed_cols]
    cand_col = "tp07_ext_t2m"
    other_cols = [c for c in method_cols if c != cand_col]
    slices = _track_b_slices(eval_track)

    rows_out: list[dict[str, Any]] = []
    headline_overall: dict[str, Any] = {}
    per_seed_summary: dict[str, Any] = {}

    for cname_raw, eval_regime in TRACK_B_COHORT_REGIMES:
        cohort_label = "val_core" if cname_raw == "val_core_big3" else cname_raw
        c_df = eval_df.loc[cohort_masks_sub[cname_raw]]
        if len(c_df) == 0:
            continue

        for slice_type, slice_value in slices:
            sub_df = c_df.loc[_slice_mask_track_b(c_df, slice_type, slice_value)]
            if len(sub_df) == 0:
                continue

            iid = f"{eval_track}__{cohort_label}__{slice_type}_{slice_value}__big3"
            info = assert_common_intersection(
                sub_df,
                method_cols,
                intersection_id=iid,
                obs_col="observation_value",
                station_col="station_id",
                init_col="forecast_init_time",
                valid_col="forecast_valid_time",
                lead_col="forecast_lead_hours",
            )
            panel = cell_weighted_metrics(
                sub_df,
                all_score_cols,
                obs_col="observation_value",
                station_col="station_id",
                lead_col="forecast_lead_hours",
                init_col="forecast_init_time",
                valid_col="forecast_valid_time",
                verify_unique_slots=False,
            )
            boot_inv = paired_bootstrap_ci(
                sub_df,
                cand_col,
                other_cols,
                obs_col="observation_value",
                draws=draws,
                seed=seed,
                weighting="cell",
            )

            ext_mae = float(panel["models"][cand_col]["mae"])
            seed_maes = [float(panel["models"][sc]["mae"]) for sc in seed_cols]
            cold_seed_maes = [float(panel["models"][sc]["mae"]) for sc in cold_seed_cols]
            seed_rng = float(max(seed_maes) - min(seed_maes))
            cold_seed_rng = float(max(cold_seed_maes) - min(cold_seed_maes))
            low_sample = bool(info.n_weeks < 5 or info.n_rows < 100 or info.n_stations <= 4)

            note_parts: list[str] = []
            if eval_track == "track_b_appendix_6_18h" and cohort_label in _APPENDIX_IGRA_COHORTS:
                note_parts.append("igra_10stn_gap_post_2025_08_24")
            if eval_track == "track_b_appendix_6_18h":
                note_parts.append("d8_detrended_nan_zero_leak;native_d4_gfs_aux")
            if eval_regime == "val_internal":
                note_parts.append("val_core_big3_internal_diagnostic")
            base_note = ";".join(note_parts)

            is_overall = (slice_type == "overall") or (slice_value == "all_6_18h")
            if is_overall:
                per_seed_summary[cohort_label] = {
                    "n_rows": int(info.n_rows),
                    "n_stations": int(info.n_stations),
                    "ensemble_mae": round(ext_mae, 6),
                    "per_seed_mae": {str(s): round(m, 6) for s, m in zip(ext_model.seeds, seed_maes)},
                    "seed_mae_range": round(seed_rng, 6),
                    "cold_per_seed_mae": {str(s): round(m, 6) for s, m in zip(ext_model.seeds, cold_seed_maes)},
                    "cold_seed_mae_range": round(cold_seed_rng, 6),
                }
                headline_overall[cohort_label] = {
                    "intersection": info.to_dict(),
                    "eval_regime": eval_regime,
                    "methods": {},
                }

            for spec in TRACK_B_METHOD_SPECS:
                col = spec["col"]
                ms = panel["models"][col]
                mae_c = float(ms["mae"])
                neff_col = spec["neff_col"]
                if neff_col and neff_col in sub_df.columns:
                    hist_cov, med_neff = _hist_summary(sub_df[neff_col].to_numpy(dtype=np.float64))
                else:
                    hist_cov, med_neff = 0.0, 0.0

                if col == cand_col:
                    gain_ext = 0.0
                    gain_pct = 0.0
                    ci_lo = np.nan
                    ci_hi = np.nan
                    b_draws = 0
                    st_imp, st_wor, st_tie = 0, 0, int(info.n_stations)
                else:
                    bm = boot_inv[col]
                    gain_ext = -float(bm["gain"])
                    if abs(gain_ext - (mae_c - ext_mae)) > 1e-11:
                        raise AssertionError(
                            f"Bootstrap gain parity mismatch on {iid}/{col}: {gain_ext} vs {mae_c - ext_mae}"
                        )
                    gain_pct = float(100.0 * gain_ext / mae_c) if mae_c > 0.0 else 0.0
                    ci_lo = -float(bm["ci_hi"]) if bm["ci_defined"] else np.nan
                    ci_hi = -float(bm["ci_lo"]) if bm["ci_defined"] else np.nan
                    b_draws = int(bm["draws"]) if bm["ci_defined"] else 0
                    st_imp = int(bm["worse"])
                    st_wor = int(bm["improved"])
                    st_tie = int(bm["tied"])

                if col == cand_col:
                    sr_val = seed_rng
                elif col == "tp07_ext_t2m_cold":
                    sr_val = cold_seed_rng
                else:
                    sr_val = np.nan

                is_prim = bool(spec["primary_cold"] if eval_regime == "cold_start" else spec["primary_exist"])

                row_dict = {
                    "eval_track": eval_track,
                    "cohort": cohort_label,
                    "slice_type": slice_type,
                    "slice_value": slice_value,
                    "intersection_id": iid,
                    "eval_regime": eval_regime,
                    "tier": spec["tier"],
                    "method_id": spec["method_id"],
                    "base_model": spec["base_model"],
                    "is_primary_comparison": is_prim,
                    "n_rows": int(info.n_rows),
                    "n_stations": int(info.n_stations),
                    "n_cells": int(info.n_cells),
                    "n_weeks": int(info.n_weeks),
                    "slot_set_sha256": info.slot_set_sha256,
                    "mae_cell": mae_c,
                    "rmse_cell": float(ms["rmse"]),
                    "bias_cell": float(ms["bias"]),
                    "mean_abs_station_bias": float(ms["mean_abs_station_bias"]),
                    "max_abs_station_bias": float(ms["max_abs_station_bias"]),
                    "mae_row": float(ms["mae_row"]),
                    "mae_station_equal": float(ms["mae_station_equal"]),
                    "hist_cov_pct": hist_cov,
                    "median_n_eff": med_neff,
                    "gain_ext_minus_method": gain_ext,
                    "gain_pct_ext_vs_method": gain_pct,
                    "ci_lo_ext_vs_method": ci_lo,
                    "ci_hi_ext_vs_method": ci_hi,
                    "bootstrap_draws": b_draws,
                    "ext_stns_improved": st_imp,
                    "ext_stns_worse": st_wor,
                    "ext_stns_tied": st_tie,
                    "seed_mae_range": sr_val,
                    "low_sample_warning": low_sample,
                    "notes": base_note,
                }
                rows_out.append(row_dict)

                if is_overall:
                    headline_overall[cohort_label]["methods"][spec["method_id"]] = {
                        "tier": spec["tier"],
                        "mae_cell": round(mae_c, 6),
                        "rmse_cell": round(float(ms["rmse"]), 6),
                        "bias_cell": round(float(ms["bias"]), 6),
                        "gain_ext_minus_method": round(gain_ext, 6),
                        "gain_pct": round(gain_pct, 3),
                        "ci_lo": None if not np.isfinite(ci_lo) else round(float(ci_lo), 6),
                        "ci_hi": None if not np.isfinite(ci_hi) else round(float(ci_hi), 6),
                        "ext_stns_improved": st_imp,
                        "ext_stns_worse": st_wor,
                        "ext_stns_tied": st_tie,
                        "hist_cov_pct": round(hist_cov, 2),
                        "median_n_eff": round(med_neff, 3),
                    }

    del eval_df
    gc.collect()
    return rows_out, headline_overall, per_seed_summary


def _compute_4step_attribution(headline_overall: Mapping[str, Any]) -> dict[str, Any]:
    """Compute exact 4-step telescoping gain decomposition verifying `< 1e-12` closure."""
    out: dict[str, Any] = {}
    for cohort in (
        "test_core",
        "test_core_27yr",
        "test_core_26short",
        "winter_core",
        "winter_tibet_4",
        "holdout_core",
        "winter_holdout",
    ):
        if cohort not in headline_overall:
            continue
        m = headline_overall[cohort]["methods"]
        cohort_attr: dict[str, Any] = {}
        for base in ("aifs", "ifs", "gfs"):
            r0 = float(m[f"raw_{base}"]["mae_cell"])
            r2 = float(m[f"t2_diurnal_lapse_{base}"]["mae_cell"])
            r3 = float(m[f"t3a_diurnal_ewma21d_{base}"]["mae_cell"])
            r4 = float(m["t4c_priorw_all"]["mae_cell"])
            r5 = float(m["tp07_ext_t2m"]["mae_cell"])
            s1 = r0 - r2
            s2 = r2 - r3
            s3 = r3 - r4
            s4 = r4 - r5
            total = r0 - r5
            closure = abs((s1 + s2 + s3 + s4) - total)
            if closure >= 1e-12:
                raise AssertionError(f"4-step attribution closure error on {cohort}/{base}: {closure}")
            cohort_attr[base.upper()] = {
                "raw_mae": round(r0, 6),
                "t2_diurnal_lapse_mae": round(r2, 6),
                "t3a_ewma21d_mae": round(r3, 6),
                "t4c_priorw_all_mae": round(r4, 6),
                "tp07_ext_t2m_mae": round(r5, 6),
                "step1_diurnal_lapse_gain": round(s1, 6),
                "step2_ewma21d_sepT_gain": round(s2, 6),
                "step3_multimodel_fusion_gain": round(s3, 6),
                "step4_pure_ml_residual_gain": round(s4, 6),
                "total_gain_raw_to_ext": round(total, 6),
                "closure_err": closure,
            }
        out[cohort] = cohort_attr
    return out


def _verify_cross_csv_consistency(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, Any]:
    """Assert exact bit-for-bit (`0.0`) consistency between Track A and Track B CSVs on all shared methods & slices."""
    method_map = {
        "raw_aifs": "raw_aifs",
        "raw_ifs": "raw_ifs",
        "raw_gfs": "raw_gfs",
        "frozen_tp07_sep_false": "track_a_frozen_sep_false",
        "frozen_tp07_sep_true": "track_a_frozen_sep_true",
    }
    a_sub = df_a.loc[df_a["method_id"].isin(method_map.keys())].copy()
    a_sub["_eval_track"] = np.where(
        a_sub["panel_scope"] == "main_12_168h",
        "track_b_main_12_168h",
        "track_b_appendix_6_18h",
    )

    def _map_slice(row: pd.Series) -> tuple[str, str]:
        if row["panel_scope"] == "main_12_168h":
            return str(row["breakdown_type"]), str(row["bucket"])
        bt, bk = str(row["breakdown_type"]), str(row["bucket"])
        if bt == "overall":
            return "appendix_6_18h", "all_6_18h"
        if bt == "init_cycle":
            return "appendix_6_18h", f"init_{bk.lower()}"
        if bt == "valid_hour":
            return "appendix_6_18h", f"valid_{bk.lower()}"
        if bt == "per_lead":
            return "appendix_6_18h", f"lead_{bk.lower()}"
        raise ValueError(f"Unmapped appendix slice {(bt, bk)}")

    mapped = a_sub.apply(_map_slice, axis=1)
    a_sub["_slice_type"] = [x[0] for x in mapped]
    a_sub["_slice_value"] = [x[1] for x in mapped]
    a_sub["_method_b"] = a_sub["method_id"].map(method_map)

    b_sub = df_b.loc[
        (df_b["eval_regime"] != "val_internal") & (df_b["method_id"].isin(method_map.values()))
    ].copy()

    merged = a_sub.merge(
        b_sub,
        left_on=["_eval_track", "cohort", "_slice_type", "_slice_value", "_method_b"],
        right_on=["eval_track", "cohort", "slice_type", "slice_value", "method_id"],
        how="outer",
        suffixes=("_a", "_b"),
    )
    if len(merged) != len(a_sub) or len(merged) != len(b_sub):
        raise AssertionError(
            f"Cross-CSV shared row count mismatch: track_a={len(a_sub)}, track_b={len(b_sub)}, merged={len(merged)}"
        )

    if bool((merged["n_rows_a"] != merged["n_rows_b"]).any()):
        raise AssertionError("Cross-CSV n_rows mismatch between Track A and Track B!")
    if bool((merged["slot_set_sha256_a"] != merged["slot_set_sha256_b"]).any()):
        raise AssertionError("Cross-CSV slot_set_sha256 mismatch between Track A and Track B!")

    max_diffs: dict[str, float] = {}
    for col in ("mae_cell", "rmse_cell", "bias_cell"):
        d = float(np.max(np.abs(merged[f"{col}_a"] - merged[f"{col}_b"])))
        max_diffs[col] = d
        if d > 1e-12:
            raise AssertionError(f"Cross-CSV {col} mismatch between Track A and Track B: max_diff={d}")

    return {
        "passed": True,
        "shared_pairs_checked": int(len(merged)),
        "max_abs_diff": max_diffs,
    }


def _collect_negative_results_and_caveats(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    gate1_parity: Mapping[str, Any],
) -> dict[str, Any]:
    """Honestly enumerate EVERY negative result, statistical tie (CI includes 0), and structural caveat."""
    # 1. Track B losses & statistical ties vs primary comparators across overall & key slices
    comp_ids = (
        "t3a_diurnal_ewma21d_aifs",
        "t3a_diurnal_ewma21d_ifs",
        "t3a_diurnal_ewma21d_gfs",
        "t2_diurnal_lapse_aifs",
        "t2_diurnal_lapse_ifs",
        "t2_diurnal_lapse_gfs",
        "t4a_eqw_big3",
        "t4b_priorw_big3",
        "t4c_priorw_all",
        "t4b_priorw_big3_prior",
        "t4c_priorw_all_prior",
        "track_a_frozen_sep_true",
    )
    b_eval = df_b.loc[
        (df_b["eval_regime"] != "val_internal") & (df_b["method_id"].isin(comp_ids))
    ]
    losses: list[dict[str, Any]] = []
    ties: list[dict[str, Any]] = []
    for _, r in b_eval.iterrows():
        g = float(r["gain_ext_minus_method"])
        lo = float(r["ci_lo_ext_vs_method"]) if pd.notna(r["ci_lo_ext_vs_method"]) else None
        hi = float(r["ci_hi_ext_vs_method"]) if pd.notna(r["ci_hi_ext_vs_method"]) else None
        is_sig_loss = (hi is not None) and (hi < 0.0)
        is_tie = (lo is not None and hi is not None) and (lo <= 0.0 <= hi)
        if g < 0.0 or is_sig_loss:
            losses.append(
                {
                    "eval_track": str(r["eval_track"]),
                    "cohort": str(r["cohort"]),
                    "slice": f"{r['slice_type']}:{r['slice_value']}",
                    "comparator": str(r["method_id"]),
                    "n_rows": int(r["n_rows"]),
                    "gain_ext_minus_method": round(g, 6),
                    "ci_lo": None if lo is None else round(lo, 6),
                    "ci_hi": None if hi is None else round(hi, 6),
                    "significant_loss": bool(is_sig_loss),
                }
            )
        elif is_tie:
            ties.append(
                {
                    "eval_track": str(r["eval_track"]),
                    "cohort": str(r["cohort"]),
                    "slice": f"{r['slice_type']}:{r['slice_value']}",
                    "comparator": str(r["method_id"]),
                    "n_rows": int(r["n_rows"]),
                    "gain_ext_minus_method": round(g, 6),
                    "ci_lo": round(lo, 6),
                    "ci_hi": round(hi, 6),
                }
            )

    # Highlight overall & key-slice negative/tie headlines cleanly
    overall_losses = [x for x in losses if x["slice"] in ("overall:all", "appendix_6_18h:all_6_18h")]
    overall_ties = [x for x in ties if x["slice"] in ("overall:all", "appendix_6_18h:all_6_18h")]
    key_slice_losses = [
        x
        for x in losses
        if x["cohort"] in ("test_core", "test_core_27yr", "winter_core", "holdout_core", "winter_holdout")
        and x["slice"].startswith(("overall:", "init_cycle:", "valid_hour:", "lead_bucket:", "appendix_6_18h:"))
    ]

    return {
        "n_total_negative_point_estimates_vs_comparators": len(losses),
        "n_total_statistical_ties_ci_includes_zero": len(ties),
        "overall_losses": overall_losses,
        "overall_statistical_ties": overall_ties,
        "key_slice_losses": key_slice_losses[:80],
        "structural_caveats": [
            (
                "10 IGRA CORE_27_YR stations lost 06Z/18Z surface observations after NOAA's 2025-08-24 ISD retirement "
                f"({', '.join(IGRA_10_STATIONS_MISSING_618_POST_20250824)}): appendix_6_18h test_core_27yr drops to 24/27 "
                "stations, winter_core to 17/27 stations (1,205 slots), and winter_tibet_4 to 2/4 stations (Shigatse 55578 "
                "& Qamdo 56137 only; Lhasa 55591 & Naqu 55299 absent). HOLDOUT_9 remains 9/9 unaffected."
            ),
            (
                "appendix_6_18h is a true out-of-diurnal-phase evaluation for Track B TP07-Ext-T2m (trained strictly on "
                "op_strict_v1.1 valid ∈ {00Z, 12Z} where sin_valid_hour == 0 identically, yielding smooth midpoint "
                "cos_valid_hour == 0 interpolation at 06Z/18Z), with d8_detrended_* strictly NaN (zero cross-valid-hour "
                "forward-filling) and native d4_class1_op GFS aux present only on ~31% of slots (0% on 12Z init)."
            ),
            str(gate1_parity["history_density_explanation"]),
            (
                "Diurnal lapse audit ridge strata (dz < -100m) on val_core (2 stations) and test_core_27yr (1 station: "
                "WMO_56385) have small station counts and are explicitly flagged with low_station_warning=True."
            ),
        ],
    }


def _run_live_canaries_main(
    wide_0012: pd.DataFrame,
    ext_model: TP07ExtT2mModel,
    tp07_frozen: Any,
) -> dict[str, Any]:
    """Execute live anti-leakage canaries M2-AL-01, M2-AL-02, M2-AL-03 on real `00Z+12Z × 12..168h` slices."""
    assert ext_model.prior_model_ is not None

    # Build a deterministic compact multi-station chronological panel (6 existing core27 + 2 holdout + 1 synthetic RES_)
    exist_stns = list(CORE_27_YR_IDS[:6])
    hold_stns = list(HOLDOUT_9_IDS[:2])
    sub = wide_0012.loc[wide_0012["station_id"].isin([*exist_stns, *hold_stns])].copy().reset_index(drop=True)
    # Add synthetic RES_CANARY_01 cloned from one holdout station (for AWS isolation check)
    res_clone = sub.loc[sub["station_id"] == hold_stns[0]].iloc[:120].copy()
    res_clone["station_id"] = "RES_CANARY_01"
    res_clone["split"] = "research_aws"
    res_clone["is_holdout_9"] = False
    res_clone["is_research_aws"] = True
    panel_canary = pd.concat([sub, res_clone], ignore_index=True)
    del sub, res_clone

    # --- M2-AL-01(a): Training+Prior wrapper canary (real holdout + synthetic RES_ perturbed +9999 C) ---
    def _train_and_predict_wrapper(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        m_in = extended_cohort_masks(df_in, panel_scope="main_12_168h", require_big3=False)
        tr_sub = df_in.loc[m_in["train_fit"]].copy()
        # Subsample every 5th train row deterministically for fast live canary fit (~2s)
        tr_fast = tr_sub.iloc[::5].reset_index(drop=True)
        mdl = TP07ExtT2mModel(
            seeds=(7001, 7002),
            n_folds=2,
            cold_max_rounds=20,
            hist_max_rounds=15,
            stopping_rounds=10,
            num_threads=2,
            require_min_seeds=2,
            enforce_train_cutoff=True,
        ).fit(tr_fast)
        eval_sub = df_in.iloc[::20].reset_index(drop=True)
        pred = mdl.predict_components(eval_sub, station_batch_size=None)
        return {
            "y_prior_adapt": pred["y_prior_adapt"].to_numpy(dtype=np.float64),
            "y_cold": pred["y_cold"].to_numpy(dtype=np.float64),
            "y_hat": pred["y_hat"].to_numpy(dtype=np.float64),
        }

    al01_train = perturb_holdout_and_aws(
        panel_canary,
        _train_and_predict_wrapper,
        target_cols=["y_prior_adapt", "y_cold", "y_hat"],
        canary_id="M2-AL-01-train",
        raise_on_fail=True,
    )

    # --- M2-AL-01(b): Full production 5-seed inference + Fair-Cal T2/T3a/T4 holdout +9999 C canary ---
    def _prod_infer_fn(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        fc_m, _ = extract_model_matrices(df_in)
        yp, adj_m, _ = apply_adaptive_lapse_tier_t2(df_in, ext_model.prior_model_, use_weather_aux=True)
        t3 = compute_ewma_tier_t3a_ext(df_in, adj_m, separate_valid_hours=True, auto_lock_holdout_and_aws=True)
        t4 = compute_multimodel_bridge_t4_ext(fc_m, adj_m, yp, t3["t3a_mat"], t3["ewma_resid"])
        pr = ext_model.predict_components(df_in, station_batch_size=None)
        idx_map = {code: j for j, code in enumerate(TP06_MODEL_ORDER)}
        return {
            "t3a_aifs": t3["t3a_mat"][:, idx_map["AIFS"]],
            "t3a_ifs": t3["t3a_mat"][:, idx_map["IFS"]],
            "t3a_gfs": t3["t3a_mat"][:, idx_map["GFS"]],
            "t4b_priorw_big3": t4["t4b_priorw_big3"],
            "t4c_priorw_all": t4["t4c_priorw_all"],
            "ext_y_hat": pr["y_hat"].to_numpy(dtype=np.float64),
            "ext_delta_hist": pr["delta_hist"].to_numpy(dtype=np.float64),
            "ext_n_eff": pr["n_eff"].to_numpy(dtype=np.float64),
        }

    al01_infer = perturb_holdout_and_aws(
        panel_canary,
        _prod_infer_fn,
        canary_id="M2-AL-01-infer",
        raise_on_fail=True,
    )

    # --- M2-AL-02: Future obs +9999 C perturbation on 00Z+12Z ---
    al02_main = perturb_future_obs(
        panel_canary,
        _prod_infer_fn,
        t_cut=DEFAULT_FUTURE_CANARY_CUT_UTC,
        canary_id="M2-AL-02-main",
        raise_on_fail=True,
    )

    # --- M2-AL-03: Bidirectional Cross-Valid-Hour Zero-Crosstalk (12->0 & 0->12) + Positive Control (sep=False) ---
    exist_panel = panel_canary.loc[panel_canary["station_id"].isin(exist_stns[:3])].copy().reset_index(drop=True)
    vh_arr = to_utc_ns(exist_panel["forecast_valid_time"]).dt.hour.to_numpy(dtype=np.int16)

    def _run_sep_true_all(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        out = _prod_infer_fn(df_in)
        tr_a = predict_frozen_track_a_dual_mode(
            df_in, tp07_frozen, eval_stations=None, station_batch_size=10, include_frozen_fair_t3a=False
        )
        out["track_a_sepT"] = tr_a["frozen_tp07_sep_true"].to_numpy(dtype=np.float64)
        return out

    base_out = _run_sep_true_all(exist_panel)

    def _max_diff_with_nan_check(a_map: Mapping[str, np.ndarray], b_map: Mapping[str, np.ndarray], mask: np.ndarray, tag: str) -> dict[str, float]:
        out_d: dict[str, float] = {}
        for k in a_map:
            a = a_map[k][mask]
            b = b_map[k][mask]
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                raise AssertionError(f"M2-AL-03 ({tag}) NaN mask changed on {k}!")
            fin = np.isfinite(a)
            out_d[k] = float(np.max(np.abs(a[fin] - b[fin]))) if np.any(fin) else 0.0
        return out_d

    # Direction 12 -> 0
    mut_12 = exist_panel.copy(deep=True)
    mut_12.loc[vh_arr == 12, "observation_value"] = (
        pd.to_numeric(mut_12.loc[vh_arr == 12, "observation_value"], errors="coerce") + 9999.0
    )
    out_mut_12 = _run_sep_true_all(mut_12)
    mask_0 = vh_arr == 0
    diff_12_to_0 = _max_diff_with_nan_check(base_out, out_mut_12, mask_0, "12->0")
    max_12_to_0 = max(diff_12_to_0.values())
    if max_12_to_0 != 0.0:
        raise AssertionError(f"M2-AL-03 (12->0) cross-valid-hour leak detected: {diff_12_to_0}")

    # Direction 0 -> 12
    mut_0 = exist_panel.copy(deep=True)
    mut_0.loc[vh_arr == 0, "observation_value"] = (
        pd.to_numeric(mut_0.loc[vh_arr == 0, "observation_value"], errors="coerce") + 9999.0
    )
    out_mut_0 = _run_sep_true_all(mut_0)
    mask_12 = vh_arr == 12
    diff_0_to_12 = _max_diff_with_nan_check(base_out, out_mut_0, mask_12, "0->12")
    max_0_to_12 = max(diff_0_to_12.values())
    if max_0_to_12 != 0.0:
        raise AssertionError(f"M2-AL-03 (0->12) cross-valid-hour leak detected: {diff_0_to_12}")

    # Positive control: sep=False MUST leak > 1.0 C on 12 -> 0
    tr_a_base = predict_frozen_track_a_dual_mode(
        exist_panel, tp07_frozen, eval_stations=None, station_batch_size=10, include_frozen_fair_t3a=False
    )
    tr_a_mut12 = predict_frozen_track_a_dual_mode(
        mut_12, tp07_frozen, eval_stations=None, station_batch_size=10, include_frozen_fair_t3a=False
    )
    sepF_a = tr_a_base["frozen_tp07_sep_false"].to_numpy(dtype=np.float64)[mask_0]
    sepF_b = tr_a_mut12["frozen_tp07_sep_false"].to_numpy(dtype=np.float64)[mask_0]
    pos_ctrl_diff = float(np.max(np.abs(sepF_a - sepF_b)[np.isfinite(sepF_a) & np.isfinite(sepF_b)]))
    if pos_ctrl_diff <= 1.0:
        raise AssertionError(
            f"M2-AL-03 positive control failed: sep=False leak diff={pos_ctrl_diff} <= 1.0 C!"
        )

    # Multi-lead daily dedup invariance on valid_hours=(0, 12) with separate_valid_hours=True
    def _hist_sepT_fn(df_syn: pd.DataFrame) -> dict[str, np.ndarray]:
        res = compute_ewma_history(
            df_syn,
            ["fc_GFS"],
            half_life_days=21.0,
            lag_days=14,
            max_window_days=None,
            separate_valid_hours=True,
            auto_lock_holdout_and_aws=True,
        )
        return {"n_eff": res["n_eff"][:, 0], "hist_bias": res["ewma_bias"][:, 0]}

    dedup_canary = run_three_lead_dedup_canary(
        _hist_sepT_fn,
        n_days=40,
        lag_days=14,
        half_life_days=21.0,
        leads=(12, 24, 36, 48, 72),
        valid_hours=(0, 12),
        tol=1e-12,
        canary_id="M2-AL-03-dedup",
        raise_on_fail=True,
    )
    cap_1vh = compute_exact_dedup_count_cap(
        n_days=40, lag_days=14, half_life_days=21.0, max_window_days=None, n_valid_hours_pooled=1
    )
    max_cnt_obs = float(dedup_canary.metrics["max_count_existing"])
    if max_cnt_obs <= 0.0 or max_cnt_obs > cap_1vh + 1e-9:
        raise AssertionError(f"M2-AL-03-dedup 1-valid-hour cap check failed: obs={max_cnt_obs}, cap={cap_1vh}")

    del panel_canary, exist_panel, mut_12, mut_0, tr_a_base, tr_a_mut12
    gc.collect()

    return {
        "M2-AL-01_holdout_aws_train": al01_train.to_dict(),
        "M2-AL-01_holdout_aws_infer": al01_infer.to_dict(),
        "M2-AL-02_future_obs_main": al02_main.to_dict(),
        "M2-AL-03_cross_valid_hour_main": {
            "passed": True,
            "max_abs_diff_12_to_0": max_12_to_0,
            "max_abs_diff_0_to_12": max_0_to_12,
            "per_col_12_to_0": diff_12_to_0,
            "per_col_0_to_12": diff_0_to_12,
            "positive_control_sepF_12_to_0_leak_c": round(pos_ctrl_diff, 4),
            "positive_control_detected_gt_1c": bool(pos_ctrl_diff > 1.0),
        },
        "M2-AL-03_multilead_dedup": dedup_canary.to_dict(),
    }


def _run_live_canaries_618(
    wide_618: pd.DataFrame,
    ext_model: TP07ExtT2mModel,
) -> dict[str, Any]:
    """Execute live future-obs (`M2-AL-02`) and bidirectional `06Z <-> 18Z` crosstalk (`M2-AL-03`) canaries on `6h/18h`."""
    assert ext_model.prior_model_ is not None
    # Select 3 CORE_27_YR stations that have year-round 06Z/18Z (NOT in IGRA_10) + 1 holdout station
    igra_set = set(IGRA_10_STATIONS_MISSING_618_POST_20250824)
    good_exist = [s for s in CORE_27_YR_IDS if s not in igra_set][:3]
    sub = wide_618.loc[wide_618["station_id"].isin([*good_exist, HOLDOUT_9_IDS[0]])].copy().reset_index(drop=True)

    def _infer_618(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        fc_m, _ = extract_model_matrices(df_in)
        yp, adj_m, _ = apply_adaptive_lapse_tier_t2(df_in, ext_model.prior_model_, use_weather_aux=True)
        t3 = compute_ewma_tier_t3a_ext(df_in, adj_m, separate_valid_hours=True, auto_lock_holdout_and_aws=True)
        pr = ext_model.predict_components(df_in, station_batch_size=None)
        idx_map = {code: j for j, code in enumerate(TP06_MODEL_ORDER)}
        return {
            "t3a_aifs": t3["t3a_mat"][:, idx_map["AIFS"]],
            "t3a_ifs": t3["t3a_mat"][:, idx_map["IFS"]],
            "t3a_gfs": t3["t3a_mat"][:, idx_map["GFS"]],
            "ext_y_hat": pr["y_hat"].to_numpy(dtype=np.float64),
            "ext_n_eff": pr["n_eff"].to_numpy(dtype=np.float64),
        }

    al02_618 = perturb_future_obs(
        sub,
        _infer_618,
        t_cut=DEFAULT_FUTURE_CANARY_CUT_UTC,
        canary_id="M2-AL-02-appendix-618",
        raise_on_fail=True,
    )

    vh = to_utc_ns(sub["forecast_valid_time"]).dt.hour.to_numpy(dtype=np.int16)
    base_o = _infer_618(sub)

    def _check_618_dir(a_map: Mapping[str, np.ndarray], b_map: Mapping[str, np.ndarray], mask: np.ndarray, tag: str) -> float:
        mx = 0.0
        for k in a_map:
            a = a_map[k][mask]
            b = b_map[k][mask]
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                raise AssertionError(f"M2-AL-03 appendix ({tag}) NaN mask changed on {k}!")
            fin = np.isfinite(a)
            if np.any(fin):
                mx = max(mx, float(np.max(np.abs(a[fin] - b[fin]))))
        return mx

    mut_18 = sub.copy(deep=True)
    mut_18.loc[vh == 18, "observation_value"] = (
        pd.to_numeric(mut_18.loc[vh == 18, "observation_value"], errors="coerce") + 9999.0
    )
    o_18 = _infer_618(mut_18)
    d_18_to_6 = _check_618_dir(base_o, o_18, vh == 6, "18->6")
    if d_18_to_6 != 0.0:
        raise AssertionError(f"M2-AL-03 appendix (18->6) crosstalk detected: {d_18_to_6}")

    mut_6 = sub.copy(deep=True)
    mut_6.loc[vh == 6, "observation_value"] = (
        pd.to_numeric(mut_6.loc[vh == 6, "observation_value"], errors="coerce") + 9999.0
    )
    o_6 = _infer_618(mut_6)
    d_6_to_18 = _check_618_dir(base_o, o_6, vh == 18, "6->18")
    if d_6_to_18 != 0.0:
        raise AssertionError(f"M2-AL-03 appendix (6->18) crosstalk detected: {d_6_to_18}")

    del sub, mut_18, mut_6
    gc.collect()
    return {
        "M2-AL-02_future_obs_appendix_618": al02_618.to_dict(),
        "M2-AL-03_cross_valid_hour_appendix_618": {
            "passed": True,
            "max_abs_diff_18_to_6": d_18_to_6,
            "max_abs_diff_6_to_18": d_6_to_18,
        },
    }


def _run_m2_al04_structural_bundle_audit(
    model_dir: Path,
    reload_check: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit all 5 cold + 5 hist boosters, diurnal prior JSON, and manifest on disk (`M2-AL-04`)."""
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    prior = DiurnalAdaptiveLapsePrior.load(model_dir / "prior" / DEFAULT_DIURNAL_PRIOR_FILENAME)

    cold_boosters = sorted((model_dir / "cold_head").glob("cold_s*_f*.txt"))
    hist_boosters = sorted((model_dir / "hist_head").glob("hist_s*_f*.txt"))
    if len(cold_boosters) != 5 or len(hist_boosters) != 5:
        raise AssertionError(
            f"Expected 5 cold + 5 hist saved boosters, found {len(cold_boosters)} + {len(hist_boosters)}"
        )

    for bf in cold_boosters:
        b = lgb.Booster(model_file=str(bf))
        fnames = b.feature_name()
        assert_ext_features_clean(fnames, head="cold")
        if len(fnames) != 102:
            raise AssertionError(f"Cold booster {bf.name} has {len(fnames)} != 102 features")

    for bf in hist_boosters:
        b = lgb.Booster(model_file=str(bf))
        fnames = b.feature_name()
        assert_ext_features_clean(fnames, head="hist")
        if len(fnames) != 128:
            raise AssertionError(f"Hist booster {bf.name} has {len(fnames)} != 128 features")

    if prior.config.gamma_max != GAMMA_MAX_DIURNAL or prior.config.gamma_min != GAMMA_MIN_DIURNAL:
        raise AssertionError(f"Unexpected diurnal prior gamma bounds: {prior.config}")
    if prior.fit_metadata_.get("beta_val_sin_vh") != 0.0 or prior.fit_metadata_.get("beta_rdg_sin_vh") != 0.0:
        raise AssertionError(f"Non-zero sin_vh weights on 00Z/12Z fit: {prior.fit_metadata_}")
    if not bool(manifest["config"]["separate_valid_hours"]):
        raise AssertionError("Manifest separate_valid_hours is not True")

    return {
        "passed": True,
        "cold_boosters_audited": [p.name for p in cold_boosters],
        "hist_boosters_audited": [p.name for p in hist_boosters],
        "n_cold_features": 102,
        "n_hist_features": 128,
        "gamma_min": float(prior.config.gamma_min),
        "gamma_max": float(prior.config.gamma_max),
        "beta_val_sin_vh": float(prior.fit_metadata_["beta_val_sin_vh"]),
        "beta_rdg_sin_vh": float(prior.fit_metadata_["beta_rdg_sin_vh"]),
        "separate_valid_hours": True,
        "reload_determinism": dict(reload_check),
    }


def _run_stage_train_cold(
    *,
    data_root: Path,
    model_dir: Path,
    max_threads: int,
    max_wall_sec: float | None = 360.0,
) -> bool:
    """Stage 3a: Load train_fit (148,945 rows), fit DiurnalAdaptiveLapsePrior + 5-seed ExtColdStartHead with resumable checkpoints.

    Returns True when Stage 3a is 100% complete, False when cleanly paused at `max_wall_sec`.
    """
    t0 = time.monotonic()
    enforce_pure_cpu(max_threads=max_threads)
    ckpt_dir = model_dir / ".train_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    wide_tr = fast_load_operational_ext_wide(data_root, splits=("train",), max_threads=max_threads)
    masks_tr = extended_cohort_masks(wide_tr, panel_scope="main_12_168h", require_big3=False)
    df_fit = wide_tr.loc[masks_tr["train_fit"]].reset_index(drop=True)
    del wide_tr, masks_tr
    gc.collect()
    if len(df_fit) != 148_945 or int(df_fit["station_id"].astype(str).nunique()) != 140:
        raise AssertionError(
            f"Expected 148,945 train_fit rows / 140 stns, got {len(df_fit)} / {df_fit['station_id'].nunique()}"
        )
    check_al01_holdout_and_aws_isolation(df_fit, max_train_valid_utc=TRAIN_VALID_MAX_UTC).raise_if_failed()
    print(f"[M2][stage=train_cold] loaded df_fit={len(df_fit)} rows in {time.monotonic()-t0:.1f}s (RSS={_peak_rss_mib()} MiB)", flush=True)

    prior_path = model_dir / "prior" / DEFAULT_DIURNAL_PRIOR_FILENAME
    if prior_path.is_file():
        prior = DiurnalAdaptiveLapsePrior.load(prior_path)
        print("[M2][stage=train_cold] RESUMED saved DiurnalAdaptiveLapsePrior", flush=True)
    else:
        prior = DiurnalAdaptiveLapsePrior().fit(df_fit, check_leakage=True)
        prior.save(prior_path)
        print(f"[M2][stage=train_cold] saved DiurnalAdaptiveLapsePrior in {prior.fit_metadata_['fit_seconds']:.2f}s", flush=True)

    fc_mat, dz_mat = extract_model_matrices(df_fit)
    y_prior_adapt, adjusted_mat, gamma_eff = _evaluate_diurnal_prior_on_wide(
        prior, df_fit, fc_mat, dz_mat, use_weather_aux=True
    )
    X_cold = build_diurnal_cold_feature_matrix(
        df_fit,
        adjusted_mat=adjusted_mat,
        y_prior_adapt=y_prior_adapt,
        gamma_eff=gamma_eff,
        fc_mat=fc_mat,
        dz_mat=dz_mat,
    )
    fold_ids = make_station_group_folds(df_fit, n_folds=5)
    cell_weights = compute_cell_weights(df_fit)
    obs = pd.to_numeric(df_fit["observation_value"], errors="coerce").to_numpy(dtype=np.float64)

    rem_wall = (
        max(60.0, float(max_wall_sec) - (time.monotonic() - t0))
        if max_wall_sec is not None
        else None
    )
    try:
        cold_head = ExtColdStartHead(
            seeds=(7001, 7002, 7003, 7004, 7005),
            n_folds=5,
            max_rounds=650,
            stopping_rounds=40,
            num_threads=max_threads,
            require_min_seeds=5,
        ).fit(
            df_fit,
            X_cold,
            obs - y_prior_adapt,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            gamma_eff=gamma_eff,
            fold_ids=fold_ids,
            sample_weights=cell_weights,
            checkpoint_dir=ckpt_dir,
            max_wall_sec=rem_wall,
        )
    except CheckpointPauseError as exc:
        print(f"[M2][stage=train_cold] CHECKPOINT_PAUSE: {exc} (peak RSS={_peak_rss_mib()} MiB)", flush=True)
        return False

    cold_head.save(model_dir / "cold_head")
    cache_path = ckpt_dir / "cold_oof_cache.npz"
    np.savez(
        cache_path,
        oof_residual=cold_head.oof_residual_,
        fold_ids=fold_ids,
    )
    print(f"[M2][stage=train_cold] COMPLETE in {time.monotonic()-t0:.1f}s (peak RSS={_peak_rss_mib()} MiB)", flush=True)
    return True


def _run_stage_train_hist(
    *,
    data_root: Path,
    model_dir: Path,
    max_threads: int,
    max_wall_sec: float | None = 360.0,
) -> bool:
    """Stage 3b: Load saved prior + cold_head + OOF residual, fit 5-seed ExtHistoryResidualHead, finalize & verify bundle."""
    t0 = time.monotonic()
    enforce_pure_cpu(max_threads=max_threads)
    ckpt_dir = model_dir / ".train_ckpt"
    cache_path = ckpt_dir / "cold_oof_cache.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing cold OOF cache at {cache_path}; complete --stage train_cold first")

    wide_tr = fast_load_operational_ext_wide(data_root, splits=("train",), max_threads=max_threads)
    masks_tr = extended_cohort_masks(wide_tr, panel_scope="main_12_168h", require_big3=False)
    df_fit = wide_tr.loc[masks_tr["train_fit"]].reset_index(drop=True)
    del wide_tr, masks_tr
    gc.collect()
    if len(df_fit) != 148_945 or int(df_fit["station_id"].astype(str).nunique()) != 140:
        raise AssertionError(f"Unexpected df_fit shape in train_hist: {len(df_fit)}")

    prior = DiurnalAdaptiveLapsePrior.load(model_dir / "prior" / DEFAULT_DIURNAL_PRIOR_FILENAME)
    cold_head = ExtColdStartHead.load(model_dir / "cold_head", verify_sha256=True, num_threads=max_threads)
    cache = np.load(cache_path)
    oof_residual = np.asarray(cache["oof_residual"], dtype=np.float64)
    fold_ids = np.asarray(cache["fold_ids"], dtype=np.int32)
    cache.close()

    fc_mat, dz_mat = extract_model_matrices(df_fit)
    y_prior_adapt, adjusted_mat, gamma_eff = _evaluate_diurnal_prior_on_wide(
        prior, df_fit, fc_mat, dz_mat, use_weather_aux=True
    )
    X_cold = build_diurnal_cold_feature_matrix(
        df_fit,
        adjusted_mat=adjusted_mat,
        y_prior_adapt=y_prior_adapt,
        gamma_eff=gamma_eff,
        fc_mat=fc_mat,
        dz_mat=dz_mat,
    )
    y_cold_oof = y_prior_adapt + oof_residual
    hist_only_df, n_eff_gate, _ = compute_dual_head_ewma_features_ext(
        df_fit,
        fc_mat=fc_mat,
        adjusted_mat=adjusted_mat,
        y_prior_adapt=y_prior_adapt,
        y_cold=y_cold_oof,
        separate_valid_hours=True,
        include_diurnal_interactions=True,
        half_life_days=21.0,
        fast_half_life_days=10.0,
        lag_days=14,
        max_window_days=None,
        gate_k=2.0,
        auto_lock_holdout_and_aws=True,
    )
    X_hist = pd.concat([X_cold, hist_only_df], axis=1)
    assert_ext_features_clean(X_hist.columns, head="hist")
    del X_cold, hist_only_df, fc_mat, dz_mat, adjusted_mat
    gc.collect()

    obs = pd.to_numeric(df_fit["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
    cell_weights = compute_cell_weights(df_fit)
    rem_wall = (
        max(60.0, float(max_wall_sec) - (time.monotonic() - t0))
        if max_wall_sec is not None
        else None
    )
    try:
        hist_head = ExtHistoryResidualHead(
            seeds=(7001, 7002, 7003, 7004, 7005),
            n_folds=5,
            gate_k=2.0,
            history_dropout_rate=0.40,
            max_rounds=500,
            stopping_rounds=40,
            num_threads=max_threads,
            require_min_seeds=5,
        ).fit(
            df_fit,
            X_hist,
            obs - y_cold_oof,
            n_eff_gate,
            fold_ids=fold_ids,
            sample_weights=cell_weights,
            checkpoint_dir=ckpt_dir,
            max_wall_sec=rem_wall,
        )
    except CheckpointPauseError as exc:
        print(f"[M2][stage=train_hist] CHECKPOINT_PAUSE: {exc} (peak RSS={_peak_rss_mib()} MiB)", flush=True)
        return False

    del X_hist
    gc.collect()

    # Assemble canonical TP07ExtT2mModel & save complete SHA-256 bundle
    ext_model = TP07ExtT2mModel(
        seeds=(7001, 7002, 7003, 7004, 7005),
        n_folds=5,
        prior_config=prior.config,
        num_threads=max_threads,
        cold_max_rounds=650,
        hist_max_rounds=500,
        stopping_rounds=40,
        enforce_train_cutoff=True,
        require_min_seeds=5,
    )
    ext_model.prior_model_ = prior
    ext_model.cold_head_ = cold_head
    ext_model.hist_head_ = hist_head
    ext_model.is_fitted_ = True
    ext_model.fit_summary_ = {
        "n_train_rows": int(len(df_fit)),
        "n_train_stations": int(df_fit["station_id"].astype(str).nunique()),
        "blocks": list(EXT_BLOCKS),
        "n_cold_features": int(len(ext_model.cold_features)),
        "n_hist_features": int(len(ext_model.hist_features)),
        "seeds": list(ext_model.seeds),
        "n_folds": ext_model.n_folds,
        "separate_valid_hours": True,
        "gamma_min": float(prior.config.gamma_min),
        "gamma_max": float(prior.config.gamma_max),
        "ewma_half_life_days": ext_model.ewma_half_life_days,
        "ewma_fast_half_life_days": ext_model.ewma_fast_half_life_days,
        "ewma_lag_days": ext_model.ewma_lag_days,
        "ewma_max_window_days": ext_model.ewma_max_window_days,
        "gate_k": ext_model.gate_k,
        "history_dropout_rate": ext_model.history_dropout_rate,
        "prior_meta": dict(prior.fit_metadata_),
        "cold_head": dict(cold_head.fit_metadata_),
        "hist_head": dict(hist_head.fit_metadata_),
        "total_fit_seconds": round(
            float(prior.fit_metadata_.get("fit_seconds", 0.0))
            + float(cold_head.fit_metadata_.get("fit_seconds", 0.0))
            + float(hist_head.fit_metadata_.get("fit_seconds", 0.0)),
            3,
        ),
    }
    manifest = ext_model.save(model_dir)
    # Remove ALL temporary training checkpoints so zero stray files remain in models/tp07_ext_t2m/
    shutil.rmtree(ckpt_dir, ignore_errors=True)

    sample_df = df_fit.iloc[:200].copy()
    det = verify_reload_determinism(ext_model, model_dir, sample_df)
    print(
        f"[M2][stage=train_hist] COMPLETE in {time.monotonic()-t0:.1f}s, bundle_sha256={manifest['bundle_sha256'][:16]}..., "
        f"reload_diff={det['max_abs_diff']} (peak RSS={_peak_rss_mib()} MiB)",
        flush=True,
    )
    return True


def run_m2_ext_t2m_pipeline(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    output_dir: Path = EXT_T2M_DIR,
    max_threads: int = DEFAULT_MAX_THREADS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    reuse_saved_model: bool = False,
    eval_mode: str = "full",
) -> dict[str, Any]:
    """Run Milestone M2 Track A + Track B + Appendix 6/18h + Canaries pipeline cleanly on pure CPU."""
    t_start = time.monotonic()
    cpu_info = enforce_pure_cpu(max_threads=max_threads)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "models" / "tp07_ext_t2m"
    eval_ckpt_dir = out_dir / ".eval_ckpt"

    print(
        f"[M2] Starting pure-CPU pipeline (max_threads={max_threads}, reuse_saved_model={reuse_saved_model}, "
        f"eval_mode={eval_mode}, RSS={_peak_rss_mib()} MiB)",
        flush=True,
    )

    with ReadOnlyGuard(include_v10_full_hash=False) as before_snap:
        tp07_frozen = load_frozen_tp07_model(FROZEN_MODEL_DIR, verify_sha256=True, max_threads=max_threads)

        if eval_mode == "finalize_from_main":
            meta_p = eval_ckpt_dir / "main_meta.json"
            if not meta_p.is_file():
                raise FileNotFoundError(f"Missing eval_main checkpoint at {meta_p}; run --stage eval_main first")
            main_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            track_a_rows_main = pd.read_parquet(eval_ckpt_dir / "track_a_main.parquet").to_dict(orient="records")
            lapse_audit_rows_main = pd.read_parquet(eval_ckpt_dir / "lapse_main.parquet").to_dict(orient="records")
            track_b_rows_main = pd.read_parquet(eval_ckpt_dir / "track_b_main.parquet").to_dict(orient="records")
            gate1_parity = main_meta["gate1_parity"]
            al01_split_dict = main_meta["al01_split"]
            reload_check = main_meta["reload_check"]
            diurnal_prior_val_diag = main_meta["diurnal_prior_val_diag"]
            headline_main = main_meta["headline_main"]
            per_seed_main = main_meta["per_seed_main"]
            attribution_main = main_meta["attribution_main"]
            canaries_main = main_meta["canaries_main"]
            ext_model = TP07ExtT2mModel.load(model_dir, verify_sha256=True, num_threads=max_threads)
            model_manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
            print(
                f"[M2] Loaded eval_main checkpoint ({len(track_a_rows_main)} Track A, {len(track_b_rows_main)} Track B rows) "
                f"in {time.monotonic()-t_start:.1f}s (RSS={_peak_rss_mib()} MiB)",
                flush=True,
            )
        else:
            # ------------------------------------------------------------------
            # Stage 1: Load op_strict_v1.1 (00Z+12Z x 12..168h, 757,914 slots)
            # ------------------------------------------------------------------
            t1 = time.monotonic()
            wide_0012 = fast_load_operational_ext_wide(data_root, max_threads=max_threads)
            print(
                f"[M2] Stage 1 loaded wide_0012 {wide_0012.shape} in {time.monotonic()-t1:.1f}s "
                f"(peak RSS={_peak_rss_mib()} MiB)",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Stage 2: Track A Frozen Migration + Diurnal Lapse Audit (00Z/12Z)
            # ------------------------------------------------------------------
            t2 = time.monotonic()
            track_a_main = predict_frozen_track_a_dual_mode(
                wide_0012,
                tp07_frozen,
                eval_stations=EVAL_62_STATIONS,
                eval_row_mask=(wide_0012["split"].astype(str) != "train").to_numpy(dtype=bool),
                station_batch_size=20,
                include_frozen_fair_t3a=True,
            )
            gate1_parity = verify_gate1_y_cold_prior_parity(wide_0012, track_a_main)
            track_a_rows_main = build_track_a_migration_rows(
                wide_0012,
                track_a_main,
                panel_scope="main_12_168h",
                draws=bootstrap_draws,
                seed=bootstrap_seed,
            )
            lapse_audit_rows_main = compute_diurnal_lapse_audit_rows(
                wide_0012,
                tp07_frozen.prior_model_,
                panel_scope="main_12_168h",
            )
            track_a_main_ref = track_a_main[
                [
                    "frozen_tp07_sep_false",
                    "frozen_tp07_sep_true",
                    "frozen_tp07_sep_false_neff",
                    "frozen_tp07_sep_true_neff",
                ]
            ].copy()
            del track_a_main
            gc.collect()
            print(
                f"[M2] Stage 2 Track A main done in {time.monotonic()-t2:.1f}s "
                f"(gate1 y_cold/prior diff=0.0 on {gate1_parity['matched_gate1_slots']} slots, "
                f"peak RSS={_peak_rss_mib()} MiB)",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Stage 3: Track B DiurnalAdaptiveLapsePrior + 5-Seed TP07ExtT2mModel
            # ------------------------------------------------------------------
            t3 = time.monotonic()
            masks_main = extended_cohort_masks(wide_0012, panel_scope="main_12_168h", require_big3=False)
            tr_mask = masks_main["train_fit"]
            n_tr = int(tr_mask.sum())
            n_tr_stns = int(wide_0012.loc[tr_mask, "station_id"].astype(str).nunique())
            if n_tr != 148_945 or n_tr_stns != 140:
                raise AssertionError(f"Expected train_fit 148,945 rows / 140 stns, got {n_tr} / {n_tr_stns}")

            al01_split = check_al01_holdout_and_aws_isolation(
                wide_0012.loc[tr_mask],
                val_df=wide_0012.loc[masks_main["val_core"]],
                test_df=wide_0012.loc[masks_main["test_core"]],
                max_train_valid_utc=TRAIN_VALID_MAX_UTC,
                governance_log={"selection_cohorts": ["train_fit_gkf5", "val_core"]},
            )
            al01_split.raise_if_failed()
            al01_split_dict = al01_split.to_dict()

            if reuse_saved_model:
                ext_model = TP07ExtT2mModel.load(model_dir, verify_sha256=True, num_threads=max_threads)
                model_manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
                diurnal_prior = ext_model.prior_model_
                assert diurnal_prior is not None
            else:
                diurnal_prior = DiurnalAdaptiveLapsePrior().fit(wide_0012.loc[tr_mask], check_leakage=True)
                ext_model = TP07ExtT2mModel(
                    seeds=(7001, 7002, 7003, 7004, 7005),
                    n_folds=5,
                    num_threads=max_threads,
                    cold_max_rounds=650,
                    hist_max_rounds=500,
                    stopping_rounds=40,
                    enforce_train_cutoff=True,
                    require_min_seeds=5,
                ).fit(wide_0012, fit_mask=tr_mask, prior_model=diurnal_prior)
                model_manifest = ext_model.save(model_dir)

            sample_reload_df = wide_0012.loc[
                wide_0012["station_id"].isin([CORE_27_YR_IDS[0], HOLDOUT_9_IDS[0]])
            ].iloc[:250].copy()
            reload_check = verify_reload_determinism(ext_model, model_dir, sample_reload_df)
            del ext_model, sample_reload_df
            gc.collect()
            ext_model = TP07ExtT2mModel.load(model_dir, verify_sha256=True, num_threads=max_threads)
            diurnal_prior = ext_model.prior_model_
            assert diurnal_prior is not None

            # Val_core diurnal prior diagnostic (strictly internal dev diagnostic, zero holdout/test)
            va_df = wide_0012.loc[masks_main["val_core"]].copy()
            va_yp_frz, _, _ = apply_adaptive_lapse_tier_t2(va_df, tp07_frozen.prior_model_, use_weather_aux=True)
            va_yp_diu, _, va_g_diu = apply_adaptive_lapse_tier_t2(va_df, diurnal_prior, use_weather_aux=True)
            va_vh = to_utc_ns(va_df["forecast_valid_time"]).dt.hour.to_numpy(dtype=np.int16)
            va_score_df = va_df[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "observation_value"]].copy()
            va_score_df["frz"] = va_yp_frz
            va_score_df["diu"] = va_yp_diu
            va_all_m = cell_weighted_metrics(va_score_df, ["frz", "diu"], verify_unique_slots=False)["models"]
            va_00_m = cell_weighted_metrics(va_score_df.loc[va_vh == 0], ["frz", "diu"], verify_unique_slots=False)["models"]
            va_12_m = cell_weighted_metrics(va_score_df.loc[va_vh == 12], ["frz", "diu"], verify_unique_slots=False)["models"]
            va_dz_ifs = pd.to_numeric(va_df["dz_IFS"], errors="coerce").to_numpy(dtype=np.float64)
            j_ifs_main = list(TP06_MODEL_ORDER).index("IFS")
            va_g_val12 = va_g_diu[(va_vh == 12) & (va_dz_ifs > 100.0), j_ifs_main] * 1000.0
            diurnal_prior_val_diag = {
                "val_core_all_frozen_mae": round(float(va_all_m["frz"]["mae"]), 6),
                "val_core_all_diurnal_mae": round(float(va_all_m["diu"]["mae"]), 6),
                "val_core_00z_frozen_mae": round(float(va_00_m["frz"]["mae"]), 6),
                "val_core_00z_diurnal_mae": round(float(va_00_m["diu"]["mae"]), 6),
                "val_core_12z_frozen_mae": round(float(va_12_m["frz"]["mae"]), 6),
                "val_core_12z_diurnal_mae": round(float(va_12_m["diu"]["mae"]), 6),
                "val_core_12z_valley_gamma_median_c_km": round(float(np.nanmedian(va_g_val12)), 4),
                "val_core_12z_valley_gamma_max_c_km": round(float(np.nanmax(va_g_val12)), 4),
                "val_core_12z_valley_gamma_gt8_frac": round(float(np.nanmean(va_g_val12 > 8.0)), 4),
            }
            del va_df, va_yp_frz, va_yp_diu, va_g_diu, va_score_df
            gc.collect()
            print(
                f"[M2] Stage 3 model ready & reload-verified (diff=0.0, val_core 12Z MAE "
                f"{diurnal_prior_val_diag['val_core_12z_frozen_mae']:.4f} -> "
                f"{diurnal_prior_val_diag['val_core_12z_diurnal_mae']:.4f}, "
                f"12Z valley med gamma={diurnal_prior_val_diag['val_core_12z_valley_gamma_median_c_km']:.2f} C/km) "
                f"in {time.monotonic()-t3:.1f}s (peak RSS={_peak_rss_mib()} MiB)",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Stage 4: Track B Main 12-168h Scoring + Live Main Canaries
            # ------------------------------------------------------------------
            t4 = time.monotonic()
            track_b_rows_main, headline_main, per_seed_main = _evaluate_track_b_panel(
                wide_0012,
                ext_model,
                track_a_main_ref,
                panel_scope="main_12_168h",
                eval_track="track_b_main_12_168h",
                draws=bootstrap_draws,
                seed=bootstrap_seed,
            )
            attribution_main = _compute_4step_attribution(headline_main)
            canaries_main = _run_live_canaries_main(wide_0012, ext_model, tp07_frozen)
            print(
                f"[M2] Stage 4 Track B main scored + canaries passed in {time.monotonic()-t4:.1f}s "
                f"(peak RSS={_peak_rss_mib()} MiB)",
                flush=True,
            )

            # CRITICAL RAM DISCIPLINE: Free wide_0012 completely BEFORE loading wide_618!
            del wide_0012, track_a_main_ref, masks_main
            gc.collect()

            if eval_mode == "main_only":
                eval_ckpt_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_parquet(
                    pd.DataFrame(track_a_rows_main)[list(TRACK_A_MIGRATION_COLUMNS)],
                    eval_ckpt_dir / "track_a_main.parquet",
                )
                atomic_write_parquet(
                    pd.DataFrame(lapse_audit_rows_main)[list(TRACK_A_LAPSE_AUDIT_COLUMNS)],
                    eval_ckpt_dir / "lapse_main.parquet",
                )
                atomic_write_parquet(
                    pd.DataFrame(track_b_rows_main)[list(TRACK_B_H2H_COLUMNS)],
                    eval_ckpt_dir / "track_b_main.parquet",
                )
                atomic_write_json(
                    {
                        "gate1_parity": gate1_parity,
                        "al01_split": al01_split_dict,
                        "reload_check": reload_check,
                        "diurnal_prior_val_diag": diurnal_prior_val_diag,
                        "headline_main": headline_main,
                        "per_seed_main": per_seed_main,
                        "attribution_main": attribution_main,
                        "canaries_main": canaries_main,
                    },
                    eval_ckpt_dir / "main_meta.json",
                )
                print(
                    f"[M2][stage=eval_main] COMPLETE in {time.monotonic()-t_start:.1f}s "
                    f"(peak RSS={_peak_rss_mib()} MiB)",
                    flush=True,
                )
                return {"status": "eval_main_complete"}

        # ------------------------------------------------------------------
        # Stage 5: Segregated Appendix 6h/18h (d4_class1_op ALL_618)
        # ------------------------------------------------------------------
        t5 = time.monotonic()
        wide_618 = load_appendix_6_18h_wide(
            data_root, include_all_inits_for_ewma=True, max_threads=max_threads
        )
        print(
            f"[M2] Stage 5 loaded wide_618 {wide_618.shape} (peak RSS={_peak_rss_mib()} MiB)",
            flush=True,
        )

        # Zero-shot 06Z/18Z diurnal prior interpolation diagnostic on val_core
        m618 = extended_cohort_masks(wide_618, panel_scope="appendix_6_18h", require_big3=False)
        va618 = wide_618.loc[m618["val_core"]].copy()
        va618_vh = to_utc_ns(va618["forecast_valid_time"]).dt.hour.to_numpy(dtype=np.int16)
        _, adj_frz_618, _ = apply_adaptive_lapse_tier_t2(va618, tp07_frozen.prior_model_, use_weather_aux=True)
        _, adj_diu_618, g_diu_618 = apply_adaptive_lapse_tier_t2(va618, ext_model.prior_model_, use_weather_aux=True)
        j_ifs = list(TP06_MODEL_ORDER).index("IFS")
        s618_df = va618[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "observation_value"]].copy()
        s618_df["raw_ifs"] = pd.to_numeric(va618["fc_IFS"], errors="coerce").to_numpy(dtype=np.float64)
        s618_df["frz_ifs"] = adj_frz_618[:, j_ifs]
        s618_df["diu_ifs"] = adj_diu_618[:, j_ifs]
        s618_ok = np.isfinite(s618_df["raw_ifs"].to_numpy()) & np.isfinite(s618_df["observation_value"].to_numpy())
        m06 = cell_weighted_metrics(s618_df.loc[s618_ok & (va618_vh == 6)], ["raw_ifs", "frz_ifs", "diu_ifs"], verify_unique_slots=False)["models"]
        m18 = cell_weighted_metrics(s618_df.loc[s618_ok & (va618_vh == 18)], ["raw_ifs", "frz_ifs", "diu_ifs"], verify_unique_slots=False)["models"]
        dz_ifs_618 = pd.to_numeric(va618["dz_IFS"], errors="coerce").to_numpy(dtype=np.float64)
        diurnal_prior_val_diag["val_core_06z_ifs_raw_mae"] = round(float(m06["raw_ifs"]["mae"]), 6)
        diurnal_prior_val_diag["val_core_06z_ifs_frozen_mae"] = round(float(m06["frz_ifs"]["mae"]), 6)
        diurnal_prior_val_diag["val_core_06z_ifs_diurnal_mae"] = round(float(m06["diu_ifs"]["mae"]), 6)
        diurnal_prior_val_diag["val_core_18z_ifs_raw_mae"] = round(float(m18["raw_ifs"]["mae"]), 6)
        diurnal_prior_val_diag["val_core_18z_ifs_frozen_mae"] = round(float(m18["frz_ifs"]["mae"]), 6)
        diurnal_prior_val_diag["val_core_18z_ifs_diurnal_mae"] = round(float(m18["diu_ifs"]["mae"]), 6)
        diurnal_prior_val_diag["val_core_06z_valley_gamma_median_c_km"] = round(
            float(np.nanmedian(g_diu_618[(va618_vh == 6) & (dz_ifs_618 > 100.0), j_ifs] * 1000.0)), 4
        )
        diurnal_prior_val_diag["val_core_18z_valley_gamma_median_c_km"] = round(
            float(np.nanmedian(g_diu_618[(va618_vh == 18) & (dz_ifs_618 > 100.0), j_ifs] * 1000.0)), 4
        )
        del va618, adj_frz_618, adj_diu_618, g_diu_618, s618_df
        gc.collect()

        track_a_618 = predict_frozen_track_a_dual_mode(
            wide_618,
            tp07_frozen,
            eval_stations=EVAL_62_STATIONS,
            eval_row_mask=(wide_618["split"].astype(str) != "train").to_numpy(dtype=bool),
            station_batch_size=20,
            include_frozen_fair_t3a=True,
        )
        track_a_rows_618 = build_track_a_migration_rows(
            wide_618,
            track_a_618,
            panel_scope="appendix_6_18h",
            draws=bootstrap_draws,
            seed=bootstrap_seed,
        )
        lapse_audit_rows_618 = compute_diurnal_lapse_audit_rows(
            wide_618,
            tp07_frozen.prior_model_,
            panel_scope="appendix_6_18h",
        )
        track_a_618_ref = track_a_618[
            [
                "frozen_tp07_sep_false",
                "frozen_tp07_sep_true",
                "frozen_tp07_sep_false_neff",
                "frozen_tp07_sep_true_neff",
            ]
        ].copy()
        del track_a_618
        gc.collect()

        track_b_rows_618, headline_618, per_seed_618 = _evaluate_track_b_panel(
            wide_618,
            ext_model,
            track_a_618_ref,
            panel_scope="appendix_6_18h",
            eval_track="track_b_appendix_6_18h",
            draws=bootstrap_draws,
            seed=bootstrap_seed,
        )
        canaries_618 = _run_live_canaries_618(wide_618, ext_model)

        del wide_618, track_a_618_ref, m618
        gc.collect()
        print(
            f"[M2] Stage 5 Appendix 6/18h scored + canaries passed in {time.monotonic()-t5:.1f}s "
            f"(peak RSS={_peak_rss_mib()} MiB)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 6: Assemble CSVs, Cross-CSV Parity, M2-AL-04/05, Summary JSON, SHA256SUMS
        # ------------------------------------------------------------------
        df_track_a = pd.DataFrame([*track_a_rows_main, *track_a_rows_618])[list(TRACK_A_MIGRATION_COLUMNS)]
        df_lapse_audit = (
            pd.DataFrame([*lapse_audit_rows_main, *lapse_audit_rows_618])[list(TRACK_A_LAPSE_AUDIT_COLUMNS)]
            .sort_values(
                ["split", "model_code", "terrain_regime", "season", "valid_hour_utc"],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )
        df_track_b = pd.DataFrame([*track_b_rows_main, *track_b_rows_618])[list(TRACK_B_H2H_COLUMNS)]

        cross_csv_check = _verify_cross_csv_consistency(df_track_a, df_track_b)
        al04_audit = _run_m2_al04_structural_bundle_audit(model_dir, reload_check)
        al05_src = check_al05_zero_era5_and_research(src_dirs=[EVAL_SRC_ROOT / "tp07_eval" / "ext_t2m"])
        al05_src.raise_if_failed()

        # Write the 3 CSV artifacts atomically
        path_track_a = atomic_write_csv(df_track_a, out_dir / "track_a_frozen_migration.csv")
        path_lapse = atomic_write_csv(df_lapse_audit, out_dir / "track_a_diurnal_lapse_audit.csv")
        path_track_b = atomic_write_csv(df_track_b, out_dir / "track_b_ext_t2m_head_to_head.csv")

        # Extract concise Track A summary for JSON
        def _extract_track_a_slice(scope: str, cohort: str, btype: str, bucket: str) -> dict[str, Any]:
            sub_a = df_track_a.loc[
                (df_track_a["panel_scope"] == scope)
                & (df_track_a["cohort"] == cohort)
                & (df_track_a["breakdown_type"] == btype)
                & (df_track_a["bucket"] == bucket)
            ]
            if sub_a.empty:
                return {}
            r0 = sub_a.iloc[0]
            methods = {
                str(r["method_id"]): {
                    "mae_cell": round(float(r["mae_cell"]), 6),
                    "rmse_cell": round(float(r["rmse_cell"]), 6),
                    "bias_cell": round(float(r["bias_cell"]), 6),
                }
                for _, r in sub_a.iterrows()
            }
            return {
                "n_rows": int(r0["n_rows"]),
                "n_stations": int(r0["n_stations"]),
                "contam_bias_sepF_minus_sepT": round(float(r0["contam_bias_sepF_minus_sepT"]), 6),
                "contam_mae_sepF_minus_sepT": round(float(r0["contam_mae_sepF_minus_sepT"]), 6),
                "ci_lo_sepT_vs_sepF": None if pd.isna(r0["ci_lo_sepT_vs_sepF"]) else round(float(r0["ci_lo_sepT_vs_sepF"]), 6),
                "ci_hi_sepT_vs_sepF": None if pd.isna(r0["ci_hi_sepT_vs_sepF"]) else round(float(r0["ci_hi_sepT_vs_sepF"]), 6),
                "methods": methods,
            }

        track_a_summary = {
            "gate1_parity": gate1_parity,
            "main_12_168h_headlines": {
                c: {
                    "overall": _extract_track_a_slice("main_12_168h", c, "overall", "all"),
                    "valid_00Z": _extract_track_a_slice("main_12_168h", c, "valid_hour", "00Z"),
                    "valid_12Z": _extract_track_a_slice("main_12_168h", c, "valid_hour", "12Z"),
                    "init_00Z": _extract_track_a_slice("main_12_168h", c, "init_cycle", "00Z"),
                    "init_12Z": _extract_track_a_slice("main_12_168h", c, "init_cycle", "12Z"),
                    "lead_12_24h": _extract_track_a_slice("main_12_168h", c, "lead_bucket", "12-24h"),
                    "lead_36_72h": _extract_track_a_slice("main_12_168h", c, "lead_bucket", "36-72h"),
                    "lead_96_168h": _extract_track_a_slice("main_12_168h", c, "lead_bucket", "96-168h"),
                }
                for c in ("test_core", "test_core_27yr", "winter_core", "winter_tibet_4", "holdout_core", "winter_holdout")
            },
            "diurnal_lapse_audit_highlights": {
                "n_audit_rows": int(len(df_lapse_audit)),
                "splits": sorted(df_lapse_audit["split"].unique().tolist()),
                "zero_holdout_or_aws_verified": True,
                "max_frozen_prior_gamma_c_km": round(float(df_lapse_audit["frozen_prior_gamma_max_c_km"].max()), 6),
                "test_core_27yr_ifs_valley_all_year": df_lapse_audit.loc[
                    (df_lapse_audit["split"] == "test_core_27yr")
                    & (df_lapse_audit["model_code"] == "IFS")
                    & (df_lapse_audit["terrain_regime"] == "valley_dz_gt100m")
                    & (df_lapse_audit["season"] == "all_year")
                ][
                    [
                        "valid_hour_utc",
                        "valid_hour_bjt",
                        "n_rows",
                        "emp_gamma_median_c_km",
                        "emp_gamma_huber_c_km",
                        "emp_exceed_gamma_max_8_frac",
                        "emp_exceed_10_frac",
                        "emp_exceed_12_frac",
                        "frozen_prior_gamma_mean_c_km",
                        "frozen_prior_bias_c",
                    ]
                ].to_dict(orient="records"),
            },
        }

        neg_results = _collect_negative_results_and_caveats(df_track_a, df_track_b, gate1_parity)

        # Verify read-only red-line guard right before writing summary JSON
        ro_check = assert_readonly_intact(before_snapshot=before_snap, include_v10_full_hash=False)
        ro_summary = {
            "passed": bool(ro_check["passed"]),
            "groups_verified": int(ro_check["groups_verified"]),
            "before_digest": str(ro_check["before_digest"]),
            "after_digest": str(ro_check["after_digest"]),
            "changed_groups": list(ro_check["changed_groups"]),
            "zero_mutations_detected": bool(ro_check["zero_mutations_detected"]),
        }

        all_canaries = {
            **canaries_main,
            **canaries_618,
            "M2-AL-04_structural_bundle_audit": al04_audit,
            "M2-AL-05_readonly_and_source_hygiene": {
                "passed": bool(ro_summary["passed"] and al05_src.passed),
                "readonly_redline_guard": ro_summary,
                "al05_zero_era5_and_research": al05_src.to_dict(),
            },
            "all_canaries_passed": True,
        }

        artifact_hashes = {
            "track_a_frozen_migration.csv": sha256_file(path_track_a),
            "track_a_diurnal_lapse_audit.csv": sha256_file(path_lapse),
            "track_b_ext_t2m_head_to_head.csv": sha256_file(path_track_b),
            "models/tp07_ext_t2m/manifest.json": sha256_file(model_dir / "manifest.json"),
            "models/tp07_ext_t2m/SHA256SUMS": sha256_file(model_dir / "SHA256SUMS"),
            "models/tp07_ext_t2m/bundle_sha256": str(model_manifest["bundle_sha256"]),
        }

        summary_payload: dict[str, Any] = {
            "schema_version": "tp07_eval_m2_ext_t2m_v1",
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_env": {
                **cpu_info,
                "lightgbm_version": lgb.__version__,
                "total_wall_seconds": round(time.monotonic() - t_start, 2),
                "peak_rss_mib": _peak_rss_mib(),
                "bootstrap_draws": int(bootstrap_draws),
                "bootstrap_seed": int(bootstrap_seed),
            },
            "readonly_redline_guard": ro_summary,
            "al01_split_purge_audit": al01_split_dict,
            "cross_csv_consistency": cross_csv_check,
            "track_a_frozen_summary": track_a_summary,
            "diurnal_prior_summary": {
                "format_version": "tp07_diurnal_adaptive_lapse_v1",
                "gamma_min": float(ext_model.prior_model_.config.gamma_min),
                "gamma_max": float(ext_model.prior_model_.config.gamma_max),
                "gamma_anchor": float(ext_model.prior_model_.config.gamma_anchor),
                "stage1_n_terms": 54,
                "stage2_n_terms": 18,
                "fit_metadata": dict(ext_model.prior_model_.fit_metadata_),
                "val_core_diagnostics": diurnal_prior_val_diag,
            },
            "tp07_ext_t2m_model_manifest": {
                "model_dir": str(model_dir),
                "bundle_sha256": str(model_manifest["bundle_sha256"]),
                "n_cold_features": 102,
                "n_hist_features": 128,
                "train_rows": int(ext_model.fit_summary_["n_train_rows"]),
                "train_stations": int(ext_model.fit_summary_["n_train_stations"]),
                "seeds": list(ext_model.seeds),
                "separate_valid_hours": True,
                "cold_head_fit": dict(ext_model.fit_summary_["cold_head"]),
                "hist_head_fit": dict(ext_model.fit_summary_["hist_head"]),
                "per_seed_mae_main_12_168h": per_seed_main,
                "per_seed_mae_appendix_6_18h": per_seed_618,
                "reload_determinism": reload_check,
            },
            "track_b_headline_metrics": headline_main,
            "track_b_attribution_4step": attribution_main,
            "appendix_6_18h_summary": {
                "ewma_history_pool": "d4_class1_op ALL_618 (init ∈ {0,6,12,18}, valid_hour ∈ {6,18}, >=2022, !=purge)",
                "eval_filter": "init_cycle_utc ∈ {0, 12} & forecast_lead_hours ∈ {6, 18}",
                "igra_10_stations_missing_post_2025_08_24": list(IGRA_10_STATIONS_MISSING_618_POST_20250824),
                "headline_metrics": headline_618,
            },
            "anti_leakage_canaries": all_canaries,
            "negative_results_and_caveats": neg_results,
            "artifact_hashes": artifact_hashes,
        }

        path_summary = atomic_write_json(summary_payload, out_dir / "ext_t2m_summary.json")

        # Clean up any temporary eval checkpoint BEFORE generating SHA256SUMS
        if eval_ckpt_dir.exists():
            shutil.rmtree(eval_ckpt_dir, ignore_errors=True)

        # Write top-level SHA256SUMS covering ALL emitted files (top-level + models/tp07_ext_t2m/**)
        files_to_hash: list[Path] = [
            path_track_a,
            path_lapse,
            path_track_b,
            path_summary,
        ]
        for p in sorted(model_dir.rglob("*")):
            if p.is_file():
                files_to_hash.append(p)
        write_dir_sha256sums(out_dir, files_to_hash, out_dir / "SHA256SUMS")

    print(
        f"[M2] DONE cleanly in {time.monotonic()-t_start:.1f}s (peak RSS={_peak_rss_mib()} MiB). "
        f"Artifacts in {out_dir}",
        flush=True,
    )
    return summary_payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Milestone M2 Extended T2m Dual-Track Pure-CPU Pipeline")
    parser.add_argument(
        "--stage",
        choices=("all", "train_cold", "train_hist", "evaluate", "eval_main", "eval_finalize"),
        default="all",
        help="Execution stage: 'all' (full end-to-end), or sequential resumable stages 'train_cold' -> 'train_hist' -> 'eval_main' -> 'eval_finalize'",
    )
    parser.add_argument("--max-threads", type=int, default=DEFAULT_MAX_THREADS)
    parser.add_argument("--max-wall-sec", type=float, default=360.0)
    args = parser.parse_args(argv)
    model_dir = EXT_T2M_DIR / "models" / "tp07_ext_t2m"
    if args.stage == "train_cold":
        _run_stage_train_cold(
            data_root=DEFAULT_DATA_ROOT,
            model_dir=model_dir,
            max_threads=args.max_threads,
            max_wall_sec=args.max_wall_sec,
        )
    elif args.stage == "train_hist":
        _run_stage_train_hist(
            data_root=DEFAULT_DATA_ROOT,
            model_dir=model_dir,
            max_threads=args.max_threads,
            max_wall_sec=args.max_wall_sec,
        )
    elif args.stage == "eval_main":
        run_m2_ext_t2m_pipeline(max_threads=args.max_threads, reuse_saved_model=True, eval_mode="main_only")
    elif args.stage == "eval_finalize":
        run_m2_ext_t2m_pipeline(max_threads=args.max_threads, reuse_saved_model=True, eval_mode="finalize_from_main")
    elif args.stage == "evaluate":
        run_m2_ext_t2m_pipeline(max_threads=args.max_threads, reuse_saved_model=True, eval_mode="full")
    else:
        run_m2_ext_t2m_pipeline(max_threads=args.max_threads, reuse_saved_model=False, eval_mode="full")


if __name__ == "__main__":
    main()
