"""Track A (Feature F5): Frozen `tp07_round1_frozen` Cross-Cycle & Extended-Lead Migration Diagnosis + Diurnal Lapse Audit.

Implements:
1. Station-batched RAM-safe frozen `tp07_round1_frozen` inference computing shared `y_prior_adapt` & `y_cold`
   ONCE per station batch, then running `hist_head_` under BOTH:
   - `frozen_tp07_sep_false` (original hardcoded `separate_valid_hours=False` bug; verified `0.0` parity vs `TP07DualHeadModel.predict_components`)
   - `frozen_tp07_sep_true` (eval-side `separate_valid_hours=True` isolation fix)
   plus frozen-prior Fair-Cal `T3a` (`frozen_fair_t3a_sepT_{aifs,ifs,gfs}`) and Raw (`raw_{aifs,ifs,gfs}`).
2. Gate-1 `y_prior_adapt` & `y_cold` bit-for-bit (`0.0`) parity verification against `locked_predictions.parquet`
   on `00Z × {24, 48, 72}h` slots.
3. Exact 32-column `track_a_frozen_migration.csv` across `main_12_168h` & segregated `appendix_6_18h`.
4. Exact 35-column `track_a_diurnal_lapse_audit.csv` across `train_fit`, `val_core`, `test_core_27yr`
   (STRICTLY ZERO holdout-9 or Research AWS rows!).
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize

from tp07.data.loader import SLOT_KEY
from tp07.models.adaptive_lapse import AdaptiveLapsePrior
from tp07.models.dual_head import TP07DualHeadModel, _evaluate_prior_on_wide
from tp07.models.features import build_cold_feature_matrix, extract_model_matrices

from tp07_eval.common.config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_53_IDS,
    DEFAULT_MAX_THREADS,
    DZ_CLIP_M,
    FROZEN_MODEL_DIR,
    HOLDOUT_9_IDS,
    LEGACY_LOCKED_PREDICTIONS_PATH,
    RESEARCH_AWS_30_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
    enforce_pure_cpu,
    to_utc_ns,
)
from tp07_eval.common.scoring_utils import (
    assert_common_intersection,
    cell_weighted_metrics,
    paired_bootstrap_ci,
)
from tp07_eval.ext_t2m.calibration_ext import (
    compute_dual_head_ewma_features_ext,
    compute_ewma_tier_t3a_ext,
)
from tp07_eval.ext_t2m.data_loader import (
    APPENDIX_618_LEADS,
    EXT_LEADS,
    LEAD_BUCKETS,
    extended_cohort_masks,
)

EVAL_62_STATIONS: tuple[str, ...] = tuple(sorted(set(CORE_53_IDS) | set(HOLDOUT_9_IDS)))

TRACK_A_MIGRATION_COLUMNS: tuple[str, ...] = (
    "panel_scope",
    "cohort",
    "eval_regime",
    "breakdown_type",
    "bucket",
    "intersection_id",
    "slot_set_sha256",
    "method_id",
    "method_group",
    "base_model",
    "ewma_sep_valid_hours",
    "n_rows",
    "n_stations",
    "n_cells",
    "n_weeks",
    "mae_cell",
    "rmse_cell",
    "bias_cell",
    "mean_abs_station_bias",
    "max_abs_station_bias",
    "mae_row",
    "mae_station_equal",
    "hist_cov_pct",
    "median_n_eff",
    "contam_bias_sepF_minus_sepT",
    "contam_mae_sepF_minus_sepT",
    "ci_lo_sepT_vs_sepF",
    "ci_hi_sepT_vs_sepF",
    "gain_sepT_vs_method",
    "ci_lo_sepT_vs_method",
    "ci_hi_sepT_vs_method",
    "igra_10stn_gap_flag",
)

TRACK_A_LAPSE_AUDIT_COLUMNS: tuple[str, ...] = (
    "split",
    "model_code",
    "terrain_regime",
    "season",
    "valid_hour_utc",
    "valid_hour_bjt",
    "n_rows",
    "n_stations",
    "n_station_days",
    "median_dz_m",
    "mean_dz_m",
    "emp_gamma_median_c_km",
    "emp_gamma_p25_c_km",
    "emp_gamma_p75_c_km",
    "emp_gamma_huber_c_km",
    "emp_gamma_ols_c_km",
    "emp_exceed_gamma_max_8_frac",
    "emp_exceed_10_frac",
    "emp_exceed_12_frac",
    "station_day_exceed_gamma_max_8_frac",
    "huber_exceeds_gamma_max_8",
    "frozen_prior_gamma_mean_c_km",
    "frozen_prior_gamma_median_c_km",
    "frozen_prior_gamma_p95_c_km",
    "frozen_prior_gamma_max_c_km",
    "frozen_prior_near_cap_ge7p5_frac",
    "gamma_deficit_huber_minus_prior_c_km",
    "raw_mae_c",
    "raw_bias_c",
    "frozen_prior_mae_c",
    "frozen_prior_bias_c",
    "unconstrained_huber_mae_c",
    "unconstrained_huber_bias_c",
    "low_station_warning",
    "notes",
)

assert len(TRACK_A_MIGRATION_COLUMNS) == 32
assert len(TRACK_A_LAPSE_AUDIT_COLUMNS) == 35

TRACK_A_METHOD_SPECS: tuple[dict[str, Any], ...] = (
    {
        "method_id": "frozen_tp07_sep_false",
        "col": "frozen_tp07_sep_false",
        "neff_col": "frozen_tp07_sep_false_neff",
        "method_group": "frozen_tp07",
        "base_model": "MULTI",
        "ewma_sep_valid_hours": "False",
    },
    {
        "method_id": "frozen_tp07_sep_true",
        "col": "frozen_tp07_sep_true",
        "neff_col": "frozen_tp07_sep_true_neff",
        "method_group": "frozen_tp07",
        "base_model": "MULTI",
        "ewma_sep_valid_hours": "True",
    },
    {
        "method_id": "frozen_tp07_cold",
        "col": "frozen_tp07_cold",
        "neff_col": None,
        "method_group": "frozen_diag",
        "base_model": "MULTI",
        "ewma_sep_valid_hours": "NA",
    },
    {
        "method_id": "frozen_tp07_prior",
        "col": "frozen_tp07_prior",
        "neff_col": None,
        "method_group": "frozen_diag",
        "base_model": "MULTI",
        "ewma_sep_valid_hours": "NA",
    },
    {
        "method_id": "raw_aifs",
        "col": "raw_aifs",
        "neff_col": None,
        "method_group": "raw_ref",
        "base_model": "AIFS",
        "ewma_sep_valid_hours": "NA",
    },
    {
        "method_id": "raw_ifs",
        "col": "raw_ifs",
        "neff_col": None,
        "method_group": "raw_ref",
        "base_model": "IFS",
        "ewma_sep_valid_hours": "NA",
    },
    {
        "method_id": "raw_gfs",
        "col": "raw_gfs",
        "neff_col": None,
        "method_group": "raw_ref",
        "base_model": "GFS",
        "ewma_sep_valid_hours": "NA",
    },
    {
        "method_id": "frozen_fair_t3a_sepT_aifs",
        "col": "frozen_fair_t3a_sepT_aifs",
        "neff_col": "frozen_fair_t3a_sepT_aifs_neff",
        "method_group": "fair_cal_frozen_ref",
        "base_model": "AIFS",
        "ewma_sep_valid_hours": "True",
    },
    {
        "method_id": "frozen_fair_t3a_sepT_ifs",
        "col": "frozen_fair_t3a_sepT_ifs",
        "neff_col": "frozen_fair_t3a_sepT_ifs_neff",
        "method_group": "fair_cal_frozen_ref",
        "base_model": "IFS",
        "ewma_sep_valid_hours": "True",
    },
    {
        "method_id": "frozen_fair_t3a_sepT_gfs",
        "col": "frozen_fair_t3a_sepT_gfs",
        "neff_col": "frozen_fair_t3a_sepT_gfs_neff",
        "method_group": "fair_cal_frozen_ref",
        "base_model": "GFS",
        "ewma_sep_valid_hours": "True",
    },
)

TRACK_A_COHORT_REGIME: tuple[tuple[str, str], ...] = (
    ("test_core", "existing_op"),
    ("test_core_27yr", "existing_op"),
    ("test_core_26short", "existing_op"),
    ("winter_core", "existing_op"),
    ("winter_tibet_4", "existing_op"),
    ("holdout_core", "cold_start_holdout"),
    ("winter_holdout", "cold_start_holdout"),
)

_IGRA_AFFECTED_COHORTS: frozenset[str] = frozenset(
    {"test_core", "test_core_27yr", "winter_core", "winter_tibet_4"}
)

_VH_TO_BJT: dict[int, str] = {0: "08:00", 6: "14:00", 12: "20:00", 18: "02:00"}


def load_frozen_tp07_model(
    model_dir: Path = FROZEN_MODEL_DIR,
    *,
    verify_sha256: bool = True,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> TP07DualHeadModel:
    """Load frozen `tp07_round1_frozen` read-only with SHA-256 verification and `num_threads=2`."""
    enforce_pure_cpu(max_threads=max_threads)
    return TP07DualHeadModel.load(model_dir, verify_sha256=verify_sha256, num_threads=max_threads)


def _predict_frozen_batch(
    tp07_model: TP07DualHeadModel,
    sub_df: pd.DataFrame,
    *,
    eval_row_mask: np.ndarray | None = None,
    include_frozen_fair_t3a: bool = True,
) -> dict[str, np.ndarray]:
    """Compute shared `y_prior_adapt`/`y_cold` ONCE, then both `sep=False` and `sep=True` hist passes."""
    n = len(sub_df)
    fc_mat, dz_mat = extract_model_matrices(sub_df)
    y_prior_adapt, adjusted_mat, gamma_eff = _evaluate_prior_on_wide(
        tp07_model.prior_model_,
        sub_df,
        fc_mat,
        dz_mat,
        use_weather_aux=tp07_model._resolve_prior_weather_aux(),
    )
    X_cold = build_cold_feature_matrix(
        sub_df,
        adjusted_mat=adjusted_mat,
        y_prior_adapt=y_prior_adapt,
        gamma_eff=gamma_eff,
        fc_mat=fc_mat,
        dz_mat=dz_mat,
        blocks=tp07_model.blocks,
        disabled_subblocks=tp07_model.disabled_subblocks,
        extra_subblocks=tp07_model.extra_subblocks,
    )
    cold_res_per_seed = tp07_model.cold_head_.predict_per_seed(X_cold)
    valid_prior = np.isfinite(y_prior_adapt)
    cold_seed_mat = np.where(valid_prior[:, None], y_prior_adapt[:, None] + cold_res_per_seed, np.nan)
    y_cold = np.where(valid_prior, cold_seed_mat.mean(axis=1), np.nan)

    run_hist_rows = np.ones(n, dtype=bool) if eval_row_mask is None else np.asarray(eval_row_mask, dtype=bool)

    def _run_hist_mode(sep_vh: bool) -> tuple[np.ndarray, np.ndarray]:
        hist_only_df, n_eff_gate, gate = compute_dual_head_ewma_features_ext(
            sub_df,
            fc_mat=fc_mat,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            y_cold=y_cold,
            separate_valid_hours=sep_vh,
            include_diurnal_interactions=False,
            half_life_days=tp07_model.ewma_half_life_days,
            fast_half_life_days=tp07_model.ewma_fast_half_life_days,
            lag_days=tp07_model.ewma_lag_days,
            max_window_days=tp07_model.ewma_max_window_days,
            gate_k=tp07_model.gate_k,
            auto_lock_holdout_and_aws=True,
        )
        has_hist = np.isfinite(n_eff_gate) & (n_eff_gate > 0.0) & valid_prior & run_hist_rows
        if np.any(has_hist):
            X_hist_sub = pd.concat([X_cold.loc[has_hist], hist_only_df.loc[has_hist]], axis=1)
            delta_per_seed = np.zeros((n, len(tp07_model.seeds)), dtype=np.float64)
            delta_per_seed[has_hist] = tp07_model.hist_head_.predict_delta_per_seed(X_hist_sub)
            del X_hist_sub
            seed_mat = np.where(
                has_hist[:, None],
                cold_seed_mat + gate[:, None] * delta_per_seed,
                cold_seed_mat,
            )
            y_hat = np.where(has_hist, seed_mat.mean(axis=1), y_cold)
        else:
            y_hat = y_cold.copy()
        del hist_only_df
        return y_hat, n_eff_gate

    y_hat_sepF, neff_sepF = _run_hist_mode(False)
    y_hat_sepT, neff_sepT = _run_hist_mode(True)

    idx_map = {code: j for j, code in enumerate(TP06_MODEL_ORDER)}
    out: dict[str, np.ndarray] = {
        "frozen_tp07_sep_false": y_hat_sepF,
        "frozen_tp07_sep_true": y_hat_sepT,
        "frozen_tp07_cold": y_cold,
        "frozen_tp07_prior": y_prior_adapt,
        "frozen_tp07_gamma": gamma_eff,
        "frozen_tp07_sep_false_neff": neff_sepF,
        "frozen_tp07_sep_true_neff": neff_sepT,
        "raw_aifs": fc_mat[:, idx_map["AIFS"]],
        "raw_ifs": fc_mat[:, idx_map["IFS"]],
        "raw_gfs": fc_mat[:, idx_map["GFS"]],
    }

    if include_frozen_fair_t3a:
        t3_res = compute_ewma_tier_t3a_ext(
            sub_df,
            adjusted_mat,
            model_order=TP06_MODEL_ORDER,
            target_models=("AIFS", "IFS", "GFS"),
            separate_valid_hours=True,
            auto_lock_holdout_and_aws=True,
        )
        for code in ("AIFS", "IFS", "GFS"):
            j = idx_map[code]
            lc = code.lower()
            out[f"frozen_fair_t3a_sepT_{lc}"] = t3_res["t3a_mat"][:, j]
            out[f"frozen_fair_t3a_sepT_{lc}_neff"] = t3_res["ewma_resid"]["n_eff"][:, j]
        del t3_res

    del X_cold, fc_mat, dz_mat, adjusted_mat, cold_res_per_seed, cold_seed_mat
    return out


def predict_frozen_track_a_dual_mode(
    wide: pd.DataFrame,
    tp07_model: TP07DualHeadModel,
    *,
    eval_stations: Sequence[str] | None = EVAL_62_STATIONS,
    eval_row_mask: np.ndarray | None = None,
    station_batch_size: int = 20,
    include_frozen_fair_t3a: bool = True,
) -> pd.DataFrame:
    """Station-batched RAM-safe Track A frozen predictions (`sep=False` & `sep=True`) over full chronological dates."""
    n = len(wide)
    out_keys = [
        "frozen_tp07_sep_false",
        "frozen_tp07_sep_true",
        "frozen_tp07_cold",
        "frozen_tp07_prior",
        "frozen_tp07_gamma",
        "frozen_tp07_sep_false_neff",
        "frozen_tp07_sep_true_neff",
        "raw_aifs",
        "raw_ifs",
        "raw_gfs",
    ]
    if include_frozen_fair_t3a:
        out_keys.extend(
            [
                "frozen_fair_t3a_sepT_aifs",
                "frozen_fair_t3a_sepT_ifs",
                "frozen_fair_t3a_sepT_gfs",
                "frozen_fair_t3a_sepT_aifs_neff",
                "frozen_fair_t3a_sepT_ifs_neff",
                "frozen_fair_t3a_sepT_gfs_neff",
            ]
        )

    out_arrays = {k: np.full(n, np.nan, dtype=np.float64) for k in out_keys}
    if n == 0:
        return pd.DataFrame(out_arrays, index=wide.index)

    stns = wide["station_id"].astype(str).to_numpy()
    if eval_stations is not None:
        target_stns = sorted(set(stns.tolist()) & set(str(s) for s in eval_stations))
    else:
        target_stns = sorted(set(stns.tolist()))

    em_arr = np.asarray(eval_row_mask, dtype=bool) if eval_row_mask is not None else None

    for b_start in range(0, len(target_stns), max(1, int(station_batch_size))):
        b_stns = target_stns[b_start : b_start + max(1, int(station_batch_size))]
        mask = np.isin(stns, b_stns)
        pos = np.flatnonzero(mask)
        if len(pos) == 0:
            continue
        sub_df = wide.iloc[pos]
        sub_em = em_arr[pos] if em_arr is not None else None
        res = _predict_frozen_batch(
            tp07_model,
            sub_df,
            eval_row_mask=sub_em,
            include_frozen_fair_t3a=include_frozen_fair_t3a,
        )
        for k in out_keys:
            out_arrays[k][pos] = res[k]
        del sub_df, res
        gc.collect()

    return pd.DataFrame(out_arrays, index=wide.index)


def verify_gate1_y_cold_prior_parity(
    wide_main: pd.DataFrame,
    track_a_preds: pd.DataFrame,
    *,
    locked_predictions_path: Path = LEGACY_LOCKED_PREDICTIONS_PATH,
) -> dict[str, Any]:
    """Verify bit-for-bit (`0.0`) parity of `y_prior_adapt` & `y_cold` vs Gate-1 `locked_predictions.parquet`."""
    locked = pq.read_table(
        locked_predictions_path,
        columns=[
            "station_id",
            "forecast_init_time",
            "forecast_lead_hours",
            "tp07_prior",
            "tp07_cold",
            "tp07_pred",
        ],
    ).to_pandas()
    locked["station_id"] = locked["station_id"].astype(str)
    locked["forecast_init_time"] = to_utc_ns(locked["forecast_init_time"])
    locked["forecast_lead_hours"] = pd.to_numeric(locked["forecast_lead_hours"]).astype("int16")

    g1_mask = (
        (pd.to_numeric(wide_main["init_cycle_utc"], errors="coerce").to_numpy() == 0)
        & np.isin(pd.to_numeric(wide_main["forecast_lead_hours"], errors="coerce").to_numpy(), (24, 48, 72))
        & np.isfinite(track_a_preds["frozen_tp07_cold"].to_numpy(dtype=np.float64))
    )
    ext_sub = pd.DataFrame(
        {
            "station_id": wide_main.loc[g1_mask, "station_id"].astype(str).to_numpy(),
            "forecast_init_time": to_utc_ns(wide_main.loc[g1_mask, "forecast_init_time"]).to_numpy(),
            "forecast_lead_hours": pd.to_numeric(wide_main.loc[g1_mask, "forecast_lead_hours"]).astype("int16").to_numpy(),
            "ext_prior": track_a_preds.loc[g1_mask, "frozen_tp07_prior"].to_numpy(dtype=np.float64),
            "ext_cold": track_a_preds.loc[g1_mask, "frozen_tp07_cold"].to_numpy(dtype=np.float64),
            "ext_sepT": track_a_preds.loc[g1_mask, "frozen_tp07_sep_true"].to_numpy(dtype=np.float64),
            "ext_sepT_neff": track_a_preds.loc[g1_mask, "frozen_tp07_sep_true_neff"].to_numpy(dtype=np.float64),
        }
    )
    merged = locked.merge(ext_sub, on=SLOT_KEY, how="inner")
    if len(merged) == 0:
        raise AssertionError("Zero matched Gate-1 slots in verify_gate1_y_cold_prior_parity!")

    diff_prior = float(np.max(np.abs(merged["ext_prior"] - merged["tp07_prior"])))
    diff_cold = float(np.max(np.abs(merged["ext_cold"] - merged["tp07_cold"])))
    if diff_prior != 0.0 or diff_cold != 0.0:
        raise AssertionError(
            f"Gate-1 bit-for-bit parity failed: y_prior max_diff={diff_prior}, y_cold max_diff={diff_cold}"
        )

    yhat_abs = np.abs(merged["ext_sepT"] - merged["tp07_pred"])
    holdout_m = merged["station_id"].isin(HOLDOUT_9_IDS).to_numpy(dtype=bool)
    holdout_yhat_diff = float(np.max(yhat_abs[holdout_m])) if np.any(holdout_m) else 0.0
    if holdout_yhat_diff != 0.0:
        raise AssertionError(f"Holdout Gate-1 y_hat parity failed: max_diff={holdout_yhat_diff}")

    existing_m = ~holdout_m
    exist_mean = round(float(np.mean(yhat_abs[existing_m])), 6) if np.any(existing_m) else 0.0
    exist_max = round(float(np.max(yhat_abs[existing_m])), 6) if np.any(existing_m) else 0.0
    exist_med_neff = (
        round(float(np.median(merged.loc[existing_m, "ext_sepT_neff"])), 4) if np.any(existing_m) else 0.0
    )

    return {
        "passed": True,
        "matched_gate1_slots": int(len(merged)),
        "y_prior_adapt_max_abs_diff": diff_prior,
        "y_cold_max_abs_diff": diff_cold,
        "holdout_y_hat_max_abs_diff": holdout_yhat_diff,
        "existing_sepT_vs_gate1_y_hat_mean_abs_diff": exist_mean,
        "existing_sepT_vs_gate1_y_hat_max_abs_diff": exist_max,
        "existing_ext_sepT_median_n_eff": exist_med_neff,
        "history_density_explanation": (
            "The operational archive uses a 5-day init stride. Gate-1's 00Z x {24,48,72}h hits 3/5 calendar days "
            "(60%) at valid=00Z, whereas Extended 00Z+12Z x {12..168}h hits 5/5 calendar days (100%) at valid=00Z "
            "(via 00Z+{24,48,72,96,120}h and 12Z+{12,36,60}h), increasing causal 21d EWMA history density symmetrically "
            "across Track A sep=True, Track B TP07-Ext-T2m, and Fair-Cal single models while keeping y_prior_adapt, "
            "y_cold, and holdout y_hat bit-for-bit identical (0.0 diff) to Gate-1."
        ),
    }


def _hist_summary(neff_arr: np.ndarray | None) -> tuple[float, float]:
    if neff_arr is None or len(neff_arr) == 0:
        return 0.0, 0.0
    vals = np.asarray(neff_arr, dtype=np.float64)
    cov = float(100.0 * np.mean(vals > 0.0))
    med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 0.0
    return cov, med


def _strata_for_panel(panel_scope: str) -> list[tuple[str, str]]:
    if panel_scope == "main_12_168h":
        strata: list[tuple[str, str]] = [
            ("overall", "all"),
            ("init_cycle", "00Z"),
            ("init_cycle", "12Z"),
            ("valid_hour", "00Z"),
            ("valid_hour", "12Z"),
            ("lead_bucket", "12-24h"),
            ("lead_bucket", "36-72h"),
            ("lead_bucket", "96-168h"),
        ]
        strata.extend([("per_lead", f"{h}h") for h in EXT_LEADS])
        return strata
    if panel_scope == "appendix_6_18h":
        return [
            ("overall", "all"),
            ("init_cycle", "00Z"),
            ("init_cycle", "12Z"),
            ("valid_hour", "06Z"),
            ("valid_hour", "18Z"),
            ("per_lead", "6h"),
            ("per_lead", "18h"),
        ]
    raise ValueError(f"Unknown panel_scope={panel_scope!r}")


def _stratum_mask(df: pd.DataFrame, breakdown_type: str, bucket: str) -> np.ndarray:
    if breakdown_type == "overall":
        return np.ones(len(df), dtype=bool)
    if breakdown_type == "init_cycle":
        hr = int(bucket.replace("Z", ""))
        return pd.to_numeric(df["init_cycle_utc"], errors="coerce").to_numpy(dtype=np.int16) == hr
    if breakdown_type == "valid_hour":
        hr = int(bucket.replace("Z", ""))
        return to_utc_ns(df["forecast_valid_time"]).dt.hour.to_numpy(dtype=np.int16) == hr
    if breakdown_type == "lead_bucket":
        leads_b = LEAD_BUCKETS[bucket]
        return np.isin(pd.to_numeric(df["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.int16), leads_b)
    if breakdown_type == "per_lead":
        lead_h = int(bucket.replace("h", ""))
        return pd.to_numeric(df["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.int16) == lead_h
    raise ValueError(f"Unknown breakdown_type={breakdown_type!r}")


def build_track_a_migration_rows(
    wide: pd.DataFrame,
    track_a_preds: pd.DataFrame,
    *,
    panel_scope: str = "main_12_168h",
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Score all Track A cohorts x strata x 10 methods on 100% matched `AIFS ∩ IFS ∩ GFS` common intersections."""
    masks = extended_cohort_masks(wide, panel_scope=panel_scope, require_big3=True)
    eval_union = np.zeros(len(wide), dtype=bool)
    for cohort_name, _ in TRACK_A_COHORT_REGIME:
        eval_union |= masks[cohort_name]

    base_cols = [
        "station_id",
        "forecast_init_time",
        "forecast_valid_time",
        "forecast_lead_hours",
        "init_cycle_utc",
        "observation_value",
    ]
    eval_df = wide.loc[eval_union, base_cols].copy()
    for c in track_a_preds.columns:
        eval_df[c] = track_a_preds.loc[eval_union, c].to_numpy(dtype=np.float64)

    cohort_masks_sub = {cname: masks[cname][eval_union] for cname, _ in TRACK_A_COHORT_REGIME}
    method_cols = [s["col"] for s in TRACK_A_METHOD_SPECS]
    sepT_col = "frozen_tp07_sep_true"
    sepF_col = "frozen_tp07_sep_false"
    other_cols = [c for c in method_cols if c != sepT_col]

    rows_out: list[dict[str, Any]] = []
    strata = _strata_for_panel(panel_scope)

    for cohort_name, eval_regime in TRACK_A_COHORT_REGIME:
        c_mask = cohort_masks_sub[cohort_name]
        c_df = eval_df.loc[c_mask]
        igra_flag = bool(panel_scope == "appendix_6_18h" and cohort_name in _IGRA_AFFECTED_COHORTS)

        for btype, bucket in strata:
            s_mask = _stratum_mask(c_df, btype, bucket)
            sub_df = c_df.loc[s_mask]
            if len(sub_df) == 0:
                continue

            iid = f"{panel_scope}__{cohort_name}__{btype}_{bucket}__big3"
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
                method_cols,
                obs_col="observation_value",
                station_col="station_id",
                lead_col="forecast_lead_hours",
                init_col="forecast_init_time",
                valid_col="forecast_valid_time",
                verify_unique_slots=False,
            )
            boot_inv = paired_bootstrap_ci(
                sub_df,
                sepT_col,
                other_cols,
                obs_col="observation_value",
                draws=draws,
                seed=seed,
                weighting="cell",
            )

            m_sepF = panel["models"][sepF_col]
            m_sepT = panel["models"][sepT_col]
            contam_bias = float(m_sepF["bias"] - m_sepT["bias"])
            contam_mae = float(m_sepF["mae"] - m_sepT["mae"])
            b_sepF = boot_inv[sepF_col]
            ci_lo_contam = -float(b_sepF["ci_hi"]) if b_sepF["ci_defined"] else np.nan
            ci_hi_contam = -float(b_sepF["ci_lo"]) if b_sepF["ci_defined"] else np.nan

            # Verify exact cold-start zero-contamination invariant on holdout
            if eval_regime == "cold_start_holdout":
                if abs(contam_bias) > 1e-12 or abs(contam_mae) > 1e-12:
                    raise AssertionError(
                        f"Holdout cold-start contamination invariant violated on {iid}: "
                        f"contam_bias={contam_bias}, contam_mae={contam_mae}"
                    )

            for spec in TRACK_A_METHOD_SPECS:
                col = spec["col"]
                ms = panel["models"][col]
                neff_col = spec["neff_col"]
                if neff_col and neff_col in sub_df.columns:
                    hist_cov, med_neff = _hist_summary(sub_df[neff_col].to_numpy(dtype=np.float64))
                else:
                    hist_cov, med_neff = 0.0, 0.0

                if col == sepT_col:
                    gain_vs = 0.0
                    ci_lo = np.nan
                    ci_hi = np.nan
                else:
                    bm = boot_inv[col]
                    gain_vs = -float(bm["gain"])
                    ci_lo = -float(bm["ci_hi"]) if bm["ci_defined"] else np.nan
                    ci_hi = -float(bm["ci_lo"]) if bm["ci_defined"] else np.nan

                rows_out.append(
                    {
                        "panel_scope": panel_scope,
                        "cohort": cohort_name,
                        "eval_regime": eval_regime,
                        "breakdown_type": btype,
                        "bucket": bucket,
                        "intersection_id": iid,
                        "slot_set_sha256": info.slot_set_sha256,
                        "method_id": spec["method_id"],
                        "method_group": spec["method_group"],
                        "base_model": spec["base_model"],
                        "ewma_sep_valid_hours": spec["ewma_sep_valid_hours"],
                        "n_rows": int(info.n_rows),
                        "n_stations": int(info.n_stations),
                        "n_cells": int(info.n_cells),
                        "n_weeks": int(info.n_weeks),
                        "mae_cell": float(ms["mae"]),
                        "rmse_cell": float(ms["rmse"]),
                        "bias_cell": float(ms["bias"]),
                        "mean_abs_station_bias": float(ms["mean_abs_station_bias"]),
                        "max_abs_station_bias": float(ms["max_abs_station_bias"]),
                        "mae_row": float(ms["mae_row"]),
                        "mae_station_equal": float(ms["mae_station_equal"]),
                        "hist_cov_pct": hist_cov,
                        "median_n_eff": med_neff,
                        "contam_bias_sepF_minus_sepT": contam_bias,
                        "contam_mae_sepF_minus_sepT": contam_mae,
                        "ci_lo_sepT_vs_sepF": ci_lo_contam,
                        "ci_hi_sepT_vs_sepF": ci_hi_contam,
                        "gain_sepT_vs_method": gain_vs,
                        "ci_lo_sepT_vs_method": ci_lo,
                        "ci_hi_sepT_vs_method": ci_hi,
                        "igra_10stn_gap_flag": igra_flag,
                    }
                )

    return rows_out


def _fit_unconstrained_huber_gamma_c_km(
    dz_km: np.ndarray,
    dt: np.ndarray,
    *,
    huber_delta_c: float = 0.5,
) -> float:
    """Fit unconstrained single-scalar pseudo-Huber effective lapse rate in `[-10, 25] °C/km`."""
    if len(dz_km) == 0:
        return float("nan")
    hd = float(huber_delta_c)
    inv_n = 1.0 / float(len(dz_km))

    def _obj(g_arr: np.ndarray) -> tuple[float, np.ndarray]:
        g = float(g_arr[0])
        r = g * dz_km - dt
        q = np.sqrt(1.0 + (r / hd) ** 2)
        loss = float(np.sum(hd * (q - 1.0)) * inv_n)
        grad = float(np.sum((r / (hd * q)) * dz_km) * inv_n)
        return loss, np.array([grad], dtype=np.float64)

    res = minimize(
        _obj,
        np.array([5.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-10.0, 25.0)],
    )
    return float(res.x[0])


def compute_diurnal_lapse_audit_rows(
    wide: pd.DataFrame,
    frozen_prior: AdaptiveLapsePrior,
    *,
    panel_scope: str = "main_12_168h",
) -> list[dict[str, Any]]:
    """Compute Explorer 2's 35-column Diurnal Lapse Audit strictly on non-holdout splits (`train_fit`, `val_core`, `test_core_27yr`)."""
    masks = extended_cohort_masks(wide, panel_scope=panel_scope, require_big3=False)
    allowed_splits: tuple[str, ...] = ("train_fit", "val_core", "test_core_27yr")
    valid_hours = (0, 12) if panel_scope == "main_12_168h" else (6, 18)

    # Hard anti-leakage guard: NEVER include holdout-9 or Research AWS rows!
    audit_union = np.zeros(len(wide), dtype=bool)
    for sp in allowed_splits:
        audit_union |= masks[sp]
    sub = wide.loc[audit_union].copy().reset_index(drop=True)
    stns_check = set(sub["station_id"].astype(str).unique())
    if stns_check & set(HOLDOUT_9_IDS) or any(s.startswith("RES_") for s in stns_check):
        raise AssertionError("Leakage violation: HOLDOUT_9 or RES_* detected in diurnal lapse audit!")

    split_masks = {sp: masks[sp][audit_union] for sp in allowed_splits}

    fc_mat, dz_mat = extract_model_matrices(sub)
    y_prior_comp, adj_mat, gamma_mat = frozen_prior.apply_prior_arrays(
        sub,
        fc_mat,
        dz_mat,
        prior_weights=TP06_PRIOR_WEIGHTS_ARRAY,
        use_weather_aux=True,
    )
    if float(np.nanmax(gamma_mat) * 1000.0) > 8.0 + 1e-9:
        raise AssertionError(
            f"Frozen AdaptiveLapsePrior exceeded GAMMA_MAX=8.0 C/km: max={np.nanmax(gamma_mat)*1000.0}"
        )

    avail = np.isfinite(fc_mat) & np.isfinite(adj_mat)
    pw = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    w_avail = pw[None, :] * avail
    w_sum = w_avail.sum(axis=1, keepdims=True)
    has_any = w_sum[:, 0] > 0.0
    w_norm = np.where(w_sum > 0.0, w_avail / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)

    dz_clip_mat = np.clip(np.nan_to_num(dz_mat, nan=0.0), -DZ_CLIP_M, DZ_CLIP_M)
    raw_comp = np.where(has_any, np.nansum(fc_mat * w_norm, axis=1), np.nan)
    dz_comp = np.where(has_any, np.sum(dz_clip_mat * w_norm, axis=1), np.nan)
    gamma_comp = np.where(has_any, np.sum(gamma_mat * w_norm, axis=1), np.nan)

    idx_map = {code: j for j, code in enumerate(TP06_MODEL_ORDER)}
    model_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        "AIFS": (
            fc_mat[:, idx_map["AIFS"]],
            dz_mat[:, idx_map["AIFS"]],
            gamma_mat[:, idx_map["AIFS"]],
            adj_mat[:, idx_map["AIFS"]],
        ),
        "IFS": (
            fc_mat[:, idx_map["IFS"]],
            dz_mat[:, idx_map["IFS"]],
            gamma_mat[:, idx_map["IFS"]],
            adj_mat[:, idx_map["IFS"]],
        ),
        "GFS": (
            fc_mat[:, idx_map["GFS"]],
            dz_mat[:, idx_map["GFS"]],
            gamma_mat[:, idx_map["GFS"]],
            adj_mat[:, idx_map["GFS"]],
        ),
        "composite_priorw": (raw_comp, dz_comp, gamma_comp, y_prior_comp),
    }

    obs_all = pd.to_numeric(sub["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
    stn_all = sub["station_id"].astype(str).to_numpy()
    valid_ts = to_utc_ns(sub["forecast_valid_time"])
    vh_all = valid_ts.dt.hour.to_numpy(dtype=np.int16)
    mo_all = valid_ts.dt.month.to_numpy(dtype=np.int16)
    valid_int = valid_ts.astype("int64").to_numpy()

    season_masks = {
        "all_year": np.ones(len(sub), dtype=bool),
        "DJF": np.isin(mo_all, (12, 1, 2)),
        "JJA": np.isin(mo_all, (6, 7, 8)),
    }

    rows: list[dict[str, Any]] = []
    for sp_name in allowed_splits:
        sp_m = split_masks[sp_name]
        for model_code, (fc_a, dz_a, g_a, adj_a) in model_arrays.items():
            fin_m = sp_m & np.isfinite(obs_all) & np.isfinite(fc_a) & np.isfinite(dz_a) & np.isfinite(g_a)
            if not np.any(fin_m):
                continue
            for terrain_regime, terr_m in (
                ("valley_dz_gt100m", dz_a > 100.0),
                ("ridge_dz_lt_neg100m", dz_a < -100.0),
            ):
                base_m = fin_m & terr_m
                if not np.any(base_m):
                    continue
                for season_name, sea_m in season_masks.items():
                    for vh in valid_hours:
                        m = base_m & sea_m & (vh_all == vh)
                        n_rows = int(np.sum(m))
                        if n_rows == 0:
                            continue

                        obs_s = obs_all[m]
                        fc_s = fc_a[m]
                        dz_s = dz_a[m]
                        dz_clip_s = np.clip(dz_s, -DZ_CLIP_M, DZ_CLIP_M)
                        dz_km = dz_clip_s / 1000.0
                        dt_s = obs_s - fc_s
                        emp_g = dt_s / dz_km  # °C/km
                        g_prior_km = g_a[m] * 1000.0
                        adj_s = adj_a[m]

                        stn_s = stn_all[m]
                        n_stns = int(len(set(stn_s.tolist())))

                        # Unique (station_id, forecast_valid_time) station-day aggregation
                        sd_df = pd.DataFrame({"s": stn_s, "v": valid_int[m], "eg": emp_g})
                        sd_med = sd_df.groupby(["s", "v"], sort=False)["eg"].median().to_numpy(dtype=np.float64)
                        n_sd = int(len(sd_med))
                        sd_gt8 = float(np.mean(sd_med > 8.0)) if n_sd > 0 else float("nan")

                        emp_huber = _fit_unconstrained_huber_gamma_c_km(dz_km, dt_s, huber_delta_c=0.5)
                        denom_ols = float(np.sum(dz_km * dz_km))
                        emp_ols = float(np.sum(dz_km * dt_s) / denom_ols) if denom_ols > 0.0 else float("nan")

                        unc_pred = fc_s + emp_huber * dz_km
                        note_list: list[str] = []
                        if sp_name == "test_core_27yr" and vh in (6, 18):
                            note_list.append("igra_10stn_gap_post_2025_08_24")
                        if sp_name == "val_core" and model_code == "AIFS" and season_name == "DJF":
                            note_list.append("aifs_starts_2025_02_27")
                        if n_stns <= 2:
                            note_list.append(f"low_station_count={n_stns}")

                        rows.append(
                            {
                                "split": sp_name,
                                "model_code": model_code,
                                "terrain_regime": terrain_regime,
                                "season": season_name,
                                "valid_hour_utc": int(vh),
                                "valid_hour_bjt": _VH_TO_BJT[int(vh)],
                                "n_rows": n_rows,
                                "n_stations": n_stns,
                                "n_station_days": n_sd,
                                "median_dz_m": float(np.median(dz_s)),
                                "mean_dz_m": float(np.mean(dz_s)),
                                "emp_gamma_median_c_km": float(np.median(emp_g)),
                                "emp_gamma_p25_c_km": float(np.percentile(emp_g, 25.0)),
                                "emp_gamma_p75_c_km": float(np.percentile(emp_g, 75.0)),
                                "emp_gamma_huber_c_km": emp_huber,
                                "emp_gamma_ols_c_km": emp_ols,
                                "emp_exceed_gamma_max_8_frac": float(np.mean(emp_g > 8.0)),
                                "emp_exceed_10_frac": float(np.mean(emp_g > 10.0)),
                                "emp_exceed_12_frac": float(np.mean(emp_g > 12.0)),
                                "station_day_exceed_gamma_max_8_frac": sd_gt8,
                                "huber_exceeds_gamma_max_8": bool(emp_huber > 8.0),
                                "frozen_prior_gamma_mean_c_km": float(np.mean(g_prior_km)),
                                "frozen_prior_gamma_median_c_km": float(np.median(g_prior_km)),
                                "frozen_prior_gamma_p95_c_km": float(np.percentile(g_prior_km, 95.0)),
                                "frozen_prior_gamma_max_c_km": float(np.max(g_prior_km)),
                                "frozen_prior_near_cap_ge7p5_frac": float(np.mean(g_prior_km >= 7.5)),
                                "gamma_deficit_huber_minus_prior_c_km": float(emp_huber - np.mean(g_prior_km)),
                                "raw_mae_c": float(np.mean(np.abs(fc_s - obs_s))),
                                "raw_bias_c": float(np.mean(fc_s - obs_s)),
                                "frozen_prior_mae_c": float(np.mean(np.abs(adj_s - obs_s))),
                                "frozen_prior_bias_c": float(np.mean(adj_s - obs_s)),
                                "unconstrained_huber_mae_c": float(np.mean(np.abs(unc_pred - obs_s))),
                                "unconstrained_huber_bias_c": float(np.mean(unc_pred - obs_s)),
                                "low_station_warning": bool(n_stns <= 2),
                                "notes": ";".join(note_list),
                            }
                        )

    del sub, fc_mat, dz_mat, adj_mat, gamma_mat
    gc.collect()
    return rows


__all__ = [
    "EVAL_62_STATIONS",
    "TRACK_A_COHORT_REGIME",
    "TRACK_A_LAPSE_AUDIT_COLUMNS",
    "TRACK_A_METHOD_SPECS",
    "TRACK_A_MIGRATION_COLUMNS",
    "build_track_a_migration_rows",
    "compute_diurnal_lapse_audit_rows",
    "load_frozen_tp07_model",
    "predict_frozen_track_a_dual_mode",
    "verify_gate1_y_cold_prior_parity",
]
