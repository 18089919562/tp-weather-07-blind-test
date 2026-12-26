"""End-to-end Milestone M1 runner: Item 1 Fair Single-Model Baselines, Gain Attribution, AWS & Canaries.

Usage:
    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/antigravity/tp_weather_07_eval/src \
      /home/antigravity/tp_weather_07/.venv/bin/python -m tp07_eval.fair_baseline.run_fair_baseline
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.common.checksums import sha256_file
from tp07.data.history import compute_ewma_history, compute_tp06_equal_weight_history
from tp07.data.loader import SLOT_KEY
from tp07.eval.cohorts import (
    EXPECTED_OP_COHORT_COUNTS,
    operational_cohort_masks,
)
from tp07.gate1.evaluate import load_station_metadata_map
from tp07.models.adaptive_lapse import AdaptiveLapsePrior

from tp07_eval.common.canaries import (
    CanaryResult,
    perturb_future_obs,
    perturb_holdout_and_aws,
    perturb_tibet_obs,
    run_readonly_integrity_canary,
    run_three_lead_dedup_canary,
)
from tp07_eval.common.config import (
    BIG3_MODELS,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    DEFAULT_DATA_ROOT,
    DEFAULT_FUTURE_CANARY_CUT_UTC,
    DEFAULT_MAX_THREADS,
    FAIR_BASELINE_DIR,
    FROZEN_MODEL_DIR,
    FROZEN_PRIOR_PATH,
    HOLDOUT_9_IDS,
    LEGACY_LOCKED_AWS_PAIRS_PATH,
    LEGACY_LOCKED_AWS_SLOTS_PATH,
    LEGACY_LOCKED_LTO_PATH,
    LEGACY_LOCKED_PREDICTIONS_PATH,
    RESEARCH_AWS_30_IDS,
    SPARSE_SECONDARY_MODELS,
    TIBET_14_IDS,
    TP06_MODEL_ORDER,
    WIN_RATE_TOL,
    assert_safe_output_path,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    enforce_pure_cpu,
    json_sanitize,
    to_utc_ns,
    write_dir_sha256sums,
)
from tp07_eval.common.readonly_guard import (
    ALL_11_REDLINE_GROUPS,
    assert_readonly_intact,
    snapshot_readonly_hashes,
)
from tp07_eval.common.scoring_utils import (
    assert_common_intersection,
    cell_weighted_metrics,
    paired_bootstrap_ci,
)
from tp07_eval.fair_baseline.aws_eval import evaluate_research_aws_fair_baselines
from tp07_eval.fair_baseline.calibration import (
    BOXCAR_LAG_DAYS,
    BOXCAR_WINDOW_DAYS,
    EWMA_ALPHA_K,
    EWMA_ERR_CLIP,
    EWMA_HALF_LIFE_DAYS,
    EWMA_LAG_DAYS,
    apply_adaptive_lapse_tier_t2,
    apply_single_model_sensitivity_prior,
    compute_multimodel_bridge_tier_t4,
    compute_rolling_bias_tiers_t3,
    compute_tier_t0_t1,
    fit_lto_adaptive_lapse_prior,
    fit_single_model_sensitivity_priors,
    load_frozen_adaptive_lapse_prior,
    load_operational_gate1_wide,
    run_frozen_tp07_with_parity,
)

# ---------------------------------------------------------------------------
# Exact Output Column Contracts (Explorer 3 §3.2–3.5)
# ---------------------------------------------------------------------------
H2H_COLUMNS: tuple[str, ...] = (
    "cohort",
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
    "mae_cell",
    "rmse_cell",
    "bias_cell",
    "mean_abs_station_bias",
    "max_abs_station_bias",
    "mae_row",
    "mae_station_equal",
    "hist_cov_pct",
    "median_n_eff",
    "gain_tp07_minus_method",
    "gain_pct_tp07_vs_method",
    "ci_lo_tp07_vs_method",
    "ci_hi_tp07_vs_method",
    "bootstrap_draws",
    "tp07_stns_improved",
    "tp07_stns_worse",
    "tp07_stns_tied",
    "gain_vs_own_raw",
    "low_sample_warning",
    "notes",
)

ATTRIBUTION_COLUMNS: tuple[str, ...] = (
    "cohort",
    "intersection_id",
    "anchor_model",
    "fusion_bridge",
    "step_index",
    "step_name",
    "from_method",
    "to_method",
    "n_rows",
    "n_stations",
    "n_weeks",
    "mae_from",
    "mae_to",
    "gain_c",
    "gain_pct_of_from",
    "share_of_total_gain_pct",
    "ci_lo",
    "ci_hi",
    "bootstrap_draws",
)

PER_STATION_COLUMNS: tuple[str, ...] = (
    "cohort",
    "intersection_id",
    "station_id",
    "station_name",
    "region",
    "elev_m",
    "median_dz_aifs_m",
    "median_dz_ifs_m",
    "median_dz_gfs_m",
    "n_rows",
    "n_cells",
    "n_dates",
    "raw_aifs_mae",
    "raw_aifs_bias",
    "raw_ifs_mae",
    "raw_gfs_mae",
    "t2_aifs_mae",
    "t2_aifs_bias",
    "t2_ifs_mae",
    "t2_gfs_mae",
    "t3a_aifs_mae",
    "t3a_aifs_bias",
    "t3a_ifs_mae",
    "t3a_ifs_bias",
    "t3a_gfs_mae",
    "t3a_gfs_bias",
    "t4a_eqw_big3_mae",
    "t4b_priorw_big3_mae",
    "t4c_priorw_all_mae",
    "tp07_mae",
    "tp07_bias",
    "tp07_abs_bias",
    "tp07_rmse",
    "fixed_cal_mae",
    "adapt_lapse_step_mae",
    "v04_mae",
    "gain_tp07_vs_t3a_aifs",
    "gain_tp07_vs_t3a_ifs",
    "gain_tp07_vs_t3a_gfs",
    "gain_tp07_vs_t4b_priorw_big3",
    "tp07_beats_t3a_aifs",
    "tp07_beats_t3a_ifs",
    "tp07_beats_t3a_gfs",
    "tp07_beats_t4b_priorw_big3",
)

PER_LEAD_MONTHLY_COLUMNS: tuple[str, ...] = (
    "cohort",
    "intersection_id",
    "breakdown_type",
    "bucket",
    "is_seasonal_lag_focus",
    "tier",
    "method_id",
    "base_model",
    "n_rows",
    "n_stations",
    "n_cells",
    "n_weeks",
    "mae_cell",
    "bias_cell",
    "rmse_cell",
    "mae_row",
    "bias_row",
    "gain_tp07_minus_method",
)

SEASONAL_LAG_FOCUS_MONTHS: frozenset[str] = frozenset({"2025-12", "2026-03", "2026-12"})


# ---------------------------------------------------------------------------
# Live Anti-Leakage Canary Runners (`FB-AL-01..05`)
# ---------------------------------------------------------------------------
def _append_synthetic_aws_probe_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Append 12 `RES_*` rows cloned from existing non-holdout structure so FB-AL-01 mutates both HOLDOUT_9 & RES_*."""
    has_res = df["station_id"].astype(str).str.startswith("RES_").any()
    if has_res:
        return df
    sample = df.loc[df["split"] == "test"].head(12).copy()
    if len(sample) == 0:
        sample = df.head(12).copy()
    sample["station_id"] = RESEARCH_AWS_30_IDS[0]
    sample["split"] = "research_aws"
    return pd.concat([df, sample], ignore_index=True)


def run_fb_al01_holdout_aws_canary(
    wide: pd.DataFrame,
    prior_frozen: AdaptiveLapsePrior,
    *,
    include_sens_refit: bool = True,
    raise_on_fail: bool = False,
) -> CanaryResult:
    """`FB-AL-01`: Perturb ALL `HOLDOUT_9_IDS` & `RES_*` observations by `+9999°C` and assert `0.0` drift."""
    probe_df = _append_synthetic_aws_probe_rows(wide)
    j_aifs = TP06_MODEL_ORDER.index("AIFS")
    j_ifs = TP06_MODEL_ORDER.index("IFS")
    j_gfs = TP06_MODEL_ORDER.index("GFS")

    def _compute(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        t01 = compute_tier_t0_t1(df_in)
        yp, adj, _ = apply_adaptive_lapse_tier_t2(df_in, prior_frozen, use_weather_aux=True)
        sens_adj: dict[str, np.ndarray] = {}
        extra_out: dict[str, np.ndarray] = {}
        if include_sens_refit:
            sens_priors = fit_single_model_sensitivity_priors(df_in, models=("IFS", "GFS"), lto=False)
            for code, pr in sens_priors.items():
                sens_adj[code] = apply_single_model_sensitivity_prior(df_in, pr, code, use_weather_aux=True)
                extra_out[f"t2_sens_{code.lower()}"] = sens_adj[code]
                extra_out[f"sens_beta1_{code.lower()}"] = np.asarray(pr.beta_stage1_, dtype=np.float64)
                if pr.beta_stage2_ is not None:
                    extra_out[f"sens_beta2_{code.lower()}"] = np.asarray(pr.beta_stage2_, dtype=np.float64)
        t3 = compute_rolling_bias_tiers_t3(
            df_in,
            t01["fc_mat"],
            adj,
            excluded_stations=None,
            include_sensitivities=False,
            sens_adj_cols=sens_adj if sens_adj else None,
        )
        t4 = compute_multimodel_bridge_tier_t4(
            t01["fc_mat"],
            adj,
            yp,
            t3["t3a_mat"],
            t3["t3b_mat"],
            t3["ewma_resid"],
            t3["ewma_raw"],
            df_in,
            excluded_stations=None,
        )
        out: dict[str, np.ndarray] = {
            "t1_fix5_aifs": t01["t1_fix5_mat"][:, j_aifs],
            "t1_step_aifs": t01["t1_adapt_step_mat"][:, j_aifs],
            "t2_aifs": adj[:, j_aifs],
            "t2_ifs": adj[:, j_ifs],
            "t2_gfs": adj[:, j_gfs],
            "t3a_aifs": t3["t3a_mat"][:, j_aifs],
            "t3a_ifs": t3["t3a_mat"][:, j_ifs],
            "t3a_gfs": t3["t3a_mat"][:, j_gfs],
            "t3b_aifs": t3["t3b_mat"][:, j_aifs],
            "t3c_shrunk_aifs": t3["t3c_shrunk_mat"][:, j_aifs],
            "t3c_unshrunk_aifs": t3["t3c_unshrunk_mat"][:, j_aifs],
            "t3d_lag0_aifs": t3["t3d_lag0_mat"][:, j_aifs],
            "t4a_eqw_big3": t4["t4a_eqw_big3"],
            "t4b_priorw_big3": t4["t4b_priorw_big3"],
            "t4c_priorw_all_t3a": t4["t4c_priorw_all_t3a"],
            "t4c_priorw_all_cal": t4["t4c_priorw_all_cal"],
            "t4c_priorw_all_dyn": t4["t4c_priorw_all_dyn"],
        }
        for code, arr in t3["t3a_sens_ownfit"].items():
            out[f"t3a_sens_{code.lower()}"] = arr
        out.update(extra_out)
        return out

    return perturb_holdout_and_aws(
        probe_df,
        _compute,
        canary_id="FB-AL-01",
        raise_on_fail=raise_on_fail,
    )


def run_fb_al02_future_canary(
    wide: pd.DataFrame,
    prior_frozen: AdaptiveLapsePrior,
    *,
    t_cut: str = DEFAULT_FUTURE_CANARY_CUT_UTC,
    raise_on_fail: bool = False,
) -> CanaryResult:
    """`FB-AL-02`: Perturb all future observations (`valid_time > t_cut`) by `+9999°C` and assert `init <= t_cut` diff == 0.0."""
    # Precompute static fc_mat / adj_mat once (independent of observation_value)
    fc_mat = np.column_stack(
        [pd.to_numeric(wide[f"fc_{c}"], errors="coerce").to_numpy(dtype=np.float64) for c in TP06_MODEL_ORDER]
    )
    yp, adj, _ = apply_adaptive_lapse_tier_t2(wide, prior_frozen, use_weather_aux=True)
    j_aifs = TP06_MODEL_ORDER.index("AIFS")
    j_ifs = TP06_MODEL_ORDER.index("IFS")
    j_gfs = TP06_MODEL_ORDER.index("GFS")

    def _compute(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        t3 = compute_rolling_bias_tiers_t3(
            df_in,
            fc_mat,
            adj,
            excluded_stations=None,
            include_sensitivities=False,
        )
        t4 = compute_multimodel_bridge_tier_t4(
            fc_mat,
            adj,
            yp,
            t3["t3a_mat"],
            t3["t3b_mat"],
            t3["ewma_resid"],
            t3["ewma_raw"],
            df_in,
            excluded_stations=None,
        )
        return {
            "t3a_aifs": t3["t3a_mat"][:, j_aifs],
            "t3a_ifs": t3["t3a_mat"][:, j_ifs],
            "t3a_gfs": t3["t3a_mat"][:, j_gfs],
            "t3b_aifs": t3["t3b_mat"][:, j_aifs],
            "t3c_shrunk_aifs": t3["t3c_shrunk_mat"][:, j_aifs],
            "t3c_unshrunk_aifs": t3["t3c_unshrunk_mat"][:, j_aifs],
            "t3d_lag0_aifs": t3["t3d_lag0_mat"][:, j_aifs],
            "t3d_lag0_ifs": t3["t3d_lag0_mat"][:, j_ifs],
            "t4a_eqw_big3": t4["t4a_eqw_big3"],
            "t4b_priorw_big3": t4["t4b_priorw_big3"],
            "t4c_priorw_all_t3a": t4["t4c_priorw_all_t3a"],
            "t4c_priorw_all_cal": t4["t4c_priorw_all_cal"],
            "t4c_priorw_all_dyn": t4["t4c_priorw_all_dyn"],
        }

    return perturb_future_obs(
        wide,
        _compute,
        t_cut=t_cut,
        canary_id="FB-AL-02",
        raise_on_fail=raise_on_fail,
    )


def run_fb_al03_three_lead_dedup_canary(*, raise_on_fail: bool = False) -> CanaryResult:
    """`FB-AL-03`: Verify 3-lead (`24/48/72h`) daily dedup invariance on BOTH EWMA (`T3a/b`) and Boxcar (`T3c`)."""

    def _ewma_fn(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        h = compute_ewma_history(
            df_in,
            ["fc_GFS"],
            half_life_days=EWMA_HALF_LIFE_DAYS,
            lag_days=EWMA_LAG_DAYS,
            max_window_days=None,
            err_clip=EWMA_ERR_CLIP,
            alpha_k=EWMA_ALPHA_K,
            dedup_policy="mean",
            auto_lock_holdout_and_aws=True,
        )
        return {"n_eff": h["n_eff"][:, 0], "hist_bias": h["ewma_bias"][:, 0]}

    def _boxcar_fn(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        h = compute_tp06_equal_weight_history(
            df_in,
            ["fc_GFS"],
            window_days=BOXCAR_WINDOW_DAYS,
            lag_days=BOXCAR_LAG_DAYS,
            err_clip=EWMA_ERR_CLIP,
            alpha_k=EWMA_ALPHA_K,
            dedup_policy="mean",
            zero_fill_empty=False,
            auto_lock_holdout_and_aws=True,
        )
        return {"n_days": h["n_days"][:, 0], "hist_bias": h["bias"][:, 0]}

    res_ewma = run_three_lead_dedup_canary(
        _ewma_fn,
        n_days=40,
        lag_days=EWMA_LAG_DAYS,
        half_life_days=EWMA_HALF_LIFE_DAYS,
        max_window_days=None,
        window_days=None,
        count_col="n_eff",
        value_cols=("hist_bias",),
        canary_id="FB-AL-03:ewma",
        raise_on_fail=False,
    )
    res_box = run_three_lead_dedup_canary(
        _boxcar_fn,
        n_days=40,
        lag_days=BOXCAR_LAG_DAYS,
        window_days=BOXCAR_WINDOW_DAYS,
        count_col="n_days",
        value_cols=("hist_bias",),
        canary_id="FB-AL-03:boxcar",
        raise_on_fail=False,
    )

    passed = res_ewma.passed and res_box.passed
    max_diff = max(res_ewma.max_abs_diff, res_box.max_abs_diff)
    violations = (*res_ewma.violations, *res_box.violations)
    combined = CanaryResult(
        canary_id="FB-AL-03",
        passed=passed,
        max_abs_diff=max_diff,
        checked_rows=res_ewma.checked_rows,
        mutated_rows=res_ewma.mutated_rows,
        nan_mask_identical=res_ewma.nan_mask_identical and res_box.nan_mask_identical,
        violations=violations,
        metrics={
            "ewma_passed": res_ewma.passed,
            "boxcar_passed": res_box.passed,
            "max_1lead_vs_3lead_diff": max(
                float(res_ewma.metrics["max_1lead_vs_3lead_diff"]),
                float(res_box.metrics["max_1lead_vs_3lead_diff"]),
            ),
            "ewma_max_n_eff": float(res_ewma.metrics["max_count_existing"]),
            "ewma_count_cap": float(res_ewma.metrics["count_cap"]),
            "boxcar_max_n_days": float(res_box.metrics["max_count_existing"]),
            "boxcar_count_cap": float(res_box.metrics["count_cap"]),
        },
    )
    if raise_on_fail:
        combined.raise_if_failed()
    return combined


def run_fb_al04_lto_zero_tibet_canary(
    wide: pd.DataFrame,
    *,
    raise_on_fail: bool = False,
) -> CanaryResult:
    """`FB-AL-04`: Perturb ALL `TIBET_14_IDS` observations by `+9999°C`, refit LTO prior + run LTO T2/T3a/T4, assert `0.0` diff."""
    j_aifs = TP06_MODEL_ORDER.index("AIFS")
    j_ifs = TP06_MODEL_ORDER.index("IFS")
    j_gfs = TP06_MODEL_ORDER.index("GFS")
    tibet_mask = wide["station_id"].astype(str).isin(set(TIBET_14_IDS)).to_numpy(dtype=bool)
    meta_capture: dict[str, Any] = {}

    def _compute_lto(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        prior_lto, meta = fit_lto_adaptive_lapse_prior(df_in, use_weather_aux=True)
        meta_capture.update(meta)
        t01 = compute_tier_t0_t1(df_in)
        yp, adj, gamma = apply_adaptive_lapse_tier_t2(df_in, prior_lto, use_weather_aux=True)
        t3 = compute_rolling_bias_tiers_t3(
            df_in,
            t01["fc_mat"],
            adj,
            excluded_stations=TIBET_14_IDS,
            include_sensitivities=False,
        )
        t4 = compute_multimodel_bridge_tier_t4(
            t01["fc_mat"],
            adj,
            yp,
            t3["t3a_mat"],
            t3["t3b_mat"],
            t3["ewma_resid"],
            t3["ewma_raw"],
            df_in,
            excluded_stations=TIBET_14_IDS,
        )
        max_tibet_neff = float(np.max(t3["ewma_resid"]["n_eff"][tibet_mask]))
        if max_tibet_neff != 0.0:
            raise AssertionError(f"LTO Tibet n_eff non-zero: {max_tibet_neff}")
        meta_capture["max_tibet_neff"] = max_tibet_neff

        out: dict[str, np.ndarray] = {
            "beta_stage1": np.asarray(prior_lto.beta_stage1_, dtype=np.float64),
            "gamma_aifs": gamma[:, j_aifs],
            "lto_t2_aifs": adj[:, j_aifs],
            "lto_t2_ifs": adj[:, j_ifs],
            "lto_t2_gfs": adj[:, j_gfs],
            "lto_t3a_aifs": t3["t3a_mat"][:, j_aifs],
            "lto_t4a_eqw_big3": t4["t4a_eqw_big3"],
            "lto_t4b_priorw_big3": t4["t4b_priorw_big3"],
            "lto_t4c_priorw_all": t4["t4c_priorw_all_t3a"],
            "lto_t4a_eqw_ifs_gfs": t4["t4a_eqw_ifs_gfs"],
            "lto_t4b_priorw_ifs_gfs": t4["t4b_priorw_ifs_gfs"],
        }
        if prior_lto.beta_stage2_ is not None:
            out["beta_stage2"] = np.asarray(prior_lto.beta_stage2_, dtype=np.float64)
        return out

    res = perturb_tibet_obs(
        wide,
        _compute_lto,
        tibet_ids=TIBET_14_IDS,
        canary_id="FB-AL-04",
        raise_on_fail=raise_on_fail,
    )
    enriched_metrics = dict(res.metrics)
    enriched_metrics.update(
        {
            "train_non_tibet_rows": int(meta_capture.get("n_rows", 0)),
            "train_non_tibet_stations": int(meta_capture.get("n_stations", 0)),
            "max_tibet_neff": float(meta_capture.get("max_tibet_neff", np.nan)),
        }
    )
    return CanaryResult(
        canary_id=res.canary_id,
        passed=res.passed,
        max_abs_diff=res.max_abs_diff,
        checked_rows=res.checked_rows,
        mutated_rows=res.mutated_rows,
        nan_mask_identical=res.nan_mask_identical,
        violations=res.violations,
        metrics=enriched_metrics,
    )


def run_fb_al05_readonly_guard_canary(
    before_snapshot: Mapping[str, Any] | None = None,
    *,
    include_v10_full_hash: bool = False,
    raise_on_fail: bool = False,
) -> CanaryResult:
    """`FB-AL-05`: Verify all 11 read-only red-line SHA-256 groups against anchors and optional pre-run snapshot."""
    return run_readonly_integrity_canary(
        before_snapshot=before_snapshot,
        include_v10_full_hash=include_v10_full_hash,
        canary_id="FB-AL-05",
        raise_on_fail=raise_on_fail,
    )


# ---------------------------------------------------------------------------
# Panel Evaluation Builders (Head-to-Head, Attribution, Per-Station, Lead/Month)
# ---------------------------------------------------------------------------
def _hist_summary(neff_arr: np.ndarray | None) -> tuple[float, float]:
    if neff_arr is None or len(neff_arr) == 0:
        return 0.0, 0.0
    vals = np.asarray(neff_arr, dtype=np.float64)
    cov = float(100.0 * np.mean(vals > 0.0))
    med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 0.0
    return cov, med


def _score_h2h_slice(
    sub_df: pd.DataFrame,
    *,
    cohort: str,
    intersection_id: str,
    eval_regime: str,
    tp07_col: str,
    method_specs: list[dict[str, Any]],
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    extra_note: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Score a matched common-intersection cohort slice into H2H CSV rows + headline/CI dicts."""
    all_cols = list(dict.fromkeys([tp07_col, *[s["col"] for s in method_specs]]))
    info = assert_common_intersection(
        sub_df,
        all_cols,
        intersection_id=intersection_id,
        obs_col="observation_value",
        station_col="station_id",
        init_col="forecast_init_time",
        valid_col="forecast_valid_time",
        lead_col="forecast_lead_hours",
    )
    panel = cell_weighted_metrics(
        sub_df,
        all_cols,
        obs_col="observation_value",
        station_col="station_id",
        lead_col="forecast_lead_hours",
        init_col="forecast_init_time",
        valid_col="forecast_valid_time",
        verify_unique_slots=False,
    )

    non_tp07_cols = list(dict.fromkeys([s["col"] for s in method_specs if s["col"] != tp07_col]))
    # Batched paired bootstrap vs TP-0.7: base=tp07_col, cand=method -> negate & swap wins for MAE(method) - MAE(tp07)
    boot_inv = (
        paired_bootstrap_ci(
            sub_df,
            tp07_col,
            non_tp07_cols,
            obs_col="observation_value",
            draws=draws,
            seed=seed,
            weighting="cell",
        )
        if non_tp07_cols
        else {}
    )

    tp07_mae = float(panel["models"][tp07_col]["mae"])
    low_sample = bool(info.n_weeks < 5 or info.n_rows < 100)

    # Map base_model -> raw_mae for gain_vs_own_raw
    raw_mae_by_model: dict[str, float] = {}
    for spec in method_specs:
        if spec["tier"] == "T0":
            raw_mae_by_model[spec["base_model"]] = float(panel["models"][spec["col"]]["mae"])

    rows_out: list[dict[str, Any]] = []
    headline_methods: dict[str, Any] = {}
    cis_vs_tp07: dict[str, Any] = {}

    for spec in method_specs:
        col = spec["col"]
        m_stats = panel["models"][col]
        mae_c = float(m_stats["mae"])
        neff_col = spec.get("neff_col")
        if neff_col and neff_col in sub_df.columns:
            hist_cov, med_neff = _hist_summary(sub_df[neff_col].to_numpy(dtype=np.float64))
        else:
            hist_cov, med_neff = 0.0, 0.0

        if col == tp07_col:
            gain_tp07 = 0.0
            gain_pct = 0.0
            ci_lo = np.nan
            ci_hi = np.nan
            b_draws = 0
            st_imp = 0
            st_wor = 0
            st_tie = int(info.n_stations)
        else:
            b = boot_inv[col]
            gain_tp07 = -float(b["gain"])
            if abs(gain_tp07 - (mae_c - tp07_mae)) > 1e-11:
                raise AssertionError(
                    f"Bootstrap gain parity check failed on {cohort}/{spec['method_id']}: "
                    f"{gain_tp07} vs {mae_c - tp07_mae}"
                )
            gain_pct = float(100.0 * gain_tp07 / mae_c) if mae_c > 0.0 else 0.0
            ci_lo = -float(b["ci_hi"]) if b["ci_defined"] else np.nan
            ci_hi = -float(b["ci_lo"]) if b["ci_defined"] else np.nan
            b_draws = int(b["draws"]) if b["ci_defined"] else 0
            # Swap improved/worse because boot_inv had base=tp07, cand=method
            st_imp = int(b["worse"])
            st_wor = int(b["improved"])
            st_tie = int(b["tied"])
            if st_imp + st_wor + st_tie != info.n_stations:
                raise AssertionError(
                    f"Station win/loss/tie sum mismatch on {cohort}/{spec['method_id']}: "
                    f"{st_imp}+{st_wor}+{st_tie} != {info.n_stations}"
                )

        own_raw = raw_mae_by_model.get(spec["base_model"])
        if own_raw is not None and spec["base_model"] not in {"BIG3", "IFS_GFS", "ALL_AVAIL", "TP07"}:
            gain_own_raw = float(own_raw - mae_c)
        else:
            gain_own_raw = np.nan

        note_parts = [p for p in (spec.get("notes", ""), extra_note) if p]
        note_str = ";".join(note_parts)

        rows_out.append(
            {
                "cohort": cohort,
                "intersection_id": intersection_id,
                "eval_regime": eval_regime,
                "tier": spec["tier"],
                "method_id": spec["method_id"],
                "base_model": spec["base_model"],
                "is_primary_comparison": bool(spec["is_primary"]),
                "n_rows": int(info.n_rows),
                "n_stations": int(info.n_stations),
                "n_cells": int(info.n_cells),
                "n_weeks": int(info.n_weeks),
                "mae_cell": mae_c,
                "rmse_cell": float(m_stats["rmse"]),
                "bias_cell": float(m_stats["bias"]),
                "mean_abs_station_bias": float(m_stats["mean_abs_station_bias"]),
                "max_abs_station_bias": float(m_stats["max_abs_station_bias"]),
                "mae_row": float(m_stats["mae_row"]),
                "mae_station_equal": float(m_stats["mae_station_equal"]),
                "hist_cov_pct": hist_cov,
                "median_n_eff": med_neff,
                "gain_tp07_minus_method": gain_tp07,
                "gain_pct_tp07_vs_method": gain_pct,
                "ci_lo_tp07_vs_method": ci_lo,
                "ci_hi_tp07_vs_method": ci_hi,
                "bootstrap_draws": int(b_draws),
                "tp07_stns_improved": st_imp,
                "tp07_stns_worse": st_wor,
                "tp07_stns_tied": st_tie,
                "gain_vs_own_raw": gain_own_raw,
                "low_sample_warning": low_sample,
                "notes": note_str,
            }
        )

        headline_methods[spec["method_id"]] = {
            "tier": spec["tier"],
            "base_model": spec["base_model"],
            "mae": mae_c,
            "rmse": float(m_stats["rmse"]),
            "bias": float(m_stats["bias"]),
            "mae_row": float(m_stats["mae_row"]),
            "mae_station_equal": float(m_stats["mae_station_equal"]),
            "mean_abs_station_bias": float(m_stats["mean_abs_station_bias"]),
            "max_abs_station_bias": float(m_stats["max_abs_station_bias"]),
            "hist_cov_pct": hist_cov,
            "median_n_eff": med_neff,
        }
        if col != tp07_col:
            cis_vs_tp07[f"tp07_vs_{spec['method_id']}"] = {
                "intersection_id": intersection_id,
                "baseline": spec["method_id"],
                "candidate": "t5_tp07_pred" if tp07_col == "tp07_pred" else tp07_col,
                "mae_base": mae_c,
                "mae_cand": tp07_mae,
                "gain": gain_tp07,
                "gain_pct": gain_pct,
                "ci_lo": None if not np.isfinite(ci_lo) else float(ci_lo),
                "ci_hi": None if not np.isfinite(ci_hi) else float(ci_hi),
                "draws": int(b_draws),
                "weeks": int(info.n_weeks),
                "improved": st_imp,
                "worse": st_wor,
                "tied": st_tie,
                "stations": int(info.n_stations),
            }

    headline_block = {
        "intersection_id": intersection_id,
        "eval_regime": eval_regime,
        "n_rows": int(info.n_rows),
        "n_stations": int(info.n_stations),
        "n_cells": int(info.n_cells),
        "n_weeks": int(info.n_weeks),
        "slot_set_sha256": info.slot_set_sha256,
        "methods": headline_methods,
    }
    return rows_out, headline_block, cis_vs_tp07


def _build_attribution_for_cohort(
    sub_df: pd.DataFrame,
    *,
    cohort: str,
    intersection_id: str,
    is_cold_start: bool,
    anchors: Sequence[str],
    bridges: Sequence[tuple[str, str, str]],  # (bridge_label, col_name, method_id)
    tp07_col: str,
    tp07_method_id: str,
    col_prefix: str = "",
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 4-step telescoping gain attribution rows and assert exact closure `< 1e-12`."""
    all_cols: list[str] = [tp07_col]
    for m in anchors:
        low = m.lower()
        all_cols.extend([f"fc_{m}", f"{col_prefix}t2_adapt_{low}", f"{col_prefix}t3a_ewma21d_resid_{low}"])
    for _, bcol, _ in bridges:
        all_cols.append(bcol)
    all_cols = list(dict.fromkeys(all_cols))

    info = assert_common_intersection(
        sub_df,
        all_cols,
        intersection_id=intersection_id,
        obs_col="observation_value",
        station_col="station_id",
        init_col="forecast_init_time",
        valid_col="forecast_valid_time",
        lead_col="forecast_lead_hours",
    )
    panel = cell_weighted_metrics(
        sub_df,
        all_cols,
        obs_col="observation_value",
        station_col="station_id",
        lead_col="forecast_lead_hours",
        init_col="forecast_init_time",
        valid_col="forecast_valid_time",
        verify_unique_slots=False,
    )

    # Batch paired bootstraps by `from_col` for clean speed
    pairs_by_from: dict[str, list[str]] = {}
    for m in anchors:
        low = m.lower()
        c_t0 = f"fc_{m}"
        c_t2 = f"{col_prefix}t2_adapt_{low}"
        c_t3a = f"{col_prefix}t3a_ewma21d_resid_{low}"
        pairs_by_from.setdefault(c_t0, []).extend([c_t2, tp07_col])
        pairs_by_from.setdefault(c_t2, []).append(c_t3a)
        for _, bcol, _ in bridges:
            pairs_by_from.setdefault(c_t3a, []).append(bcol)
            pairs_by_from.setdefault(bcol, []).append(tp07_col)

    boot_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for fcol, to_list in pairs_by_from.items():
        uniq_to = [c for c in dict.fromkeys(to_list) if c != fcol]
        if not uniq_to:
            continue
        res = paired_bootstrap_ci(
            sub_df, fcol, uniq_to, obs_col="observation_value", draws=draws, seed=seed, weighting="cell"
        )
        for tcol, val in res.items():
            boot_cache[(fcol, tcol)] = val

    def _get_boot(fcol: str, tcol: str) -> tuple[float, float, int]:
        if fcol == tcol:
            return 0.0, 0.0, 0
        b = boot_cache[(fcol, tcol)]
        if b["ci_defined"]:
            return float(b["ci_lo"]), float(b["ci_hi"]), int(b["draws"])
        return np.nan, np.nan, 0

    rows_out: list[dict[str, Any]] = []
    max_closure_err = 0.0

    for m in anchors:
        low = m.lower()
        c_t0 = f"fc_{m}"
        c_t2 = f"{col_prefix}t2_adapt_{low}"
        c_t3a = f"{col_prefix}t3a_ewma21d_resid_{low}"

        id_t0 = f"raw_{low}"
        id_t2 = f"t2_adapt_{low}"
        id_t3a = f"t3a_ewma21d_resid_{low}"

        mae_t0 = float(panel["models"][c_t0]["mae"])
        mae_t2 = float(panel["models"][c_t2]["mae"])
        mae_t3a = float(panel["models"][c_t3a]["mae"])
        mae_tp07 = float(panel["models"][tp07_col]["mae"])
        total_gain = mae_t0 - mae_tp07

        if is_cold_start:
            # Verify exact zero-history Step-2 degeneracy
            if mae_t2 != mae_t3a:
                raise AssertionError(
                    f"Cold-start Step-2 degeneracy violated on {cohort}/{m}: mae_t2={mae_t2} != mae_t3a={mae_t3a}"
                )

        for bridge_label, bcol, b_mid in bridges:
            mae_b = float(panel["models"][bcol]["mae"])
            steps = [
                (1, "step1_lapse_prior", id_t0, id_t2, c_t0, c_t2, mae_t0, mae_t2),
                (2, "step2_rolling_21d", id_t2, id_t3a, c_t2, c_t3a, mae_t2, mae_t3a),
                (3, "step3_multimodel_fusion", id_t3a, b_mid, c_t3a, bcol, mae_t3a, mae_b),
                (4, "step4_lgbm_ml_residual", b_mid, tp07_method_id, bcol, tp07_col, mae_b, mae_tp07),
                (0, "total_raw_to_tp07", id_t0, tp07_method_id, c_t0, tp07_col, mae_t0, mae_tp07),
            ]
            step_sum = sum(mf - mt for idx, _, _, _, _, _, mf, mt in steps if idx in (1, 2, 3, 4))
            closure_err = abs(step_sum - total_gain)
            if closure_err >= 1e-12:
                raise AssertionError(
                    f"Attribution telescoping closure failed on {cohort}/{m}/{bridge_label}: err={closure_err}"
                )
            max_closure_err = max(max_closure_err, closure_err)

            for s_idx, s_name, f_mid, t_mid, f_col, t_col, mf, mt in steps:
                g_c = float(mf - mt)
                if s_idx == 2 and is_cold_start:
                    g_c = 0.0
                    lo, hi, b_dr = 0.0, 0.0, (int(draws) if info.n_weeks >= 2 else 0)
                else:
                    lo, hi, b_dr = _get_boot(f_col, t_col)
                g_pct = float(100.0 * g_c / mf) if mf > 0.0 else 0.0
                share = float(100.0 * g_c / total_gain) if abs(total_gain) > 1e-12 else np.nan
                rows_out.append(
                    {
                        "cohort": cohort,
                        "intersection_id": intersection_id,
                        "anchor_model": m,
                        "fusion_bridge": bridge_label,
                        "step_index": np.int8(s_idx),
                        "step_name": s_name,
                        "from_method": f_mid,
                        "to_method": t_mid,
                        "n_rows": int(info.n_rows),
                        "n_stations": int(info.n_stations),
                        "n_weeks": int(info.n_weeks),
                        "mae_from": mf,
                        "mae_to": mt,
                        "gain_c": g_c,
                        "gain_pct_of_from": g_pct,
                        "share_of_total_gain_pct": share,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "bootstrap_draws": int(b_dr),
                    }
                )

    # Summary record anchored on primary model (AIFS if available, else IFS)
    prim_anchor = "AIFS" if "AIFS" in anchors else anchors[0]
    plow = prim_anchor.lower()
    raw_m = float(panel["models"][f"fc_{prim_anchor}"]["mae"])
    t2_m = float(panel["models"][f"{col_prefix}t2_adapt_{plow}"]["mae"])
    t3a_m = float(panel["models"][f"{col_prefix}t3a_ewma21d_resid_{plow}"]["mae"])
    b_map = {lbl: float(panel["models"][bcol]["mae"]) for lbl, bcol, _ in bridges}
    t4a_m = b_map.get("T4a_EqW", np.nan)
    t4b_m = b_map.get("T4b_PriorW_Big3", np.nan)
    t4c_m = b_map.get("T4c_PriorW_All", np.nan)
    tp07_m = float(panel["models"][tp07_col]["mae"])

    summary_entry = {
        "intersection_id": intersection_id,
        "anchor_model": prim_anchor,
        "n_rows": int(info.n_rows),
        "raw_mae": raw_m,
        "t2_adapt_lapse_mae": t2_m,
        "t3a_ewma21d_mae": t3a_m,
        "t4a_eqw_big3_mae": t4a_m,
        "t4b_priorw_big3_mae": t4b_m,
        "t4c_priorw_all_mae": t4c_m,
        "t5_tp07_mae": tp07_m,
        "gain_step1_lapse_prior": float(raw_m - t2_m),
        "gain_step2_rolling_21d": 0.0 if is_cold_start else float(t2_m - t3a_m),
        "gain_step3_multimodel_fusion_big3_priorw": float(t3a_m - t4b_m),
        "gain_step4_lgbm_ml_vs_big3_priorw": float(t4b_m - tp07_m),
        "gain_step4_lgbm_ml_vs_all_priorw": float(t4c_m - tp07_m),
        "total_gain_raw_to_tp07": float(raw_m - tp07_m),
        "additive_closure_max_err": float(max_closure_err),
    }
    return rows_out, summary_entry


def _build_per_station_rows(
    sub_df: pd.DataFrame,
    *,
    cohort: str,
    intersection_id: str,
    station_meta: Mapping[str, Mapping[str, Any]],
    is_lto: bool = False,
) -> list[dict[str, Any]]:
    """Build per-station cell-equal MAE/Bias/RMSE/win rows matching `scoring.py:133-137`."""
    pfx = "lto_" if is_lto else ""
    t2_aifs = f"{pfx}t2_adapt_aifs"
    t2_ifs = f"{pfx}t2_adapt_ifs"
    t2_gfs = f"{pfx}t2_adapt_gfs"
    t3a_aifs = f"{pfx}t3a_ewma21d_resid_aifs"
    t3a_ifs = f"{pfx}t3a_ewma21d_resid_ifs"
    t3a_gfs = f"{pfx}t3a_ewma21d_resid_gfs"
    t4a_col = "lto_t4a_eqw" if is_lto else "t4a_eqw_big3"
    t4b_col = "lto_t4b_priorw" if is_lto else "t4b_priorw_big3"
    t4c_col = "lto_t4c_priorw_all" if is_lto else "t4c_priorw_all_t3a"
    tp07_col = "lto_tp07_pred" if is_lto else "tp07_pred"
    fcal_col = "lto_fixed_cal_zero_hist" if is_lto else "fixed_cal"
    step_col = "lto_adapt_lapse_step" if is_lto else "adapt_lapse_step"

    score_cols = [
        "fc_AIFS",
        "fc_IFS",
        "fc_GFS",
        t2_aifs,
        t2_ifs,
        t2_gfs,
        t3a_aifs,
        t3a_ifs,
        t3a_gfs,
        t4a_col,
        t4b_col,
        t4c_col,
        tp07_col,
        fcal_col,
        step_col,
        "V04",
    ]
    assert_common_intersection(
        sub_df,
        score_cols,
        intersection_id=f"{intersection_id}:per_station",
        obs_col="observation_value",
    )

    rows_out: list[dict[str, Any]] = []
    for stn, grp in sub_df.groupby("station_id", sort=True):
        sid = str(stn)
        sc = cell_weighted_metrics(
            grp,
            score_cols,
            obs_col="observation_value",
            verify_unique_slots=False,
        )
        m = sc["models"]
        meta = station_meta.get(sid, {})
        elev = meta.get("elev_m")
        if elev is None or not np.isfinite(elev):
            elev = float(np.nanmedian(grp["station_elev_m"].to_numpy(dtype=np.float64)))

        tp_mae = float(m[tp07_col]["mae"])
        tp_bias = float(m[tp07_col]["bias"])
        t3a_a_mae = float(m[t3a_aifs]["mae"])
        t3a_i_mae = float(m[t3a_ifs]["mae"])
        t3a_g_mae = float(m[t3a_gfs]["mae"])
        t4b_mae = float(m[t4b_col]["mae"])

        g_a = t3a_a_mae - tp_mae
        g_i = t3a_i_mae - tp_mae
        g_g = t3a_g_mae - tp_mae
        g_b = t4b_mae - tp_mae

        rows_out.append(
            {
                "cohort": cohort,
                "intersection_id": intersection_id,
                "station_id": sid,
                "station_name": str(meta.get("name", sid)),
                "region": str(meta.get("region", "")),
                "elev_m": float(elev),
                "median_dz_aifs_m": float(np.nanmedian(grp["dz_AIFS"].to_numpy(dtype=np.float64))),
                "median_dz_ifs_m": float(np.nanmedian(grp["dz_IFS"].to_numpy(dtype=np.float64))),
                "median_dz_gfs_m": float(np.nanmedian(grp["dz_GFS"].to_numpy(dtype=np.float64))),
                "n_rows": int(sc["n"]),
                "n_cells": int(sc["cells"]),
                "n_dates": int(sc["dates"]),
                "raw_aifs_mae": float(m["fc_AIFS"]["mae"]),
                "raw_aifs_bias": float(m["fc_AIFS"]["bias"]),
                "raw_ifs_mae": float(m["fc_IFS"]["mae"]),
                "raw_gfs_mae": float(m["fc_GFS"]["mae"]),
                "t2_aifs_mae": float(m[t2_aifs]["mae"]),
                "t2_aifs_bias": float(m[t2_aifs]["bias"]),
                "t2_ifs_mae": float(m[t2_ifs]["mae"]),
                "t2_gfs_mae": float(m[t2_gfs]["mae"]),
                "t3a_aifs_mae": t3a_a_mae,
                "t3a_aifs_bias": float(m[t3a_aifs]["bias"]),
                "t3a_ifs_mae": t3a_i_mae,
                "t3a_ifs_bias": float(m[t3a_ifs]["bias"]),
                "t3a_gfs_mae": t3a_g_mae,
                "t3a_gfs_bias": float(m[t3a_gfs]["bias"]),
                "t4a_eqw_big3_mae": float(m[t4a_col]["mae"]),
                "t4b_priorw_big3_mae": t4b_mae,
                "t4c_priorw_all_mae": float(m[t4c_col]["mae"]),
                "tp07_mae": tp_mae,
                "tp07_bias": tp_bias,
                "tp07_abs_bias": abs(tp_bias),
                "tp07_rmse": float(m[tp07_col]["rmse"]),
                "fixed_cal_mae": float(m[fcal_col]["mae"]),
                "adapt_lapse_step_mae": float(m[step_col]["mae"]),
                "v04_mae": float(m["V04"]["mae"]),
                "gain_tp07_vs_t3a_aifs": g_a,
                "gain_tp07_vs_t3a_ifs": g_i,
                "gain_tp07_vs_t3a_gfs": g_g,
                "gain_tp07_vs_t4b_priorw_big3": g_b,
                "tp07_beats_t3a_aifs": bool(g_a > WIN_RATE_TOL),
                "tp07_beats_t3a_ifs": bool(g_i > WIN_RATE_TOL),
                "tp07_beats_t3a_gfs": bool(g_g > WIN_RATE_TOL),
                "tp07_beats_t4b_priorw_big3": bool(g_b > WIN_RATE_TOL),
            }
        )
    return rows_out


def _build_lead_monthly_rows(
    sub_df: pd.DataFrame,
    *,
    cohort: str,
    intersection_id: str,
    breakdown_type: str,
    tp07_col: str,
    method_specs: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Score per-lead (`24/48/72`) or monthly (`YYYY-MM`) buckets across core headline methods."""
    if breakdown_type == "lead":
        keys = sub_df["forecast_lead_hours"].astype(int).astype(str)
    elif breakdown_type == "month":
        vts = to_utc_ns(sub_df["forecast_valid_time"]).dt.tz_localize(None)
        keys = vts.dt.to_period("M").astype(str)
    else:
        raise ValueError(f"Unsupported breakdown_type={breakdown_type!r}")

    all_cols = list(dict.fromkeys([tp07_col, *[s["col"] for s in method_specs]]))
    rows_out: list[dict[str, Any]] = []
    for bucket, idx in keys.groupby(keys, sort=True).indices.items():
        grp = sub_df.iloc[idx]
        if len(grp) == 0:
            continue
        sc = cell_weighted_metrics(
            grp,
            all_cols,
            obs_col="observation_value",
            verify_unique_slots=True,
        )
        tp07_mae = float(sc["models"][tp07_col]["mae"])
        is_focus = bool(breakdown_type == "month" and str(bucket) in SEASONAL_LAG_FOCUS_MONTHS)
        for spec in method_specs:
            ms = sc["models"][spec["col"]]
            mae_c = float(ms["mae"])
            rows_out.append(
                {
                    "cohort": cohort,
                    "intersection_id": intersection_id,
                    "breakdown_type": breakdown_type,
                    "bucket": str(bucket),
                    "is_seasonal_lag_focus": is_focus,
                    "tier": spec["tier"],
                    "method_id": spec["method_id"],
                    "base_model": spec["base_model"],
                    "n_rows": int(sc["n"]),
                    "n_stations": int(sc["stations"]),
                    "n_cells": int(sc["cells"]),
                    "n_weeks": int(sc["weeks"]),
                    "mae_cell": mae_c,
                    "bias_cell": float(ms["bias"]),
                    "rmse_cell": float(ms["rmse"]),
                    "mae_row": float(ms["mae_row"]),
                    "bias_row": float(ms["bias_row"]),
                    "gain_tp07_minus_method": 0.0 if spec["col"] == tp07_col else float(mae_c - tp07_mae),
                }
            )
    return rows_out


def _build_caveats_and_negative_results(
    h2h_df: pd.DataFrame,
    aws_df: pd.DataFrame,
) -> list[str]:
    """Honestly enumerate EVERY primary cohort/AWS stratum where TP-0.7 trails or statistically ties a Fair/Bridge baseline."""
    caveats: list[str] = []

    # 1. Operational / Holdout / LTO primary fair single-model, raw, legacy & bridge comparisons
    fair_tiers = {"T0", "T1", "T2", "T3a", "T3b", "T3c_shrunk", "T3c_unshrunk", "T4a", "T4b", "T4c", "T5_legacy"}
    sub = h2h_df[h2h_df["tier"].isin(fair_tiers)].copy()
    for r in sub.itertuples(index=False):
        g = float(r.gain_tp07_minus_method)
        lo = float(r.ci_lo_tp07_vs_method) if pd.notna(r.ci_lo_tp07_vs_method) else np.nan
        hi = float(r.ci_hi_tp07_vs_method) if pd.notna(r.ci_hi_tp07_vs_method) else np.nan
        is_primary_int = str(r.intersection_id).endswith(("__big3", "__ifs_gfs")) or (
            str(r.cohort) == "winter_holdout" and str(r.intersection_id) == "winter_holdout__big3_plus_aens"
        )
        if not is_primary_int:
            continue
        if g < 0.0:
            ci_str = f"[{lo:+.4f}, {hi:+.4f}]" if np.isfinite(lo) and np.isfinite(hi) else "[CI undefined]"
            caveats.append(
                f"NEGATIVE_RESULT [{r.cohort} / {r.intersection_id}]: TP-0.7 TRAILS {r.tier} {r.method_id} "
                f"by {g:+.4f}°C (MAE(method)={r.mae_cell:.4f}°C, 95% CI {ci_str}, "
                f"stns {r.tp07_stns_improved}W/{r.tp07_stns_worse}L/{r.tp07_stns_tied}T)."
            )
        elif str(r.tier) != "T0" and np.isfinite(lo) and np.isfinite(hi) and lo <= 0.0 <= hi and bool(r.is_primary_comparison):
            caveats.append(
                f"STATISTICAL_TIE [{r.cohort} / {r.intersection_id}]: TP-0.7 vs {r.tier} {r.method_id} "
                f"gain={g:+.4f}°C has 95% CI spanning zero ([{lo:+.4f}, {hi:+.4f}], "
                f"stns {r.tp07_stns_improved}W/{r.tp07_stns_worse}L/{r.tp07_stns_tied}T)."
            )

    # 2. 30 Research AWS key strata (slots: all_avail & ifs_gfs, excluding 1-station AIFS)
    aws_key = aws_df[
        (aws_df["level"] == "slots")
        & (aws_df["subset_key"].isin(["all_avail", "ifs_gfs"]))
        & (aws_df["tier"].isin(["T0", "T1", "T2_wx", "T4a", "T4b", "T4c"]))
        & (aws_df["stratum"].isin(["aws_all", "aws_all_ge4500", "aws_all_ge5000", "aws_g1", "aws_g1_djf", "aws_g1_djf_ridge", "aws_g1_djf_valley"]))
    ]
    for r in aws_key.itertuples(index=False):
        g = float(r.gain_tp07_minus_method_row)
        lo = float(r.ci_lo_tp07_minus_method_row) if pd.notna(r.ci_lo_tp07_minus_method_row) else np.nan
        hi = float(r.ci_hi_tp07_minus_method_row) if pd.notna(r.ci_hi_tp07_minus_method_row) else np.nan
        if g < 0.0:
            ci_str = f"[{lo:+.4f}, {hi:+.4f}]" if np.isfinite(lo) and np.isfinite(hi) else "[CI undefined]"
            caveats.append(
                f"AWS_NEGATIVE_RESULT [slots/{r.stratum}/{r.subset_key}]: TP-0.7 TRAILS {r.tier} {r.method_id} "
                f"by {g:+.4f}°C row-MAE (method={r.mae_row:.4f}°C, 95% CI {ci_str}, n={r.n_rows}, stns={r.n_stations})."
            )
        elif np.isfinite(lo) and np.isfinite(hi) and lo <= 0.0 <= hi and str(r.tier) in {"T2_wx", "T4a", "T4b", "T4c"}:
            caveats.append(
                f"AWS_STATISTICAL_TIE [slots/{r.stratum}/{r.subset_key}]: TP-0.7 vs {r.tier} {r.method_id} "
                f"row-MAE gain={g:+.4f}°C has 95% CI spanning zero ([{lo:+.4f}, {hi:+.4f}])."
            )

    # 3. Structural / Methodological Caveats (always included)
    caveats.extend(
        [
            "STRUCTURAL_CAVEAT [AIFS train_fit=0]: ECMWF AIFS archive begins 2025-02-27 (0 rows in train_fit <= 2024-06-25), "
            "so AIFS uses TP-0.7's model-agnostic AdaptiveLapsePrior; IFS/GFS own-fit sensitivity priors are reported separately.",
            "STRUCTURAL_CAVEAT [lto_val_tibet_djf AIFS n=10]: Within lto_val_tibet_djf (533 rows, 14 weeks), AIFS covers only "
            "10 rows on 2025-02-28 (1 ISO week, bootstrap CI undefined). Primary LTO-val evaluation uses IFS ∩ GFS (533 rows, 14 weeks); "
            "the 10-row Big-3 slice is segregated as a flagged diagnostic.",
            "STRUCTURAL_CAVEAT [Research AWS AIFS n_stations=1]: All 751 AIFS Research AWS slots come from a single station "
            "(RES_KQG_AWS, 5,600m, ridge dz=-508.65m; 48 G1 slots, 1 G1-DJF slot). Every AIFS AWS row is segregated with single_station_warning=True.",
            "STRUCTURAL_CAVEAT [RES_PYR_KALAPATTHAR cross-model dz sign flip]: RES_PYR_KALAPATTHAR (5,600m) is the sole AWS station "
            "whose dz changes sign across models (IFS/ENS -42.2m ridge vs GFS +47.0m valley). Per-model AdaptiveLapsePrior conditions "
            "on each model's own dz_m, matching TP-0.7's internal prior calculation.",
            "STRUCTURAL_CAVEAT [T3d lag=0 asymmetry]: T3d (lag_days=0, valid_time <= init_time) is reported purely as a real-time "
            "operational lag diagnostic; primary head-to-head fairness against TP-0.7 uses identical lag_days=14 (T3a/T3b/T3c).",
            "STRUCTURAL_CAVEAT [5-day stride vs daily density]: Operational v1.1 uses a 5-day forecast archive stride over much of "
            "test_core (giving median EWMA n_eff ~17.65 vs ~18.19 in winter and 56 zero-history rows in 21d boxcar during 2026-08-27..09-08); "
            "true daily operational rolling density is evaluated in Milestone M5 (Path C-Lite v2).",
        ]
    )
    return caveats


# ---------------------------------------------------------------------------
# Main End-to-End Orchestrator
# ---------------------------------------------------------------------------
def run_fair_baseline_pipeline(
    *,
    out_dir: Path = FAIR_BASELINE_DIR,
    data_root: Path = DEFAULT_DATA_ROOT,
    frozen_model_dir: Path = FROZEN_MODEL_DIR,
    frozen_prior_path: Path = FROZEN_PRIOR_PATH,
    locked_predictions_path: Path = LEGACY_LOCKED_PREDICTIONS_PATH,
    locked_lto_path: Path = LEGACY_LOCKED_LTO_PATH,
    locked_aws_slots_path: Path = LEGACY_LOCKED_AWS_SLOTS_PATH,
    locked_aws_pairs_path: Path = LEGACY_LOCKED_AWS_PAIRS_PATH,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    include_v10_full_hash: bool = False,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> dict[str, Any]:
    """Execute the full Milestone M1 Fair Single-Model Baselines evaluation and write all 8 deliverables."""
    t_start = time.perf_counter()
    cpu_env = enforce_pure_cpu(max_threads=max_threads)
    safe_out = assert_safe_output_path(out_dir, allow_tmp=True, allow_docs=False)
    safe_out.mkdir(parents=True, exist_ok=True)

    # 1. Pre-run 11-group read-only red-line snapshot
    pre_snap = snapshot_readonly_hashes(include_v10_full_hash=include_v10_full_hash)
    if not pre_snap["all_passed"]:
        bad = [k for k, v in pre_snap["groups"].items() if not v["passed"]]
        raise AssertionError(f"Pre-run read-only guard FAILED on groups: {bad}")

    # 2. Load FULL unfiltered 108,858-row operational Gate-1 panel + frozen prior
    wide = load_operational_gate1_wide(data_root=data_root, max_threads=max_threads)
    prior_frozen = load_frozen_adaptive_lapse_prior(frozen_prior_path, verify_sha256=True)

    # Verify exact operational cohort denominators
    op_masks = operational_cohort_masks(wide)
    for cname, exp in EXPECTED_OP_COHORT_COUNTS.items():
        m = op_masks[cname]
        n_r = int(np.sum(m))
        n_s = int(wide.loc[m, "station_id"].astype(str).nunique())
        n_c = int(
            pd.MultiIndex.from_arrays(
                [wide.loc[m, "station_id"].astype(str).to_numpy(), wide.loc[m, "forecast_lead_hours"].to_numpy()]
            ).nunique()
        )
        if n_r != exp["rows"] or n_s != exp["stations"] or n_c != exp["cells"]:
            raise AssertionError(
                f"Operational cohort {cname!r} denominator mismatch: got ({n_r},{n_s},{n_c}) vs expected {exp}"
            )
    if int(np.sum(op_masks["test_core_27yr"])) + int(np.sum(op_masks["test_core_26short"])) != int(np.sum(op_masks["test_core"])):
        raise AssertionError("Additive split invariant failed: test_core_27yr + test_core_26short != test_core")

    # 3. Compute Tiers T0–T4 on FULL unfiltered 108,858-row panel (operational + holdout)
    t01 = compute_tier_t0_t1(wide)
    y_prior_adapt, adj_mat, gamma_mat = apply_adaptive_lapse_tier_t2(wide, prior_frozen, use_weather_aux=True)

    # Sensitivity train_fit own-fit priors (IFS, GFS)
    sens_priors_op = fit_single_model_sensitivity_priors(wide, models=("IFS", "GFS"), lto=False, use_weather_aux=True)
    sens_adj_op = {
        code: apply_single_model_sensitivity_prior(wide, pr, code, use_weather_aux=True)
        for code, pr in sens_priors_op.items()
    }

    t3_op = compute_rolling_bias_tiers_t3(
        wide,
        t01["fc_mat"],
        adj_mat,
        excluded_stations=None,
        include_sensitivities=True,
        sens_adj_cols=sens_adj_op,
    )
    t4_op = compute_multimodel_bridge_tier_t4(
        t01["fc_mat"],
        adj_mat,
        y_prior_adapt,
        t3_op["t3a_mat"],
        t3_op["t3b_mat"],
        t3_op["ewma_resid"],
        t3_op["ewma_raw"],
        wide,
        excluded_stations=None,
    )

    # 4. Compute Strict LTO Non-Tibet Tiers (non-Tibet AdaptiveLapsePrior + excluded_stations=TIBET_14_IDS)
    prior_lto, lto_fit_meta = fit_lto_adaptive_lapse_prior(wide, use_weather_aux=True)
    y_prior_lto, adj_mat_lto, _ = apply_adaptive_lapse_tier_t2(wide, prior_lto, use_weather_aux=True)
    sens_priors_lto = fit_single_model_sensitivity_priors(wide, models=("IFS", "GFS"), lto=True, use_weather_aux=True)
    sens_adj_lto = {
        code: apply_single_model_sensitivity_prior(wide, pr, code, use_weather_aux=True)
        for code, pr in sens_priors_lto.items()
    }
    t3_lto = compute_rolling_bias_tiers_t3(
        wide,
        t01["fc_mat"],
        adj_mat_lto,
        excluded_stations=TIBET_14_IDS,
        include_sensitivities=False,
        sens_adj_cols=sens_adj_lto,
    )
    t4_lto = compute_multimodel_bridge_tier_t4(
        t01["fc_mat"],
        adj_mat_lto,
        y_prior_lto,
        t3_lto["t3a_mat"],
        t3_lto["t3b_mat"],
        t3_lto["ewma_resid"],
        t3_lto["ewma_raw"],
        wide,
        excluded_stations=TIBET_14_IDS,
    )

    # Verify strict cold-start identities on holdout_core & LTO Tibet rows
    for mask_name, m_arr, t3_dict, adj_ref in (
        ("holdout_core", op_masks["holdout_core"], t3_op, adj_mat),
        ("lto_test_tibet_all", op_masks["lto_test_tibet_all"], t3_lto, adj_mat_lto),
        ("lto_val_tibet_djf", op_masks["lto_val_tibet_djf"], t3_lto, adj_mat_lto),
    ):
        for code in BIG3_MODELS:
            j = TP06_MODEL_ORDER.index(code)
            fin = m_arr & np.isfinite(adj_ref[:, j])
            if not np.any(fin):
                continue
            for key in ("t3a_mat", "t3b_mat", "t3c_shrunk_mat", "t3c_unshrunk_mat", "t3d_lag0_mat"):
                d = float(np.max(np.abs(t3_dict[key][fin, j] - adj_ref[fin, j])))
                if d != 0.0:
                    raise AssertionError(f"Cold-start degeneracy broken on {mask_name}/{code}/{key}: {d}")

    # 5. Live pure-CPU Frozen TP-0.7 inference & bit-for-bit parity (`max_abs_diff == 0.0` on 46,484 rows)
    tp07_full, op_parity, tp07_model = run_frozen_tp07_with_parity(
        wide,
        t1_adapt_step_all_avail=t01["t1_adapt_step_all_avail"],
        frozen_model_dir=frozen_model_dir,
        locked_predictions_path=locked_predictions_path,
        locked_lto_path=locked_lto_path,
        max_threads=max_threads,
    )

    # 6. Assemble unified evaluation panel over exact union (10,659 rows)
    union_mask = op_masks["test_core"] | op_masks["holdout_core"] | op_masks["lto_val_tibet_djf"]
    if int(np.sum(union_mask)) != 10_659:
        raise AssertionError(f"Expected 10,659 union eval rows, got {int(np.sum(union_mask))}")

    idx_u = np.flatnonzero(union_mask)
    stn_u = wide["station_id"].astype(str).to_numpy()[idx_u]
    lto_row_mask = (
        op_masks["lto_val_tibet_djf"] | op_masks["lto_test_tibet_all"] | op_masks["lto_test_tibet_win"]
    )[idx_u]
    if int(np.sum(lto_row_mask)) != 1_832:
        raise AssertionError(f"Expected 1,832 is_lto_eval rows in eval_df, got {int(np.sum(lto_row_mask))}")

    def _mask_lto(arr_full: np.ndarray) -> np.ndarray:
        vals = arr_full[idx_u]
        return np.where(lto_row_mask, vals, np.nan)

    eval_cols: dict[str, Any] = {
        "station_id": stn_u,
        "forecast_init_time": to_utc_ns(wide["forecast_init_time"]).to_numpy()[idx_u],
        "forecast_valid_time": to_utc_ns(wide["forecast_valid_time"]).to_numpy()[idx_u],
        "forecast_lead_hours": pd.to_numeric(wide["forecast_lead_hours"]).to_numpy(dtype=np.int16)[idx_u],
        "split": wide["split"].astype(str).to_numpy()[idx_u],
        "n_models_avail": pd.to_numeric(wide["n_models_avail"]).to_numpy(dtype=np.int16)[idx_u],
        "station_elev_m": pd.to_numeric(wide["station_elev_m"]).to_numpy(dtype=np.float64)[idx_u],
        "is_tp_core": wide["is_tp_core"].astype(bool).to_numpy()[idx_u],
        "is_core_27yr": np.isin(stn_u, CORE_27_YR_IDS),
        "is_core_26short": np.isin(stn_u, CORE_26_SHORT_IDS),
        "is_holdout_9": np.isin(stn_u, HOLDOUT_9_IDS),
        "is_tibet": np.isin(stn_u, TIBET_14_IDS),
        "is_lto_eval": lto_row_mask,
        "observation_value": pd.to_numeric(wide["observation_value"]).to_numpy(dtype=np.float64)[idx_u],
    }

    # Target models (Big-3 + 5 sparse secondaries)
    tracked_models = (*BIG3_MODELS, *SPARSE_SECONDARY_MODELS)
    for code in tracked_models:
        j = TP06_MODEL_ORDER.index(code)
        eval_cols[f"fc_{code}"] = t01["fc_mat"][idx_u, j]
    for code in tracked_models:
        j = TP06_MODEL_ORDER.index(code)
        eval_cols[f"dz_{code}"] = t01["dz_mat"][idx_u, j].astype(np.float32)

    # Big-3 T1, T2, T3a, T3b, T3c, T3d + sensitivities
    for code in BIG3_MODELS:
        j = TP06_MODEL_ORDER.index(code)
        low = code.lower()
        eval_cols[f"t1_fix5_{low}"] = t01["t1_fix5_mat"][idx_u, j]
        eval_cols[f"t1_adapt_step_{low}"] = t01["t1_adapt_step_mat"][idx_u, j]
        eval_cols[f"t2_adapt_{low}"] = adj_mat[idx_u, j]
        eval_cols[f"t2_gamma_{low}"] = gamma_mat[idx_u, j]
        eval_cols[f"t3a_ewma21d_resid_{low}"] = t3_op["t3a_mat"][idx_u, j]
        eval_cols[f"t3a_neff_{low}"] = t3_op["ewma_resid"]["n_eff"][idx_u, j]
        eval_cols[f"t3a_k2_{low}"] = t3_op["t3a_k2_mat"][idx_u, j]
        eval_cols[f"t3a_win21_{low}"] = t3_op["t3a_win21"][code][idx_u]
        eval_cols[f"t3a_win21_neff_{low}"] = t3_op["t3a_win21_neff"][code][idx_u]
        eval_cols[f"t3b_ewma21d_blend_{low}"] = t3_op["t3b_mat"][idx_u, j]
        eval_cols[f"t3b_neff_{low}"] = t3_op["ewma_raw"]["n_eff"][idx_u, j]
        eval_cols[f"t3c_boxcar21d_shrunk_{low}"] = t3_op["t3c_shrunk_mat"][idx_u, j]
        eval_cols[f"t3c_boxcar21d_unshrunk_{low}"] = t3_op["t3c_unshrunk_mat"][idx_u, j]
        eval_cols[f"t3c_ndays_{low}"] = t3_op["box21"]["n_days"][idx_u, j]
        eval_cols[f"t3d_ewma21d_lag0_{low}"] = t3_op["t3d_lag0_mat"][idx_u, j]
        eval_cols[f"t3d_neff_{low}"] = t3_op["ewma_lag0"]["n_eff"][idx_u, j]

    for code in ("IFS", "GFS"):
        low = code.lower()
        eval_cols[f"t2_sens_ownfit_{low}"] = sens_adj_op[code][idx_u]
        eval_cols[f"t3a_sens_ownfit_{low}"] = t3_op["t3a_sens_ownfit"][code][idx_u]
        eval_cols[f"t3a_sens_ownfit_neff_{low}"] = t3_op["t3a_sens_ownfit_neff"][code][idx_u]

    # Sparse secondary models T2 & T3a
    for code in SPARSE_SECONDARY_MODELS:
        j = TP06_MODEL_ORDER.index(code)
        low = code.lower()
        eval_cols[f"t2_adapt_{low}"] = adj_mat[idx_u, j]
        eval_cols[f"t3a_ewma21d_resid_{low}"] = t3_op["t3a_mat"][idx_u, j]
        eval_cols[f"t3a_neff_{low}"] = t3_op["ewma_resid"]["n_eff"][idx_u, j]

    # Zero-ML Multi-Model Fusion Bridge T4
    eval_cols["t4a_eqw_big3"] = t4_op["t4a_eqw_big3"][idx_u]
    eval_cols["t4a_comp"] = t4_op["t4a_comp"][idx_u]
    eval_cols["t4a_comp_neff"] = t4_op["t4a_comp_neff"][idx_u]
    eval_cols["t4b_priorw_big3"] = t4_op["t4b_priorw_big3"][idx_u]
    eval_cols["t4b_comp"] = t4_op["t4b_comp"][idx_u]
    eval_cols["t4b_comp_neff"] = t4_op["t4b_comp_neff"][idx_u]
    eval_cols["t4c_priorw_all_t3a"] = t4_op["t4c_priorw_all_t3a"][idx_u]
    eval_cols["t4c_priorw_all_comp"] = t4_op["t4c_priorw_all_comp"][idx_u]
    eval_cols["t4c_priorw_all_comp_neff"] = t4_op["t4c_priorw_all_comp_neff"][idx_u]
    eval_cols["t4c_priorw_all_cal"] = t4_op["t4c_priorw_all_cal"][idx_u]
    eval_cols["t4c_priorw_all_dyn"] = t4_op["t4c_priorw_all_dyn"][idx_u]
    eval_cols["t4_big3_neff"] = t4_op["t4_big3_neff"][idx_u]
    eval_cols["t4_all_neff"] = t4_op["t4_all_neff"][idx_u]
    eval_cols["t4_raw_neff"] = t4_op["t4_raw_neff"][idx_u]

    # T5 Frozen TP-0.7 & legacy anchors
    for col in ("tp07_pred", "tp07_cold", "tp07_prior", "tp07_neff", "fixed_cal", "adapt_lapse_step", "V04", "D100", "D111"):
        eval_cols[col] = tp07_full[col].to_numpy(dtype=np.float64)[idx_u]

    # Strict LTO Non-Tibet Cold-Start columns (finite strictly on the 1,832 is_lto_eval rows, NaN elsewhere)
    for code in BIG3_MODELS:
        j = TP06_MODEL_ORDER.index(code)
        low = code.lower()
        eval_cols[f"lto_t2_adapt_{low}"] = _mask_lto(adj_mat_lto[:, j])
        eval_cols[f"lto_t3a_ewma21d_resid_{low}"] = _mask_lto(t3_lto["t3a_mat"][:, j])
    for code in ("IFS", "GFS"):
        low = code.lower()
        eval_cols[f"lto_t2_sens_ownfit_{low}"] = _mask_lto(sens_adj_lto[code])
    eval_cols["lto_t4a_eqw"] = _mask_lto(t4_lto["t4a_eqw_big3"])
    eval_cols["lto_t4b_priorw"] = _mask_lto(t4_lto["t4b_priorw_big3"])
    eval_cols["lto_t4c_priorw_all"] = _mask_lto(t4_lto["t4c_priorw_all_t3a"])
    eval_cols["lto_t4a_eqw_ifs_gfs"] = _mask_lto(t4_lto["t4a_eqw_ifs_gfs"])
    eval_cols["lto_t4b_priorw_ifs_gfs"] = _mask_lto(t4_lto["t4b_priorw_ifs_gfs"])
    eval_cols["lto_tp07_pred"] = tp07_full["lto_tp07_pred"].to_numpy(dtype=np.float64)[idx_u]
    eval_cols["lto_fixed_cal_zero_hist"] = tp07_full["lto_fixed_cal_zero_hist"].to_numpy(dtype=np.float64)[idx_u]
    eval_cols["lto_adapt_lapse_step"] = tp07_full["lto_adapt_lapse_step"].to_numpy(dtype=np.float64)[idx_u]

    eval_df = pd.DataFrame(eval_cols)

    # Sort canonically & assert unique PK
    eval_df = eval_df.sort_values(
        ["station_id", "forecast_valid_time", "forecast_lead_hours", "forecast_init_time"],
        kind="mergesort",
    ).reset_index(drop=True)
    if eval_df.duplicated(subset=list(SLOT_KEY)).any():
        raise AssertionError("Duplicate SLOT_KEY in eval_df (10,659 rows)")

    # Verify eval_df reproduces all 10 evaluated cohort masks identically
    eval_masks = operational_cohort_masks(eval_df)
    eval_10_cohorts = (
        "test_core",
        "test_core_27yr",
        "test_core_26short",
        "winter_core",
        "winter_tibet_4",
        "holdout_core",
        "winter_holdout",
        "lto_test_tibet_win",
        "lto_test_tibet_all",
        "lto_val_tibet_djf",
    )
    for cname in eval_10_cohorts:
        if int(np.sum(eval_masks[cname])) != EXPECTED_OP_COHORT_COUNTS[cname]["rows"]:
            raise AssertionError(
                f"eval_df cohort {cname!r} row count mismatch: "
                f"{int(np.sum(eval_masks[cname]))} != {EXPECTED_OP_COHORT_COUNTS[cname]['rows']}"
            )

    # 7. Build Head-to-Head CSV, Headline Tables, Bootstrap CIs & Cohort Catalog
    def _op_big3_specs() -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for code in BIG3_MODELS:
            low = code.lower()
            specs.extend(
                [
                    {"tier": "T0", "method_id": f"raw_{low}", "col": f"fc_{code}", "base_model": code, "is_primary": True},
                    {"tier": "T1", "method_id": f"t1_fix5_{low}", "col": f"t1_fix5_{low}", "base_model": code, "is_primary": False},
                    {"tier": "T1", "method_id": f"t1_adapt_step_{low}", "col": f"t1_adapt_step_{low}", "base_model": code, "is_primary": False},
                    {"tier": "T2", "method_id": f"t2_adapt_{low}", "col": f"t2_adapt_{low}", "base_model": code, "is_primary": True},
                ]
            )
            if code in ("IFS", "GFS"):
                specs.extend(
                    [
                        {"tier": "T2_sens", "method_id": f"t2_sens_ownfit_{low}", "col": f"t2_sens_ownfit_{low}", "base_model": code, "is_primary": False, "notes": "train_fit_model_specific_prior"},
                        {"tier": "T3a", "method_id": f"t3a_sens_ownfit_{low}", "col": f"t3a_sens_ownfit_{low}", "base_model": code, "is_primary": False, "neff_col": f"t3a_sens_ownfit_neff_{low}", "notes": "train_fit_model_specific_prior"},
                    ]
                )
            specs.extend(
                [
                    {"tier": "T3a", "method_id": f"t3a_ewma21d_resid_{low}", "col": f"t3a_ewma21d_resid_{low}", "base_model": code, "is_primary": True, "neff_col": f"t3a_neff_{low}"},
                    {"tier": "T3a", "method_id": f"t3a_win21_{low}", "col": f"t3a_win21_{low}", "base_model": code, "is_primary": False, "neff_col": f"t3a_win21_neff_{low}", "notes": "ewma_max_window_21d"},
                    {"tier": "T3a", "method_id": f"t3a_k2_{low}", "col": f"t3a_k2_{low}", "base_model": code, "is_primary": False, "neff_col": f"t3a_neff_{low}", "notes": "ewma_alpha_k2"},
                    {"tier": "T3b", "method_id": f"t3b_ewma21d_blend_{low}", "col": f"t3b_ewma21d_blend_{low}", "base_model": code, "is_primary": False, "neff_col": f"t3b_neff_{low}"},
                    {"tier": "T3c_shrunk", "method_id": f"t3c_boxcar21d_shrunk_{low}", "col": f"t3c_boxcar21d_shrunk_{low}", "base_model": code, "is_primary": False, "neff_col": f"t3c_ndays_{low}"},
                    {"tier": "T3c_unshrunk", "method_id": f"t3c_boxcar21d_unshrunk_{low}", "col": f"t3c_boxcar21d_unshrunk_{low}", "base_model": code, "is_primary": False, "neff_col": f"t3c_ndays_{low}"},
                    {"tier": "T3d_diag", "method_id": f"t3d_ewma21d_lag0_{low}", "col": f"t3d_ewma21d_lag0_{low}", "base_model": code, "is_primary": False, "neff_col": f"t3d_neff_{low}", "notes": "real_time_lag0_asymmetric"},
                ]
            )
        specs.extend(
            [
                {"tier": "T4a", "method_id": "t4a_eqw_big3", "col": "t4a_eqw_big3", "base_model": "BIG3", "is_primary": True, "neff_col": "t4_big3_neff"},
                {"tier": "T4a", "method_id": "t4a_comp", "col": "t4a_comp", "base_model": "BIG3", "is_primary": False, "neff_col": "t4a_comp_neff"},
                {"tier": "T4b", "method_id": "t4b_priorw_big3", "col": "t4b_priorw_big3", "base_model": "BIG3", "is_primary": True, "neff_col": "t4_big3_neff"},
                {"tier": "T4b", "method_id": "t4b_comp", "col": "t4b_comp", "base_model": "BIG3", "is_primary": False, "neff_col": "t4b_comp_neff"},
                {"tier": "T4c", "method_id": "t4c_priorw_all_t3a", "col": "t4c_priorw_all_t3a", "base_model": "ALL_AVAIL", "is_primary": True, "neff_col": "t4_all_neff"},
                {"tier": "T4c", "method_id": "t4c_priorw_all_comp", "col": "t4c_priorw_all_comp", "base_model": "ALL_AVAIL", "is_primary": False, "neff_col": "t4c_priorw_all_comp_neff"},
                {"tier": "T4c", "method_id": "t4c_priorw_all_cal", "col": "t4c_priorw_all_cal", "base_model": "ALL_AVAIL", "is_primary": False, "neff_col": "t4_raw_neff"},
                {"tier": "T4c", "method_id": "t4c_priorw_all_dyn", "col": "t4c_priorw_all_dyn", "base_model": "ALL_AVAIL", "is_primary": False, "neff_col": "t4_raw_neff"},
                {"tier": "T5", "method_id": "t5_tp07_pred", "col": "tp07_pred", "base_model": "TP07", "is_primary": True, "neff_col": "tp07_neff"},
                {"tier": "T5", "method_id": "t5_tp07_cold", "col": "tp07_cold", "base_model": "TP07", "is_primary": False},
                {"tier": "T5", "method_id": "t5_tp07_prior", "col": "tp07_prior", "base_model": "TP07", "is_primary": False},
                {"tier": "T5_legacy", "method_id": "legacy_fixed_cal", "col": "fixed_cal", "base_model": "ALL_AVAIL", "is_primary": False},
                {"tier": "T5_legacy", "method_id": "legacy_adapt_lapse_step", "col": "adapt_lapse_step", "base_model": "ALL_AVAIL", "is_primary": False},
                {"tier": "T5_legacy", "method_id": "legacy_v04", "col": "V04", "base_model": "ALL_AVAIL", "is_primary": False},
                {"tier": "T5_legacy", "method_id": "legacy_d100", "col": "D100", "base_model": "ALL_AVAIL", "is_primary": False},
                {"tier": "T5_legacy", "method_id": "legacy_d111", "col": "D111", "base_model": "ALL_AVAIL", "is_primary": False},
            ]
        )
        return specs

    def _lto_specs(include_aifs: bool) -> list[dict[str, Any]]:
        models_use = BIG3_MODELS if include_aifs else ("IFS", "GFS")
        specs: list[dict[str, Any]] = []
        for code in models_use:
            low = code.lower()
            specs.extend(
                [
                    {"tier": "T0", "method_id": f"raw_{low}", "col": f"fc_{code}", "base_model": code, "is_primary": True},
                    {"tier": "T1", "method_id": f"t1_fix5_{low}", "col": f"t1_fix5_{low}", "base_model": code, "is_primary": False},
                    {"tier": "T1", "method_id": f"t1_adapt_step_{low}", "col": f"t1_adapt_step_{low}", "base_model": code, "is_primary": False},
                    {"tier": "T2", "method_id": f"t2_adapt_{low}", "col": f"lto_t2_adapt_{low}", "base_model": code, "is_primary": True},
                    {"tier": "T3a", "method_id": f"t3a_ewma21d_resid_{low}", "col": f"lto_t3a_ewma21d_resid_{low}", "base_model": code, "is_primary": True, "notes": "cold_start_equals_t2"},
                ]
            )
            if code in ("IFS", "GFS"):
                specs.append(
                    {"tier": "T2_sens", "method_id": f"t2_sens_ownfit_{low}", "col": f"lto_t2_sens_ownfit_{low}", "base_model": code, "is_primary": False, "notes": "lto_non_tibet_model_specific_prior"}
                )
        if include_aifs:
            specs.extend(
                [
                    {"tier": "T4a", "method_id": "t4a_eqw_big3", "col": "lto_t4a_eqw", "base_model": "BIG3", "is_primary": True},
                    {"tier": "T4b", "method_id": "t4b_priorw_big3", "col": "lto_t4b_priorw", "base_model": "BIG3", "is_primary": True},
                ]
            )
        else:
            specs.extend(
                [
                    {"tier": "T4a", "method_id": "t4a_eqw_ifs_gfs", "col": "lto_t4a_eqw_ifs_gfs", "base_model": "IFS_GFS", "is_primary": True},
                    {"tier": "T4b", "method_id": "t4b_priorw_ifs_gfs", "col": "lto_t4b_priorw_ifs_gfs", "base_model": "IFS_GFS", "is_primary": True},
                ]
            )
        specs.extend(
            [
                {"tier": "T4c", "method_id": "t4c_priorw_all_t3a", "col": "lto_t4c_priorw_all", "base_model": "ALL_AVAIL", "is_primary": True},
                {"tier": "T5", "method_id": "t5_lto_tp07_pred", "col": "lto_tp07_pred", "base_model": "TP07", "is_primary": True},
                {"tier": "T5_legacy", "method_id": "legacy_lto_fixed_cal_zero_hist", "col": "lto_fixed_cal_zero_hist", "base_model": "ALL_AVAIL", "is_primary": False},
                {"tier": "T5_legacy", "method_id": "legacy_adapt_lapse_step", "col": "lto_adapt_lapse_step", "base_model": "ALL_AVAIL", "is_primary": False},
            ]
        )
        return specs

    def _sparse_specs(sparse_code: str) -> list[dict[str, Any]]:
        slow = sparse_code.lower()
        specs: list[dict[str, Any]] = [
            {"tier": "T0", "method_id": f"raw_{slow}", "col": f"fc_{sparse_code}", "base_model": sparse_code, "is_primary": True},
            {"tier": "T2", "method_id": f"t2_adapt_{slow}", "col": f"t2_adapt_{slow}", "base_model": sparse_code, "is_primary": True},
            {"tier": "T3a", "method_id": f"t3a_ewma21d_resid_{slow}", "col": f"t3a_ewma21d_resid_{slow}", "base_model": sparse_code, "is_primary": True, "neff_col": f"t3a_neff_{slow}"},
        ]
        for code in BIG3_MODELS:
            low = code.lower()
            specs.extend(
                [
                    {"tier": "T0", "method_id": f"raw_{low}", "col": f"fc_{code}", "base_model": code, "is_primary": False},
                    {"tier": "T2", "method_id": f"t2_adapt_{low}", "col": f"t2_adapt_{low}", "base_model": code, "is_primary": False},
                    {"tier": "T3a", "method_id": f"t3a_ewma21d_resid_{low}", "col": f"t3a_ewma21d_resid_{low}", "base_model": code, "is_primary": False, "neff_col": f"t3a_neff_{low}"},
                ]
            )
        specs.extend(
            [
                {"tier": "T4a", "method_id": "t4a_eqw_big3", "col": "t4a_eqw_big3", "base_model": "BIG3", "is_primary": False, "neff_col": "t4_big3_neff"},
                {"tier": "T4b", "method_id": "t4b_priorw_big3", "col": "t4b_priorw_big3", "base_model": "BIG3", "is_primary": False, "neff_col": "t4_big3_neff"},
                {"tier": "T4c", "method_id": "t4c_priorw_all_t3a", "col": "t4c_priorw_all_t3a", "base_model": "ALL_AVAIL", "is_primary": False, "neff_col": "t4_all_neff"},
                {"tier": "T5", "method_id": "t5_tp07_pred", "col": "tp07_pred", "base_model": "TP07", "is_primary": True, "neff_col": "tp07_neff"},
            ]
        )
        return specs

    h2h_rows: list[dict[str, Any]] = []
    headline_tables: dict[str, Any] = {}
    bootstrap_cis: dict[str, Any] = {}
    cohort_catalog_cohorts: dict[str, Any] = {}

    op_big3_list = _op_big3_specs()
    primary_op_cohorts = [
        ("test_core_27yr", "existing_station"),
        ("test_core_26short", "existing_station"),
        ("test_core", "existing_station"),
        ("winter_core", "existing_station"),
        ("winter_tibet_4", "existing_station"),
        ("holdout_core", "cold_start_holdout"),
        ("winter_holdout", "cold_start_holdout"),
    ]
    for cname, regime in primary_op_cohorts:
        sub = eval_df.loc[eval_masks[cname]]
        int_id = f"{cname}__big3"
        rows, hl, cis = _score_h2h_slice(
            sub,
            cohort=cname,
            intersection_id=int_id,
            eval_regime=regime,
            tp07_col="tp07_pred",
            method_specs=op_big3_list,
            draws=draws,
            seed=seed,
        )
        h2h_rows.extend(rows)
        headline_tables[cname] = hl
        bootstrap_cis[cname] = cis
        vts = to_utc_ns(sub["forecast_valid_time"])
        cohort_catalog_cohorts[cname] = {
            "eval_regime": regime,
            "n_rows": hl["n_rows"],
            "n_stations": hl["n_stations"],
            "n_cells": hl["n_cells"],
            "n_weeks": hl["n_weeks"],
            "valid_min_utc": vts.min(),
            "valid_max_utc": vts.max(),
            "intersections": {int_id: {"n_rows": hl["n_rows"], "n_weeks": hl["n_weeks"]}},
        }

    # LTO cohorts
    lto_big3_list = _lto_specs(include_aifs=True)
    lto_ig_list = _lto_specs(include_aifs=False)
    for cname in ("lto_test_tibet_win", "lto_test_tibet_all"):
        sub = eval_df.loc[eval_masks[cname]]
        int_id = f"{cname}__big3"
        rows, hl, cis = _score_h2h_slice(
            sub,
            cohort=cname,
            intersection_id=int_id,
            eval_regime="cold_start_lto",
            tp07_col="lto_tp07_pred",
            method_specs=lto_big3_list,
            draws=draws,
            seed=seed,
        )
        h2h_rows.extend(rows)
        headline_tables[cname] = hl
        bootstrap_cis[cname] = cis
        vts = to_utc_ns(sub["forecast_valid_time"])
        cohort_catalog_cohorts[cname] = {
            "eval_regime": "cold_start_lto",
            "n_rows": hl["n_rows"],
            "n_stations": hl["n_stations"],
            "n_cells": hl["n_cells"],
            "n_weeks": hl["n_weeks"],
            "valid_min_utc": vts.min(),
            "valid_max_utc": vts.max(),
            "intersections": {int_id: {"n_rows": hl["n_rows"], "n_weeks": hl["n_weeks"]}},
        }

    # lto_val_tibet_djf: primary IFS∩GFS (533 rows, 14 wks) + segregated diagnostic Big-3 (10 rows, 1 wk)
    sub_lto_val = eval_df.loc[eval_masks["lto_val_tibet_djf"]]
    rows_lv_ig, hl_lv_ig, cis_lv_ig = _score_h2h_slice(
        sub_lto_val,
        cohort="lto_val_tibet_djf",
        intersection_id="lto_val_tibet_djf__ifs_gfs",
        eval_regime="cold_start_lto",
        tp07_col="lto_tp07_pred",
        method_specs=lto_ig_list,
        draws=draws,
        seed=seed,
    )
    h2h_rows.extend(rows_lv_ig)
    headline_tables["lto_val_tibet_djf_ifs_gfs"] = hl_lv_ig
    bootstrap_cis["lto_val_tibet_djf_ifs_gfs"] = cis_lv_ig

    sub_lto_val_b3 = sub_lto_val.loc[sub_lto_val["fc_AIFS"].notna()]
    rows_lv_b3, hl_lv_b3, cis_lv_b3 = _score_h2h_slice(
        sub_lto_val_b3,
        cohort="lto_val_tibet_djf",
        intersection_id="lto_val_tibet_djf__big3",
        eval_regime="cold_start_lto",
        tp07_col="lto_tp07_pred",
        method_specs=lto_big3_list,
        draws=draws,
        seed=seed,
        extra_note="lto_val_aifs_1wk_no_ci",
    )
    h2h_rows.extend(rows_lv_b3)
    bootstrap_cis["lto_val_tibet_djf_big3_diag"] = cis_lv_b3
    vts_lv = to_utc_ns(sub_lto_val["forecast_valid_time"])
    cohort_catalog_cohorts["lto_val_tibet_djf"] = {
        "eval_regime": "cold_start_lto",
        "n_rows": hl_lv_ig["n_rows"],
        "n_stations": hl_lv_ig["n_stations"],
        "n_cells": hl_lv_ig["n_cells"],
        "n_weeks": hl_lv_ig["n_weeks"],
        "valid_min_utc": vts_lv.min(),
        "valid_max_utc": vts_lv.max(),
        "intersections": {
            "lto_val_tibet_djf__ifs_gfs": {"n_rows": hl_lv_ig["n_rows"], "n_weeks": hl_lv_ig["n_weeks"]},
            "lto_val_tibet_djf__big3": {"n_rows": hl_lv_b3["n_rows"], "n_weeks": hl_lv_b3["n_weeks"], "bootstrap_valid": False},
        },
    }

    # Optional diagnostic lto_combined_tibet_djf (746 IFS∩GFS, 223 Big-3)
    sub_lto_comb = eval_df.loc[eval_masks["lto_val_tibet_djf"] | eval_masks["lto_test_tibet_win"]]
    rows_lc_ig, _, _ = _score_h2h_slice(
        sub_lto_comb,
        cohort="lto_combined_tibet_djf",
        intersection_id="lto_combined_tibet_djf__ifs_gfs",
        eval_regime="cold_start_lto",
        tp07_col="lto_tp07_pred",
        method_specs=lto_ig_list,
        draws=draws,
        seed=seed,
        extra_note="gate1_combined_djf_diag",
    )
    h2h_rows.extend(rows_lc_ig)
    sub_lc_b3 = sub_lto_comb.loc[sub_lto_comb["fc_AIFS"].notna()]
    rows_lc_b3, _, _ = _score_h2h_slice(
        sub_lc_b3,
        cohort="lto_combined_tibet_djf",
        intersection_id="lto_combined_tibet_djf__big3",
        eval_regime="cold_start_lto",
        tp07_col="lto_tp07_pred",
        method_specs=lto_big3_list,
        draws=draws,
        seed=seed,
        extra_note="gate1_combined_djf_diag",
    )
    h2h_rows.extend(rows_lc_b3)

    # Sparse secondary matched subsets (`<cohort>__big3_plus_<m>`)
    sparse_cohorts = [
        ("test_core", "existing_station"),
        ("test_core_27yr", "existing_station"),
        ("test_core_26short", "existing_station"),
        ("winter_core", "existing_station"),
        ("holdout_core", "cold_start_holdout"),
        ("winter_holdout", "cold_start_holdout"),
    ]
    for cname, regime in sparse_cohorts:
        base_sub = eval_df.loc[eval_masks[cname]]
        for scode in SPARSE_SECONDARY_MODELS:
            sm_sub = base_sub.loc[
                base_sub[f"fc_{scode}"].notna()
                & base_sub["fc_AIFS"].notna()
                & base_sub["fc_IFS"].notna()
                & base_sub["fc_GFS"].notna()
            ]
            if len(sm_sub) == 0:
                continue
            int_id = f"{cname}__big3_plus_{scode.lower()}"
            rows_sp, hl_sp, cis_sp = _score_h2h_slice(
                sm_sub,
                cohort=cname,
                intersection_id=int_id,
                eval_regime=regime,
                tp07_col="tp07_pred",
                method_specs=_sparse_specs(scode),
                draws=draws,
                seed=seed,
            )
            h2h_rows.extend(rows_sp)
            cohort_catalog_cohorts[cname]["intersections"][int_id] = {
                "n_rows": hl_sp["n_rows"],
                "n_weeks": hl_sp["n_weeks"],
            }
            if cname == "winter_holdout" and scode == "AENS":
                headline_tables["winter_holdout_aens_subset"] = hl_sp
                bootstrap_cis["winter_holdout_aens_subset"] = cis_sp

    h2h_df = pd.DataFrame(h2h_rows, columns=list(H2H_COLUMNS))
    if h2h_df.duplicated(subset=["cohort", "intersection_id", "tier", "method_id"]).any():
        raise AssertionError("Duplicate primary keys in fair_baseline_head_to_head.csv")

    # 8. Build 4-Step Gain Attribution CSV (`fair_baseline_attribution.csv`)
    attr_rows: list[dict[str, Any]] = []
    attr_summary: dict[str, Any] = {}
    op_bridges = (
        ("T4a_EqW", "t4a_eqw_big3", "t4a_eqw_big3"),
        ("T4b_PriorW_Big3", "t4b_priorw_big3", "t4b_priorw_big3"),
        ("T4c_PriorW_All", "t4c_priorw_all_t3a", "t4c_priorw_all_t3a"),
    )
    lto_b3_bridges = (
        ("T4a_EqW", "lto_t4a_eqw", "t4a_eqw_big3"),
        ("T4b_PriorW_Big3", "lto_t4b_priorw", "t4b_priorw_big3"),
        ("T4c_PriorW_All", "lto_t4c_priorw_all", "t4c_priorw_all_t3a"),
    )
    lto_ig_bridges = (
        ("T4a_EqW", "lto_t4a_eqw_ifs_gfs", "t4a_eqw_ifs_gfs"),
        ("T4b_PriorW_Big3", "lto_t4b_priorw_ifs_gfs", "t4b_priorw_ifs_gfs"),
        ("T4c_PriorW_All", "lto_t4c_priorw_all", "t4c_priorw_all_t3a"),
    )

    for cname, is_cold in (
        ("test_core", False),
        ("test_core_27yr", False),
        ("test_core_26short", False),
        ("winter_core", False),
        ("winter_tibet_4", False),
        ("holdout_core", True),
        ("winter_holdout", True),
    ):
        r_a, s_a = _build_attribution_for_cohort(
            eval_df.loc[eval_masks[cname]],
            cohort=cname,
            intersection_id=f"{cname}__big3",
            is_cold_start=is_cold,
            anchors=BIG3_MODELS,
            bridges=op_bridges,
            tp07_col="tp07_pred",
            tp07_method_id="t5_tp07_pred",
            col_prefix="",
            draws=draws,
            seed=seed,
        )
        attr_rows.extend(r_a)
        attr_summary[cname] = s_a

    for cname in ("lto_test_tibet_win", "lto_test_tibet_all"):
        r_a, s_a = _build_attribution_for_cohort(
            eval_df.loc[eval_masks[cname]],
            cohort=cname,
            intersection_id=f"{cname}__big3",
            is_cold_start=True,
            anchors=BIG3_MODELS,
            bridges=lto_b3_bridges,
            tp07_col="lto_tp07_pred",
            tp07_method_id="t5_lto_tp07_pred",
            col_prefix="lto_",
            draws=draws,
            seed=seed,
        )
        attr_rows.extend(r_a)
        attr_summary[cname] = s_a

    r_lv, s_lv = _build_attribution_for_cohort(
        eval_df.loc[eval_masks["lto_val_tibet_djf"]],
        cohort="lto_val_tibet_djf",
        intersection_id="lto_val_tibet_djf__ifs_gfs",
        is_cold_start=True,
        anchors=("IFS", "GFS"),
        bridges=lto_ig_bridges,
        tp07_col="lto_tp07_pred",
        tp07_method_id="t5_lto_tp07_pred",
        col_prefix="lto_",
        draws=draws,
        seed=seed,
    )
    attr_rows.extend(r_lv)
    attr_summary["lto_val_tibet_djf_ifs_gfs"] = s_lv

    attr_df = pd.DataFrame(attr_rows, columns=list(ATTRIBUTION_COLUMNS))
    if attr_df.duplicated(subset=["cohort", "intersection_id", "anchor_model", "fusion_bridge", "step_index"]).any():
        raise AssertionError("Duplicate primary keys in fair_baseline_attribution.csv")

    # 9. Build Per-Station Table (`fair_baseline_per_station.csv`, exact 53 rows)
    station_meta = load_station_metadata_map(data_root)
    per_stn_rows: list[dict[str, Any]] = []
    for cname, is_lto in (
        ("holdout_core", False),
        ("winter_holdout", False),
        ("winter_tibet_4", False),
        ("test_core_27yr", False),
        ("lto_test_tibet_win", True),
    ):
        per_stn_rows.extend(
            _build_per_station_rows(
                eval_df.loc[eval_masks[cname]],
                cohort=cname,
                intersection_id=f"{cname}__big3",
                station_meta=station_meta,
                is_lto=is_lto,
            )
        )
    per_station_df = pd.DataFrame(per_stn_rows, columns=list(PER_STATION_COLUMNS))
    if len(per_station_df) != 53 or per_station_df.duplicated(subset=["cohort", "station_id"]).any():
        raise AssertionError(f"Expected 53 unique per-station rows, got {len(per_station_df)}")

    # 10. Build Per-Lead & Monthly Breakdown Table (`fair_baseline_per_lead_monthly.csv`)
    lead_monthly_op_specs: list[dict[str, Any]] = []
    for code in BIG3_MODELS:
        low = code.lower()
        lead_monthly_op_specs.extend(
            [
                {"tier": "T0", "method_id": f"raw_{low}", "col": f"fc_{code}", "base_model": code},
                {"tier": "T2", "method_id": f"t2_adapt_{low}", "col": f"t2_adapt_{low}", "base_model": code},
                {"tier": "T3a", "method_id": f"t3a_ewma21d_resid_{low}", "col": f"t3a_ewma21d_resid_{low}", "base_model": code},
                {"tier": "T3b", "method_id": f"t3b_ewma21d_blend_{low}", "col": f"t3b_ewma21d_blend_{low}", "base_model": code},
                {"tier": "T3c_shrunk", "method_id": f"t3c_boxcar21d_shrunk_{low}", "col": f"t3c_boxcar21d_shrunk_{low}", "base_model": code},
            ]
        )
    lead_monthly_op_specs.extend(
        [
            {"tier": "T4a", "method_id": "t4a_eqw_big3", "col": "t4a_eqw_big3", "base_model": "BIG3"},
            {"tier": "T4b", "method_id": "t4b_priorw_big3", "col": "t4b_priorw_big3", "base_model": "BIG3"},
            {"tier": "T4c", "method_id": "t4c_priorw_all_t3a", "col": "t4c_priorw_all_t3a", "base_model": "ALL_AVAIL"},
            {"tier": "T4c", "method_id": "t4c_priorw_all_cal", "col": "t4c_priorw_all_cal", "base_model": "ALL_AVAIL"},
            {"tier": "T5", "method_id": "t5_tp07_pred", "col": "tp07_pred", "base_model": "TP07"},
            {"tier": "T5_legacy", "method_id": "legacy_fixed_cal", "col": "fixed_cal", "base_model": "ALL_AVAIL"},
            {"tier": "T5_legacy", "method_id": "legacy_adapt_lapse_step", "col": "adapt_lapse_step", "base_model": "ALL_AVAIL"},
            {"tier": "T5_legacy", "method_id": "legacy_d111", "col": "D111", "base_model": "ALL_AVAIL"},
        ]
    )

    lead_monthly_lto_b3_specs: list[dict[str, Any]] = []
    for code in BIG3_MODELS:
        low = code.lower()
        lead_monthly_lto_b3_specs.extend(
            [
                {"tier": "T0", "method_id": f"raw_{low}", "col": f"fc_{code}", "base_model": code},
                {"tier": "T2", "method_id": f"t2_adapt_{low}", "col": f"lto_t2_adapt_{low}", "base_model": code},
                {"tier": "T3a", "method_id": f"t3a_ewma21d_resid_{low}", "col": f"lto_t3a_ewma21d_resid_{low}", "base_model": code},
            ]
        )
    lead_monthly_lto_b3_specs.extend(
        [
            {"tier": "T4a", "method_id": "t4a_eqw_big3", "col": "lto_t4a_eqw", "base_model": "BIG3"},
            {"tier": "T4b", "method_id": "t4b_priorw_big3", "col": "lto_t4b_priorw", "base_model": "BIG3"},
            {"tier": "T4c", "method_id": "t4c_priorw_all_t3a", "col": "lto_t4c_priorw_all", "base_model": "ALL_AVAIL"},
            {"tier": "T5", "method_id": "t5_lto_tp07_pred", "col": "lto_tp07_pred", "base_model": "TP07"},
            {"tier": "T5_legacy", "method_id": "legacy_lto_fixed_cal_zero_hist", "col": "lto_fixed_cal_zero_hist", "base_model": "ALL_AVAIL"},
            {"tier": "T5_legacy", "method_id": "legacy_adapt_lapse_step", "col": "lto_adapt_lapse_step", "base_model": "ALL_AVAIL"},
        ]
    )

    lead_monthly_lto_ig_specs: list[dict[str, Any]] = [
        {"tier": "T0", "method_id": "raw_ifs", "col": "fc_IFS", "base_model": "IFS"},
        {"tier": "T0", "method_id": "raw_gfs", "col": "fc_GFS", "base_model": "GFS"},
        {"tier": "T2", "method_id": "t2_adapt_ifs", "col": "lto_t2_adapt_ifs", "base_model": "IFS"},
        {"tier": "T2", "method_id": "t2_adapt_gfs", "col": "lto_t2_adapt_gfs", "base_model": "GFS"},
        {"tier": "T4a", "method_id": "t4a_eqw_ifs_gfs", "col": "lto_t4a_eqw_ifs_gfs", "base_model": "IFS_GFS"},
        {"tier": "T4b", "method_id": "t4b_priorw_ifs_gfs", "col": "lto_t4b_priorw_ifs_gfs", "base_model": "IFS_GFS"},
        {"tier": "T4c", "method_id": "t4c_priorw_all_t3a", "col": "lto_t4c_priorw_all", "base_model": "ALL_AVAIL"},
        {"tier": "T5", "method_id": "t5_lto_tp07_pred", "col": "lto_tp07_pred", "base_model": "TP07"},
        {"tier": "T5_legacy", "method_id": "legacy_lto_fixed_cal_zero_hist", "col": "lto_fixed_cal_zero_hist", "base_model": "ALL_AVAIL"},
        {"tier": "T5_legacy", "method_id": "legacy_adapt_lapse_step", "col": "lto_adapt_lapse_step", "base_model": "ALL_AVAIL"},
    ]

    lm_rows: list[dict[str, Any]] = []
    for cname, _ in primary_op_cohorts:
        lm_rows.extend(
            _build_lead_monthly_rows(
                eval_df.loc[eval_masks[cname]],
                cohort=cname,
                intersection_id=f"{cname}__big3",
                breakdown_type="lead",
                tp07_col="tp07_pred",
                method_specs=lead_monthly_op_specs,
            )
        )
    for cname in ("lto_test_tibet_win", "lto_test_tibet_all"):
        lm_rows.extend(
            _build_lead_monthly_rows(
                eval_df.loc[eval_masks[cname]],
                cohort=cname,
                intersection_id=f"{cname}__big3",
                breakdown_type="lead",
                tp07_col="lto_tp07_pred",
                method_specs=lead_monthly_lto_b3_specs,
            )
        )
    lm_rows.extend(
        _build_lead_monthly_rows(
            eval_df.loc[eval_masks["lto_val_tibet_djf"]],
            cohort="lto_val_tibet_djf",
            intersection_id="lto_val_tibet_djf__ifs_gfs",
            breakdown_type="lead",
            tp07_col="lto_tp07_pred",
            method_specs=lead_monthly_lto_ig_specs,
        )
    )
    for cname in ("test_core_27yr", "test_core", "holdout_core"):
        lm_rows.extend(
            _build_lead_monthly_rows(
                eval_df.loc[eval_masks[cname]],
                cohort=cname,
                intersection_id=f"{cname}__big3",
                breakdown_type="month",
                tp07_col="tp07_pred",
                method_specs=lead_monthly_op_specs,
            )
        )
    per_lead_monthly_df = pd.DataFrame(lm_rows, columns=list(PER_LEAD_MONTHLY_COLUMNS))
    if per_lead_monthly_df.duplicated(
        subset=["cohort", "intersection_id", "breakdown_type", "bucket", "tier", "method_id"]
    ).any():
        raise AssertionError("Duplicate primary keys in fair_baseline_per_lead_monthly.csv")

    # 11. Run 30 Research AWS 16-Stratum Fair Baseline Evaluation + Live Frozen TP-0.7 Parity
    aws_df, aws_summary, aws_parity = evaluate_research_aws_fair_baselines(
        prior_frozen,
        tp07_model=tp07_model,
        data_root=data_root,
        frozen_model_dir=frozen_model_dir,
        locked_aws_slots_path=locked_aws_slots_path,
        locked_aws_pairs_path=locked_aws_pairs_path,
        draws=draws,
        seed=seed,
        max_threads=max_threads,
    )

    # 12. Execute all 5 Live Anti-Leakage & Integrity Canaries (`FB-AL-01..05`)
    c1 = run_fb_al01_holdout_aws_canary(wide, prior_frozen, include_sens_refit=True, raise_on_fail=True)
    c2 = run_fb_al02_future_canary(wide, prior_frozen, t_cut=DEFAULT_FUTURE_CANARY_CUT_UTC, raise_on_fail=True)
    c3 = run_fb_al03_three_lead_dedup_canary(raise_on_fail=True)
    c4 = run_fb_al04_lto_zero_tibet_canary(wide, raise_on_fail=True)

    # 13. Persist 6 data/CSV/Parquet deliverables atomically
    p_h2h = atomic_write_csv(h2h_df, safe_out / "fair_baseline_head_to_head.csv")
    p_attr = atomic_write_csv(attr_df, safe_out / "fair_baseline_attribution.csv")
    p_stn = atomic_write_csv(per_station_df, safe_out / "fair_baseline_per_station.csv")
    p_lm = atomic_write_csv(per_lead_monthly_df, safe_out / "fair_baseline_per_lead_monthly.csv")
    p_aws = atomic_write_csv(aws_df, safe_out / "fair_baseline_aws_breakdown.csv")

    # Select canonical prediction Parquet columns (all groups from Explorer 3 §3.7 + T4c_t3a & sensitivities)
    parquet_cols = [
        # 1. Keys & cohort tags (13)
        "station_id",
        "forecast_init_time",
        "forecast_valid_time",
        "forecast_lead_hours",
        "split",
        "n_models_avail",
        "station_elev_m",
        "is_tp_core",
        "is_core_27yr",
        "is_core_26short",
        "is_holdout_9",
        "is_tibet",
        "is_lto_eval",
        # 2. Target & raw inputs (17)
        "observation_value",
        *[f"fc_{c}" for c in tracked_models],
        *[f"dz_{c}" for c in tracked_models],
        # 3. Single-model fair baselines Big-3
        *[f"t1_fix5_{c.lower()}" for c in BIG3_MODELS],
        *[f"t1_adapt_step_{c.lower()}" for c in BIG3_MODELS],
        *[f"t2_adapt_{c.lower()}" for c in BIG3_MODELS],
        *[f"t2_gamma_{c.lower()}" for c in BIG3_MODELS],
        "t2_sens_ownfit_ifs",
        "t2_sens_ownfit_gfs",
        "t3a_sens_ownfit_ifs",
        "t3a_sens_ownfit_gfs",
        *[f"t3a_ewma21d_resid_{c.lower()}" for c in BIG3_MODELS],
        *[f"t3a_neff_{c.lower()}" for c in BIG3_MODELS],
        *[f"t3a_win21_{c.lower()}" for c in BIG3_MODELS],
        *[f"t3a_k2_{c.lower()}" for c in BIG3_MODELS],
        *[f"t3b_ewma21d_blend_{c.lower()}" for c in BIG3_MODELS],
        *[f"t3c_boxcar21d_shrunk_{c.lower()}" for c in BIG3_MODELS],
        *[f"t3c_boxcar21d_unshrunk_{c.lower()}" for c in BIG3_MODELS],
        *[f"t3d_ewma21d_lag0_{c.lower()}" for c in BIG3_MODELS],
        # 4. Sparse secondary models (10)
        *[f"t2_adapt_{c.lower()}" for c in SPARSE_SECONDARY_MODELS],
        *[f"t3a_ewma21d_resid_{c.lower()}" for c in SPARSE_SECONDARY_MODELS],
        # 5. Zero-ML Multi-Model Fusion Bridge T4
        "t4a_eqw_big3",
        "t4a_comp",
        "t4b_priorw_big3",
        "t4b_comp",
        "t4c_priorw_all_t3a",
        "t4c_priorw_all_comp",
        "t4c_priorw_all_cal",
        "t4c_priorw_all_dyn",
        # 6. Frozen TP-0.7 & Legacy Anchors T5 (8)
        "tp07_pred",
        "tp07_cold",
        "tp07_prior",
        "fixed_cal",
        "adapt_lapse_step",
        "V04",
        "D100",
        "D111",
        # 7. Strict LTO Non-Tibet Cold-Start Columns
        "lto_t2_adapt_aifs",
        "lto_t2_adapt_ifs",
        "lto_t2_adapt_gfs",
        "lto_t2_sens_ownfit_ifs",
        "lto_t2_sens_ownfit_gfs",
        "lto_t3a_ewma21d_resid_aifs",
        "lto_t3a_ewma21d_resid_ifs",
        "lto_t3a_ewma21d_resid_gfs",
        "lto_t4a_eqw",
        "lto_t4b_priorw",
        "lto_t4c_priorw_all",
        "lto_t4a_eqw_ifs_gfs",
        "lto_t4b_priorw_ifs_gfs",
        "lto_tp07_pred",
        "lto_fixed_cal_zero_hist",
        "lto_adapt_lapse_step",
    ]
    p_pq = atomic_write_parquet(eval_df[parquet_cols], safe_out / "fair_baseline_predictions.parquet")

    # 14. Post-run 11-group read-only verification (`FB-AL-05`)
    post_ver = assert_readonly_intact(before_snapshot=pre_snap, include_v10_full_hash=include_v10_full_hash)
    c5 = run_fb_al05_readonly_guard_canary(
        before_snapshot=pre_snap,
        include_v10_full_hash=include_v10_full_hash,
        raise_on_fail=True,
    )

    # Compact per-group summary for JSON (all 11 groups, keeping JSON clean and concise)
    after_groups = post_ver["after_snapshot"]["groups"]
    readonly_groups_summary: dict[str, Any] = {}
    for gname in ALL_11_REDLINE_GROUPS:
        g = after_groups[gname]
        entry: dict[str, Any] = {
            "passed": bool(g["passed"]),
            "checked_count": int(g["checked_count"]),
            "total_bytes": int(g["total_bytes"]),
            "anchor_sha256": str(g.get("anchor_sha256", "")),
        }
        if "writable_violations" in g:
            entry["writable_violations"] = int(g["writable_violations"])
        if "bundle_sha256" in g:
            entry["bundle_sha256"] = str(g["bundle_sha256"])
        if "dual_head_bundle_sha256" in g:
            entry["dual_head_bundle_sha256"] = str(g["dual_head_bundle_sha256"])
        if "certificate_sha256" in g:
            entry["certificate_sha256"] = str(g["certificate_sha256"])
        readonly_groups_summary[gname] = entry

    six_artifacts = [p_attr, p_aws, p_h2h, p_lm, p_stn, p_pq]
    artifact_sha256 = {p.name: sha256_file(p) for p in sorted(six_artifacts, key=lambda x: x.name)}

    frozen_parity_all = {
        **op_parity,
        **aws_parity,
        "passed": bool(
            op_parity["passed"]
            and op_parity["operational_tp07_pred_max_abs_diff"] == 0.0
            and op_parity["operational_tp07_cold_max_abs_diff"] == 0.0
            and op_parity["operational_tp07_prior_max_abs_diff"] == 0.0
            and aws_parity["aws_slots_tp07_pred_max_abs_diff"] == 0.0
            and aws_parity["aws_pairs_tp07_pred_max_abs_diff"] == 0.0
        ),
    }

    caveats_and_negatives = _build_caveats_and_negative_results(h2h_df, aws_df)

    elapsed_total = time.perf_counter() - t_start
    summary_payload: dict[str, Any] = {
        "schema_version": "tp07_eval_fair_baseline_v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {
            "evaluation_name": "item1_fair_single_model_baselines",
            "zero_holdout_aws_tuning": True,
            "canonical_sign_contract": (
                "adjusted = forecast_value + gamma * clip("
                "model_grid_elevation_m - COALESCE(elevation, d6_dem_30m_elevation_m), -2000, 2000)"
            ),
            "primary_metric": "cell_equal_mae_c",
            "bootstrap_method": "iso_week_W_SUN_exp1_dirichlet",
            "bootstrap_draws": int(draws),
            "bootstrap_seed": int(seed),
            "ci_sign_convention": "MAE(baseline) - MAE(candidate); > 0 means candidate improves over baseline",
            "ewma_primary_params": {
                "half_life_days": EWMA_HALF_LIFE_DAYS,
                "lag_days": EWMA_LAG_DAYS,
                "max_window_days": None,
                "alpha_k": EWMA_ALPHA_K,
                "dedup_policy": "mean",
                "err_clip": EWMA_ERR_CLIP,
                "separate_valid_hours": False,
            },
            "boxcar_params": {
                "window_days": BOXCAR_WINDOW_DAYS,
                "lag_days": BOXCAR_LAG_DAYS,
                "alpha_k": EWMA_ALPHA_K,
                "window_bounds": "[init_d - 34, init_d - 14]",
            },
            "lto_prior_fit": lto_fit_meta,
        },
        "pure_cpu_env": cpu_env,
        "readonly_guard": {
            "all_passed": True,
            "pre_run_passed": bool(pre_snap["all_passed"]),
            "post_run_passed": bool(post_ver["passed"]),
            "zero_mutations_detected": bool(post_ver["zero_mutations_detected"]),
            "groups_verified": int(post_ver["groups_verified"]),
            "include_v10_full_hash": bool(include_v10_full_hash),
            "before_digest": post_ver["before_digest"],
            "after_digest": post_ver["after_digest"],
            "groups": readonly_groups_summary,
        },
        "frozen_tp07_parity": frozen_parity_all,
        "canaries": {
            "all_passed": bool(c1.passed and c2.passed and c3.passed and c4.passed and c5.passed),
            "by_id": {
                "FB-AL-01": {
                    "description": "+9999C holdout/AWS obs perturbation",
                    **c1.to_dict(),
                },
                "FB-AL-02": {
                    "description": "+9999C future obs perturbation",
                    "t_cut_utc": c2.metrics.get("t_cut_utc"),
                    "eval_rows": c2.metrics.get("eval_rows"),
                    **c2.to_dict(),
                },
                "FB-AL-03": {
                    "description": "3-lead daily dedup invariance (EWMA & Boxcar)",
                    "max_1lead_vs_3lead_diff": c3.metrics.get("max_1lead_vs_3lead_diff"),
                    "ewma_passed": c3.metrics.get("ewma_passed"),
                    "boxcar_passed": c3.metrics.get("boxcar_passed"),
                    **c3.to_dict(),
                },
                "FB-AL-04": {
                    "description": "LTO zero-Tibet +9999C contamination canary",
                    "train_non_tibet_rows": c4.metrics.get("train_non_tibet_rows"),
                    "train_non_tibet_stations": c4.metrics.get("train_non_tibet_stations"),
                    **c4.to_dict(),
                },
                "FB-AL-05": {
                    "description": "Pre/post read-only red-line SHA-256 guard (all 11 groups)",
                    "groups_verified": c5.metrics.get("groups_verified"),
                    **c5.to_dict(),
                },
            },
        },
        "cohort_catalog": {
            "operational_denominators_verified": True,
            "aws_denominators_verified": bool(aws_summary["denominators_verified"]),
            "cohorts": cohort_catalog_cohorts,
        },
        "headline_tables": headline_tables,
        "bootstrap_cis": bootstrap_cis,
        "attribution_summary": attr_summary,
        "aws_summary": aws_summary,
        "caveats_and_negative_results": caveats_and_negatives,
        "artifact_sha256": artifact_sha256,
        "elapsed_seconds": float(elapsed_total),
    }

    p_summary = atomic_write_json(summary_payload, safe_out / "fair_baseline_summary.json")

    # 15. Write canonical GNU SHA256SUMS covering strictly all 7 generated deliverables
    all_seven = sorted([*six_artifacts, p_summary], key=lambda x: x.name)
    p_sums = write_dir_sha256sums(safe_out, all_seven, safe_out / "SHA256SUMS")

    # Verify zero stray files in output directory
    actual_dir_files = sorted(p.name for p in safe_out.iterdir() if p.is_file())
    expected_dir_files = sorted([*[p.name for p in all_seven], p_sums.name])
    if actual_dir_files != expected_dir_files:
        raise AssertionError(
            f"Unexpected files in {safe_out}: actual={actual_dir_files} != expected={expected_dir_files}"
        )

    return json_sanitize(summary_payload)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Milestone M1 Fair Single-Model Baselines Evaluation")
    parser.add_argument("--out-dir", type=Path, default=FAIR_BASELINE_DIR, help="Output artifact directory")
    parser.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS, help="Bootstrap draws (default: 2000)")
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED, help="Bootstrap RNG seed (default: 60624)")
    parser.add_argument(
        "--include-v10-full-hash",
        action="store_true",
        help="Also hash all 155 v1.0 files byte-by-byte (~6.6s extra)",
    )
    parser.add_argument("--max-threads", type=int, default=DEFAULT_MAX_THREADS, help="Pure-CPU thread cap")
    args = parser.parse_args(argv)

    summary = run_fair_baseline_pipeline(
        out_dir=args.out_dir,
        draws=args.draws,
        seed=args.seed,
        include_v10_full_hash=args.include_v10_full_hash,
        max_threads=args.max_threads,
    )
    print(
        f"[M1 Fair Baseline] DONE in {summary['elapsed_seconds']:.2f}s | "
        f"parity={summary['frozen_tp07_parity']['passed']} "
        f"(op_diff={summary['frozen_tp07_parity']['operational_tp07_pred_max_abs_diff']}, "
        f"aws_slots_diff={summary['frozen_tp07_parity']['aws_slots_tp07_pred_max_abs_diff']}, "
        f"aws_pairs_diff={summary['frozen_tp07_parity']['aws_pairs_tp07_pred_max_abs_diff']}) | "
        f"canaries={summary['canaries']['all_passed']} | "
        f"readonly={summary['readonly_guard']['all_passed']} ({summary['readonly_guard']['groups_verified']} groups) | "
        f"out={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
