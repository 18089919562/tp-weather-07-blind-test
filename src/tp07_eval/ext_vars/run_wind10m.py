"""End-to-end runner for M3 Feature F8 — `00Z + 12Z × 12..168h` 10m Wind Speed Evaluation.

Produces inside `/home/antigravity/tp_weather_07_eval/artifacts/ext_vars/`:
- `wind10m_head_to_head.csv`
- `wind10m_strong_and_vector.csv`
- `wind10m_aws_2m_appendix.csv`
- `wind10m_summary.json`
- `models/tp07_ext_wind10m/` (5-seed bundle + `TerrainWindPrior` JSON + `manifest.json` + `SHA256SUMS`)
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.data.history import compute_ewma_history
from tp07.eval.anti_leakage import AntiLeakageError
from tp07.models.cold_head import compute_cell_weights
from tp07_eval.common.canaries import (
    CanaryResult,
    perturb_future_obs,
    perturb_holdout_and_aws,
    run_readonly_integrity_canary,
    run_three_lead_dedup_canary,
)
from tp07_eval.common.config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    DEFAULT_FUTURE_CANARY_CUT_UTC,
    EXT_DATA_CACHE_DIR,
    EXT_VARS_DIR,
    HOLDOUT_9_IDS,
    TIBET_WINTER_4_IDS,
    TP06_PRIOR_WEIGHTS,
    WIN_RATE_TOL,
    WINTER_2526_END_UTC,
    WINTER_2526_START_UTC,
    atomic_write_csv,
    atomic_write_json,
    enforce_pure_cpu,
    json_sanitize,
    to_utc_ns,
)
from tp07_eval.common.readonly_guard import assert_readonly_intact, snapshot_readonly_hashes
from tp07_eval.common.scoring_utils import (
    assert_common_intersection,
    cell_weighted_metrics,
    extract_common_intersection,
    paired_bootstrap_ci,
)
from tp07_eval.ext_vars.backfill_common import current_peak_rss_mib, utc_now_ns
from tp07_eval.ext_vars.wind_data import (
    WIND_LEADS_ALL,
    WIND_MODEL_ORDER,
    load_wind_aws_2m_appendix,
    load_wind_operational_wide,
)
from tp07_eval.ext_vars.wind_model import (
    TP07WindDualHeadModel,
    WIND_EWMA_ALPHA_K,
    WIND_EWMA_CONF_K,
    WIND_EWMA_ERR_CLIP,
    WIND_EWMA_HALF_LIFE_DAYS,
    WIND_EWMA_LAG_DAYS,
)
from tp07_eval.ext_vars.wind_prior import TerrainWindPrior, TerrainWindPriorConfig

BIG3_WIND_WEIGHTS = (
    float(TP06_PRIOR_WEIGHTS["AIFS"]),
    float(TP06_PRIOR_WEIGHTS["IFS"]),
    float(TP06_PRIOR_WEIGHTS["GFS"]),
)

METHOD_META: dict[str, tuple[str, str, bool]] = {
    "raw_aifs": ("T0", "AIFS", True),
    "raw_ifs": ("T0", "IFS", True),
    "raw_gfs": ("T0", "GFS", True),
    "prior_aifs": ("T2", "AIFS", False),
    "prior_ifs": ("T2", "IFS", False),
    "prior_gfs": ("T2", "GFS", False),
    "fair_cal_aifs": ("T3a", "AIFS", True),
    "fair_cal_ifs": ("T3a", "IFS", True),
    "fair_cal_gfs": ("T3a", "GFS", True),
    "fair_cal_lag0_aifs": ("T3d", "AIFS", False),
    "fair_cal_lag0_ifs": ("T3d", "IFS", False),
    "fair_cal_lag0_gfs": ("T3d", "GFS", False),
    "t4a_prior": ("T4a_prior", "Big3_EqW", False),
    "t4b_prior": ("T4b_prior", "Big3_PriorW", False),
    "t4a_eqw_big3": ("T4a", "Big3_EqW", True),
    "t4b_priorw_big3": ("T4b", "Big3_PriorW", True),
    "tp07_ext_wind10m_cold": ("T5_cold", "TP07_Ext_Wind10m", False),
    "tp07_ext_wind10m": ("T5", "TP07_Ext_Wind10m", True),
}

PRIMARY_COMPARE_METHODS: tuple[str, ...] = (
    "raw_aifs",
    "raw_ifs",
    "raw_gfs",
    "prior_aifs",
    "prior_ifs",
    "prior_gfs",
    "fair_cal_aifs",
    "fair_cal_ifs",
    "fair_cal_gfs",
    "fair_cal_lag0_aifs",
    "fair_cal_lag0_ifs",
    "fair_cal_lag0_gfs",
    "t4a_prior",
    "t4b_prior",
    "t4a_eqw_big3",
    "t4b_priorw_big3",
    "tp07_ext_wind10m_cold",
    "tp07_ext_wind10m",
)

H2H_WIND_COLS: list[str] = [
    "cohort",
    "cycle_slice",
    "lead_slice",
    "intersection_id",
    "slot_set_sha256",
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
    "pearson_r",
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
]


def _safe_pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    fin = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(np.sum(fin)) < 2:
        return float("nan")
    a = y_true[fin]
    b = y_pred[fin]
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compute_wind_fair_comparators(
    df_panel: pd.DataFrame,
    prior: TerrainWindPrior,
    *,
    obs_col: str = "obs_wind_ms",
    separate_valid_hours: bool = True,
) -> pd.DataFrame:
    """Compute all Fair-Cal wind comparators (T0..T4b) on the FULL unfiltered panel, strictly `>= 0.0`."""
    out = pd.DataFrame(index=df_panel.index)
    for m_low, m_code in (("aifs", "AIFS"), ("ifs", "IFS"), ("gfs", "GFS")):
        raw_v = pd.to_numeric(df_panel[f"w_{m_code}"], errors="coerce").to_numpy(dtype=np.float64)
        out[f"raw_{m_low}"] = np.where(np.isfinite(raw_v), np.maximum(0.0, raw_v), np.nan)
        out[f"prior_{m_low}"] = prior.apply_prior(df_panel, f"w_{m_code}", f"dz_{m_code}")

    work = pd.DataFrame(
        {
            "station_id": df_panel["station_id"].astype(str).to_numpy(),
            "forecast_valid_time": to_utc_ns(df_panel["forecast_valid_time"]),
            "forecast_init_time": to_utc_ns(df_panel["forecast_init_time"]),
            "forecast_lead_hours": pd.to_numeric(df_panel["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.float64),
            obs_col: pd.to_numeric(df_panel[obs_col], errors="coerce").to_numpy(dtype=np.float64),
            "prior_aifs": out["prior_aifs"].to_numpy(dtype=np.float64),
            "prior_ifs": out["prior_ifs"].to_numpy(dtype=np.float64),
            "prior_gfs": out["prior_gfs"].to_numpy(dtype=np.float64),
        },
        index=df_panel.index,
    )
    if "split" in df_panel.columns:
        work["split"] = df_panel["split"].astype(str).to_numpy()

    pcols = ["prior_aifs", "prior_ifs", "prior_gfs"]
    ewma_14 = compute_ewma_history(
        work,
        pcols,
        obs_col=obs_col,
        half_life_days=WIND_EWMA_HALF_LIFE_DAYS,
        lag_days=WIND_EWMA_LAG_DAYS,
        max_window_days=None,
        err_clip=WIND_EWMA_ERR_CLIP,
        alpha_k=WIND_EWMA_ALPHA_K,
        conf_k=WIND_EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=separate_valid_hours,
        auto_lock_holdout_and_aws=True,
    )
    ewma_0 = compute_ewma_history(
        work,
        pcols,
        obs_col=obs_col,
        half_life_days=WIND_EWMA_HALF_LIFE_DAYS,
        lag_days=0,
        max_window_days=None,
        err_clip=WIND_EWMA_ERR_CLIP,
        alpha_k=WIND_EWMA_ALPHA_K,
        conf_k=WIND_EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=separate_valid_hours,
        auto_lock_holdout_and_aws=True,
    )

    for j, m_low in enumerate(("aifs", "ifs", "gfs")):
        p_arr = out[f"prior_{m_low}"].to_numpy(dtype=np.float64)
        for prefix, res_ewma in (("fair_cal", ewma_14), ("fair_cal_lag0", ewma_0)):
            b_arr = res_ewma["ewma_bias"][:, j]
            a_arr = res_ewma["alpha"][:, j]
            ne_arr = res_ewma["n_eff"][:, j]
            has_h = np.isfinite(ne_arr) & (ne_arr > 0.0) & np.isfinite(b_arr)
            # Exact mathematical identity == T2 whenever n_eff == 0; strictly clipped >= 0.0!
            cal = np.where(
                np.isfinite(p_arr),
                np.where(has_h, np.maximum(0.0, p_arr - a_arr * b_arr), p_arr),
                np.nan,
            )
            out[f"{prefix}_{m_low}"] = cal
        out[f"n_eff_{m_low}"] = ewma_14["n_eff"][:, j]
        out[f"n_eff_lag0_{m_low}"] = ewma_0["n_eff"][:, j]

    # Zero-ML Multi-Model Fusion Bridges (strictly NaN unless all 3 finite)
    w_a, w_i, w_g = BIG3_WIND_WEIGHTS
    w_sum = w_a + w_i + w_g

    out["t4a_prior"] = (out["prior_aifs"] + out["prior_ifs"] + out["prior_gfs"]) / 3.0
    out["t4b_prior"] = (w_a * out["prior_aifs"] + w_i * out["prior_ifs"] + w_g * out["prior_gfs"]) / w_sum
    out["t4a_eqw_big3"] = (out["fair_cal_aifs"] + out["fair_cal_ifs"] + out["fair_cal_gfs"]) / 3.0
    out["t4b_priorw_big3"] = (
        w_a * out["fair_cal_aifs"] + w_i * out["fair_cal_ifs"] + w_g * out["fair_cal_gfs"]
    ) / w_sum

    # Verify non-negativity across every single comparator column
    for c in out.columns:
        if c.startswith("n_eff_"):
            continue
        arr = out[c].to_numpy(dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        if len(fin) > 0 and float(np.min(fin)) < 0.0:
            raise AssertionError(f"Negative wind prediction detected in comparator {c}: min={np.min(fin)}")

    return out


def _cohort_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    split = df["split"].astype(str)
    stn = df["station_id"].astype(str)
    vts = to_utc_ns(df["forecast_valid_time"])
    is_win = (vts >= pd.Timestamp(WINTER_2526_START_UTC)) & (vts <= pd.Timestamp(WINTER_2526_END_UTC))

    return {
        "val_core": ((split == "val") & stn.isin(CORE_53_IDS)).to_numpy(dtype=bool),
        "test_core": ((split == "test") & stn.isin(CORE_53_IDS)).to_numpy(dtype=bool),
        "test_core_27yr": ((split == "test") & stn.isin(CORE_27_YR_IDS)).to_numpy(dtype=bool),
        "test_core_26short": ((split == "test") & stn.isin(CORE_26_SHORT_IDS)).to_numpy(dtype=bool),
        "winter_core": ((split == "test") & stn.isin(CORE_27_YR_IDS) & is_win).to_numpy(dtype=bool),
        "winter_tibet_4": ((split == "test") & stn.isin(TIBET_WINTER_4_IDS) & is_win).to_numpy(dtype=bool),
        "holdout_core": ((split == "holdout_test") & stn.isin(HOLDOUT_9_IDS) & (vts >= pd.Timestamp("2025-07-15T00:00:00Z"))).to_numpy(dtype=bool),
        "winter_holdout": ((split == "holdout_test") & stn.isin(HOLDOUT_9_IDS) & is_win).to_numpy(dtype=bool),
    }


def _cycle_slice_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    cyc = pd.to_numeric(df["init_cycle_utc"], errors="coerce").to_numpy(dtype=np.int16)
    vh = to_utc_ns(df["forecast_valid_time"]).dt.hour.to_numpy(dtype=np.int16)
    return {
        "00Z_plus_12Z": np.ones(len(df), dtype=bool),
        "00Z": cyc == 0,
        "12Z": cyc == 12,
        "valid_00Z": vh == 0,
        "valid_12Z": vh == 12,
    }


def _lead_slice_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    lead = pd.to_numeric(df["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.int16)
    out: dict[str, np.ndarray] = {
        "all_12_168h": np.ones(len(df), dtype=bool),
        "g1_24_48_72h": np.isin(lead, [24, 48, 72]),
        "short_12_24h": np.isin(lead, [12, 24]),
        "med_36_72h": np.isin(lead, [36, 48, 60, 72]),
        "ext_96_168h": np.isin(lead, [96, 120, 144, 168]),
    }
    for lh in WIND_LEADS_ALL:
        out[f"lead_{lh}h"] = lead == int(lh)
    return out


def _per_station_wins(
    df: pd.DataFrame,
    obs_col: str,
    tp07_col: str,
    other_col: str,
) -> tuple[int, int, int]:
    obs = pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    err_tp = np.abs(pd.to_numeric(df[tp07_col], errors="coerce").to_numpy(dtype=np.float64) - obs)
    err_ot = np.abs(pd.to_numeric(df[other_col], errors="coerce").to_numpy(dtype=np.float64) - obs)
    tmp = pd.DataFrame({"s": df["station_id"].astype(str).to_numpy(), "tp": err_tp, "ot": err_ot})
    grp = tmp.groupby("s", sort=True)[["tp", "ot"]].mean()
    diff = grp["ot"] - grp["tp"]
    improved = int((diff > WIN_RATE_TOL).sum())
    worse = int((diff < -WIN_RATE_TOL).sum())
    tied = int(len(diff) - improved - worse)
    return improved, worse, tied


def _score_wind_slice(
    df_slice: pd.DataFrame,
    *,
    cohort: str,
    cycle_slice: str,
    lead_slice: str,
    method_cols: Sequence[str],
    obs_col: str = "obs_wind_ms",
    draws: int = BOOTSTRAP_DRAWS,
) -> list[dict[str, Any]]:
    intersection_id = f"wind10m_big3__{cohort}__{cycle_slice}__{lead_slice}"
    sub, info = extract_common_intersection(
        df_slice,
        method_cols,
        intersection_id=intersection_id,
        obs_col=obs_col,
        allow_empty=True,
    )
    if info.n_rows == 0:
        return []

    panel_metrics = cell_weighted_metrics(
        sub,
        method_cols,
        obs_col=obs_col,
        verify_unique_slots=False,
    )
    # Bootstrap: baseline = each method, candidate = tp07_ext_wind10m => gain = MAE(method) - MAE(tp07) > 0 means tp07 wins!
    # Wait: paired_bootstrap_ci(df, baseline_col="tp07_ext_wind10m", candidate_cols=others) computes MAE(tp07) - MAE(other),
    # so negating gives exact MAE(other) - MAE(tp07) in 1 single vectorized bootstrap pass!
    other_cols = [c for c in method_cols if c != "tp07_ext_wind10m"]
    boot_from_tp07 = paired_bootstrap_ci(
        sub,
        "tp07_ext_wind10m",
        other_cols,
        obs_col=obs_col,
        draws=draws,
        seed=BOOTSTRAP_SEED,
        weighting="cell",
    )

    obs_v = pd.to_numeric(sub[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    tp07_mae = float(panel_metrics["models"]["tp07_ext_wind10m"]["mae"])

    neff_tp = pd.to_numeric(sub["n_eff_tp07"], errors="coerce").to_numpy(dtype=np.float64)
    neff_map = {
        "aifs": pd.to_numeric(sub["n_eff_aifs"], errors="coerce").to_numpy(dtype=np.float64),
        "ifs": pd.to_numeric(sub["n_eff_ifs"], errors="coerce").to_numpy(dtype=np.float64),
        "gfs": pd.to_numeric(sub["n_eff_gfs"], errors="coerce").to_numpy(dtype=np.float64),
    }
    neff_lag0_map = {
        "aifs": pd.to_numeric(sub["n_eff_lag0_aifs"], errors="coerce").to_numpy(dtype=np.float64),
        "ifs": pd.to_numeric(sub["n_eff_lag0_ifs"], errors="coerce").to_numpy(dtype=np.float64),
        "gfs": pd.to_numeric(sub["n_eff_lag0_gfs"], errors="coerce").to_numpy(dtype=np.float64),
    }

    rows: list[dict[str, Any]] = []
    for m_id in method_cols:
        tier, base_m, is_prim = METHOD_META[m_id]
        mm = panel_metrics["models"][m_id]
        mae_c = float(mm["mae"])
        pred_v = pd.to_numeric(sub[m_id], errors="coerce").to_numpy(dtype=np.float64)
        pr = _safe_pearson_r(obs_v, pred_v)

        if m_id == "tp07_ext_wind10m":
            gain_val = 0.0
            gain_pct = 0.0
            ci_lo = 0.0 if info.n_weeks >= 2 else float("nan")
            ci_hi = 0.0 if info.n_weeks >= 2 else float("nan")
            st_imp, st_wor, st_tie = 0, 0, info.n_stations
        else:
            gain_val = mae_c - tp07_mae
            gain_pct = (100.0 * gain_val / mae_c) if mae_c > 1e-12 else float("nan")
            be = boot_from_tp07[m_id]
            if be["ci_defined"]:
                # Negate MAE(tp07) - MAE(m) -> MAE(m) - MAE(tp07)
                ci_lo = -float(be["ci_hi"])
                ci_hi = -float(be["ci_lo"])
            else:
                ci_lo = float("nan")
                ci_hi = float("nan")
            st_imp, st_wor, st_tie = _per_station_wins(sub, obs_col, "tp07_ext_wind10m", m_id)

        # Own raw gain for single-model tiers
        own_raw_key = f"raw_{base_m.lower()}" if base_m in ("AIFS", "IFS", "GFS") else None
        gain_own_raw = (
            float(panel_metrics["models"][own_raw_key]["mae"]) - mae_c
            if own_raw_key and own_raw_key in panel_metrics["models"]
            else float("nan")
        )

        # History coverage stats
        if m_id == "tp07_ext_wind10m":
            ne_vec = neff_tp
        elif m_id.startswith("fair_cal_lag0_") and base_m.lower() in neff_lag0_map:
            ne_vec = neff_lag0_map[base_m.lower()]
        elif m_id.startswith("fair_cal_") and base_m.lower() in neff_map:
            ne_vec = neff_map[base_m.lower()]
        elif m_id in ("t4a_eqw_big3", "t4b_priorw_big3"):
            ne_vec = np.nanmean(np.column_stack([neff_map["aifs"], neff_map["ifs"], neff_map["gfs"]]), axis=1)
        else:
            ne_vec = np.zeros(len(sub), dtype=np.float64)

        hist_cov = float(100.0 * np.mean(ne_vec > 0.0)) if len(ne_vec) > 0 else 0.0
        med_neff = float(np.nanmedian(ne_vec)) if len(ne_vec) > 0 else 0.0

        note = ""
        if m_id.startswith("fair_cal_lag0_"):
            note = "diagnostic_lag0_realtime_sensitivity"
        elif m_id == "tp07_ext_wind10m_cold":
            note = "cold_head_only_diagnostic"

        rows.append(
            {
                "cohort": cohort,
                "cycle_slice": cycle_slice,
                "lead_slice": lead_slice,
                "intersection_id": intersection_id,
                "slot_set_sha256": info.slot_set_sha256,
                "tier": tier,
                "method_id": m_id,
                "base_model": base_m,
                "is_primary_comparison": bool(is_prim),
                "n_rows": int(info.n_rows),
                "n_stations": int(info.n_stations),
                "n_cells": int(info.n_cells),
                "n_weeks": int(info.n_weeks),
                "mae_cell": mae_c,
                "rmse_cell": float(mm["rmse"]),
                "bias_cell": float(mm["bias"]),
                "pearson_r": pr,
                "mean_abs_station_bias": float(mm["mean_abs_station_bias"]),
                "max_abs_station_bias": float(mm["max_abs_station_bias"]),
                "mae_row": float(mm["mae_row"]),
                "mae_station_equal": float(mm["mae_station_equal"]),
                "hist_cov_pct": hist_cov,
                "median_n_eff": med_neff,
                "gain_tp07_minus_method": gain_val,
                "gain_pct_tp07_vs_method": gain_pct,
                "ci_lo_tp07_vs_method": ci_lo,
                "ci_hi_tp07_vs_method": ci_hi,
                "bootstrap_draws": int(draws) if info.n_weeks >= 2 else 0,
                "tp07_stns_improved": int(st_imp),
                "tp07_stns_worse": int(st_wor),
                "tp07_stns_tied": int(st_tie),
                "gain_vs_own_raw": gain_own_raw,
                "low_sample_warning": bool(info.n_rows < 300 or info.n_weeks < 8),
                "notes": note,
            }
        )
    return rows


def _build_strong_and_vector_table(
    df_eval: pd.DataFrame,
    cohort_masks: Mapping[str, np.ndarray],
    cycle_masks: Mapping[str, np.ndarray],
    obs_col: str = "obs_wind_ms",
) -> pd.DataFrame:
    """Build `wind10m_strong_and_vector.csv` covering `obs >= 6 m/s` and `12Z` Big-3 `u10/v10` vector diagnostics."""
    diag_methods = (
        "raw_aifs",
        "raw_ifs",
        "raw_gfs",
        "prior_aifs",
        "prior_ifs",
        "prior_gfs",
        "fair_cal_aifs",
        "fair_cal_ifs",
        "fair_cal_gfs",
        "t4a_eqw_big3",
        "t4b_priorw_big3",
        "tp07_ext_wind10m",
    )
    rows: list[dict[str, Any]] = []

    # 1. Strong-wind stratum (`obs >= 6.0 m/s`)
    strong_cohorts = ("test_core", "test_core_27yr", "winter_core", "holdout_core", "winter_holdout")
    for cohort in strong_cohorts:
        for cyc_slice in ("00Z_plus_12Z", "00Z", "12Z"):
            base_sub, _base_info = extract_common_intersection(
                df_eval.loc[cohort_masks[cohort] & cycle_masks[cyc_slice]],
                diag_methods,
                intersection_id=f"wind10m_full__{cohort}__{cyc_slice}",
                obs_col=obs_col,
                allow_empty=True,
            )
            if len(base_sub) == 0:
                continue
            strong_sub = base_sub[base_sub[obs_col] >= 6.0].copy()
            if len(strong_sub) == 0:
                continue
            inter_id = f"wind10m_strong_ge6ms__{cohort}__{cyc_slice}"
            s_info = assert_common_intersection(
                strong_sub, diag_methods, intersection_id=inter_id, obs_col=obs_col
            )
            obs_full = base_sub[obs_col].to_numpy(dtype=np.float64)
            obs_ge6_full = obs_full >= 6.0

            obs_s = strong_sub[obs_col].to_numpy(dtype=np.float64)
            tp_s = strong_sub["tp07_ext_wind10m"].to_numpy(dtype=np.float64)
            tp_mae_row = float(np.mean(np.abs(tp_s - obs_s)))
            boot_row = paired_bootstrap_ci(
                strong_sub,
                "tp07_ext_wind10m",
                [m for m in diag_methods if m != "tp07_ext_wind10m"],
                obs_col=obs_col,
                draws=BOOTSTRAP_DRAWS,
                seed=BOOTSTRAP_SEED,
                weighting="row",
            )
            for m_id in diag_methods:
                tier, base_m, _ = METHOD_META[m_id]
                pred_s = strong_sub[m_id].to_numpy(dtype=np.float64)
                pred_full = base_sub[m_id].to_numpy(dtype=np.float64)
                pred_ge6_full = pred_full >= 6.0
                hits = int(np.sum(obs_ge6_full & pred_ge6_full))
                misses = int(np.sum(obs_ge6_full & (~pred_ge6_full)))
                fa = int(np.sum((~obs_ge6_full) & pred_ge6_full))
                pod = float(hits / (hits + misses)) if (hits + misses) > 0 else float("nan")
                far = float(fa / (hits + fa)) if (hits + fa) > 0 else float("nan")
                csi = float(hits / (hits + misses + fa)) if (hits + misses + fa) > 0 else float("nan")

                err = pred_s - obs_s
                mae_r = float(np.mean(np.abs(err)))
                rmse_r = float(np.sqrt(np.mean(err * err)))
                bias_r = float(np.mean(err))
                if m_id == "tp07_ext_wind10m":
                    g_r = 0.0
                    lo_r = 0.0 if s_info.n_weeks >= 2 else float("nan")
                    hi_r = 0.0 if s_info.n_weeks >= 2 else float("nan")
                else:
                    g_r = mae_r - tp_mae_row
                    be = boot_row[m_id]
                    lo_r = -float(be["ci_hi"]) if be["ci_defined"] else float("nan")
                    hi_r = -float(be["ci_lo"]) if be["ci_defined"] else float("nan")

                rows.append(
                    {
                        "diagnostic_type": "strong_wind_ge6ms",
                        "cohort": cohort,
                        "cycle_slice": cyc_slice,
                        "intersection_id": inter_id,
                        "slot_set_sha256": s_info.slot_set_sha256,
                        "tier": tier,
                        "method_id": m_id,
                        "base_model": base_m,
                        "vector_mode": "scalar_speed_only",
                        "n_rows": int(s_info.n_rows),
                        "n_stations": int(s_info.n_stations),
                        "n_weeks": int(s_info.n_weeks),
                        "obs_mean_ms": float(np.mean(obs_s)),
                        "pred_mean_ms": float(np.mean(pred_s)),
                        "mae_row": mae_r,
                        "rmse_row": rmse_r,
                        "bias_row": bias_r,
                        "pearson_r": _safe_pearson_r(obs_s, pred_s),
                        "vrmse_ms": float("nan"),
                        "u_bias_ms": float("nan"),
                        "v_bias_ms": float("nan"),
                        "angular_mae_deg": float("nan"),
                        "pod_ge6ms": pod,
                        "far_ge6ms": far,
                        "csi_ge6ms": csi,
                        "gain_tp07_minus_method_row": g_r,
                        "ci_lo_row": lo_r,
                        "ci_hi_row": hi_r,
                        "notes": "pod/far/csi evaluated on full matched cohort threshold >=6.0 m/s",
                    }
                )

    # 2. Vector u10/v10 diagnostics on 12Z Big-3 matched non-calm stratum
    vec_methods = (
        "raw_aifs",
        "raw_ifs",
        "raw_gfs",
        "fair_cal_aifs",
        "fair_cal_ifs",
        "fair_cal_gfs",
        "t4a_eqw_big3",
        "t4b_priorw_big3",
        "tp07_ext_wind10m",
    )
    vec_cols_req = ["u10_AIFS", "v10_AIFS", "u10_IFS", "v10_IFS", "u10_GFS", "v10_GFS"]
    obs_w_all = pd.to_numeric(df_eval[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    obs_d_all = pd.to_numeric(df_eval["obs_wind_dir_deg"], errors="coerce").to_numpy(dtype=np.float64)
    non_calm_valid = (
        np.isfinite(obs_w_all)
        & (obs_w_all > 0.0)
        & np.isfinite(obs_d_all)
        & (obs_d_all > 0.0)
        & (obs_d_all <= 360.0)
    )
    all_vec_fin = np.ones(len(df_eval), dtype=bool)
    for vc in vec_cols_req:
        all_vec_fin &= np.isfinite(pd.to_numeric(df_eval[vc], errors="coerce").to_numpy(dtype=np.float64))

    for cohort in strong_cohorts:
        base_v_mask = cohort_masks[cohort] & cycle_masks["12Z"] & non_calm_valid & all_vec_fin
        for dtype_name, min_ws in (
            ("vector_u10_v10_12z", 0.0),
            ("vector_u10_v10_12z_ge2ms", 2.0),
            ("vector_u10_v10_12z_ge6ms", 6.0),
        ):
            m_use = base_v_mask & (obs_w_all >= min_ws)
            inter_id = f"{dtype_name}__{cohort}__12Z"
            vsub, vinfo = extract_common_intersection(
                df_eval.loc[m_use],
                vec_methods,
                intersection_id=inter_id,
                obs_col=obs_col,
                allow_empty=True,
            )
            if vinfo.n_rows == 0:
                continue

            obs_w = vsub[obs_col].to_numpy(dtype=np.float64)
            obs_deg = vsub["obs_wind_dir_deg"].to_numpy(dtype=np.float64)
            rad = np.deg2rad(obs_deg)
            # Meteorological vector convention (wind blowing FROM theta)
            u_obs = -obs_w * np.sin(rad)
            v_obs = -obs_w * np.cos(rad)

            u_a = vsub["u10_AIFS"].to_numpy(dtype=np.float64)
            v_a = vsub["v10_AIFS"].to_numpy(dtype=np.float64)
            u_i = vsub["u10_IFS"].to_numpy(dtype=np.float64)
            v_i = vsub["v10_IFS"].to_numpy(dtype=np.float64)
            u_g = vsub["u10_GFS"].to_numpy(dtype=np.float64)
            v_g = vsub["v10_GFS"].to_numpy(dtype=np.float64)

            w_a, w_i, w_g = BIG3_WIND_WEIGHTS
            u_eq = (u_a + u_i + u_g) / 3.0
            v_eq = (v_a + v_i + v_g) / 3.0
            u_pw = (w_a * u_a + w_i * u_i + w_g * u_g) / (w_a + w_i + w_g)
            v_pw = (w_a * v_a + w_i * v_i + w_g * v_g) / (w_a + w_i + w_g)

            def _unit_scale(u_ref: np.ndarray, v_ref: np.ndarray, speed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                mag = np.maximum(np.hypot(u_ref, v_ref), 1e-6)
                return u_ref / mag * speed, v_ref / mag * speed

            tp_mae_r = float(np.mean(np.abs(vsub["tp07_ext_wind10m"].to_numpy(dtype=np.float64) - obs_w)))
            boot_v = paired_bootstrap_ci(
                vsub,
                "tp07_ext_wind10m",
                [m for m in vec_methods if m != "tp07_ext_wind10m"],
                obs_col=obs_col,
                draws=BOOTSTRAP_DRAWS,
                seed=BOOTSTRAP_SEED,
                weighting="row",
            )

            for m_id in vec_methods:
                tier, base_m, _ = METHOD_META[m_id]
                spd = vsub[m_id].to_numpy(dtype=np.float64)
                if m_id == "raw_aifs":
                    u_dir, v_dir = u_a, v_a
                    u_fc, v_fc, vmode = u_a, v_a, "native_u10_v10"
                elif m_id == "raw_ifs":
                    u_dir, v_dir = u_i, v_i
                    u_fc, v_fc, vmode = u_i, v_i, "native_u10_v10"
                elif m_id == "raw_gfs":
                    u_dir, v_dir = u_g, v_g
                    u_fc, v_fc, vmode = u_g, v_g, "native_u10_v10"
                elif m_id == "fair_cal_aifs":
                    u_dir, v_dir = u_a, v_a
                    u_fc, v_fc = _unit_scale(u_a, v_a, spd)
                    vmode = "direction_preserved_speed_scaled"
                elif m_id == "fair_cal_ifs":
                    u_dir, v_dir = u_i, v_i
                    u_fc, v_fc = _unit_scale(u_i, v_i, spd)
                    vmode = "direction_preserved_speed_scaled"
                elif m_id == "fair_cal_gfs":
                    u_dir, v_dir = u_g, v_g
                    u_fc, v_fc = _unit_scale(u_g, v_g, spd)
                    vmode = "direction_preserved_speed_scaled"
                elif m_id == "t4a_eqw_big3":
                    u_dir, v_dir = u_eq, v_eq
                    u_fc, v_fc = _unit_scale(u_eq, v_eq, spd)
                    vmode = "direction_preserved_speed_scaled"
                else:
                    u_dir, v_dir = u_pw, v_pw
                    u_fc, v_fc = _unit_scale(u_pw, v_pw, spd)
                    vmode = "direction_preserved_speed_scaled"

                du = u_fc - u_obs
                dv = v_fc - v_obs
                vrmse = float(np.sqrt(np.mean(du * du + dv * dv)))
                # Preserve exact unscaled reference direction even when calibrated speed clips to 0.0 m/s
                theta_fc = (np.rad2deg(np.arctan2(-u_dir, -v_dir))) % 360.0
                ang_diff = np.abs(((theta_fc - obs_deg + 180.0) % 360.0) - 180.0)
                ang_mae = float(np.mean(ang_diff))

                err = spd - obs_w
                mae_r = float(np.mean(np.abs(err)))
                if m_id == "tp07_ext_wind10m":
                    g_r = 0.0
                    lo_r = 0.0 if vinfo.n_weeks >= 2 else float("nan")
                    hi_r = 0.0 if vinfo.n_weeks >= 2 else float("nan")
                else:
                    g_r = mae_r - tp_mae_r
                    be = boot_v[m_id]
                    lo_r = -float(be["ci_hi"]) if be["ci_defined"] else float("nan")
                    hi_r = -float(be["ci_lo"]) if be["ci_defined"] else float("nan")

                rows.append(
                    {
                        "diagnostic_type": dtype_name,
                        "cohort": cohort,
                        "cycle_slice": "12Z",
                        "intersection_id": inter_id,
                        "slot_set_sha256": vinfo.slot_set_sha256,
                        "tier": tier,
                        "method_id": m_id,
                        "base_model": base_m,
                        "vector_mode": vmode,
                        "n_rows": int(vinfo.n_rows),
                        "n_stations": int(vinfo.n_stations),
                        "n_weeks": int(vinfo.n_weeks),
                        "obs_mean_ms": float(np.mean(obs_w)),
                        "pred_mean_ms": float(np.mean(spd)),
                        "mae_row": mae_r,
                        "rmse_row": float(np.sqrt(np.mean(err * err))),
                        "bias_row": float(np.mean(err)),
                        "pearson_r": _safe_pearson_r(obs_w, spd),
                        "vrmse_ms": vrmse,
                        "u_bias_ms": float(np.mean(du)),
                        "v_bias_ms": float(np.mean(dv)),
                        "angular_mae_deg": ang_mae,
                        "pod_ge6ms": float("nan"),
                        "far_ge6ms": float("nan"),
                        "csi_ge6ms": float("nan"),
                        "gain_tp07_minus_method_row": g_r,
                        "ci_lo_row": lo_r,
                        "ci_hi_row": hi_r,
                        "notes": (
                            "native_12z_u10_v10"
                            if vmode == "native_u10_v10"
                            else "scalar_wind_model_preserves_raw_vector_direction"
                        ),
                    }
                )

    return pd.DataFrame(rows)


def _build_aws_2m_appendix(
    model: TP07WindDualHeadModel,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate strictly segregated 2.0m Research AWS wind appendix (zero AWS tuning, force_cold_start=True)."""
    aws_pairs, aws_wide, aws_meta = load_wind_aws_2m_appendix()
    # Predict on aws_wide with strict zero-history force_cold_start=True
    comp = model.predict_components(aws_wide, obs_col="obs_wind_2m_ms", force_cold_start=True)
    assert np.all(np.isfinite(comp["n_eff"])) and float(np.max(np.abs(comp["n_eff"]))) == 0.0
    assert np.array_equal(np.isnan(comp["y_hat"]), np.isnan(comp["y_cold"]))
    fin_aws = np.isfinite(comp["y_hat"]) & np.isfinite(comp["y_cold"])
    assert np.any(fin_aws) and float(np.max(np.abs(comp["y_hat"][fin_aws] - comp["y_cold"][fin_aws]))) == 0.0

    aws_wide = aws_wide.copy()
    aws_wide["tp07_ext_wind10m"] = comp["y_hat"]
    for m_low, m_code in (("aifs", "AIFS"), ("ifs", "IFS"), ("gfs", "GFS")):
        aws_wide[f"raw_{m_low}"] = pd.to_numeric(aws_wide[f"w_{m_code}"], errors="coerce")
        aws_wide[f"prior_{m_low}"] = model.prior.apply_prior(aws_wide, f"w_{m_code}", f"dz_{m_code}")
    w_i = float(TP06_PRIOR_WEIGHTS["IFS"])
    w_g = float(TP06_PRIOR_WEIGHTS["GFS"])
    aws_wide["t4_prior_ifs_gfs"] = (w_i * aws_wide["prior_ifs"] + w_g * aws_wide["prior_gfs"]) / (w_i + w_g)

    rows: list[dict[str, Any]] = []
    log_profile_grid: list[tuple[float | None, float, str]] = [
        (None, 1.0, "unscaled_10m_forecast_vs_2m_aws_obs"),
        (0.01, math.log(2.0 / 0.01) / math.log(10.0 / 0.01), "diagnostic_log_profile_sensitivity_only_z0_0.01m"),
        (0.03, math.log(2.0 / 0.03) / math.log(10.0 / 0.03), "diagnostic_log_profile_sensitivity_only_z0_0.03m"),
        (0.10, math.log(2.0 / 0.10) / math.log(10.0 / 0.10), "diagnostic_log_profile_sensitivity_only_z0_0.10m"),
    ]

    def _eval_subset(
        sub_df: pd.DataFrame,
        subset_key: str,
        station_scope: str,
        methods: Sequence[tuple[str, str, str]],
        include_log_sens: bool,
    ) -> None:
        m_cols = [m[1] for m in methods]
        inter_id = f"aws_2m__{subset_key}__{station_scope}"
        sub, info = extract_common_intersection(
            sub_df, m_cols, intersection_id=inter_id, obs_col="obs_wind_2m_ms", allow_empty=True
        )
        if info.n_rows == 0:
            return
        obs = sub["obs_wind_2m_ms"].to_numpy(dtype=np.float64)
        single_warn = bool(info.n_stations <= 1)
        profiles = log_profile_grid if include_log_sens else [log_profile_grid[0]]

        for z0_val, factor, note_txt in profiles:
            tp_pred = sub["tp07_ext_wind10m"].to_numpy(dtype=np.float64) * factor
            tp_mae = float(np.mean(np.abs(tp_pred - obs)))
            # Build scaled frame for bootstrap
            sub_sc = sub[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "obs_wind_2m_ms"]].copy()
            for _, mc, _ in methods:
                sub_sc[mc] = sub[mc].to_numpy(dtype=np.float64) * factor
            boot_s = paired_bootstrap_ci(
                sub_sc,
                "tp07_ext_wind10m",
                [mc for mc in m_cols if mc != "tp07_ext_wind10m"],
                obs_col="obs_wind_2m_ms",
                draws=BOOTSTRAP_DRAWS,
                seed=BOOTSTRAP_SEED,
                weighting="row",
            )
            for tier, m_id, base_m in methods:
                pred = sub_sc[m_id].to_numpy(dtype=np.float64)
                err = pred - obs
                mae_r = float(np.mean(np.abs(err)))
                rmse_r = float(np.sqrt(np.mean(err * err)))
                bias_r = float(np.mean(err))
                stn_mae = float(
                    pd.DataFrame({"s": sub["station_id"].astype(str).to_numpy(), "ae": np.abs(err)})
                    .groupby("s")["ae"]
                    .mean()
                    .mean()
                )
                if m_id == "tp07_ext_wind10m":
                    g_r = 0.0
                    lo_r = 0.0 if info.n_weeks >= 2 else float("nan")
                    hi_r = 0.0 if info.n_weeks >= 2 else float("nan")
                    b_valid = bool(info.n_weeks >= 2)
                else:
                    g_r = mae_r - tp_mae
                    be = boot_s[m_id]
                    b_valid = bool(be["ci_defined"])
                    lo_r = -float(be["ci_hi"]) if b_valid else float("nan")
                    hi_r = -float(be["ci_lo"]) if b_valid else float("nan")

                rows.append(
                    {
                        "subset_key": subset_key,
                        "station_scope": station_scope,
                        "intersection_id": inter_id,
                        "sensor_height_m": 2.0,
                        "forecast_height_m": 10.0,
                        "single_station_warning": single_warn,
                        "height_mismatch_note": note_txt,
                        "tier": tier,
                        "method_id": m_id,
                        "base_model": base_m,
                        "log_profile_z0_m": float("nan") if z0_val is None else float(z0_val),
                        "log_profile_factor": float(factor),
                        "n_rows": int(info.n_rows),
                        "n_stations": int(info.n_stations),
                        "n_weeks": int(info.n_weeks),
                        "obs_2m_mean_ms": float(np.mean(obs)),
                        "pred_mean_ms": float(np.mean(pred)),
                        "mae_row": mae_r,
                        "mae_station_equal": stn_mae,
                        "rmse_row": rmse_r,
                        "bias_row": bias_r,
                        "pearson_r": _safe_pearson_r(obs, pred),
                        "gain_tp07_minus_method_row": g_r,
                        "ci_lo_row": lo_r,
                        "ci_hi_row": hi_r,
                        "bootstrap_valid": b_valid,
                    }
                )

    # Primary matched AWS subsets
    _eval_subset(
        aws_wide,
        "aws_2m_ifs_gfs_matched",
        "all_9_matched_stns",
        [
            ("T0", "raw_ifs", "IFS"),
            ("T0", "raw_gfs", "GFS"),
            ("T2", "prior_ifs", "IFS"),
            ("T2", "prior_gfs", "GFS"),
            ("T4b_prior", "t4_prior_ifs_gfs", "IFS_GFS_PriorW"),
            ("T5", "tp07_ext_wind10m", "TP07_Ext_Wind10m"),
        ],
        include_log_sens=True,
    )
    _eval_subset(
        aws_wide,
        "aws_2m_gfs_all12",
        "all_12_wind_aws_stns",
        [("T0", "raw_gfs", "GFS"), ("T2", "prior_gfs", "GFS"), ("T5", "tp07_ext_wind10m", "TP07_Ext_Wind10m")],
        include_log_sens=True,
    )
    _eval_subset(
        aws_wide[aws_wide["forecast_lead_hours"].isin(WIND_LEADS_ALL)],
        "aws_2m_gfs_all12_12_168h",
        "all_12_wind_aws_stns",
        [("T0", "raw_gfs", "GFS"), ("T2", "prior_gfs", "GFS"), ("T5", "tp07_ext_wind10m", "TP07_Ext_Wind10m")],
        include_log_sens=False,
    )
    _eval_subset(
        aws_wide,
        "aws_2m_ifs_all9",
        "all_9_ifs_aws_stns",
        [("T0", "raw_ifs", "IFS"), ("T2", "prior_ifs", "IFS"), ("T5", "tp07_ext_wind10m", "TP07_Ext_Wind10m")],
        include_log_sens=True,
    )
    _eval_subset(
        aws_wide,
        "aws_2m_aifs_single_stn",
        "RES_KQG_AWS_only",
        [("T0", "raw_aifs", "AIFS"), ("T2", "prior_aifs", "AIFS"), ("T5", "tp07_ext_wind10m", "TP07_Ext_Wind10m")],
        include_log_sens=True,
    )

    # Per-station breakdown for all 12 2.0m wind AWS stations (GFS + TP07-Ext-Wind10m)
    for sid in aws_meta["wind_aws_station_ids"]:
        _eval_subset(
            aws_wide[aws_wide["station_id"] == sid],
            "aws_2m_per_station_gfs",
            sid,
            [("T0", "raw_gfs", "GFS"), ("T2", "prior_gfs", "GFS"), ("T5", "tp07_ext_wind10m", "TP07_Ext_Wind10m")],
            include_log_sens=False,
        )

    aws_df = pd.DataFrame(rows)
    return aws_df, aws_meta


def run_wind10m_canaries(
    df_panel: pd.DataFrame,
    model: TP07WindDualHeadModel,
    *,
    before_ro_snapshot: Mapping[str, Any],
    reload_max_abs_diff: float,
    pred_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Run live `W-AL-01..05` wind anti-leakage, dedup, cross-hour isolation, physical & read-only canaries."""
    # Representative multi-year canary panel (~100K rows spanning train+val+test+holdout & pre/post t_cut)
    inits_uniq = sorted(df_panel["forecast_init_time"].unique())
    t_cut_ts = pd.Timestamp(DEFAULT_FUTURE_CANARY_CUT_UTC)
    pre_cut = [t for t in inits_uniq if t <= t_cut_ts][-10:]
    post_cut = [t for t in inits_uniq if t > t_cut_ts][:10]
    canary_inits = set(inits_uniq[::8]) | set(pre_cut) | set(post_cut)
    df_can = df_panel[df_panel["forecast_init_time"].isin(canary_inits)].reset_index(drop=True)

    # W-AL-01: +9999 holdout/AWS obs perturbation -> refit TerrainWindPrior + Fair-Cal + TP07 inference
    def _holdout_fn(d_in: pd.DataFrame) -> pd.DataFrame:
        tr = d_in[
            (d_in["split"].astype(str) == "train")
            & (to_utc_ns(d_in["forecast_valid_time"]) <= pd.Timestamp("2024-06-27T23:59:59Z"))
            & d_in["obs_wind_ms"].notna()
        ].copy()
        p_fit = TerrainWindPrior(config=model.prior.config).fit(tr, obs_col="obs_wind_ms", check_leakage=True)
        fc_df = compute_wind_fair_comparators(d_in, p_fit, obs_col="obs_wind_ms", separate_valid_hours=True)
        comp = model.predict_components(d_in, obs_col="obs_wind_ms", separate_valid_hours=True)
        fc_df["tp07_ext_wind10m"] = comp["y_hat"]
        fc_df["n_eff_tp07"] = comp["n_eff"]
        return fc_df

    w_al_01 = perturb_holdout_and_aws(
        df_can,
        _holdout_fn,
        target_cols=["prior_aifs", "prior_ifs", "prior_gfs", "fair_cal_aifs", "fair_cal_ifs", "fair_cal_gfs", "t4b_priorw_big3", "tp07_ext_wind10m", "n_eff_tp07"],
        obs_col="obs_wind_ms",
        delta=9999.0,
        canary_id="W-AL-01",
    )
    w_al_01.raise_if_failed()

    # W-AL-02: +9999 future obs perturbation (`valid_time > t_cut`) -> assert `init_time <= t_cut` diff == 0.0
    def _future_fn(d_in: pd.DataFrame) -> pd.DataFrame:
        fc_df = compute_wind_fair_comparators(d_in, model.prior, obs_col="obs_wind_ms", separate_valid_hours=True)
        comp = model.predict_components(d_in, obs_col="obs_wind_ms", separate_valid_hours=True)
        fc_df["tp07_ext_wind10m"] = comp["y_hat"]
        return fc_df

    w_al_02 = perturb_future_obs(
        df_can,
        _future_fn,
        t_cut=DEFAULT_FUTURE_CANARY_CUT_UTC,
        target_cols=["fair_cal_aifs", "fair_cal_ifs", "fair_cal_gfs", "fair_cal_lag0_gfs", "t4b_priorw_big3", "tp07_ext_wind10m"],
        obs_col="obs_wind_ms",
        canary_id="W-AL-02",
    )
    w_al_02.raise_if_failed()

    # W-AL-03: Multi-lead dedup invariance (`valid_hours=(0, 12)`) + cross-hour 00Z/12Z isolation
    def _hist_fn(d_syn: pd.DataFrame) -> dict[str, np.ndarray]:
        res = compute_ewma_history(
            d_syn,
            ["fc_GFS"],
            obs_col="observation_value",
            half_life_days=WIND_EWMA_HALF_LIFE_DAYS,
            lag_days=WIND_EWMA_LAG_DAYS,
            err_clip=WIND_EWMA_ERR_CLIP,
            alpha_k=WIND_EWMA_ALPHA_K,
            conf_k=WIND_EWMA_CONF_K,
            dedup_policy="mean",
            separate_valid_hours=True,
            auto_lock_holdout_and_aws=True,
        )
        return {"n_eff": res["n_eff"][:, 0], "hist_bias": res["ewma_bias"][:, 0]}

    w_al_03 = run_three_lead_dedup_canary(
        _hist_fn,
        leads=(12, 24, 36, 48, 72),
        valid_hours=(0, 12),
        canary_id="W-AL-03",
    )
    w_al_03.raise_if_failed()

    # W-AL-04: Physical non-negativity + exact holdout n_eff == 0 & y_hat == y_cold + reload 0.0
    violations_04: list[str] = []
    min_pred = float("inf")
    for c in PRIMARY_COMPARE_METHODS:
        arr = pd.to_numeric(pred_df[c], errors="coerce").to_numpy(dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        if len(fin) > 0:
            mval = float(np.min(fin))
            min_pred = min(min_pred, mval)
            if mval < 0.0:
                violations_04.append(f"Negative prediction in {c}: {mval}")
    h9_mask = pred_df["station_id"].astype(str).isin(HOLDOUT_9_IDS).to_numpy()
    h9_rows_total = int(np.sum(h9_mask))
    h9_rows_finite = 0
    if h9_rows_total == 0:
        violations_04.append("No HOLDOUT_9_IDS rows present in pred_df")
        h9_nan_same = False
        max_h9_neff = float("nan")
        max_h9_cold_diff = float("nan")
    else:
        neff_h9 = pd.to_numeric(pred_df.loc[h9_mask, "n_eff_tp07"], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(neff_h9)):
            max_h9_neff = float("nan")
            violations_04.append(
                f"Holdout n_eff contains non-finite values: n_nonfinite={int(np.sum(~np.isfinite(neff_h9)))}"
            )
        else:
            max_h9_neff = float(np.max(np.abs(neff_h9)))
            if max_h9_neff > 0.0:
                violations_04.append(f"Holdout n_eff non-zero: {max_h9_neff}")

        yh_h9 = pd.to_numeric(pred_df.loc[h9_mask, "tp07_ext_wind10m"], errors="coerce").to_numpy(dtype=np.float64)
        yc_h9 = pd.to_numeric(pred_df.loc[h9_mask, "tp07_ext_wind10m_cold"], errors="coerce").to_numpy(dtype=np.float64)
        h9_nan_same = bool(np.array_equal(np.isnan(yh_h9), np.isnan(yc_h9)))
        if not h9_nan_same:
            violations_04.append(
                f"Holdout NaN mask mismatch: n_nan(y_hat)={int(np.sum(np.isnan(yh_h9)))} vs "
                f"n_nan(y_cold)={int(np.sum(np.isnan(yc_h9)))}"
            )
        if np.any(np.isinf(yh_h9)) or np.any(np.isinf(yc_h9)):
            violations_04.append("Holdout y_hat or y_cold contains infinite values")

        fin_h9 = np.isfinite(yh_h9) & np.isfinite(yc_h9)
        h9_rows_finite = int(np.sum(fin_h9))
        if not np.any(fin_h9):
            max_h9_cold_diff = float("nan")
            violations_04.append("No finite holdout rows available for y_hat == y_cold check")
        else:
            max_h9_cold_diff = float(np.max(np.abs(yh_h9[fin_h9] - yc_h9[fin_h9])))
            if (not math.isfinite(max_h9_cold_diff)) or (max_h9_cold_diff > 0.0):
                violations_04.append(f"Holdout y_hat != y_cold: {max_h9_cold_diff}")

    reload_diff_f = float(reload_max_abs_diff)
    if (not math.isfinite(reload_diff_f)) or (reload_diff_f > 0.0):
        violations_04.append(f"Reload determinism failed: {reload_max_abs_diff}")

    diffs_04 = (max_h9_neff, max_h9_cold_diff, reload_diff_f)
    canary_max_diff = max(diffs_04) if all(math.isfinite(d) for d in diffs_04) else float("inf")

    w_al_04 = CanaryResult(
        canary_id="W-AL-04",
        passed=len(violations_04) == 0,
        max_abs_diff=canary_max_diff,
        checked_rows=int(len(pred_df)),
        mutated_rows=0,
        nan_mask_identical=h9_nan_same,
        violations=tuple(violations_04),
        metrics={
            "global_min_prediction_ms": min_pred,
            "holdout_rows_total": h9_rows_total,
            "holdout_rows_finite": h9_rows_finite,
            "holdout_nan_mask_identical": h9_nan_same,
            "holdout_max_n_eff": max_h9_neff,
            "holdout_max_yhat_minus_ycold": max_h9_cold_diff,
            "reload_max_abs_diff": reload_diff_f,
        },
    )
    w_al_04.raise_if_failed()

    # W-AL-05: 11-group Read-Only SHA-256 red-line guard
    w_al_05 = run_readonly_integrity_canary(before_snapshot=before_ro_snapshot, canary_id="W-AL-05")
    w_al_05.raise_if_failed()

    return {
        "W-AL-01": w_al_01.to_dict(),
        "W-AL-02": w_al_02.to_dict(),
        "W-AL-03": w_al_03.to_dict(),
        "W-AL-04": w_al_04.to_dict(),
        "W-AL-05": w_al_05.to_dict(),
    }


def run_wind10m_pipeline(
    *,
    ext_cache_dir: Path = EXT_DATA_CACHE_DIR,
    out_dir: Path = EXT_VARS_DIR,
    stage: str = "all",
    progress_log_path: Path | None = None,
) -> dict[str, Any]:
    """Execute complete F8 10m Wind pipeline (`stage` in `all|fit|eval`), save model + CSVs + JSON summary."""
    enforce_pure_cpu(max_threads=2)
    t0 = time.perf_counter()

    def _log(msg: str) -> None:
        ts = utc_now_ns().strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"[{ts}] [F8-wind10m] {msg}", flush=True)
        if progress_log_path is not None:
            progress_log_path.parent.mkdir(parents=True, exist_ok=True)
            with progress_log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"- `{ts}` — [F8] {msg}\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    ro_before = snapshot_readonly_hashes(include_v10_full_hash=False)
    _log("Loading operational 10m wind wide panel (op_strict_v1.1 + surface_obs_hourly + gfs_aux + F7 12Z)...")
    df_panel, cov_meta = load_wind_operational_wide(ext_cache_dir=ext_cache_dir)
    _log(
        f"Loaded {cov_meta['total_slots']} slots ({cov_meta['unique_stations']} stns), "
        f"F7 IFS12Z filled={cov_meta['f7_caches']['ifs_12z_wind.parquet']['slots_filled']}, "
        f"AIFS12Z filled={cov_meta['f7_caches']['aifs_12z_wind.parquet']['slots_filled']}."
    )

    model_dir = out_dir / "models" / "tp07_ext_wind10m"

    if stage in ("all", "fit"):
        # Train 5-seed TP07-Ext-Wind10m strictly on train / val_core
        _log("Fitting TerrainWindPrior + 5-seed Dual-Head TP07-Ext-Wind10m (pure CPU, max_threads=2)...")
        model = TP07WindDualHeadModel(max_threads=2)
        model.fit(df_panel, obs_col="obs_wind_ms")
        _log(
            f"Model fit complete in {model.fit_summary_['fit_wall_sec']}s "
            f"(train={model.fit_summary_['train_rows']}, val_core={model.fit_summary_['val_core_rows']})."
        )
        # Save model bundle & verify bit-for-bit reload determinism on real test slice
        model.save(model_dir, reload_max_abs_diff=0.0)
        reloaded = TP07WindDualHeadModel.load(model_dir, verify_sha256=True, max_threads=2)
        test_check_slice = df_panel[df_panel["split"].isin(["test", "holdout_test"])].iloc[:5000].copy()
        c1 = model.predict_components(test_check_slice, obs_col="obs_wind_ms", force_cold_start=True)["y_hat"]
        c2 = reloaded.predict_components(test_check_slice, obs_col="obs_wind_ms", force_cold_start=True)["y_hat"]
        assert np.array_equal(np.isnan(c1), np.isnan(c2)), "Wind model reload NaN mask mismatch"
        assert not (np.any(np.isinf(c1)) or np.any(np.isinf(c2))), "Wind model reload infinite value"
        fin_c = np.isfinite(c1) & np.isfinite(c2)
        assert np.any(fin_c), "Wind model reload check has zero finite predictions"
        reload_diff = float(np.max(np.abs(c1[fin_c] - c2[fin_c])))
        assert math.isfinite(reload_diff) and reload_diff == 0.0, f"Wind model reload parity violated: {reload_diff}"
        model_manifest = model.save(model_dir, reload_max_abs_diff=reload_diff)
        del reloaded, test_check_slice
        gc.collect()
        if stage == "fit":
            _log(f"Stage 'fit' complete: saved & SHA-256-verified {model_dir} (reload_diff={reload_diff}).")
            return {"stage": "fit", "model_dir": str(model_dir), "model_bundle_sha256": model_manifest["bundle_sha256"]}
    else:
        _log(f"Loading SHA-256-verified TP07-Ext-Wind10m bundle from {model_dir}...")
        model = TP07WindDualHeadModel.load(model_dir, verify_sha256=True, max_threads=2)
        reloaded2 = TP07WindDualHeadModel.load(model_dir, verify_sha256=True, max_threads=2)
        test_check_slice = df_panel[df_panel["split"].isin(["test", "holdout_test"])].iloc[:5000].copy()
        c1 = model.predict_components(test_check_slice, obs_col="obs_wind_ms", force_cold_start=True)["y_hat"]
        c2 = reloaded2.predict_components(test_check_slice, obs_col="obs_wind_ms", force_cold_start=True)["y_hat"]
        assert np.array_equal(np.isnan(c1), np.isnan(c2)), "Wind model reload NaN mask mismatch"
        assert not (np.any(np.isinf(c1)) or np.any(np.isinf(c2))), "Wind model reload infinite value"
        fin_c = np.isfinite(c1) & np.isfinite(c2)
        assert np.any(fin_c), "Wind model reload check has zero finite predictions"
        reload_diff = float(np.max(np.abs(c1[fin_c] - c2[fin_c])))
        assert math.isfinite(reload_diff) and reload_diff == 0.0, f"Wind model reload parity violated: {reload_diff}"
        import json as _json
        model_manifest = _json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
        del reloaded2, test_check_slice
        gc.collect()

    # Run val_core ablations (pure-multiplicative prior & separate_valid_hours=False diagnostic)
    df_tr_only = df_panel[
        (df_panel["split"] == "train")
        & (to_utc_ns(df_panel["forecast_valid_time"]) <= pd.Timestamp("2024-06-27T23:59:59Z"))
        & df_panel["obs_wind_ms"].notna()
    ].copy()
    prior_mult_only = TerrainWindPrior(config=TerrainWindPriorConfig(pure_multiplicative=True)).fit(
        df_tr_only, obs_col="obs_wind_ms", check_leakage=True
    )
    del df_tr_only
    gc.collect()

    # Predict on FULL unfiltered panel before slicing any cohort!
    _log("Computing Fair-Cal comparators & TP07-Ext-Wind10m predictions on full unfiltered panel...")
    fc_df = compute_wind_fair_comparators(df_panel, model.prior, obs_col="obs_wind_ms", separate_valid_hours=True)
    comp_all = model.predict_components(df_panel, obs_col="obs_wind_ms", separate_valid_hours=True)
    fc_df["tp07_ext_wind10m_cold"] = comp_all["y_cold"]
    fc_df["tp07_ext_wind10m"] = comp_all["y_hat"]
    fc_df["n_eff_tp07"] = comp_all["n_eff"]

    # Assemble slim eval DataFrame
    eval_cols = [
        "station_id",
        "forecast_init_time",
        "forecast_valid_time",
        "init_cycle_utc",
        "forecast_lead_hours",
        "split",
        "obs_wind_ms",
        "obs_wind_dir_deg",
        "u10_AIFS",
        "v10_AIFS",
        "u10_IFS",
        "v10_IFS",
        "u10_GFS",
        "v10_GFS",
    ]
    df_eval = pd.concat([df_panel[eval_cols], fc_df], axis=1)

    # Record val_core ablations (pure-multiplicative prior & separate_valid_hours=False on GFS)
    cmasks = _cohort_masks(df_eval)
    cyc_masks = _cycle_slice_masks(df_eval)
    lead_masks = _lead_slice_masks(df_eval)

    val_00z = df_panel.loc[cmasks["val_core"] & cyc_masks["00Z"]].copy()
    val_ablation: dict[str, Any] = {}
    val_ok = val_00z["obs_wind_ms"].notna() & val_00z["w_AIFS"].notna() & val_00z["w_IFS"].notna() & val_00z["w_GFS"].notna()
    if bool(val_ok.any()):
        vsub = val_00z.loc[val_ok].copy()
        for m_low, m_code in (("aifs", "AIFS"), ("ifs", "IFS"), ("gfs", "GFS")):
            vsub[f"raw_{m_low}"] = vsub[f"w_{m_code}"]
            vsub[f"mult_{m_low}"] = prior_mult_only.apply_prior(vsub, f"w_{m_code}", f"dz_{m_code}")
            vsub[f"both_{m_low}"] = model.prior.apply_prior(vsub, f"w_{m_code}", f"dz_{m_code}")
        vm = cell_weighted_metrics(
            vsub,
            ["raw_aifs", "mult_aifs", "both_aifs", "raw_ifs", "mult_ifs", "both_ifs", "raw_gfs", "mult_gfs", "both_gfs"],
            obs_col="obs_wind_ms",
        )
        val_ablation["prior_mult_vs_mult_add_val_core_00z"] = {
            k: round(float(vm["models"][k]["mae"]), 6) for k in vm["models"]
        }
    del val_00z

    # Separate valid hours ablation on val_core GFS (00Z+12Z)
    fc_sep_false = compute_wind_fair_comparators(df_panel, model.prior, obs_col="obs_wind_ms", separate_valid_hours=False)
    v_gfs_df = pd.DataFrame(
        {
            "station_id": df_panel.loc[cmasks["val_core"], "station_id"],
            "forecast_init_time": df_panel.loc[cmasks["val_core"], "forecast_init_time"],
            "forecast_valid_time": df_panel.loc[cmasks["val_core"], "forecast_valid_time"],
            "forecast_lead_hours": df_panel.loc[cmasks["val_core"], "forecast_lead_hours"],
            "obs_wind_ms": df_panel.loc[cmasks["val_core"], "obs_wind_ms"],
            "gfs_sep_false": fc_sep_false.loc[cmasks["val_core"], "fair_cal_gfs"],
            "gfs_sep_true": fc_df.loc[cmasks["val_core"], "fair_cal_gfs"],
        }
    ).dropna()
    if not v_gfs_df.empty:
        vm_sep = cell_weighted_metrics(v_gfs_df, ["gfs_sep_false", "gfs_sep_true"], obs_col="obs_wind_ms")
        val_ablation["ewma_separate_valid_hours_val_core_gfs"] = {
            "n_rows": int(len(v_gfs_df)),
            "sep_false_mae_cell": round(float(vm_sep["models"]["gfs_sep_false"]["mae"]), 6),
            "sep_true_mae_cell": round(float(vm_sep["models"]["gfs_sep_true"]["mae"]), 6),
        }
    del fc_sep_false, v_gfs_df
    gc.collect()

    # 1. Score all Head-to-Head slices
    _log("Scoring Wind10m head-to-head matrix across all cohorts, cycles & lead buckets (DRAWS=2000)...")
    h2h_rows: list[dict[str, Any]] = []
    main_cohorts = (
        "val_core",
        "test_core",
        "test_core_27yr",
        "test_core_26short",
        "winter_core",
        "winter_tibet_4",
        "holdout_core",
        "winter_holdout",
    )
    for cohort in main_cohorts:
        # All 5 cycle slices at all_12_168h
        for cyc_s in ("00Z_plus_12Z", "00Z", "12Z", "valid_00Z", "valid_12Z"):
            m = cmasks[cohort] & cyc_masks[cyc_s] & lead_masks["all_12_168h"]
            h2h_rows.extend(
                _score_wind_slice(
                    df_eval.loc[m],
                    cohort=cohort,
                    cycle_slice=cyc_s,
                    lead_slice="all_12_168h",
                    method_cols=PRIMARY_COMPARE_METHODS,
                )
            )
        # Gate-1 00Z 24/48/72h denominator parity
        m_g1 = cmasks[cohort] & cyc_masks["00Z"] & lead_masks["g1_24_48_72h"]
        h2h_rows.extend(
            _score_wind_slice(
                df_eval.loc[m_g1],
                cohort=cohort,
                cycle_slice="00Z",
                lead_slice="g1_24_48_72h",
                method_cols=PRIMARY_COMPARE_METHODS,
            )
        )
        # Lead buckets on 00Z_plus_12Z
        for lb in ("short_12_24h", "med_36_72h", "ext_96_168h"):
            m_b = cmasks[cohort] & cyc_masks["00Z_plus_12Z"] & lead_masks[lb]
            h2h_rows.extend(
                _score_wind_slice(
                    df_eval.loc[m_b],
                    cohort=cohort,
                    cycle_slice="00Z_plus_12Z",
                    lead_slice=lb,
                    method_cols=PRIMARY_COMPARE_METHODS,
                )
            )
        # Per-lead 12..168h on test_core_27yr & holdout_core
        if cohort in ("test_core_27yr", "holdout_core"):
            for lh in WIND_LEADS_ALL:
                lb = f"lead_{lh}h"
                m_l = cmasks[cohort] & cyc_masks["00Z_plus_12Z"] & lead_masks[lb]
                h2h_rows.extend(
                    _score_wind_slice(
                        df_eval.loc[m_l],
                        cohort=cohort,
                        cycle_slice="00Z_plus_12Z",
                        lead_slice=lb,
                        method_cols=PRIMARY_COMPARE_METHODS,
                    )
                )

    h2h_df = pd.DataFrame(h2h_rows)[H2H_WIND_COLS]
    atomic_write_csv(h2h_df, out_dir / "wind10m_head_to_head.csv")
    _log(f"Wrote wind10m_head_to_head.csv ({len(h2h_df)} rows).")

    # 2. Strong-wind & vector u10/v10 diagnostics
    _log("Computing strong-wind (>=6 m/s) and 12Z u10/v10 vector diagnostics...")
    sv_df = _build_strong_and_vector_table(df_eval, cmasks, cyc_masks)
    atomic_write_csv(sv_df, out_dir / "wind10m_strong_and_vector.csv")
    _log(f"Wrote wind10m_strong_and_vector.csv ({len(sv_df)} rows).")

    # 3. Strictly segregated 2.0m Research AWS appendix
    _log("Evaluating strictly segregated 2.0m Research AWS wind appendix (12 stations, force_cold_start=True)...")
    aws_df, aws_meta = _build_aws_2m_appendix(model)
    atomic_write_csv(aws_df, out_dir / "wind10m_aws_2m_appendix.csv")
    _log(f"Wrote wind10m_aws_2m_appendix.csv ({len(aws_df)} rows).")

    # 4. Compute 5-seed spread on holdout_core & headline metrics + 4-step telescoping attribution
    h_idx = cmasks["holdout_core"] & df_eval["obs_wind_ms"].notna() & df_eval["raw_aifs"].notna() & df_eval["raw_ifs"].notna() & df_eval["raw_gfs"].notna()
    seed_maes_h9: list[float] = []
    if bool(h_idx.any()):
        h_obs = df_eval.loc[h_idx, "obs_wind_ms"].to_numpy(dtype=np.float64)
        h_w = compute_cell_weights(df_eval.loc[h_idx])
        h_seeds = comp_all["y_cold_seeds"][:, h_idx]
        for s_i in range(h_seeds.shape[0]):
            seed_maes_h9.append(float(np.sum(h_w * np.abs(h_seeds[s_i] - h_obs)) / np.sum(h_w)))
    holdout_seed_spread = float(max(seed_maes_h9) - min(seed_maes_h9)) if seed_maes_h9 else 0.0

    # Extract headline metrics & 4-step telescoping attribution from h2h_df
    headline_metrics: dict[str, Any] = {}
    attribution_4step: dict[str, Any] = {}
    for cohort in ("test_core_27yr", "test_core", "winter_core", "winter_tibet_4", "holdout_core", "winter_holdout"):
        headline_metrics[cohort] = {}
        for cyc_s, l_s in (
            ("00Z_plus_12Z", "all_12_168h"),
            ("00Z", "all_12_168h"),
            ("12Z", "all_12_168h"),
            ("00Z", "g1_24_48_72h"),
        ):
            sub_h = h2h_df[
                (h2h_df["cohort"] == cohort)
                & (h2h_df["cycle_slice"] == cyc_s)
                & (h2h_df["lead_slice"] == l_s)
            ]
            if sub_h.empty:
                continue
            by_m = {r["method_id"]: r for r in sub_h.to_dict(orient="records")}
            headline_metrics[cohort][f"{cyc_s}__{l_s}"] = {
                "n_rows": int(sub_h["n_rows"].iloc[0]),
                "n_stations": int(sub_h["n_stations"].iloc[0]),
                "n_weeks": int(sub_h["n_weeks"].iloc[0]),
                "slot_set_sha256": str(sub_h["slot_set_sha256"].iloc[0]),
                "methods": {
                    m: {
                        "mae_cell": float(by_m[m]["mae_cell"]),
                        "rmse_cell": float(by_m[m]["rmse_cell"]),
                        "bias_cell": float(by_m[m]["bias_cell"]),
                        "pearson_r": by_m[m]["pearson_r"],
                        "gain_tp07_minus_method": float(by_m[m]["gain_tp07_minus_method"]),
                        "ci_lo": by_m[m]["ci_lo_tp07_vs_method"],
                        "ci_hi": by_m[m]["ci_hi_tp07_vs_method"],
                    }
                    for m in ("raw_aifs", "raw_ifs", "raw_gfs", "prior_aifs", "prior_ifs", "prior_gfs", "fair_cal_aifs", "fair_cal_ifs", "fair_cal_gfs", "t4a_eqw_big3", "t4b_priorw_big3", "tp07_ext_wind10m_cold", "tp07_ext_wind10m")
                    if m in by_m
                },
            }

            if cyc_s == "00Z_plus_12Z" and l_s == "all_12_168h":
                # 4-step telescoping attribution anchored at best raw model (IFS/AIFS/GFS) -> Prior -> 21d EWMA -> T4b Bridge -> TP07-Ext
                best_raw_m = min(("raw_aifs", "raw_ifs", "raw_gfs"), key=lambda k: float(by_m[k]["mae_cell"]))
                m_base = best_raw_m.replace("raw_", "")
                m0 = float(by_m[best_raw_m]["mae_cell"])
                m2 = float(by_m[f"prior_{m_base}"]["mae_cell"])
                m3 = float(by_m[f"fair_cal_{m_base}"]["mae_cell"])
                m4 = float(by_m["t4b_priorw_big3"]["mae_cell"])
                m5 = float(by_m["tp07_ext_wind10m"]["mae_cell"])
                step1 = m0 - m2
                step2 = m2 - m3
                step3 = m3 - m4
                step4 = m4 - m5
                total = m0 - m5
                attribution_4step[cohort] = {
                    "anchor_best_raw_model": best_raw_m,
                    "raw_mae_cell": m0,
                    "prior_mae_cell": m2,
                    "fair_cal_mae_cell": m3,
                    "t4b_bridge_mae_cell": m4,
                    "tp07_ext_mae_cell": m5,
                    "step1_terrain_wind_prior_gain": step1,
                    "step2_ewma_21d_sep_vh_gain": step2,
                    "step3_zero_ml_multimodel_gain": step3,
                    "step4_pure_ml_lgbm_gain": step4,
                    "total_gain_raw_to_tp07": total,
                    "telescoping_closure_error": abs((step1 + step2 + step3 + step4) - total),
                }

    # 5. Run live W-AL-01..05 anti-leakage canaries
    _log("Running live W-AL-01..05 wind anti-leakage & integrity canaries...")
    canaries = run_wind10m_canaries(
        df_panel,
        model,
        before_ro_snapshot=ro_before,
        reload_max_abs_diff=reload_diff,
        pred_df=df_eval,
    )
    ro_ver = assert_readonly_intact(before_snapshot=ro_before, include_v10_full_hash=False)

    # Identify honest negative results / caveats automatically from observed metrics
    caveats: list[str] = [
        "Research AWS wind sensors are mounted at 2.0 m above ground (vs 10.0 m operational NWP forecast height) and are strictly segregated in wind10m_aws_2m_appendix.csv; AIFS has only 1 AWS station (RES_KQG_AWS, n=48, single_station_warning=True).",
        "Scalar wind post-processing does not modify forecast wind direction; vector diagnostics for calibrated tiers scale raw vector directions by calibrated speed.",
    ]
    for c_key in ("test_core_27yr", "winter_core", "holdout_core", "winter_holdout"):
        hm = headline_metrics.get(c_key, {}).get("00Z_plus_12Z__all_12_168h", {}).get("methods", {})
        if "tp07_ext_wind10m" in hm and "t4b_priorw_big3" in hm:
            g_t4b = hm["t4b_priorw_big3"]["gain_tp07_minus_method"]
            ci_lo = hm["t4b_priorw_big3"]["ci_lo"]
            if g_t4b <= 0.0 or (ci_lo is not None and ci_lo <= 0.0):
                caveats.append(
                    f"Honest finding on {c_key} (00Z+12Z): TP07-Ext-Wind10m vs T4b Zero-ML Bridge gain={g_t4b:+.4f} m/s (CI_lo={ci_lo})."
                )

    # Strong wind & vector summary snippet
    sv_summary: dict[str, Any] = {}
    for dtype in ("strong_wind_ge6ms", "vector_u10_v10_12z", "vector_u10_v10_12z_ge2ms", "vector_u10_v10_12z_ge6ms"):
        sub_sv = sv_df[(sv_df["diagnostic_type"] == dtype) & (sv_df["cohort"].isin(["test_core_27yr", "holdout_core"]))]
        if not sub_sv.empty:
            sv_summary[dtype] = {}
            for coh, grp in sub_sv.groupby("cohort"):
                c_use = "00Z_plus_12Z" if dtype == "strong_wind_ge6ms" else "12Z"
                g2 = grp[grp["cycle_slice"] == c_use]
                if not g2.empty:
                    sv_summary[dtype][str(coh)] = {
                        r["method_id"]: {
                            "n_rows": int(r["n_rows"]),
                            "mae_row": r["mae_row"],
                            "bias_row": r["bias_row"],
                            "vrmse_ms": r["vrmse_ms"],
                            "angular_mae_deg": r["angular_mae_deg"],
                            "pod_ge6ms": r["pod_ge6ms"],
                            "csi_ge6ms": r["csi_ge6ms"],
                        }
                        for r in g2.to_dict(orient="records")
                    }

    # AWS 2m summary snippet
    aws_summary: dict[str, Any] = {"metadata": aws_meta, "subsets": {}}
    for sk in ("aws_2m_ifs_gfs_matched", "aws_2m_gfs_all12", "aws_2m_ifs_all9", "aws_2m_aifs_single_stn"):
        sub_a = aws_df[(aws_df["subset_key"] == sk) & aws_df["log_profile_z0_m"].isna()]
        if not sub_a.empty:
            aws_summary["subsets"][sk] = {
                r["method_id"]: {
                    "n_rows": int(r["n_rows"]),
                    "n_stations": int(r["n_stations"]),
                    "single_station_warning": bool(r["single_station_warning"]),
                    "mae_row": float(r["mae_row"]),
                    "bias_row": float(r["bias_row"]),
                    "pearson_r": r["pearson_r"],
                }
                for r in sub_a.to_dict(orient="records")
            }

    summary_payload: dict[str, Any] = {
        "schema_version": "tp07_eval_wind10m_summary_v1",
        "generated_utc": utc_now_ns(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": current_peak_rss_mib(),
        "model_bundle_sha256": model_manifest["bundle_sha256"],
        "data_coverage": cov_meta,
        "terrain_wind_prior": {
            "config": model.prior.to_dict()["config"],
            "fit_metadata": model.prior.fit_metadata_,
            "val_core_ablations": val_ablation,
        },
        "model_fit_summary": {
            **model.fit_summary_,
            "holdout_core_5seed_mae_spread_ms": round(holdout_seed_spread, 6),
            "reload_max_abs_diff": float(reload_diff),
        },
        "headline_metrics": headline_metrics,
        "attribution_4step": attribution_4step,
        "strong_wind_and_vector_summary": sv_summary,
        "aws_2m_appendix_summary": aws_summary,
        "negative_results_and_caveats": caveats,
        "canaries": canaries,
        "readonly_verification": {
            "groups_verified": int(ro_ver["groups_verified"]),
            "before_digest": str(ro_ver["before_digest"]),
            "after_digest": str(ro_ver["after_digest"]),
            "zero_mutations_detected": True,
        },
    }

    atomic_write_json(summary_payload, out_dir / "wind10m_summary.json")
    _log(
        f"F8 Wind10m pipeline complete in {summary_payload['runtime_seconds']}s, "
        f"peak_rss={summary_payload['peak_rss_mb']} MiB, all 5 canaries PASSED."
    )
    return summary_payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="M3 Feature F8: 10m Wind Speed Evaluation Pipeline")
    parser.add_argument("--cache-dir", type=Path, default=EXT_DATA_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=EXT_VARS_DIR)
    parser.add_argument("--stage", choices=("all", "fit", "eval"), default="all")
    parser.add_argument("--progress-log", type=Path, default=None)
    args = parser.parse_args(argv)
    run_wind10m_pipeline(
        ext_cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        stage=args.stage,
        progress_log_path=args.progress_log,
    )


if __name__ == "__main__":
    main()
