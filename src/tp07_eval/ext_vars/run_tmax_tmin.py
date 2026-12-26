"""End-to-end runner for M3 Feature F9 — Day 1–3 Daily `Tmax` & `Tmin` Dual-Rubric Evaluation.

Produces inside `/home/antigravity/tp_weather_07_eval/artifacts/ext_vars/`:
- `tmax_tmin_head_to_head.csv` (BOTH Primary Official Daily Extrema & Secondary 4-Step `Tmax4/Tmin4`)
- `tmax_tmin_summary.json` (RFC 8259, priors, crossing diagnostics, `M3-AL-01..06` canaries, caveats)
- `models/tp07_ext_tmax/` & `models/tp07_ext_tmin/` (5-seed bundles + priors + `manifest.json` + `SHA256SUMS`)
- Top-level `artifacts/ext_vars/SHA256SUMS` covering EVERY deliverable file recursively under `artifacts/ext_vars/`.
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.data.history import compute_ewma_history, compute_tp06_equal_weight_history
from tp07.models.cold_head import compute_cell_weights
from tp07_eval.common.canaries import (
    CanaryResult,
    perturb_future_obs,
    perturb_holdout_and_aws,
    run_readonly_integrity_canary,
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
    to_utc_ns,
    write_dir_sha256sums,
)
from tp07_eval.common.readonly_guard import assert_readonly_intact, snapshot_readonly_hashes
from tp07_eval.common.scoring_utils import (
    cell_weighted_metrics,
    extract_common_intersection,
    paired_bootstrap_ci,
)
from tp07_eval.ext_vars.backfill_common import current_peak_rss_mib, utc_now_ns
from tp07_eval.ext_vars.tmax_tmin_data import (
    DAILY_TRAIN_TARGET_MAX_UTC,
    extrema_obs_availability,
    load_tmax_tmin_daily_panel,
)
from tp07_eval.ext_vars.tmax_tmin_model import (
    DAILY_EWMA_ALPHA_K,
    DAILY_EWMA_CONF_K,
    DAILY_EWMA_ERR_CLIP,
    DAILY_EWMA_HALF_LIFE_DAYS,
    DAILY_EWMA_LAG_DAYS,
    TP07ExtremaDualHeadModel,
    compute_extrema_prior_state,
    finalize_variable_dual_rubric_manifest,
    load_variable_dual_rubric_bundle,
    save_single_rubric_submodel,
    save_variable_dual_rubric_bundle,
)
from tp07_eval.ext_vars.tmax_tmin_prior import (
    DailyExtremaLapsePrior,
    Seasonal6hToContOffsetPrior,
)

_W_AIFS = float(TP06_PRIOR_WEIGHTS["AIFS"])
_W_IFS = float(TP06_PRIOR_WEIGHTS["IFS"])
_W_GFS = float(TP06_PRIOR_WEIGHTS["GFS"])

TMAX_TMIN_H2H_COLS: list[str] = [
    "variable",
    "rubric",
    "cohort",
    "cycle_slice",
    "forecast_day_slice",
    "intersection_id",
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
    "corr_r",
    "hist_cov_pct",
    "median_n_eff",
    "gain_tp07_vs_method",
    "gain_pct_tp07_vs_method",
    "ci_lo_tp07_vs_method",
    "ci_hi_tp07_vs_method",
    "ci_defined",
    "bootstrap_draws",
    "tp07_stns_improved",
    "tp07_stns_worse",
    "tp07_stns_tied",
    "gain_vs_own_raw",
    "low_sample_warning",
    "notes",
]

OFFICIAL_METHOD_META: dict[str, tuple[str, str, bool, str]] = {
    "raw_ifs": ("T0", "IFS", True, "native_3h_mx2t3_mn2t3"),
    "raw_gfs": ("T0", "GFS", True, "native_6h_tmax_tmin"),
    "raw_aifs": ("T0", "AIFS", True, "proxy_6h_sampling_no_native_mx2t"),
    "t2_prior_ifs": ("T2", "IFS", False, "native_3h_plus_lapse_prior"),
    "t2_prior_gfs": ("T2", "GFS", False, "native_6h_plus_lapse_prior"),
    "t2_prior_aifs": ("T2", "AIFS", False, "proxy_6h_sampling_plus_lapse_prior"),
    "t2_prior_aifs_debias6h": ("T2_debias6h", "AIFS", False, "pure_nwp_train_delta6h_debias"),
    "fair_cal_ifs": ("T3a", "IFS", True, "native_3h_plus_prior_plus_21d_ewma"),
    "fair_cal_gfs": ("T3a", "GFS", True, "native_6h_plus_prior_plus_21d_ewma"),
    "fair_cal_aifs": ("T3a", "AIFS", True, "proxy_6h_sampling_plus_prior_plus_21d_ewma"),
    "t3c_box21_ifs": ("T3c", "IFS", False, "literal_21d_boxcar_shrunk"),
    "t3c_box21_gfs": ("T3c", "GFS", False, "literal_21d_boxcar_shrunk"),
    "t3c_box21_aifs": ("T3c", "AIFS", False, "literal_21d_boxcar_shrunk_proxy_6h"),
    "t3d_lag0_ifs": ("T3d", "IFS", False, "diagnostic_lag0_realtime_sensitivity"),
    "t3d_lag0_gfs": ("T3d", "GFS", False, "diagnostic_lag0_realtime_sensitivity"),
    "t3d_lag0_aifs": ("T3d", "AIFS", False, "diagnostic_lag0_realtime_sensitivity_proxy_6h"),
    "t4_native_ifs_gfs": ("T4_native", "IFS_GFS_PriorW", True, "zero_ml_native_only_bridge_20_6"),
    "t4a_eqw_big3": ("T4a", "Big3_EqW", True, "zero_ml_eqw_bridge_incl_aifs6h"),
    "t4b_priorw_big3": ("T4b", "Big3_PriorW", False, "zero_ml_priorw_bridge_raw_aifs6h"),
    "t4b_priorw_big3_debias6h": ("T4b_debias6h", "Big3_PriorW_Debias6h", True, "zero_ml_priorw_bridge_nwp_debias6h"),
    "tp07_ext_cold": ("T5_cold", "TP07_Ext", False, "cold_head_only_diagnostic"),
    "tp07_ext": ("T5", "TP07_Ext", True, "dual_head_5seed"),
}

SYN4_METHOD_META: dict[str, tuple[str, str, bool, str]] = {
    "raw_ifs": ("T0", "IFS", True, "symmetric_4step_06_24z"),
    "raw_gfs": ("T0", "GFS", True, "symmetric_4step_06_24z"),
    "raw_aifs": ("T0", "AIFS", True, "symmetric_4step_06_24z"),
    "t2_prior_ifs": ("T2", "IFS", False, "symmetric_4step_plus_lapse_prior"),
    "t2_prior_gfs": ("T2", "GFS", False, "symmetric_4step_plus_lapse_prior"),
    "t2_prior_aifs": ("T2", "AIFS", False, "symmetric_4step_plus_lapse_prior"),
    "fair_cal_ifs": ("T3a", "IFS", True, "symmetric_4step_plus_prior_plus_21d_ewma"),
    "fair_cal_gfs": ("T3a", "GFS", True, "symmetric_4step_plus_prior_plus_21d_ewma"),
    "fair_cal_aifs": ("T3a", "AIFS", True, "symmetric_4step_plus_prior_plus_21d_ewma"),
    "t3c_box21_ifs": ("T3c", "IFS", False, "literal_21d_boxcar_shrunk"),
    "t3c_box21_gfs": ("T3c", "GFS", False, "literal_21d_boxcar_shrunk"),
    "t3c_box21_aifs": ("T3c", "AIFS", False, "literal_21d_boxcar_shrunk"),
    "t3d_lag0_ifs": ("T3d", "IFS", False, "diagnostic_lag0_realtime_sensitivity"),
    "t3d_lag0_gfs": ("T3d", "GFS", False, "diagnostic_lag0_realtime_sensitivity"),
    "t3d_lag0_aifs": ("T3d", "AIFS", False, "diagnostic_lag0_realtime_sensitivity"),
    "t4a_eqw_big3": ("T4a", "Big3_EqW", True, "zero_ml_eqw_bridge_symmetric"),
    "t4b_priorw_big3": ("T4b", "Big3_PriorW", True, "zero_ml_priorw_bridge_symmetric"),
    "tp07_ext_cold": ("T5_cold", "TP07_Ext", False, "cold_head_only_diagnostic"),
    "tp07_ext": ("T5", "TP07_Ext", True, "dual_head_5seed"),
}


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    fin = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(fin)) < 2:
        return float("nan")
    x, y = a[fin], b[fin]
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def compute_extrema_fair_comparators(
    df_panel: pd.DataFrame,
    prior: DailyExtremaLapsePrior,
    *,
    variable: Literal["tmax", "tmin"],
    rubric: Literal["official", "synoptic4"],
    obs_col: str,
    delta_6h_prior: Seasonal6hToContOffsetPrior | None = None,
) -> pd.DataFrame:
    """Compute all T0..T4b comparators on the FULL unfiltered daily panel BEFORE slicing any cohort."""
    sfx = "" if rubric == "official" else "4"
    out = pd.DataFrame(index=df_panel.index)

    for m_low, m_code in (("ifs", "IFS"), ("gfs", "GFS"), ("aifs", "AIFS")):
        fc_col = f"fc_{variable}{sfx}_{m_code}"
        out[f"raw_{m_low}"] = pd.to_numeric(df_panel[fc_col], errors="coerce").to_numpy(dtype=np.float64)
        adj_v, _ = prior.apply_prior(df_panel, fc_col, f"dz_{m_code}")
        out[f"t2_prior_{m_low}"] = adj_v

    if rubric == "official" and delta_6h_prior is not None:
        d6 = delta_6h_prior.predict(df_panel, date_col="target_date_utc")
        out["t2_prior_aifs_debias6h"] = out["t2_prior_aifs"] + d6

    pcols = ["t2_prior_ifs", "t2_prior_gfs", "t2_prior_aifs"]
    if rubric == "official" and "t2_prior_aifs_debias6h" in out.columns:
        pcols.append("t2_prior_aifs_debias6h")

    work = pd.DataFrame(
        {
            "station_id": df_panel["station_id"].astype(str).to_numpy(),
            "obs_avail_utc": extrema_obs_availability(df_panel, variable),
            "forecast_init_time": to_utc_ns(df_panel["forecast_init_time"]),
            "lead_h_end": pd.to_numeric(df_panel["lead_h_end"], errors="coerce").to_numpy(dtype=np.float64),
            obs_col: pd.to_numeric(df_panel[obs_col], errors="coerce").to_numpy(dtype=np.float64),
            **{c: out[c].to_numpy(dtype=np.float64) for c in pcols},
        },
        index=df_panel.index,
    )
    if "split" in df_panel.columns:
        work["split"] = df_panel["split"].astype(str).to_numpy()

    ewma_14 = compute_ewma_history(
        work,
        pcols,
        valid_col="obs_avail_utc",
        init_col="forecast_init_time",
        lead_col="lead_h_end",
        obs_col=obs_col,
        half_life_days=DAILY_EWMA_HALF_LIFE_DAYS,
        lag_days=DAILY_EWMA_LAG_DAYS,
        max_window_days=None,
        err_clip=DAILY_EWMA_ERR_CLIP,
        alpha_k=DAILY_EWMA_ALPHA_K,
        conf_k=DAILY_EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        auto_lock_holdout_and_aws=True,
    )
    box_21 = compute_tp06_equal_weight_history(
        work,
        pcols[:3],
        valid_col="obs_avail_utc",
        init_col="forecast_init_time",
        lead_col="lead_h_end",
        obs_col=obs_col,
        window_days=21,
        lag_days=DAILY_EWMA_LAG_DAYS,
        err_clip=DAILY_EWMA_ERR_CLIP,
        alpha_k=DAILY_EWMA_ALPHA_K,
        conf_k=DAILY_EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        auto_lock_holdout_and_aws=True,
    )
    ewma_0 = compute_ewma_history(
        work,
        pcols[:3],
        valid_col="obs_avail_utc",
        init_col="forecast_init_time",
        lead_col="lead_h_end",
        obs_col=obs_col,
        half_life_days=DAILY_EWMA_HALF_LIFE_DAYS,
        lag_days=0,
        max_window_days=None,
        err_clip=DAILY_EWMA_ERR_CLIP,
        alpha_k=DAILY_EWMA_ALPHA_K,
        conf_k=DAILY_EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        auto_lock_holdout_and_aws=True,
    )

    for j, m_low in enumerate(("ifs", "gfs", "aifs")):
        p_arr = out[f"t2_prior_{m_low}"].to_numpy(dtype=np.float64)
        for prefix, res_h, b_key, cnt_key in (
            ("fair_cal", ewma_14, "ewma_bias", "n_eff"),
            ("t3c_box21", box_21, "bias", "n_days"),
            ("t3d_lag0", ewma_0, "ewma_bias", "n_eff"),
        ):
            b = res_h[b_key][:, j]
            a = res_h["alpha"][:, j]
            c_arr = res_h[cnt_key][:, j]
            has_h = np.isfinite(c_arr) & (c_arr > 0.0) & np.isfinite(b)
            out[f"{prefix}_{m_low}"] = np.where(np.isfinite(p_arr), np.where(has_h, p_arr - a * b, p_arr), np.nan)
        out[f"n_eff_{m_low}"] = ewma_14["n_eff"][:, j]
        out[f"n_eff_lag0_{m_low}"] = ewma_0["n_eff"][:, j]
        out[f"n_days_box21_{m_low}"] = box_21["n_days"][:, j]

    # Zero-ML Fusion Bridges
    w_sum = _W_AIFS + _W_IFS + _W_GFS
    out["t4a_eqw_big3"] = (out["fair_cal_aifs"] + out["fair_cal_ifs"] + out["fair_cal_gfs"]) / 3.0
    out["t4b_priorw_big3"] = (
        _W_AIFS * out["fair_cal_aifs"] + _W_IFS * out["fair_cal_ifs"] + _W_GFS * out["fair_cal_gfs"]
    ) / w_sum

    if rubric == "official":
        out["t4_native_ifs_gfs"] = (
            _W_IFS * out["fair_cal_ifs"] + _W_GFS * out["fair_cal_gfs"]
        ) / (_W_IFS + _W_GFS)
        if len(pcols) == 4:
            p_d6 = out["t2_prior_aifs_debias6h"].to_numpy(dtype=np.float64)
            b_d6 = ewma_14["ewma_bias"][:, 3]
            a_d6 = ewma_14["alpha"][:, 3]
            n_d6 = ewma_14["n_eff"][:, 3]
            has_d6 = np.isfinite(n_d6) & (n_d6 > 0.0) & np.isfinite(b_d6)
            fc_aifs_d6 = np.where(np.isfinite(p_d6), np.where(has_d6, p_d6 - a_d6 * b_d6, p_d6), np.nan)
            out["t4b_priorw_big3_debias6h"] = (
                _W_AIFS * fc_aifs_d6 + _W_IFS * out["fair_cal_ifs"] + _W_GFS * out["fair_cal_gfs"]
            ) / w_sum

    return out


def _daily_cohort_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    split = df["split"].astype(str)
    stn = df["station_id"].astype(str)
    td = to_utc_ns(df["target_date_utc"])
    is_win = (td >= pd.Timestamp("2025-12-01T00:00:00Z")) & (td <= pd.Timestamp("2026-02-28T00:00:00Z"))
    return {
        "val_core": ((split == "val") & stn.isin(CORE_53_IDS)).to_numpy(dtype=bool),
        "test_core": ((split == "test") & stn.isin(CORE_53_IDS)).to_numpy(dtype=bool),
        "test_core_27yr": ((split == "test") & stn.isin(CORE_27_YR_IDS)).to_numpy(dtype=bool),
        "test_core_26short": ((split == "test") & stn.isin(CORE_26_SHORT_IDS)).to_numpy(dtype=bool),
        "winter_core": ((split == "test") & stn.isin(CORE_27_YR_IDS) & is_win).to_numpy(dtype=bool),
        "winter_tibet_4": ((split == "test") & stn.isin(TIBET_WINTER_4_IDS) & is_win).to_numpy(dtype=bool),
        "holdout_core": (
            (split == "holdout_test") & stn.isin(HOLDOUT_9_IDS) & (td >= pd.Timestamp("2025-07-15T00:00:00Z"))
        ).to_numpy(dtype=bool),
        "winter_holdout": ((split == "holdout_test") & stn.isin(HOLDOUT_9_IDS) & is_win).to_numpy(dtype=bool),
    }


def _score_extrema_slice(
    df_slice: pd.DataFrame,
    *,
    variable: str,
    rubric_label: str,
    cohort: str,
    cycle_slice: str,
    day_slice: str,
    method_meta: Mapping[str, tuple[str, str, bool, str]],
    obs_col: str,
) -> list[dict[str, Any]]:
    method_cols = [m for m in method_meta.keys() if m in df_slice.columns]
    inter_id = f"{variable}__{rubric_label}__{cohort}__{cycle_slice}__{day_slice}"
    sub, info = extract_common_intersection(
        df_slice,
        method_cols,
        intersection_id=inter_id,
        obs_col=obs_col,
        lead_col="lead_h_end",
        valid_col="obs_valid_end_utc",
        allow_empty=True,
    )
    if info.n_rows == 0:
        return []

    pm = cell_weighted_metrics(
        sub,
        method_cols,
        obs_col=obs_col,
        lead_col="lead_h_end",
        valid_col="obs_valid_end_utc",
        verify_unique_slots=False,
    )
    others = [m for m in method_cols if m != "tp07_ext"]
    boot_from_tp = paired_bootstrap_ci(
        sub,
        "tp07_ext",
        others,
        obs_col=obs_col,
        lead_col="lead_h_end",
        draws=BOOTSTRAP_DRAWS,
        seed=BOOTSTRAP_SEED,
        weighting="cell",
    )

    obs_v = pd.to_numeric(sub[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    tp_mae = float(pm["models"]["tp07_ext"]["mae"])
    tp_v = pd.to_numeric(sub["tp07_ext"], errors="coerce").to_numpy(dtype=np.float64)
    tp_err = np.abs(tp_v - obs_v)
    stns_arr = sub["station_id"].astype(str).to_numpy()

    neff_tp = pd.to_numeric(sub["n_eff_tp07"], errors="coerce").to_numpy(dtype=np.float64)
    neff_map = {
        "ifs": pd.to_numeric(sub["n_eff_ifs"], errors="coerce").to_numpy(dtype=np.float64),
        "gfs": pd.to_numeric(sub["n_eff_gfs"], errors="coerce").to_numpy(dtype=np.float64),
        "aifs": pd.to_numeric(sub["n_eff_aifs"], errors="coerce").to_numpy(dtype=np.float64),
    }
    neff_lag0_map = {
        "ifs": pd.to_numeric(sub["n_eff_lag0_ifs"], errors="coerce").to_numpy(dtype=np.float64),
        "gfs": pd.to_numeric(sub["n_eff_lag0_gfs"], errors="coerce").to_numpy(dtype=np.float64),
        "aifs": pd.to_numeric(sub["n_eff_lag0_aifs"], errors="coerce").to_numpy(dtype=np.float64),
    }
    ndays_box21_map = {
        "ifs": pd.to_numeric(sub["n_days_box21_ifs"], errors="coerce").to_numpy(dtype=np.float64),
        "gfs": pd.to_numeric(sub["n_days_box21_gfs"], errors="coerce").to_numpy(dtype=np.float64),
        "aifs": pd.to_numeric(sub["n_days_box21_aifs"], errors="coerce").to_numpy(dtype=np.float64),
    }

    rows: list[dict[str, Any]] = []
    for m_id in method_cols:
        tier, base_m, is_prim, note = method_meta[m_id]
        mm = pm["models"][m_id]
        mae_c = float(mm["mae"])
        pred_v = pd.to_numeric(sub[m_id], errors="coerce").to_numpy(dtype=np.float64)
        cr = _safe_corr(obs_v, pred_v)

        if m_id == "tp07_ext":
            g_v = 0.0
            g_pct = 0.0
            ci_def = bool(info.n_weeks >= 2)
            ci_lo = 0.0 if ci_def else float("nan")
            ci_hi = 0.0 if ci_def else float("nan")
            st_imp, st_wor, st_tie = 0, 0, int(info.n_stations)
        else:
            g_v = mae_c - tp_mae
            g_pct = (100.0 * g_v / mae_c) if mae_c > 1e-12 else float("nan")
            be = boot_from_tp[m_id]
            ci_def = bool(be["ci_defined"])
            ci_lo = -float(be["ci_hi"]) if ci_def else float("nan")
            ci_hi = -float(be["ci_lo"]) if ci_def else float("nan")
            ot_err = np.abs(pred_v - obs_v)
            grp = pd.DataFrame({"s": stns_arr, "tp": tp_err, "ot": ot_err}).groupby("s", sort=True)[["tp", "ot"]].mean()
            diff = grp["ot"] - grp["tp"]
            st_imp = int((diff > WIN_RATE_TOL).sum())
            st_wor = int((diff < -WIN_RATE_TOL).sum())
            st_tie = int(len(diff) - st_imp - st_wor)

        own_raw = f"raw_{base_m.lower()}" if base_m in ("IFS", "GFS", "AIFS") else None
        g_raw = float(pm["models"][own_raw]["mae"]) - mae_c if (own_raw and own_raw in pm["models"]) else float("nan")

        if m_id == "tp07_ext":
            ne_vec = neff_tp
        elif m_id.startswith("fair_cal_") and base_m.lower() in neff_map:
            ne_vec = neff_map[base_m.lower()]
        elif m_id.startswith("t3c_box21_") and base_m.lower() in ndays_box21_map:
            ne_vec = ndays_box21_map[base_m.lower()]
        elif m_id.startswith("t3d_lag0_") and base_m.lower() in neff_lag0_map:
            ne_vec = neff_lag0_map[base_m.lower()]
        elif m_id == "t4_native_ifs_gfs":
            ne_vec = 0.5 * (neff_map["ifs"] + neff_map["gfs"])
        elif m_id in ("t4a_eqw_big3", "t4b_priorw_big3", "t4b_priorw_big3_debias6h"):
            ne_vec = np.nanmean(np.column_stack([neff_map["ifs"], neff_map["gfs"], neff_map["aifs"]]), axis=1)
        else:
            ne_vec = np.zeros(len(sub), dtype=np.float64)

        rows.append(
            {
                "variable": variable,
                "rubric": rubric_label,
                "cohort": cohort,
                "cycle_slice": cycle_slice,
                "forecast_day_slice": day_slice,
                "intersection_id": inter_id,
                "tier": tier,
                "method_id": m_id,
                "base_model": base_m,
                "is_primary_comparison": bool(is_prim),
                "n_rows": int(info.n_rows),
                "n_stations": int(info.n_stations),
                "n_cells": int(info.n_cells),
                "n_weeks": int(info.n_weeks),
                "slot_set_sha256": info.slot_set_sha256,
                "mae_cell": mae_c,
                "rmse_cell": float(mm["rmse"]),
                "bias_cell": float(mm["bias"]),
                "mean_abs_station_bias": float(mm["mean_abs_station_bias"]),
                "max_abs_station_bias": float(mm["max_abs_station_bias"]),
                "mae_row": float(mm["mae_row"]),
                "mae_station_equal": float(mm["mae_station_equal"]),
                "corr_r": cr,
                "hist_cov_pct": float(100.0 * np.mean(ne_vec > 0.0)),
                "median_n_eff": float(np.nanmedian(ne_vec)),
                "gain_tp07_vs_method": g_v,
                "gain_pct_tp07_vs_method": g_pct,
                "ci_lo_tp07_vs_method": ci_lo,
                "ci_hi_tp07_vs_method": ci_hi,
                "ci_defined": ci_def,
                "bootstrap_draws": int(BOOTSTRAP_DRAWS) if ci_def else 0,
                "tp07_stns_improved": st_imp,
                "tp07_stns_worse": st_wor,
                "tp07_stns_tied": st_tie,
                "gain_vs_own_raw": g_raw,
                "low_sample_warning": bool(info.n_rows < 250 or info.n_weeks < 8),
                "notes": note,
            }
        )
    return rows


def _compute_crossing_diagnostics(
    df_panel: pd.DataFrame,
    preds_tmax: pd.DataFrame,
    preds_tmin: pd.DataFrame,
    *,
    obs_tmax_col: str,
    obs_tmin_col: str,
    cohort_masks: Mapping[str, np.ndarray],
    method_ids: Sequence[str],
) -> dict[str, Any]:
    """Explicitly quantify `pred_tmax < pred_tmin` crossing counts/rates (zero silent masking!)."""
    obs_tx = pd.to_numeric(df_panel[obs_tmax_col], errors="coerce").to_numpy(dtype=np.float64)
    obs_tn = pd.to_numeric(df_panel[obs_tmin_col], errors="coerce").to_numpy(dtype=np.float64)
    both_obs = np.isfinite(obs_tx) & np.isfinite(obs_tn)

    diag: dict[str, Any] = {}
    for cohort in ("val_core", "test_core", "test_core_27yr", "winter_core", "holdout_core", "winter_holdout"):
        cm = cohort_masks[cohort] & both_obs
        n_pairs = int(np.sum(cm))
        obs_cross = int(np.sum(obs_tx[cm] < obs_tn[cm])) if n_pairs > 0 else 0
        c_entry: dict[str, Any] = {"n_pairs": n_pairs, "obs_crossing_count": obs_cross, "methods": {}}
        for m_id in method_ids:
            if m_id not in preds_tmax.columns or m_id not in preds_tmin.columns:
                continue
            px = preds_tmax[m_id].to_numpy(dtype=np.float64)
            pn = preds_tmin[m_id].to_numpy(dtype=np.float64)
            paired = cm & np.isfinite(px) & np.isfinite(pn)
            deficit = pn[paired] - px[paired]
            n_cr = int(np.sum(deficit > 0.0))
            c_entry["methods"][m_id] = {
                "n_pairs": int(deficit.size),
                "n_crossings": n_cr,
                "crossing_rate_pct": round(100.0 * n_cr / deficit.size, 4) if deficit.size else 0.0,
                "max_deficit_c": round(float(np.max(deficit, initial=0.0)), 4),
            }
        diag[cohort] = c_entry
    return diag


_COHERENCE_COHORTS: tuple[str, ...] = (
    "val_core",
    "test_core",
    "test_core_27yr",
    "winter_core",
    "holdout_core",
    "winter_holdout",
)
_COHERENCE_DISJOINT_SPLITS: tuple[str, ...] = ("val_core", "test_core", "holdout_core")


def _compute_physical_coherence_audit(
    df_panel: pd.DataFrame,
    pred_frames: Mapping[tuple[str, str], pd.DataFrame],
    cohort_masks: Mapping[str, np.ndarray],
    *,
    official_method_ids: Sequence[str] = tuple(OFFICIAL_METHOD_META.keys()),
    synoptic4_method_ids: Sequence[str] = tuple(SYN4_METHOD_META.keys()),
) -> dict[str, Any]:
    """Compute machine-verifiable `Tmax >= Tmin` physical coherence & min-spread audit across all 12/12 blocks.

    Certify each of `tp07_ext`, `tp07_ext_cold`, and `obs` on its own paired sample,
    matching the masks in `_compute_crossing_diagnostics()`.
    """
    rubric_specs = (
        ("official", "official_daily_extrema", "obs_tmax_official", "obs_tmin_official"),
        ("synoptic4", "synoptic_4step_tmax4_tmin4", "obs_tmax4", "obs_tmin4"),
    )

    by_rubric: dict[str, Any] = {}
    all_tp07_mins: list[float] = []
    all_cold_mins: list[float] = []
    all_obs_mins: list[float] = []
    all_blocks_passed = True
    n_blocks = 0

    for rub_key, rub_label, obs_tx_col, obs_tn_col in rubric_specs:
        preds_tx = pred_frames[("tmax", rub_key)]
        preds_tn = pred_frames[("tmin", rub_key)]
        obs_tx = pd.to_numeric(df_panel[obs_tx_col], errors="coerce").to_numpy(dtype=np.float64)
        obs_tn = pd.to_numeric(df_panel[obs_tn_col], errors="coerce").to_numpy(dtype=np.float64)

        both_obs = np.isfinite(obs_tx) & np.isfinite(obs_tn)
        tp07_tx = preds_tx["tp07_ext"].to_numpy(dtype=np.float64)
        tp07_tn = preds_tn["tp07_ext"].to_numpy(dtype=np.float64)
        cold_tx = (
            preds_tx["tp07_ext_cold"].to_numpy(dtype=np.float64)
            if "tp07_ext_cold" in preds_tx.columns
            else tp07_tx
        )
        cold_tn = (
            preds_tn["tp07_ext_cold"].to_numpy(dtype=np.float64)
            if "tp07_ext_cold" in preds_tn.columns
            else tp07_tn
        )

        cohorts_out: dict[str, Any] = {}
        rub_tp07_mins: list[float] = []
        rub_cold_mins: list[float] = []
        rub_obs_mins: list[float] = []

        for cohort in _COHERENCE_COHORTS:
            n_blocks += 1
            cm = np.asarray(cohort_masks[cohort], dtype=bool) & both_obs
            result: dict[str, Any] = {}
            for prefix, tx, tn, by_rubric_mins, all_mins in (
                ("", tp07_tx, tp07_tn, rub_tp07_mins, all_tp07_mins),
                ("tp07_ext_cold_", cold_tx, cold_tn, rub_cold_mins, all_cold_mins),
                ("obs_", obs_tx, obs_tn, rub_obs_mins, all_obs_mins),
            ):
                paired = cm & np.isfinite(tx) & np.isfinite(tn)
                diff = tx[paired] - tn[paired]
                violations = int(np.sum(diff < 0.0))
                minimum = round(float(np.min(diff)), 4) if diff.size else None
                result[f"{prefix}n_pairs"] = int(diff.size)
                result[f"{prefix}tmax_lt_tmin_violations"] = violations
                result[f"{prefix}min_tmax_minus_tmin_c"] = minimum
                if minimum is not None:
                    by_rubric_mins.append(minimum)
                    all_mins.append(minimum)
                if violations or not diff.size:
                    all_blocks_passed = False
            cohorts_out[cohort] = result

        disjoint_pairs = sum(int(cohorts_out[c]["n_pairs"]) for c in _COHERENCE_DISJOINT_SPLITS)
        disjoint_v_tp07 = sum(int(cohorts_out[c]["tmax_lt_tmin_violations"]) for c in _COHERENCE_DISJOINT_SPLITS)
        disjoint_v_cold = sum(
            int(cohorts_out[c]["tp07_ext_cold_tmax_lt_tmin_violations"]) for c in _COHERENCE_DISJOINT_SPLITS
        )
        disjoint_v_obs = sum(int(cohorts_out[c]["obs_tmax_lt_tmin_violations"]) for c in _COHERENCE_DISJOINT_SPLITS)
        # Never hide a violation if a subset cohort had one while disjoint splits were empty in synthetic tests
        any_v_tp07 = max(disjoint_v_tp07, max(int(cohorts_out[c]["tmax_lt_tmin_violations"]) for c in _COHERENCE_COHORTS))
        any_v_cold = max(
            disjoint_v_cold,
            max(int(cohorts_out[c]["tp07_ext_cold_tmax_lt_tmin_violations"]) for c in _COHERENCE_COHORTS),
        )
        any_v_obs = max(
            disjoint_v_obs, max(int(cohorts_out[c]["obs_tmax_lt_tmin_violations"]) for c in _COHERENCE_COHORTS)
        )

        by_rubric[rub_label] = {
            "n_pairs_disjoint_eval": int(disjoint_pairs),
            "tmax_lt_tmin_violations": int(any_v_tp07),
            "min_tmax_minus_tmin_c": min(rub_tp07_mins) if rub_tp07_mins else None,
            "tp07_ext_cold_tmax_lt_tmin_violations": int(any_v_cold),
            "tp07_ext_cold_min_tmax_minus_tmin_c": min(rub_cold_mins) if rub_cold_mins else None,
            "obs_tmax_lt_tmin_violations": int(any_v_obs),
            "obs_min_tmax_minus_tmin_c": min(rub_obs_mins) if rub_obs_mins else None,
            "cohorts": cohorts_out,
        }

    total_v_tp07 = sum(int(by_rubric[r]["tmax_lt_tmin_violations"]) for r in by_rubric)
    total_v_cold = sum(int(by_rubric[r]["tp07_ext_cold_tmax_lt_tmin_violations"]) for r in by_rubric)
    total_v_obs = sum(int(by_rubric[r]["obs_tmax_lt_tmin_violations"]) for r in by_rubric)

    return {
        "model_audited": "tp07_ext",
        "cohorts_checked": list(_COHERENCE_COHORTS),
        "rubrics_checked": ["official_daily_extrema", "synoptic_4step_tmax4_tmin4"],
        "n_rubric_cohort_blocks": int(n_blocks),
        "n_pairs_disjoint_eval_official": int(by_rubric["official_daily_extrema"]["n_pairs_disjoint_eval"]),
        "n_pairs_disjoint_eval_synoptic4": int(by_rubric["synoptic_4step_tmax4_tmin4"]["n_pairs_disjoint_eval"]),
        "tmax_lt_tmin_violations": int(total_v_tp07),
        "tp07_ext_cold_tmax_lt_tmin_violations": int(total_v_cold),
        "obs_tmax_lt_tmin_violations": int(total_v_obs),
        "min_tmax_minus_tmin_c": min(all_tp07_mins) if all_tp07_mins else None,
        "tp07_ext_cold_min_tmax_minus_tmin_c": min(all_cold_mins) if all_cold_mins else None,
        "obs_min_tmax_minus_tmin_c": min(all_obs_mins) if all_obs_mins else None,
        "passed": bool(all_blocks_passed and total_v_tp07 == 0 and total_v_cold == 0 and total_v_obs == 0),
        "by_rubric": by_rubric,
        "note": (
            "Each method uses its own finite forecast pairs with both observations present. "
            "Disjoint pair totals for tp07_ext exclude nested cohorts."
        ),
    }


def run_extrema_canaries(
    df_panel: pd.DataFrame,
    *,
    models: Mapping[tuple[str, str], TP07ExtremaDualHeadModel],
    dtr_priors: Mapping[str, np.ndarray],
    delta_6h: Mapping[str, Seasonal6hToContOffsetPrior],
    before_ro_snapshot: Mapping[str, Any],
    reload_diffs: Mapping[str, float],
) -> dict[str, dict[str, Any]]:
    """Run live `M3-AL-01`, `M3-AL-02`, `M3-AL-03` (6-slot daily dedup), and `M3-AL-06` read-only canaries."""
    # Representative multi-year canary panel spanning train/val/test/holdout & pre/post t_cut
    inits_u = sorted(df_panel["forecast_init_time"].unique())
    t_cut_ts = pd.Timestamp(DEFAULT_FUTURE_CANARY_CUT_UTC)
    pre_cut = [t for t in inits_u if t <= t_cut_ts][-10:]
    post_cut = [t for t in inits_u if t > t_cut_ts][:10]
    can_inits = set(inits_u[::6]) | set(pre_cut) | set(post_cut)
    mask_can = df_panel["forecast_init_time"].isin(can_inits).to_numpy()
    df_can = df_panel.loc[mask_can].reset_index(drop=True)
    dtr_can = {k: v[mask_can] for k, v in dtr_priors.items()}

    results: dict[str, dict[str, Any]] = {}

    # M3-AL-01: +9999 holdout/AWS perturbation across BOTH Tmax & Tmin and BOTH Official & 4-step
    for var, rub, obs_c in (
        ("tmax", "official", "obs_tmax_official"),
        ("tmin", "official", "obs_tmin_official"),
        ("tmax", "synoptic4", "obs_tmax4"),
        ("tmin", "synoptic4", "obs_tmin4"),
    ):
        mdl = models[(var, rub)]
        d6 = delta_6h[var] if rub == "official" else None
        cid = f"M3-AL-01_{var}_{rub}"

        def _holdout_fn(d_in: pd.DataFrame, _mdl=mdl, _var=var, _rub=rub, _obs=obs_c, _d6=d6) -> pd.DataFrame:
            m_refit = TP07ExtremaDualHeadModel(
                variable=_var, rubric=_rub, anchor_mode=_mdl.anchor_mode
            ).fit_prior_only(d_in, obs_col=_obs, delta_6h_prior=_d6)
            fc = compute_extrema_fair_comparators(
                d_in, m_refit.prior, variable=_var, rubric=_rub, obs_col=_obs, delta_6h_prior=_d6
            )
            comp = _mdl.predict_components(d_in, obs_col=_obs, dtr_prior_all=dtr_can[_rub])
            fc["tp07_ext"] = comp["y_hat"]
            fc["n_eff_tp07"] = comp["n_eff"]
            return fc

        res_h = perturb_holdout_and_aws(
            df_can,
            _holdout_fn,
            target_cols=["t2_prior_ifs", "t2_prior_gfs", "fair_cal_ifs", "fair_cal_gfs", "fair_cal_aifs", "t4a_eqw_big3", "tp07_ext", "n_eff_tp07"],
            obs_col=obs_c,
            delta=9999.0,
            canary_id=cid,
        )
        res_h.raise_if_failed()
        results[cid] = res_h.to_dict()

    # M3-AL-02: +9999 future obs perturbation (`obs_valid_end_utc > t_cut`) at BOTH lag=14 and lag=0!
    for var, rub, obs_c in (
        ("tmax", "official", "obs_tmax_official"),
        ("tmin", "official", "obs_tmin_official"),
        ("tmax", "synoptic4", "obs_tmax4"),
        ("tmin", "synoptic4", "obs_tmin4"),
    ):
        mdl = models[(var, rub)]
        d6 = delta_6h[var] if rub == "official" else None
        cid = f"M3-AL-02_{var}_{rub}"

        def _future_fn(d_in: pd.DataFrame, _mdl=mdl, _var=var, _rub=rub, _obs=obs_c, _d6=d6) -> pd.DataFrame:
            fc = compute_extrema_fair_comparators(
                d_in, _mdl.prior, variable=_var, rubric=_rub, obs_col=_obs, delta_6h_prior=_d6
            )
            comp = _mdl.predict_components(d_in, obs_col=_obs, dtr_prior_all=dtr_can[_rub])
            fc["tp07_ext"] = comp["y_hat"]
            return fc

        res_f = perturb_future_obs(
            df_can,
            _future_fn,
            t_cut=DEFAULT_FUTURE_CANARY_CUT_UTC,
            target_cols=["fair_cal_ifs", "fair_cal_gfs", "fair_cal_aifs", "t3c_box21_gfs", "t3d_lag0_gfs", "t4a_eqw_big3", "tp07_ext"],
            obs_col=obs_c,
            init_col="forecast_init_time",
            valid_col="obs_valid_end_utc",
            delta=9999.0,
            canary_id=cid,
        )
        res_f.raise_if_failed()
        results[cid] = res_f.to_dict()

    # M3-AL-03: 6-slot daily deduplication canary (00Z/12Z x Day 1-3 vs 1-slot 00Z Day 1)
    rng = np.random.default_rng(4242)
    base_d = pd.Timestamp("2025-01-01T00:00:00Z")
    r1: list[dict[str, Any]] = []
    r6: list[dict[str, Any]] = []
    for stn in ("WMO_55591", HOLDOUT_9_IDS[0]):
        sp = "holdout_test" if stn == HOLDOUT_9_IDS[0] else "test"
        for d_i in range(45):
            td = base_d + pd.Timedelta(days=d_i)
            vend = td + pd.Timedelta(days=1)
            obs_v = float(5.0 + 0.1 * d_i + rng.normal(0.0, 2.0))
            fc_v = float(obs_v + 1.8 + rng.normal(0.0, 0.4))
            for cyc in (0, 12):
                for fday in (1, 2, 3):
                    lead_end = fday * 24 if cyc == 0 else fday * 24 + 12
                    init_ts = vend - pd.Timedelta(hours=lead_end)
                    rec = {
                        "station_id": stn,
                        "forecast_init_time": init_ts,
                        "obs_valid_end_utc": vend,
                        "lead_h_end": np.int16(lead_end),
                        "split": sp,
                        "obs": obs_v,
                        "fc": fc_v,
                    }
                    r6.append(rec)
                    if cyc == 0 and fday == 1:
                        r1.append(dict(rec))
    df1 = pd.DataFrame(r1)
    df6 = pd.DataFrame(r6)
    e1 = compute_ewma_history(
        df1, ["fc"], valid_col="obs_valid_end_utc", init_col="forecast_init_time", lead_col="lead_h_end",
        obs_col="obs", half_life_days=21.0, lag_days=14, err_clip=17.0, alpha_k=3.0, dedup_policy="mean",
        separate_valid_hours=False, auto_lock_holdout_and_aws=True,
    )
    e6 = compute_ewma_history(
        df6, ["fc"], valid_col="obs_valid_end_utc", init_col="forecast_init_time", lead_col="lead_h_end",
        obs_col="obs", half_life_days=21.0, lag_days=14, err_clip=17.0, alpha_k=3.0, dedup_policy="mean",
        separate_valid_hours=False, auto_lock_holdout_and_aws=True,
    )
    m_sub = df6["lead_h_end"].to_numpy() == 24
    diff_neff = float(np.nanmax(np.abs(e1["n_eff"][:, 0] - e6["n_eff"][m_sub, 0])))
    fin_b = np.isfinite(e1["ewma_bias"][:, 0]) & np.isfinite(e6["ewma_bias"][m_sub, 0])
    diff_bias = float(np.max(np.abs(e1["ewma_bias"][fin_b, 0] - e6["ewma_bias"][m_sub, 0][fin_b]))) if np.any(fin_b) else 0.0
    h9_m = df6["station_id"].to_numpy() == HOLDOUT_9_IDS[0]
    h9_max_neff = float(np.max(np.abs(e6["n_eff"][h9_m, 0])))
    dedup_ok = (diff_neff < 1e-12) and (diff_bias < 1e-12) and (h9_max_neff == 0.0)
    c_dedup = CanaryResult(
        canary_id="M3-AL-03_daily_6slot_dedup",
        passed=dedup_ok,
        max_abs_diff=max(diff_neff, diff_bias, h9_max_neff),
        checked_rows=len(df1),
        mutated_rows=0,
        nan_mask_identical=bool(np.array_equal(np.isnan(e1["ewma_bias"][:, 0]), np.isnan(e6["ewma_bias"][m_sub, 0]))),
        violations=() if dedup_ok else (f"diff_neff={diff_neff}, diff_bias={diff_bias}, h9_neff={h9_max_neff}",),
        metrics={"diff_neff": diff_neff, "diff_bias": diff_bias, "holdout_max_neff": h9_max_neff},
    )
    c_dedup.raise_if_failed()
    results["M3-AL-03_daily_6slot_dedup"] = c_dedup.to_dict()

    # M3-AL-05 reload determinism & M3-AL-06 read-only guard
    max_reload = float(max(reload_diffs.values())) if reload_diffs else 0.0
    c_rel = CanaryResult(
        canary_id="M3-AL-05_reload_determinism",
        passed=(max_reload == 0.0),
        max_abs_diff=max_reload,
        checked_rows=len(reload_diffs),
        mutated_rows=0,
        nan_mask_identical=True,
        violations=() if max_reload == 0.0 else (f"reload diff={max_reload}",),
        metrics={"per_model_reload_max_abs_diff": dict(reload_diffs)},
    )
    c_rel.raise_if_failed()
    results["M3-AL-05_reload_determinism"] = c_rel.to_dict()

    c_ro = run_readonly_integrity_canary(before_snapshot=before_ro_snapshot, canary_id="M3-AL-06_readonly_11group")
    c_ro.raise_if_failed()
    results["M3-AL-06_readonly_11group"] = c_ro.to_dict()

    return results


def write_ext_vars_top_sha256sums(out_dir: Path = EXT_VARS_DIR) -> Path:
    """Write top-level `artifacts/ext_vars/SHA256SUMS` covering EVERY deliverable file recursively."""
    root = Path(out_dir).resolve()
    sums_path = root / "SHA256SUMS"
    all_files = sorted(
        (
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.resolve() != sums_path.resolve()
            and "__pycache__" not in p.parts
            and not p.name.endswith(".pyc")
        ),
        key=lambda x: x.relative_to(root).as_posix(),
    )
    return write_dir_sha256sums(root, all_files, out_path=sums_path)


def run_tmax_tmin_pipeline(
    *,
    ext_cache_dir: Path = EXT_DATA_CACHE_DIR,
    out_dir: Path = EXT_VARS_DIR,
    stage: str = "all",
    write_top_sha256sums: bool = True,
    progress_log_path: Path | None = None,
) -> dict[str, Any]:
    """Execute complete F9 Day 1–3 Tmax & Tmin Dual-Rubric pipeline (`stage` in `all|fit|eval`)."""
    enforce_pure_cpu(max_threads=2)
    t0 = time.perf_counter()

    def _log(msg: str) -> None:
        ts = utc_now_ns().strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"[{ts}] [F9-tmax-tmin] {msg}", flush=True)
        if progress_log_path is not None:
            progress_log_path.parent.mkdir(parents=True, exist_ok=True)
            with progress_log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"- `{ts}` — [F9] {msg}\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    ro_before = snapshot_readonly_hashes(include_v10_full_hash=False)

    _log("Loading Option A Day 1–3 daily panel (GFS + IFS + AIFS + SFLAG=2-cured Dual-Rubric ground truth)...")
    df_panel, panel_meta = load_tmax_tmin_daily_panel(ext_cache_dir=ext_cache_dir)
    _log(
        f"Loaded daily panel: {panel_meta['panel_rows']} rows, "
        f"SFLAG=2 replaced by Ogimet={panel_meta['ground_truth']['sflag2_rows_replaced_by_ogimet_ge_202506']}, "
        f"remaining={panel_meta['ground_truth']['sflag2_rows_remaining_ge_202506']}."
    )

    # 1. Fit pure-NWP train-only 6h -> continuous discretization offsets (zero obs leakage!)
    df_tr_nwp = df_panel[
        (df_panel["split"] == "train") & (to_utc_ns(df_panel["target_date_utc"]) <= DAILY_TRAIN_TARGET_MAX_UTC)
    ].copy()
    delta_6h: dict[str, Seasonal6hToContOffsetPrior] = {
        "tmax": Seasonal6hToContOffsetPrior("tmax").fit(df_tr_nwp, native_col="fc_tmax_GFS", step4_col="fc_tmax4_GFS"),
        "tmin": Seasonal6hToContOffsetPrior("tmin").fit(df_tr_nwp, native_col="fc_tmin_GFS", step4_col="fc_tmin4_GFS"),
    }
    del df_tr_nwp
    gc.collect()

    # 2. Fit independent Tmax & Tmin priors for BOTH rubrics and select Official anchor strictly on val_core!
    _log("Fitting independent Tmax & Tmin DailyExtremaLapsePriors (GAMMA_MAX=0.013, train-only)...")
    cmasks = _daily_cohort_masks(df_panel)
    val_anchor_selection: dict[str, Any] = {}
    models: dict[tuple[str, str], TP07ExtremaDualHeadModel] = {}

    for rub, obs_map in (
        ("official", {"tmax": "obs_tmax_official", "tmin": "obs_tmin_official"}),
        ("synoptic4", {"tmax": "obs_tmax4", "tmin": "obs_tmin4"}),
    ):
        for var in ("tmax", "tmin"):
            if rub == "official":
                # Fit prior once, then compare native_ifs_gfs vs big3_debiased strictly on val_core!
                tmp_m = TP07ExtremaDualHeadModel(variable=var, rubric="official", anchor_mode="native_ifs_gfs")
                tmp_m.fit_prior_only(df_panel, obs_col=obs_map[var], delta_6h_prior=delta_6h[var])

                val_df = df_panel.loc[cmasks["val_core"]].copy()
                p_nat = compute_extrema_prior_state(
                    val_df, tmp_m.prior, variable=var, rubric="official", anchor_mode="native_ifs_gfs", delta_6h_prior=delta_6h[var]
                )["y_prior_adapt"]
                p_d6 = compute_extrema_prior_state(
                    val_df, tmp_m.prior, variable=var, rubric="official", anchor_mode="big3_debiased", delta_6h_prior=delta_6h[var]
                )["y_prior_adapt"]
                v_chk = pd.DataFrame(
                    {
                        "station_id": val_df["station_id"],
                        "forecast_init_time": val_df["forecast_init_time"],
                        "obs_valid_end_utc": val_df["obs_valid_end_utc"],
                        "lead_h_end": val_df["lead_h_end"],
                        obs_map[var]: val_df[obs_map[var]],
                        "native_ifs_gfs": p_nat,
                        "big3_debiased": p_d6,
                    }
                ).dropna()
                if not v_chk.empty:
                    vm = cell_weighted_metrics(
                        v_chk, ["native_ifs_gfs", "big3_debiased"], obs_col=obs_map[var], lead_col="lead_h_end", valid_col="obs_valid_end_utc"
                    )
                    m_nat = float(vm["models"]["native_ifs_gfs"]["mae"])
                    m_d6 = float(vm["models"]["big3_debiased"]["mae"])
                    chosen_anchor: Literal["native_ifs_gfs", "big3_debiased"] = (
                        "big3_debiased" if m_d6 < m_nat else "native_ifs_gfs"
                    )
                else:
                    m_nat, m_d6 = float("nan"), float("nan")
                    chosen_anchor = "native_ifs_gfs"

                val_anchor_selection[var] = {
                    "selected_on": "val_core_only_zero_holdout_peeking",
                    "val_core_n_rows": int(len(v_chk)),
                    "native_ifs_gfs_prior_mae_cell": m_nat,
                    "big3_debiased_prior_mae_cell": m_d6,
                    "chosen_anchor_mode": chosen_anchor,
                }
                mdl = TP07ExtremaDualHeadModel(variable=var, rubric="official", anchor_mode=chosen_anchor)
                mdl.prior = tmp_m.prior
                mdl.delta_6h_prior = delta_6h[var]
                models[(var, "official")] = mdl
            else:
                mdl = TP07ExtremaDualHeadModel(variable=var, rubric="synoptic4", anchor_mode="big3_symmetric")
                mdl.fit_prior_only(df_panel, obs_col=obs_map[var], delta_6h_prior=None)
                models[(var, "synoptic4")] = mdl

    # Verify physical separation: valley median gamma_Tmax > gamma_Tmin!
    g_tx_val = models[("tmax", "official")].prior.fit_metadata_["gamma_median_valley_all"]
    g_tn_val = models[("tmin", "official")].prior.fit_metadata_["gamma_median_valley_all"]
    _log(
        f"Fitted priors (GAMMA_MAX=0.013): official valley median gamma Tmax={g_tx_val*1000:.3f} vs Tmin={g_tn_val*1000:.3f} C/km."
    )

    # Compute cross-variable dtr_prior = y_prior_tmax - y_prior_tmin for BOTH rubrics (100% zero-history!)
    dtr_priors: dict[str, np.ndarray] = {}
    for rub in ("official", "synoptic4"):
        st_tx = compute_extrema_prior_state(
            df_panel, models[("tmax", rub)].prior, variable="tmax", rubric=rub,
            anchor_mode=models[("tmax", rub)].anchor_mode, delta_6h_prior=delta_6h["tmax"] if rub == "official" else None
        )
        st_tn = compute_extrema_prior_state(
            df_panel, models[("tmin", rub)].prior, variable="tmin", rubric=rub,
            anchor_mode=models[("tmin", rub)].anchor_mode, delta_6h_prior=delta_6h["tmin"] if rub == "official" else None
        )
        dtr_priors[rub] = st_tx["y_prior_adapt"] - st_tn["y_prior_adapt"]

    # 3. Train or reload all 4 5-seed Dual-Head models
    reload_diffs: dict[str, float] = {}
    bundle_manifests: dict[str, dict[str, Any]] = {}
    chk_slice_mask = df_panel["split"].isin(["test", "holdout_test"]).to_numpy()
    chk_idx = np.flatnonzero(chk_slice_mask)[:4000]
    df_chk = df_panel.iloc[chk_idx].copy()

    single_stage_map: dict[str, tuple[Literal["tmax", "tmin"], Literal["official", "synoptic4"]]] = {
        "fit_tmax_official": ("tmax", "official"),
        "fit_tmax_synoptic4": ("tmax", "synoptic4"),
        "fit_tmin_official": ("tmin", "official"),
        "fit_tmin_synoptic4": ("tmin", "synoptic4"),
    }

    if stage in single_stage_map:
        var, rub = single_stage_map[stage]
        obs_c = f"obs_{var}_official" if rub == "official" else f"obs_{var}4"
        _log(f"Training single-rubric 5-seed Dual-Head TP07-Ext-{var} ({rub}, anchor={models[(var, rub)].anchor_mode})...")
        models[(var, rub)].fit_heads(df_panel, obs_col=obs_c, dtr_prior_all=dtr_priors[rub])
        _log(
            f"Finished {var} ({rub}) in {models[(var, rub)].fit_summary_['fit_wall_sec']}s "
            f"(train={models[(var, rub)].fit_summary_['train_rows']}, val_core={models[(var, rub)].fit_summary_['val_core_rows']})."
        )
        mdir = out_dir / "models" / f"tp07_ext_{var}"
        save_single_rubric_submodel(mdir, mdl=models[(var, rub)], delta_6h_prior=delta_6h[var])
        if (mdir / "official" / "meta.json").is_file() and (mdir / "synoptic4" / "meta.json").is_file():
            finalize_variable_dual_rubric_manifest(mdir, variable=var, reload_max_abs_diff=0.0)
            rel_m = load_variable_dual_rubric_bundle(mdir, rubric=rub, verify_sha256=True, max_threads=2)
            p1 = models[(var, rub)].predict_components(df_chk, obs_col=obs_c, dtr_prior_all=dtr_priors[rub][chk_idx], force_cold_start=True)["y_hat"]
            p2 = rel_m.predict_components(df_chk, obs_col=obs_c, dtr_prior_all=dtr_priors[rub][chk_idx], force_cold_start=True)["y_hat"]
            assert np.array_equal(np.isnan(p1), np.isnan(p2)), f"Reload NaN mask mismatch for {var}_{rub}"
            assert not (np.any(np.isinf(p1)) or np.any(np.isinf(p2))), f"Reload infinite prediction for {var}_{rub}"
            fin = np.isfinite(p1) & np.isfinite(p2)
            assert np.any(fin), f"Reload check has zero finite predictions for {var}_{rub}"
            diff = float(np.max(np.abs(p1[fin] - p2[fin])))
            assert math.isfinite(diff) and diff == 0.0, f"Reload parity failed for {var}_{rub}: {diff}"
            finalize_variable_dual_rubric_manifest(mdir, variable=var, reload_max_abs_diff=diff)
            del rel_m
        del df_chk
        gc.collect()
        _log(f"Stage {stage!r} complete and persisted to {mdir}.")
        return {"stage": stage, "model_dir": str(mdir)}

    if stage in ("all", "fit", "fit_tmax", "fit_tmin"):
        target_vars = ("tmax",) if stage == "fit_tmax" else (("tmin",) if stage == "fit_tmin" else ("tmax", "tmin"))
        for var in target_vars:
            for rub, obs_c in (("official", f"obs_{var}_official"), ("synoptic4", f"obs_{var}4")):
                _log(f"Training 5-seed Dual-Head TP07-Ext-{var} ({rub}, anchor={models[(var, rub)].anchor_mode})...")
                models[(var, rub)].fit_heads(df_panel, obs_col=obs_c, dtr_prior_all=dtr_priors[rub])
                _log(
                    f"Finished {var} ({rub}) in {models[(var, rub)].fit_summary_['fit_wall_sec']}s "
                    f"(train={models[(var, rub)].fit_summary_['train_rows']}, val_core={models[(var, rub)].fit_summary_['val_core_rows']})."
                )
                gc.collect()

            mdir = out_dir / "models" / f"tp07_ext_{var}"
            save_variable_dual_rubric_bundle(
                mdir,
                variable=var,
                model_official=models[(var, "official")],
                model_synoptic4=models[(var, "synoptic4")],
                delta_6h_prior=delta_6h[var],
                reload_max_abs_diff=0.0,
            )
            max_var_diff = 0.0
            for rub, obs_c in (("official", f"obs_{var}_official"), ("synoptic4", f"obs_{var}4")):
                rel_m = load_variable_dual_rubric_bundle(mdir, rubric=rub, verify_sha256=True, max_threads=2)
                p1 = models[(var, rub)].predict_components(df_chk, obs_col=obs_c, dtr_prior_all=dtr_priors[rub][chk_idx], force_cold_start=True)["y_hat"]
                p2 = rel_m.predict_components(df_chk, obs_col=obs_c, dtr_prior_all=dtr_priors[rub][chk_idx], force_cold_start=True)["y_hat"]
                assert np.array_equal(np.isnan(p1), np.isnan(p2)), f"Reload NaN mask mismatch for {var}_{rub}"
                assert not (np.any(np.isinf(p1)) or np.any(np.isinf(p2))), f"Reload infinite prediction for {var}_{rub}"
                fin = np.isfinite(p1) & np.isfinite(p2)
                assert np.any(fin), f"Reload check has zero finite predictions for {var}_{rub}"
                diff = float(np.max(np.abs(p1[fin] - p2[fin])))
                assert math.isfinite(diff) and diff == 0.0, f"Reload parity failed for {var}_{rub}: {diff}"
                reload_diffs[f"{var}_{rub}"] = diff
                max_var_diff = max(max_var_diff, diff)
                del rel_m
            bundle_manifests[var] = save_variable_dual_rubric_bundle(
                mdir,
                variable=var,
                model_official=models[(var, "official")],
                model_synoptic4=models[(var, "synoptic4")],
                delta_6h_prior=delta_6h[var],
                reload_max_abs_diff=max_var_diff,
            )
        if stage in ("fit", "fit_tmax", "fit_tmin"):
            del df_chk
            gc.collect()
            _log(f"Stage {stage!r} complete: saved & SHA-256-verified {target_vars} bundles (reload_diffs={reload_diffs}).")
            return {"stage": stage, "reload_diffs": reload_diffs}
    else:
        import json as _json
        _log("Reloading SHA-256-verified TP07-Ext-Tmax and TP07-Ext-Tmin bundles from disk...")
        for var in ("tmax", "tmin"):
            mdir = out_dir / "models" / f"tp07_ext_{var}"
            bundle_manifests[var] = _json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
            for rub, obs_c in (("official", f"obs_{var}_official"), ("synoptic4", f"obs_{var}4")):
                m1 = load_variable_dual_rubric_bundle(mdir, rubric=rub, verify_sha256=True, max_threads=2)
                m2 = load_variable_dual_rubric_bundle(mdir, rubric=rub, verify_sha256=True, max_threads=2)
                p1 = m1.predict_components(df_chk, obs_col=obs_c, dtr_prior_all=dtr_priors[rub][chk_idx], force_cold_start=True)["y_hat"]
                p2 = m2.predict_components(df_chk, obs_col=obs_c, dtr_prior_all=dtr_priors[rub][chk_idx], force_cold_start=True)["y_hat"]
                assert np.array_equal(np.isnan(p1), np.isnan(p2)), f"Reload NaN mask mismatch for {var}_{rub}"
                assert not (np.any(np.isinf(p1)) or np.any(np.isinf(p2))), f"Reload infinite prediction for {var}_{rub}"
                fin = np.isfinite(p1) & np.isfinite(p2)
                assert np.any(fin), f"Reload check has zero finite predictions for {var}_{rub}"
                diff = float(np.max(np.abs(p1[fin] - p2[fin])))
                assert math.isfinite(diff) and diff == 0.0, f"Reload parity failed for {var}_{rub}: {diff}"
                reload_diffs[f"{var}_{rub}"] = diff
                models[(var, rub)] = m1
                del m2
    del df_chk
    gc.collect()

    # 5. Compute ALL comparators & TP07-Ext predictions on FULL unfiltered panel before slicing!
    _log("Computing all T0..T5 predictions on full unfiltered daily panel (both rubrics)...")
    pred_frames: dict[tuple[str, str], pd.DataFrame] = {}
    seed_spreads_h9: dict[str, float] = {}

    for rub, obs_map in (
        ("official", {"tmax": "obs_tmax_official", "tmin": "obs_tmin_official"}),
        ("synoptic4", {"tmax": "obs_tmax4", "tmin": "obs_tmin4"}),
    ):
        for var in ("tmax", "tmin"):
            mdl = models[(var, rub)]
            obs_c = obs_map[var]
            fc = compute_extrema_fair_comparators(
                df_panel,
                mdl.prior,
                variable=var,
                rubric=rub,
                obs_col=obs_c,
                delta_6h_prior=delta_6h[var] if rub == "official" else None,
            )
            comp = mdl.predict_components(df_panel, obs_col=obs_c, dtr_prior_all=dtr_priors[rub])
            fc["tp07_ext_cold"] = comp["y_cold"]
            fc["tp07_ext"] = comp["y_hat"]
            fc["n_eff_tp07"] = comp["n_eff"]
            pred_frames[(var, rub)] = fc

            # 5-seed spread on holdout_core
            hm = cmasks["holdout_core"] & df_panel[obs_c].notna().to_numpy() & fc["raw_ifs"].notna().to_numpy() & fc["raw_gfs"].notna().to_numpy() & fc["raw_aifs"].notna().to_numpy()
            if bool(hm.any()):
                h_obs = df_panel.loc[hm, obs_c].to_numpy(dtype=np.float64)
                h_w = compute_cell_weights(df_panel.loc[hm], lead_col="lead_h_end")
                s_maes = [float(np.sum(h_w * np.abs(comp["y_cold_seeds"][i, hm] - h_obs)) / np.sum(h_w)) for i in range(comp["y_cold_seeds"].shape[0])]
                seed_spreads_h9[f"{var}_{rub}"] = round(float(max(s_maes) - min(s_maes)), 6)
            else:
                seed_spreads_h9[f"{var}_{rub}"] = 0.0

    # Fast deterministic --stage audit_coherence path (ZERO model retraining, ZERO CSV/model rewrite!)
    if stage == "audit_coherence":
        import json as _json

        summary_path = out_dir / "tmax_tmin_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Existing tmax_tmin_summary.json required for --stage audit_coherence: {summary_path}")

        crossing_diag = {
            "official_daily_extrema": _compute_crossing_diagnostics(
                df_panel,
                pred_frames[("tmax", "official")],
                pred_frames[("tmin", "official")],
                obs_tmax_col="obs_tmax_official",
                obs_tmin_col="obs_tmin_official",
                cohort_masks=cmasks,
                method_ids=list(OFFICIAL_METHOD_META.keys()),
            ),
            "synoptic_4step_tmax4_tmin4": _compute_crossing_diagnostics(
                df_panel,
                pred_frames[("tmax", "synoptic4")],
                pred_frames[("tmin", "synoptic4")],
                obs_tmax_col="obs_tmax4",
                obs_tmin_col="obs_tmin4",
                cohort_masks=cmasks,
                method_ids=list(SYN4_METHOD_META.keys()),
            ),
        }
        physical_coherence_audit = _compute_physical_coherence_audit(
            df_panel,
            pred_frames,
            cmasks,
        )

        existing_summary = _json.loads(summary_path.read_text(encoding="utf-8"))
        if existing_summary.get("crossing_diagnostics") != crossing_diag:
            raise AssertionError(
                "audit_coherence parity check FAILED: recomputed crossing_diagnostics diverged from tmax_tmin_summary.json!"
            )

        ro_ver = assert_readonly_intact(before_snapshot=ro_before, include_v10_full_hash=False)
        existing_summary["physical_coherence_audit"] = physical_coherence_audit
        existing_summary["readonly_verification"] = {
            "groups_verified": int(ro_ver["groups_verified"]),
            "before_digest": str(ro_ver["before_digest"]),
            "after_digest": str(ro_ver["after_digest"]),
            "zero_mutations_detected": True,
        }
        atomic_write_json(existing_summary, summary_path)

        if write_top_sha256sums:
            sums_p = write_ext_vars_top_sha256sums(out_dir)
            _log(f"Wrote top-level {sums_p}.")

        _log(
            f"Stage 'audit_coherence' complete in {round(time.perf_counter() - t0, 2)}s: "
            f"violations={physical_coherence_audit['tmax_lt_tmin_violations']}, "
            f"min_tmax_minus_tmin_c={physical_coherence_audit['min_tmax_minus_tmin_c']}, "
            f"passed={physical_coherence_audit['passed']}."
        )
        return existing_summary

    # 6. Score Head-to-Head tables across all cohorts x cycle slices x forecast_day slices
    _log("Scoring Day 1–3 Tmax & Tmin head-to-head matrix across both rubrics (DRAWS=2000)...")
    h2h_rows: list[dict[str, Any]] = []
    cyc_arr = df_panel["init_cycle_utc"].to_numpy(dtype=np.int8)
    day_arr = df_panel["forecast_day"].to_numpy(dtype=np.int8)
    cohorts_all = (
        "val_core",
        "test_core",
        "test_core_27yr",
        "test_core_26short",
        "winter_core",
        "winter_tibet_4",
        "holdout_core",
        "winter_holdout",
    )

    base_meta_cols = [
        "station_id",
        "forecast_init_time",
        "obs_valid_end_utc",
        "target_date_utc",
        "init_cycle_utc",
        "forecast_day",
        "lead_h_end",
        "split",
    ]

    for rub, rub_label, m_meta, obs_map in (
        ("official", "official_daily_extrema", OFFICIAL_METHOD_META, {"tmax": "obs_tmax_official", "tmin": "obs_tmin_official"}),
        ("synoptic4", "synoptic_4step_tmax4_tmin4", SYN4_METHOD_META, {"tmax": "obs_tmax4", "tmin": "obs_tmin4"}),
    ):
        for var in ("tmax", "tmin"):
            obs_c = obs_map[var]
            df_v = pd.concat([df_panel[[*base_meta_cols, obs_c]], pred_frames[(var, rub)]], axis=1)

            for cohort in cohorts_all:
                cm = cmasks[cohort]
                # Standard cycle & day slices
                slice_plan: list[tuple[str, str, np.ndarray]] = [
                    ("all_cycles", "all_days", cm),
                    ("00Z", "all_days", cm & (cyc_arr == 0)),
                    ("12Z", "all_days", cm & (cyc_arr == 12)),
                    ("all_cycles", "day1", cm & (day_arr == 1)),
                    ("all_cycles", "day2", cm & (day_arr == 2)),
                    ("all_cycles", "day3", cm & (day_arr == 3)),
                ]
                if cohort in ("test_core_27yr", "holdout_core"):
                    for c_lbl, c_val in (("00Z", 0), ("12Z", 12)):
                        for fd in (1, 2, 3):
                            slice_plan.append((c_lbl, f"day{fd}", cm & (cyc_arr == c_val) & (day_arr == fd)))

                for cyc_s, day_s, smask in slice_plan:
                    h2h_rows.extend(
                        _score_extrema_slice(
                            df_v.loc[smask],
                            variable=var,
                            rubric_label=rub_label,
                            cohort=cohort,
                            cycle_slice=cyc_s,
                            day_slice=day_s,
                            method_meta=m_meta,
                            obs_col=obs_c,
                        )
                    )
            del df_v
            gc.collect()

    h2h_df = pd.DataFrame(h2h_rows)[TMAX_TMIN_H2H_COLS]
    atomic_write_csv(h2h_df, out_dir / "tmax_tmin_head_to_head.csv")
    _log(f"Wrote tmax_tmin_head_to_head.csv ({len(h2h_df)} rows).")

    # 7. Explicit Tmax >= Tmin crossing diagnostics (NO silent masking!)
    crossing_diag = {
        "official_daily_extrema": _compute_crossing_diagnostics(
            df_panel,
            pred_frames[("tmax", "official")],
            pred_frames[("tmin", "official")],
            obs_tmax_col="obs_tmax_official",
            obs_tmin_col="obs_tmin_official",
            cohort_masks=cmasks,
            method_ids=list(OFFICIAL_METHOD_META.keys()),
        ),
        "synoptic_4step_tmax4_tmin4": _compute_crossing_diagnostics(
            df_panel,
            pred_frames[("tmax", "synoptic4")],
            pred_frames[("tmin", "synoptic4")],
            obs_tmax_col="obs_tmax4",
            obs_tmin_col="obs_tmin4",
            cohort_masks=cmasks,
            method_ids=list(SYN4_METHOD_META.keys()),
        ),
    }
    physical_coherence_audit = _compute_physical_coherence_audit(
        df_panel,
        pred_frames,
        cmasks,
    )

    # 8. Build nested headline metrics (rubric -> variable -> cohort) for exact cross-file reconciliation
    headline_metrics: dict[str, Any] = {}
    for rub_label in ("official_daily_extrema", "synoptic_4step_tmax4_tmin4"):
        headline_metrics[rub_label] = {}
        for var in ("tmax", "tmin"):
            headline_metrics[rub_label][var] = {}
            for cohort in ("test_core_27yr", "test_core", "winter_core", "winter_tibet_4", "holdout_core", "winter_holdout"):
                sub_h = h2h_df[
                    (h2h_df["rubric"] == rub_label)
                    & (h2h_df["variable"] == var)
                    & (h2h_df["cohort"] == cohort)
                    & (h2h_df["cycle_slice"] == "all_cycles")
                    & (h2h_df["forecast_day_slice"] == "all_days")
                ]
                if sub_h.empty:
                    continue
                by_m = {r["method_id"]: r for r in sub_h.to_dict(orient="records")}
                headline_metrics[rub_label][var][cohort] = {
                    "n_rows": int(sub_h["n_rows"].iloc[0]),
                    "n_stations": int(sub_h["n_stations"].iloc[0]),
                    "n_weeks": int(sub_h["n_weeks"].iloc[0]),
                    "slot_set_sha256": str(sub_h["slot_set_sha256"].iloc[0]),
                    "methods": {
                        m: {
                            "mae_cell": float(by_m[m]["mae_cell"]),
                            "rmse_cell": float(by_m[m]["rmse_cell"]),
                            "bias_cell": float(by_m[m]["bias_cell"]),
                            "corr_r": by_m[m]["corr_r"],
                            "gain_tp07_vs_method": float(by_m[m]["gain_tp07_vs_method"]),
                            "ci_lo": by_m[m]["ci_lo_tp07_vs_method"],
                            "ci_hi": by_m[m]["ci_hi_tp07_vs_method"],
                            "ci_defined": bool(by_m[m]["ci_defined"]),
                        }
                        for m in by_m
                    },
                }

    # 9. Run live M3-AL-01..06 anti-leakage & integrity canaries
    _log("Running live M3-AL-01..06 daily Tmax/Tmin anti-leakage canaries...")
    canaries = run_extrema_canaries(
        df_panel,
        models=models,
        dtr_priors=dtr_priors,
        delta_6h=delta_6h,
        before_ro_snapshot=ro_before,
        reload_diffs=reload_diffs,
    )
    ro_ver = assert_readonly_intact(before_snapshot=ro_before, include_v10_full_hash=False)

    # Honest caveats & negative results
    caveats: list[str] = [
        panel_meta["aifs_6h_only_limitation"],
        (
            "ECMWF IFS native 3h mx2t3/mn2t3 began on 2024-11-12 12:00 UTC (Cycle 49r1); train era (<=2024-06-27) "
            "therefore fits the Official rubric solely on native continuous NOAA GFS TMAX/TMIN (100% present across "
            "2022-2024), whereas val/test/holdout evaluate on ECMWF-weighted multi-model IFS+GFS(+AIFS_debiased) inputs. "
            "This GFS-train -> ECMWF-test NWP-regime transition induces an observed Official ColdHead transfer bias shift "
            "(-0.24 C to -0.50 C vs T4b_debias6h across test/holdout slices), in contrast to the symmetric 4-step "
            "synoptic_4step_tmax4_tmin4 rubric which exhibits zero NWP-regime shift."
        ),
        (
            "Ogimet 333 Tmin fallback reports at (D+1) 03:00Z become eligible at 03:00Z or later. "
            "The primary 14-day lag starts from the actual availability time."
        ),
    ]
    for rub_label in ("official_daily_extrema", "synoptic_4step_tmax4_tmin4"):
        for var in ("tmax", "tmin"):
            for coh in ("test_core_27yr", "winter_core", "holdout_core", "winter_holdout"):
                hm = headline_metrics.get(rub_label, {}).get(var, {}).get(coh, {}).get("methods", {})
                bridge_k = "t4b_priorw_big3_debias6h" if rub_label == "official_daily_extrema" else "t4b_priorw_big3"
                if bridge_k in hm:
                    g = hm[bridge_k]["gain_tp07_vs_method"]
                    lo = hm[bridge_k]["ci_lo"]
                    if g <= 0.0 or (lo is not None and lo <= 0.0):
                        caveats.append(
                            f"Honest finding ({rub_label} {var} {coh}): TP07-Ext vs {bridge_k} gain={g:+.4f} C (CI_lo={lo})."
                        )

    summary_payload: dict[str, Any] = {
        "schema_version": "tp07_eval_tmax_tmin_summary_v1",
        "generated_utc": utc_now_ns(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": current_peak_rss_mib(),
        "protocol": {
            "option_a_mapping": {
                "00Z_days_1_2_3_leads_h": ["(0,24]", "(24,48]", "(48,72]"],
                "12Z_days_1_2_3_leads_h": ["(12,36]", "(36,60]", "(60,84]"],
                "synoptic_4step_window": "(00Z, 24Z] = {06Z, 12Z, 18Z, (D+1) 00Z} (zero f000 leakage)",
                "ewma_valid_col": "obs_avail_utc = max(window end, source report time, first seen)",
            },
            "purge_boundaries": {
                "train_target_max_utc": "2024-06-27T00:00:00Z",
                "val_init_min_utc": "2024-07-12T00:00:00Z",
                "val_target_range_utc": ["2024-07-15T00:00:00Z", "2025-06-30T00:00:00Z"],
                "test_init_min_utc": "2025-07-12T00:00:00Z",
                "test_target_min_utc": "2025-07-15T00:00:00Z",
            },
            "ewma_params": {
                "half_life_days": DAILY_EWMA_HALF_LIFE_DAYS,
                "lag_days": DAILY_EWMA_LAG_DAYS,
                "err_clip": DAILY_EWMA_ERR_CLIP,
                "alpha_k": DAILY_EWMA_ALPHA_K,
                "conf_k": DAILY_EWMA_CONF_K,
                "separate_valid_hours": False,
                "auto_lock_holdout_and_aws": True,
            },
            "seeds": [7001, 7002, 7003, 7004, 7005],
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "data_coverage": panel_meta,
        "priors": {
            "tmax_official": models[("tmax", "official")].prior.fit_metadata_,
            "tmin_official": models[("tmin", "official")].prior.fit_metadata_,
            "tmax_synoptic4": models[("tmax", "synoptic4")].prior.fit_metadata_,
            "tmin_synoptic4": models[("tmin", "synoptic4")].prior.fit_metadata_,
            "delta_6h_train_coeffs": {
                "tmax": delta_6h["tmax"].to_dict(),
                "tmin": delta_6h["tmin"].to_dict(),
            },
            "val_core_anchor_selection": val_anchor_selection,
        },
        "models": {
            "tp07_ext_tmax": {
                "bundle_sha256": bundle_manifests["tmax"]["bundle_sha256"],
                "fit_summary_official": models[("tmax", "official")].fit_summary_,
                "fit_summary_synoptic4": models[("tmax", "synoptic4")].fit_summary_,
            },
            "tp07_ext_tmin": {
                "bundle_sha256": bundle_manifests["tmin"]["bundle_sha256"],
                "fit_summary_official": models[("tmin", "official")].fit_summary_,
                "fit_summary_synoptic4": models[("tmin", "synoptic4")].fit_summary_,
            },
            "holdout_core_5seed_spread_c": seed_spreads_h9,
            "reload_max_abs_diff": reload_diffs,
        },
        "headline_metrics": headline_metrics,
        "crossing_diagnostics": crossing_diag,
        "physical_coherence_audit": physical_coherence_audit,
        "canaries": canaries,
        "readonly_verification": {
            "groups_verified": int(ro_ver["groups_verified"]),
            "before_digest": str(ro_ver["before_digest"]),
            "after_digest": str(ro_ver["after_digest"]),
            "zero_mutations_detected": True,
        },
        "caveats": caveats,
    }

    atomic_write_json(summary_payload, out_dir / "tmax_tmin_summary.json")

    if write_top_sha256sums:
        sums_p = write_ext_vars_top_sha256sums(out_dir)
        _log(f"Wrote top-level {sums_p}.")

    _log(
        f"F9 Tmax/Tmin pipeline complete in {summary_payload['runtime_seconds']}s, "
        f"peak_rss={summary_payload['peak_rss_mb']} MiB, all canaries PASSED."
    )
    return summary_payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="M3 Feature F9: Day 1–3 Daily Tmax/Tmin Dual-Rubric Pipeline")
    parser.add_argument("--cache-dir", type=Path, default=EXT_DATA_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=EXT_VARS_DIR)
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "fit",
            "fit_tmax",
            "fit_tmin",
            "fit_tmax_official",
            "fit_tmax_synoptic4",
            "fit_tmin_official",
            "fit_tmin_synoptic4",
            "eval",
            "audit_coherence",
        ),
        default="all",
    )
    parser.add_argument("--skip-top-sha256sums", action="store_true")
    parser.add_argument("--progress-log", type=Path, default=None)
    args = parser.parse_args(argv)
    run_tmax_tmin_pipeline(
        ext_cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        stage=args.stage,
        write_top_sha256sums=not args.skip_top_sha256sums,
        progress_log_path=args.progress_log,
    )


if __name__ == "__main__":
    main()
