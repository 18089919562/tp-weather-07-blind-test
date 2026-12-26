"""Extended Fair Single-Model Calibration (T0/T2/T3a), Zero-ML Bridge (T4a-c), and Multi-Valid-Hour EWMA Features.

Fixes the hardcoded `separate_valid_hours=False` limitation in read-only M1 `fair_baseline/calibration.py`
and legacy `tp07/models/features.py:compute_dual_head_ewma_features` without modifying any read-only file.
"""

from __future__ import annotations

from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.data.history import compute_ewma_history
from tp07.models.features import (
    HIST_ONLY_FEATURES,
    _MODEL_IDX,
    assert_no_forbidden_features,
)

from tp07_eval.common.config import (
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS,
    TP06_PRIOR_WEIGHTS_ARRAY,
    to_utc_ns,
)
from tp07_eval.fair_baseline.calibration import (
    EWMA_ALPHA_K,
    EWMA_CONF_K,
    EWMA_ERR_CLIP,
    EWMA_HALF_LIFE_DAYS,
    EWMA_LAG_DAYS,
    apply_adaptive_lapse_tier_t2,
    compute_tier_t0_t1,
    load_frozen_adaptive_lapse_prior,
)

DIURNAL_EXTRA_HIST_FEATURES: tuple[str, ...] = (
    "hist_ewma_cold_bias_x_cos_vh",
    "hist_ewma_cal_shift_x_cos_vh",
)


def _prior_weights_for_order(model_order: Sequence[str]) -> np.ndarray:
    return np.asarray([float(TP06_PRIOR_WEIGHTS[m]) for m in model_order], dtype=np.float64)


def compute_ewma_tier_t3a_ext(
    wide: pd.DataFrame,
    adj_mat: np.ndarray,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
    target_models: Sequence[str] | None = None,
    separate_valid_hours: bool = True,
    half_life_days: float = EWMA_HALF_LIFE_DAYS,
    lag_days: int = EWMA_LAG_DAYS,
    max_window_days: int | None = None,
    err_clip: float = EWMA_ERR_CLIP,
    alpha_k: float = EWMA_ALPHA_K,
    conf_k: float = EWMA_CONF_K,
    excluded_stations: Iterable[str] | None = None,
    locked_mask: np.ndarray | pd.Series | None = None,
    auto_lock_holdout_and_aws: bool = True,
) -> dict[str, Any]:
    """Compute Fair-Cal single-model Tier `T3a` (`T2 - alpha * ewma_bias(T2 - obs)`) with configurable `separate_valid_hours`.

    MUST be called on the FULL unfiltered chronological panel before slicing any evaluation cohort.
    Guarantees bit-for-bit `T3a == T2` whenever `n_eff == 0` (including 100% of `HOLDOUT_9_IDS` and `RES_*`).
    """
    adj_arr = np.asarray(adj_mat, dtype=np.float64)
    n_rows, n_m = adj_arr.shape
    if n_m != len(model_order):
        raise ValueError(f"adj_mat shape {adj_arr.shape} != ({n_rows}, {len(model_order)})")

    models_to_run = list(model_order) if target_models is None else list(target_models)
    idx_map = {code: j for j, code in enumerate(model_order)}
    run_indices = [idx_map[m] for m in models_to_run]

    base_cols = [
        c
        for c in (
            "station_id",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "observation_value",
            "obs_first_seen_utc",
            "split",
        )
        if c in wide.columns
    ]
    work = wide[base_cols].copy()
    adj_cols: list[str] = []
    for code, j in zip(models_to_run, run_indices):
        col = f"_adj_{code}"
        work[col] = adj_arr[:, j]
        adj_cols.append(col)

    ewma_sub = compute_ewma_history(
        work,
        adj_cols,
        half_life_days=float(half_life_days),
        lag_days=int(lag_days),
        max_window_days=max_window_days,
        err_clip=float(err_clip),
        alpha_k=float(alpha_k),
        conf_k=float(conf_k),
        dedup_policy="mean",
        separate_valid_hours=bool(separate_valid_hours),
        excluded_stations=excluded_stations,
        locked_mask=locked_mask,
        auto_lock_holdout_and_aws=bool(auto_lock_holdout_and_aws),
    )

    # Expand back to full (N, len(model_order)) arrays (untouched models stay adj_mat / 0.0 n_eff)
    t3a_mat = adj_arr.copy()
    n_eff_full = np.zeros((n_rows, n_m), dtype=np.float64)
    n_days_full = np.zeros((n_rows, n_m), dtype=np.float64)
    bias_full = np.full((n_rows, n_m), np.nan, dtype=np.float64)
    alpha_full = np.zeros((n_rows, n_m), dtype=np.float64)

    for k, j in enumerate(run_indices):
        ne = ewma_sub["n_eff"][:, k]
        nd = ewma_sub["n_days"][:, k]
        eb = ewma_sub["ewma_bias"][:, k]
        al = ewma_sub["alpha"][:, k]
        has_h = (ne > 0.0) & np.isfinite(eb)
        corr = np.where(has_h, al * np.where(has_h, eb, 0.0), 0.0)
        t3a_mat[:, j] = np.where(np.isfinite(adj_arr[:, j]), adj_arr[:, j] - corr, np.nan)
        n_eff_full[:, j] = ne
        n_days_full[:, j] = nd
        bias_full[:, j] = eb
        alpha_full[:, j] = al

    return {
        "t3a_mat": t3a_mat,
        "ewma_resid": {
            "n_eff": n_eff_full,
            "n_days": n_days_full,
            "ewma_bias": bias_full,
            "alpha": alpha_full,
        },
        "separate_valid_hours": bool(separate_valid_hours),
    }


def compute_multimodel_bridge_t4_ext(
    fc_mat: np.ndarray,
    adj_mat: np.ndarray,
    y_prior_adapt: np.ndarray,
    t3a_mat: np.ndarray,
    ewma_resid: Mapping[str, np.ndarray],
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
) -> dict[str, np.ndarray]:
    """Compute Zero-ML Multi-Model Fusion Bridges `T4a/T4b/T4c` (prior-only cold + T3a existing).

    Guarantees exact bit-for-bit cold-start identity `T4x == T4x_prior` whenever `n_eff == 0`.
    """
    idx_map = {code: j for j, code in enumerate(model_order)}
    j_aifs = idx_map["AIFS"]
    j_ifs = idx_map["IFS"]
    j_gfs = idx_map["GFS"]

    all3_fin = (
        np.isfinite(adj_mat[:, j_aifs])
        & np.isfinite(adj_mat[:, j_ifs])
        & np.isfinite(adj_mat[:, j_gfs])
    )
    t4a_eqw_big3_prior = np.where(
        all3_fin,
        (adj_mat[:, j_aifs] + adj_mat[:, j_ifs] + adj_mat[:, j_gfs]) / 3.0,
        np.nan,
    )
    t4a_eqw_big3 = np.where(
        all3_fin,
        (t3a_mat[:, j_aifs] + t3a_mat[:, j_ifs] + t3a_mat[:, j_gfs]) / 3.0,
        np.nan,
    )

    w_aifs = float(TP06_PRIOR_WEIGHTS["AIFS"])  # 26.0
    w_ifs = float(TP06_PRIOR_WEIGHTS["IFS"])    # 20.0
    w_gfs = float(TP06_PRIOR_WEIGHTS["GFS"])    # 6.0
    w_big3_sum = w_aifs + w_ifs + w_gfs          # 52.0

    t4b_priorw_big3_prior = np.where(
        all3_fin,
        (w_aifs * adj_mat[:, j_aifs] + w_ifs * adj_mat[:, j_ifs] + w_gfs * adj_mat[:, j_gfs]) / w_big3_sum,
        np.nan,
    )
    t4b_priorw_big3 = np.where(
        all3_fin,
        (w_aifs * t3a_mat[:, j_aifs] + w_ifs * t3a_mat[:, j_ifs] + w_gfs * t3a_mat[:, j_gfs]) / w_big3_sum,
        np.nan,
    )

    avail = np.isfinite(fc_mat) & np.isfinite(adj_mat)
    pw = _prior_weights_for_order(model_order)
    w_avail = pw[None, :] * avail
    w_sum = w_avail.sum(axis=1, keepdims=True)
    has_any = w_sum[:, 0] > 0.0
    w_norm = np.where(w_sum > 0.0, w_avail / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)

    has_any_hist = (ewma_resid["n_eff"] > 0.0).any(axis=1)
    t4c_raw = np.where(has_any, np.nansum(t3a_mat * w_norm, axis=1), np.nan)
    t4c_priorw_all_prior = np.asarray(y_prior_adapt, dtype=np.float64)
    t4c_priorw_all = np.where(has_any_hist, t4c_raw, t4c_priorw_all_prior)

    neff_big3_mean = (
        ewma_resid["n_eff"][:, j_aifs] + ewma_resid["n_eff"][:, j_ifs] + ewma_resid["n_eff"][:, j_gfs]
    ) / 3.0
    neff_all_wmean = np.where(has_any, (ewma_resid["n_eff"] * w_norm).sum(axis=1), 0.0)

    return {
        "t4a_eqw_big3_prior": t4a_eqw_big3_prior,
        "t4b_priorw_big3_prior": t4b_priorw_big3_prior,
        "t4c_priorw_all_prior": t4c_priorw_all_prior,
        "t4a_eqw_big3": t4a_eqw_big3,
        "t4b_priorw_big3": t4b_priorw_big3,
        "t4c_priorw_all": t4c_priorw_all,
        "t4_big3_neff": neff_big3_mean,
        "t4_all_neff": neff_all_wmean,
    }


def compute_dual_head_ewma_features_ext(
    df: pd.DataFrame,
    *,
    fc_mat: np.ndarray,
    adjusted_mat: np.ndarray,
    y_prior_adapt: np.ndarray,
    y_cold: np.ndarray,
    separate_valid_hours: bool = True,
    include_diurnal_interactions: bool = False,
    half_life_days: float = 21.0,
    fast_half_life_days: float = 10.0,
    lag_days: int = 14,
    max_window_days: int | None = None,
    gate_k: float = 2.0,
    alpha_k: float = 3.0,
    conf_k: float = 8.0,
    dedup_policy: Literal["mean", "shortest_lead"] = "mean",
    excluded_stations: Iterable[str] | None = None,
    locked_mask: np.ndarray | pd.Series | None = None,
    auto_lock_holdout_and_aws: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Mirror of `tp07.models.features.compute_dual_head_ewma_features` with `separate_valid_hours` support.

    When `separate_valid_hours=False` and `include_diurnal_interactions=False`, outputs match
    legacy `tp07.models.features.compute_dual_head_ewma_features` bit-for-bit (`max_abs_diff == 0.0`).
    When `include_diurnal_interactions=True`, appends `hist_ewma_cold_bias_x_cos_vh` and
    `hist_ewma_cal_shift_x_cos_vh` for Track B `TP07-Ext-T2m`.
    """
    if gate_k <= 0.0 or not np.isfinite(gate_k):
        raise ValueError(f"gate_k must be finite and > 0, got {gate_k}")

    n = len(df)
    fc_arr = np.asarray(fc_mat, dtype=np.float64)
    adj_arr = np.asarray(adjusted_mat, dtype=np.float64)
    y_prior = np.asarray(y_prior_adapt, dtype=np.float64)
    y_c = np.asarray(y_cold, dtype=np.float64)

    station_col = "station_id" if "station_id" in df.columns else "station"
    valid_col = "forecast_valid_time" if "forecast_valid_time" in df.columns else "valid"
    init_col = "forecast_init_time" if "forecast_init_time" in df.columns else "init"
    lead_col = "forecast_lead_hours" if "forecast_lead_hours" in df.columns else "lead"
    obs_col = "observation_value" if "observation_value" in df.columns else "obs"

    work = pd.DataFrame(
        {
            station_col: df[station_col].astype(str).to_numpy(),
            valid_col: to_utc_ns(df[valid_col]).to_numpy(),
            init_col: to_utc_ns(df[init_col]).to_numpy(),
            lead_col: pd.to_numeric(df[lead_col], errors="coerce").fillna(24.0).to_numpy()
            if lead_col in df.columns
            else np.full(n, 24.0),
            obs_col: pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64)
            if obs_col in df.columns
            else np.full(n, np.nan, dtype=np.float64),
        },
        index=df.index,
    )
    if "obs_first_seen_utc" in df:
        work["obs_first_seen_utc"] = df["obs_first_seen_utc"]
    if "split" in df.columns:
        work["split"] = df["split"].astype(str).to_numpy()

    m_count = len(TP06_MODEL_ORDER)
    model_cols: list[str] = []
    for j, code in enumerate(TP06_MODEL_ORDER):
        col_name = f"_m_{code}"
        work[col_name] = fc_arr[:, j]
        model_cols.append(col_name)
    work["_m_prior"] = y_prior
    work["_m_cold"] = y_c
    all_hist_cols = [*model_cols, "_m_prior", "_m_cold"]

    ewma_main = compute_ewma_history(
        work,
        all_hist_cols,
        station_col=station_col,
        valid_col=valid_col,
        init_col=init_col,
        lead_col=lead_col,
        obs_col=obs_col,
        excluded_stations=excluded_stations,
        locked_mask=locked_mask,
        half_life_days=float(half_life_days),
        lag_days=int(lag_days),
        max_window_days=max_window_days,
        alpha_k=float(alpha_k),
        conf_k=float(conf_k),
        dedup_policy=dedup_policy,
        separate_valid_hours=bool(separate_valid_hours),
        auto_lock_holdout_and_aws=bool(auto_lock_holdout_and_aws),
    )

    ewma_fast = compute_ewma_history(
        work,
        ["_m_cold"],
        station_col=station_col,
        valid_col=valid_col,
        init_col=init_col,
        lead_col=lead_col,
        obs_col=obs_col,
        excluded_stations=excluded_stations,
        locked_mask=locked_mask,
        half_life_days=float(fast_half_life_days),
        lag_days=int(lag_days),
        max_window_days=max_window_days,
        alpha_k=float(alpha_k),
        conf_k=float(conf_k),
        dedup_policy=dedup_policy,
        separate_valid_hours=bool(separate_valid_hours),
        auto_lock_holdout_and_aws=bool(auto_lock_holdout_and_aws),
    )

    n_days_m = ewma_main["n_days"][:, :m_count]
    n_eff_m = ewma_main["n_eff"][:, :m_count]
    bias_m = ewma_main["ewma_bias"][:, :m_count]
    stdev_m = ewma_main["ewma_stdev"][:, :m_count]
    alpha_m = ewma_main["alpha"][:, :m_count]
    conf_m = ewma_main["conf"][:, :m_count]

    prior_bias = ewma_main["ewma_bias"][:, m_count]
    cold_n_eff = ewma_main["n_eff"][:, m_count + 1]
    cold_alpha = ewma_main["alpha"][:, m_count + 1]
    cold_bias = ewma_main["ewma_bias"][:, m_count + 1]
    cold_stdev = ewma_main["ewma_stdev"][:, m_count + 1]
    cold_bias_fast = ewma_fast["ewma_bias"][:, 0]

    avail = np.isfinite(fc_arr) & np.isfinite(adj_arr)
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    w_avail = prior_w[None, :] * avail
    w_sum = w_avail.sum(axis=1, keepdims=True)
    has_any = w_sum[:, 0] > 0.0
    w_norm = np.where(w_sum > 0.0, w_avail / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)

    phys_err_adapt = fc_arr - adj_arr
    bias_filled = np.where(np.isfinite(bias_m), bias_m, 0.0)
    corr_ewma = alpha_m * bias_filled + (1.0 - alpha_m) * np.where(
        np.isfinite(phys_err_adapt), phys_err_adapt, 0.0
    )
    adj_ewma = fc_arr - corr_ewma
    y_ewma_cal = np.where(has_any, np.nansum(adj_ewma * w_norm, axis=1), np.nan)

    stdev_filled = np.where(np.isfinite(stdev_m), stdev_m, 3.0)
    noise_m = conf_m * stdev_filled + (1.0 - conf_m) * 3.0
    skill_m = np.power(1.2 + noise_m, -1.65)
    dyn_raw = skill_m * w_norm
    dyn_sum = dyn_raw.sum(axis=1, keepdims=True)
    w_dyn = np.where(dyn_sum > 0.0, dyn_raw / np.where(dyn_sum > 0.0, dyn_sum, 1.0), w_norm)
    y_ewma_dyn = np.where(has_any, np.nansum(adj_ewma * w_dyn, axis=1), np.nan)

    n_eff_wmean = np.where(has_any, (n_eff_m * w_norm).sum(axis=1), 0.0)
    n_days_wmean = np.where(has_any, (n_days_m * w_norm).sum(axis=1), 0.0)
    alpha_wmean = np.where(has_any, (alpha_m * w_norm).sum(axis=1), 0.0)
    conf_wmean = np.where(has_any, (conf_m * w_norm).sum(axis=1), 0.0)
    weighted_noise = np.where(has_any, (noise_m * w_dyn).sum(axis=1), np.nan)
    weighted_spread = np.where(
        has_any,
        np.nansum(np.abs(adj_ewma - y_ewma_dyn[:, None]) * w_dyn, axis=1),
        np.nan,
    )
    max_weight = np.where(has_any, w_dyn.max(axis=1), np.nan)

    n_eff_gate = np.maximum(n_eff_wmean, cold_n_eff)
    n_eff_gate = np.where(np.isfinite(n_eff_gate) & (n_eff_gate > 0.0), n_eff_gate, 0.0)
    gate = np.where(n_eff_gate > 0.0, n_eff_gate / (n_eff_gate + float(gate_k)), 0.0)

    has_hist = n_eff_gate > 0.0
    valid_ts = to_utc_ns(df[valid_col])
    cos_doy = np.cos(2.0 * np.pi * (valid_ts.dt.day_of_year.to_numpy(dtype=np.float64) - 1.0) / 365.25)

    cold_bias_clean = np.where(has_hist, cold_bias, np.nan)
    cold_bias_shrunk = np.where(has_hist & np.isfinite(cold_bias), -cold_alpha * cold_bias, 0.0)
    cold_stdev_clean = np.where(has_hist, cold_stdev, np.nan)
    cold_bias_fast_clean = np.where(has_hist, cold_bias_fast, np.nan)
    cold_drift = np.where(
        has_hist & np.isfinite(cold_bias_fast) & np.isfinite(cold_bias),
        cold_bias_fast - cold_bias,
        np.nan,
    )
    prior_bias_clean = np.where(has_hist, prior_bias, np.nan)
    cal_shift = np.where(has_hist, y_ewma_cal - y_c, 0.0)
    dyn_shift = np.where(has_hist, y_ewma_dyn - y_c, 0.0)
    dyn_vs_cal = np.where(has_hist, y_ewma_dyn - y_ewma_cal, 0.0)

    ifs_b = np.where(has_hist, bias_m[:, _MODEL_IDX["IFS"]], np.nan)
    aifs_b = np.where(has_hist, bias_m[:, _MODEL_IDX["AIFS"]], np.nan)
    gfs_b = np.where(has_hist, bias_m[:, _MODEL_IDX["GFS"]], np.nan)

    hist_data: dict[str, np.ndarray] = {
        "hist_n_eff_wmean": np.where(has_hist, n_eff_wmean, 0.0),
        "hist_n_eff_cold": np.where(has_hist, cold_n_eff, 0.0),
        "hist_n_days_wmean": np.where(has_hist, n_days_wmean, 0.0),
        "hist_gate": gate,
        "hist_alpha_wmean": np.where(has_hist, alpha_wmean, 0.0),
        "hist_conf_wmean": np.where(has_hist, conf_wmean, 0.0),
        "hist_ewma_cold_bias": cold_bias_clean,
        "hist_ewma_cold_bias_shrunk": cold_bias_shrunk,
        "hist_ewma_cold_stdev": cold_stdev_clean,
        "hist_ewma_cold_bias_fast": cold_bias_fast_clean,
        "hist_ewma_cold_drift": cold_drift,
        "hist_ewma_prior_bias": prior_bias_clean,
        "hist_ewma_cal_shift": cal_shift,
        "hist_ewma_dyn_shift": dyn_shift,
        "hist_ewma_dyn_vs_cal": dyn_vs_cal,
        "hist_ewma_weighted_noise": np.where(has_hist, weighted_noise, np.nan),
        "hist_ewma_weighted_spread": np.where(has_hist, weighted_spread, np.nan),
        "hist_ewma_max_weight": np.where(has_hist, max_weight, np.nan),
        "hist_ewma_ifs_bias": ifs_b,
        "hist_ewma_aifs_bias": aifs_b,
        "hist_ewma_gfs_bias": gfs_b,
        "hist_ewma_ifs_minus_aifs_bias": np.where(
            has_hist & np.isfinite(ifs_b) & np.isfinite(aifs_b), ifs_b - aifs_b, np.nan
        ),
        "hist_ewma_cold_bias_x_winter": np.where(
            has_hist & np.isfinite(cold_bias_clean), cold_bias_clean * cos_doy, np.nan
        ),
        "hist_ewma_cal_shift_x_winter": np.where(has_hist, cal_shift * cos_doy, 0.0),
    }

    ordered_cols = list(HIST_ONLY_FEATURES)
    if include_diurnal_interactions:
        vh = valid_ts.dt.hour.to_numpy(dtype=np.float64)
        cos_vh_raw = np.cos(2.0 * np.pi * vh / 24.0)
        cos_vh = np.where(np.abs(cos_vh_raw) < 1e-12, 0.0, cos_vh_raw)
        hist_data["hist_ewma_cold_bias_x_cos_vh"] = np.where(
            has_hist & np.isfinite(cold_bias_clean), cold_bias_clean * cos_vh, np.nan
        )
        hist_data["hist_ewma_cal_shift_x_cos_vh"] = np.where(has_hist, cal_shift * cos_vh, 0.0)
        ordered_cols.extend(DIURNAL_EXTRA_HIST_FEATURES)

    out_dict = {
        c: np.where(np.isfinite(hist_data[c]), hist_data[c], np.nan).astype(np.float32)
        for c in ordered_cols
    }
    hist_df = pd.DataFrame(out_dict, index=df.index)
    assert_no_forbidden_features(hist_df.columns, head="hist")
    return hist_df, n_eff_gate.astype(np.float64), gate.astype(np.float64)


__all__ = [
    "DIURNAL_EXTRA_HIST_FEATURES",
    "EWMA_ALPHA_K",
    "EWMA_CONF_K",
    "EWMA_ERR_CLIP",
    "EWMA_HALF_LIFE_DAYS",
    "EWMA_LAG_DAYS",
    "apply_adaptive_lapse_tier_t2",
    "compute_dual_head_ewma_features_ext",
    "compute_ewma_tier_t3a_ext",
    "compute_multimodel_bridge_t4_ext",
    "compute_tier_t0_t1",
    "load_frozen_adaptive_lapse_prior",
]
