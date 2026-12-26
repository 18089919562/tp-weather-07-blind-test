"""Isomorphic 5-Seed Pure-CPU Dual-Head `TP07-Ext-Wind10m` Model for M3 Feature F8.

Architecture mirrors `tp07.models.{cold_head,hist_head,dual_head}`:
- `TerrainWindPrior` (train-only bounded multiplicative+additive physical prior, `w_hat >= 0`)
- `WindColdHead`: 5-seed (`7001..7005`) LightGBM Huber (`alpha=1.0`) residual ensemble on zero-history
  physical/terrain/boundary-layer features, with 5-fold Station-GroupKFold OOF for `WindHistHead`,
  25% model-subset & 20% aux dropout, and `val_core` early stopping (ZERO holdout/AWS!).
- `WindHistHead`: 5-seed (`7001..7005`) gated pseudo-Huber (`delta=1.0`) residual ensemble on
  `separate_valid_hours=True` 21d daily-dedup causal EWMA features (`lag=14, err_clip=15.0, alpha_k=3.0`,
  `auto_lock_holdout_and_aws=True`) with all-season 40% `(station_id, iso_week)` Station-History Dropout.
- Exact mathematical cold-start identity `y_hat == y_cold` whenever `n_eff == 0` (`gate(0) == 0.0`),
  and hard non-negativity `y_hat >= 0.0` everywhere.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp07.common.checksums import sha256_bytes, sha256_file, verify_bundle_sha256sums
from tp07.data.history import compute_ewma_history
from tp07.eval.anti_leakage import check_al01_holdout_and_aws_isolation
from tp07.models.cold_head import (
    DEFAULT_SEEDS,
    compute_cell_weights,
    make_cell_mae_feval,
    make_station_group_folds,
)
from tp07.models.features import assert_no_forbidden_features
from tp07.models.hist_head import (
    _make_gated_cell_mae_feval,
    _make_gated_huber_objective,
    compute_history_gate,
)
from tp07_eval.common.config import (
    CORE_53_IDS,
    DZ_CLIP_M,
    TRAIN_VALID_MAX_UTC,
    assert_lgb_cpu_params,
    atomic_write_json,
    atomic_write_text,
    enforce_pure_cpu,
    json_sanitize,
    to_utc_ns,
    write_dir_sha256sums,
)
from tp07_eval.ext_vars.wind_data import (
    WIND_ATMOS_AUX_COLS,
    WIND_D6_COLS,
    WIND_MODEL_ORDER,
    WIND_PRIOR_WEIGHTS,
)
from tp07_eval.ext_vars.wind_prior import TerrainWindPrior, TerrainWindPriorConfig

WIND_EWMA_HALF_LIFE_DAYS: float = 21.0
WIND_EWMA_FAST_HALF_LIFE_DAYS: float = 10.0
WIND_EWMA_LAG_DAYS: int = 14
WIND_EWMA_ERR_CLIP: float = 15.0
WIND_EWMA_ALPHA_K: float = 3.0
WIND_EWMA_CONF_K: float = 8.0
WIND_GATE_K: float = 2.0

WIND_COLD_LGB_PARAMS: dict[str, Any] = {
    "boosting_type": "gbdt",
    "objective": "huber",
    "alpha": 1.0,
    "learning_rate": 0.06,
    "num_leaves": 19,
    "max_depth": 5,
    "min_data_in_leaf": 100,
    "lambda_l1": 0.5,
    "lambda_l2": 8.0,
    "feature_fraction": 0.80,
    "bagging_fraction": 0.80,
    "bagging_freq": 1,
    "max_bin": 63,
    "min_gain_to_split": 0.01,
    "device_type": "cpu",
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "metric": "None",
}

WIND_HIST_LGB_PARAMS: dict[str, Any] = {
    "boosting_type": "gbdt",
    "learning_rate": 0.06,
    "num_leaves": 19,
    "max_depth": 5,
    "min_data_in_leaf": 95,
    "lambda_l1": 0.5,
    "lambda_l2": 8.0,
    "feature_fraction": 0.80,
    "bagging_fraction": 0.80,
    "bagging_freq": 1,
    "max_bin": 63,
    "min_gain_to_split": 0.01,
    "device_type": "cpu",
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "metric": "None",
}

WIND_HIST_ONLY_FEATURES: tuple[str, ...] = (
    "hist_n_eff_wmean",
    "hist_n_eff_cold",
    "hist_n_days_wmean",
    "hist_gate",
    "hist_alpha_wmean",
    "hist_conf_wmean",
    "hist_ewma_cold_bias",
    "hist_ewma_cold_bias_shrunk",
    "hist_ewma_cold_stdev",
    "hist_ewma_cold_bias_fast",
    "hist_ewma_cold_drift",
    "hist_ewma_prior_bias",
    "hist_ewma_cal_shift",
    "hist_ewma_dyn_shift",
    "hist_ewma_dyn_vs_cal",
    "hist_ewma_weighted_noise",
    "hist_ewma_weighted_spread",
    "hist_ewma_max_weight",
    "hist_ewma_ifs_bias",
    "hist_ewma_aifs_bias",
    "hist_ewma_gfs_bias",
    "hist_ewma_cold_bias_x_cos_vh",
)

_WIND_MODEL_IDX: dict[str, int] = {m: i for i, m in enumerate(WIND_MODEL_ORDER)}
_WIND_PRIOR_WEIGHTS_ARR: np.ndarray = np.asarray(WIND_PRIOR_WEIGHTS, dtype=np.float64)


def _weighted_row_mean(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    w = np.where(fin, weights[None, :], 0.0)
    wsum = np.sum(w, axis=1)
    num = np.sum(np.where(fin, mat * w, 0.0), axis=1)
    return np.where(wsum > 0.0, num / np.where(wsum > 0.0, wsum, 1.0), np.nan)


def _row_nanstd(mat: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    mean = np.sum(np.where(fin, mat, 0.0), axis=1) / np.maximum(cnt, 1)
    var = np.sum(np.where(fin, (mat - mean[:, None]) ** 2, 0.0), axis=1) / np.maximum(cnt, 1)
    return np.where(cnt >= 2, np.sqrt(np.maximum(var, 0.0)), 0.0)


def _row_nanmax_min(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fin = np.isfinite(mat)
    any_fin = np.any(fin, axis=1)
    mx = np.max(np.where(fin, mat, -np.inf), axis=1)
    mn = np.min(np.where(fin, mat, np.inf), axis=1)
    return np.where(any_fin, mx, np.nan), np.where(any_fin, mn, np.nan)


def _row_naniqr(mat: np.ndarray) -> np.ndarray:
    n = mat.shape[0]
    out = np.zeros(n, dtype=np.float64)
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    idx = np.flatnonzero(cnt >= 2)
    if len(idx) > 0:
        sub = mat[idx]
        q75 = np.nanpercentile(sub, 75.0, axis=1)
        q25 = np.nanpercentile(sub, 25.0, axis=1)
        out[idx] = np.maximum(0.0, q75 - q25)
    return out


def extract_wind_model_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(raw_wind_mat, dz_mat)` of shape `(N, 5)` in canonical `WIND_MODEL_ORDER`."""
    n = len(df)
    raw = np.full((n, len(WIND_MODEL_ORDER)), np.nan, dtype=np.float64)
    dz = np.full((n, len(WIND_MODEL_ORDER)), np.nan, dtype=np.float64)
    for j, code in enumerate(WIND_MODEL_ORDER):
        wc = f"w_{code}"
        dc = f"dz_{code}"
        if wc in df.columns:
            raw[:, j] = pd.to_numeric(df[wc], errors="coerce").to_numpy(dtype=np.float64)
        if dc in df.columns:
            dz[:, j] = pd.to_numeric(df[dc], errors="coerce").to_numpy(dtype=np.float64)
    return raw, dz


def build_wind_cold_features(
    df: pd.DataFrame,
    raw_wind_mat: np.ndarray,
    dz_mat: np.ndarray,
    adj_wind_mat: np.ndarray,
    y_prior_wind: np.ndarray,
    scale_mat: np.ndarray,
    offset_mat: np.ndarray,
) -> pd.DataFrame:
    """Build zero-history physical/terrain/boundary-layer feature matrix (`float32`, AL-02..05 verified)."""
    n = len(df)
    vts = to_utc_ns(df["forecast_valid_time"])
    doy = vts.dt.day_of_year.to_numpy(dtype=np.float64)
    vh = (
        vts.dt.hour.to_numpy(dtype=np.float64)
        + vts.dt.minute.to_numpy(dtype=np.float64) / 60.0
    )
    ang1 = 2.0 * np.pi * (doy / 365.25)
    ang2 = 4.0 * np.pi * (doy / 365.25)
    ang_vh = 2.0 * np.pi * (vh / 24.0)
    cos_vh = np.cos(ang_vh)

    fin_raw = np.isfinite(raw_wind_mat)
    n_avail = np.sum(fin_raw, axis=1).astype(np.float64)
    dz_avail = np.where(fin_raw, np.clip(dz_mat, -DZ_CLIP_M, DZ_CLIP_M), np.nan)
    mean_dz = _weighted_row_mean(dz_avail, _WIND_PRIOR_WEIGHTS_ARR)
    mean_dz = np.where(np.isfinite(mean_dz), mean_dz, 0.0)

    y_raw_wmean = _weighted_row_mean(raw_wind_mat, _WIND_PRIOR_WEIGHTS_ARR)
    y_prior_scale = _weighted_row_mean(np.where(fin_raw, scale_mat, np.nan), _WIND_PRIOR_WEIGHTS_ARR)
    y_prior_offset = _weighted_row_mean(np.where(fin_raw, offset_mat, np.nan), _WIND_PRIOR_WEIGHTS_ARR)
    raw_max, raw_min = _row_nanmax_min(raw_wind_mat)
    adj_max, adj_min = _row_nanmax_min(adj_wind_mat)
    adj_range = np.where(n_avail >= 2, adj_max - adj_min, 0.0)

    idx_ifs = _WIND_MODEL_IDX["IFS"]
    idx_aifs = _WIND_MODEL_IDX["AIFS"]
    idx_gfs = _WIND_MODEL_IDX["GFS"]

    svf = (
        pd.to_numeric(df["d6_svf"], errors="coerce").to_numpy(dtype=np.float64)
        if "d6_svf" in df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    elev = (
        pd.to_numeric(df["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
        if "station_elev_m" in df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )

    feats: dict[str, np.ndarray] = {
        # Timing & cyclic (7)
        "forecast_lead_hours": pd.to_numeric(df["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.float64),
        "sin_doy": np.sin(ang1),
        "cos_doy": np.cos(ang1),
        "sin_doy2": np.sin(ang2),
        "cos_doy2": np.cos(ang2),
        "sin_valid_hour": np.sin(ang_vh),
        "cos_valid_hour": cos_vh,
        # Terrain & grid mismatch (5)
        "station_elev_m": elev,
        "mean_dz_wmean": mean_dz,
        "dz_pos_m": np.maximum(mean_dz, 0.0),
        "dz_neg_m": np.minimum(mean_dz, 0.0),
        "abs_dz_m": np.abs(mean_dz),
        # Wind Prior & Multi-Model Wind State (19)
        "y_prior_wind": y_prior_wind,
        "y_prior_scale": y_prior_scale,
        "y_prior_offset": y_prior_offset,
        "y_raw_wind_wmean": y_raw_wmean,
        "y_raw_wind_max": raw_max,
        "y_raw_wind_min": raw_min,
        "y_prior_wind_shift": y_prior_wind - y_raw_wmean,
        "n_wind_models_avail": n_avail,
        "adj_wind_spread_std": _row_nanstd(adj_wind_mat),
        "adj_wind_spread_iqr": _row_naniqr(adj_wind_mat),
        "adj_wind_range": adj_range,
        "raw_wind_spread_std": _row_nanstd(raw_wind_mat),
        "adj_wind_diff_ifs": adj_wind_mat[:, idx_ifs] - y_prior_wind,
        "adj_wind_diff_aifs": adj_wind_mat[:, idx_aifs] - y_prior_wind,
        "adj_wind_diff_gfs": adj_wind_mat[:, idx_gfs] - y_prior_wind,
        "adj_wind_diff_ifs_aifs": adj_wind_mat[:, idx_ifs] - adj_wind_mat[:, idx_aifs],
        "adj_wind_diff_ifs_gfs": adj_wind_mat[:, idx_ifs] - adj_wind_mat[:, idx_gfs],
        "raw_wind_x_svf": y_raw_wmean * svf,
        "raw_wind_x_cos_vh": y_raw_wmean * cos_vh,
    }

    # Atmospheric boundary-layer aux (12)
    for col in WIND_ATMOS_AUX_COLS:
        feats[col] = (
            pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            if col in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )

    # D6 microclimate & terrain exposure (30 + d6_dem30_minus_station_elev_m)
    for col in (*WIND_D6_COLS, "d6_dem30_minus_station_elev_m"):
        if col == "d6_dem_30m_elevation_m":
            continue  # redundant with station_elev_m + d6_dem30_minus_station_elev_m
        feats[col] = (
            pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            if col in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )

    col_names = list(feats.keys())
    assert_no_forbidden_features(col_names, head="cold")
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in feats.items()}, index=df.index)


def compute_wind_ewma_features(
    df: pd.DataFrame,
    adj_wind_mat: np.ndarray,
    y_prior_wind: np.ndarray,
    y_cold: np.ndarray,
    *,
    obs_col: str = "obs_wind_ms",
    half_life_days: float = WIND_EWMA_HALF_LIFE_DAYS,
    fast_half_life_days: float = WIND_EWMA_FAST_HALF_LIFE_DAYS,
    lag_days: int = WIND_EWMA_LAG_DAYS,
    err_clip: float = WIND_EWMA_ERR_CLIP,
    alpha_k: float = WIND_EWMA_ALPHA_K,
    conf_k: float = WIND_EWMA_CONF_K,
    gate_k: float = WIND_GATE_K,
    separate_valid_hours: bool = True,
    auto_lock_holdout_and_aws: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Compute `separate_valid_hours=True` daily-dedup causal EWMA wind history features on the FULL panel."""
    n = len(df)
    n_models = len(WIND_MODEL_ORDER)
    aux_cols = [f"_adj_w_{m}" for m in WIND_MODEL_ORDER] + ["_y_prior_wind", "_y_cold_wind"]
    work = pd.DataFrame(
        {
            "station_id": df["station_id"].astype(str).to_numpy(),
            "forecast_valid_time": to_utc_ns(df["forecast_valid_time"]),
            "forecast_init_time": to_utc_ns(df["forecast_init_time"]),
            "forecast_lead_hours": pd.to_numeric(df["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.float64),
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
    for j, m in enumerate(WIND_MODEL_ORDER):
        work[f"_adj_w_{m}"] = adj_wind_mat[:, j]
    work["_y_prior_wind"] = y_prior_wind
    work["_y_cold_wind"] = y_cold

    ewma = compute_ewma_history(
        work,
        aux_cols,
        obs_col=obs_col,
        half_life_days=half_life_days,
        lag_days=lag_days,
        max_window_days=None,
        err_clip=err_clip,
        alpha_k=alpha_k,
        conf_k=conf_k,
        dedup_policy="mean",
        separate_valid_hours=separate_valid_hours,
        auto_lock_holdout_and_aws=auto_lock_holdout_and_aws,
    )
    ewma_fast = compute_ewma_history(
        work,
        ["_y_cold_wind"],
        obs_col=obs_col,
        half_life_days=fast_half_life_days,
        lag_days=lag_days,
        max_window_days=None,
        err_clip=err_clip,
        alpha_k=alpha_k,
        conf_k=conf_k,
        dedup_policy="mean",
        separate_valid_hours=separate_valid_hours,
        auto_lock_holdout_and_aws=auto_lock_holdout_and_aws,
    )

    m_bias = ewma["ewma_bias"][:, :n_models]
    m_stdev = ewma["ewma_stdev"][:, :n_models]
    m_neff = ewma["n_eff"][:, :n_models]
    m_ndays = ewma["n_days"][:, :n_models]
    m_alpha = ewma["alpha"][:, :n_models]
    m_conf = ewma["conf"][:, :n_models]

    prior_bias = ewma["ewma_bias"][:, n_models]
    cold_bias = ewma["ewma_bias"][:, n_models + 1]
    cold_stdev = ewma["ewma_stdev"][:, n_models + 1]
    cold_neff = ewma["n_eff"][:, n_models + 1]
    cold_alpha = ewma["alpha"][:, n_models + 1]
    cold_bias_fast = ewma_fast["ewma_bias"][:, 0]

    avail_m = np.isfinite(adj_wind_mat)
    neff_wmean = _weighted_row_mean(np.where(avail_m, m_neff, np.nan), _WIND_PRIOR_WEIGHTS_ARR)
    neff_wmean = np.where(np.isfinite(neff_wmean), neff_wmean, 0.0)
    ndays_wmean = _weighted_row_mean(np.where(avail_m, m_ndays, np.nan), _WIND_PRIOR_WEIGHTS_ARR)
    ndays_wmean = np.where(np.isfinite(ndays_wmean), ndays_wmean, 0.0)
    alpha_wmean = _weighted_row_mean(np.where(avail_m, m_alpha, np.nan), _WIND_PRIOR_WEIGHTS_ARR)
    alpha_wmean = np.where(np.isfinite(alpha_wmean), alpha_wmean, 0.0)
    conf_wmean = _weighted_row_mean(np.where(avail_m, m_conf, np.nan), _WIND_PRIOR_WEIGHTS_ARR)
    conf_wmean = np.where(np.isfinite(conf_wmean), conf_wmean, 0.0)

    # Calibrated per-model predictions and dynamic precision weights
    m_bias_shrunk = np.where(np.isfinite(m_bias), m_alpha * m_bias, 0.0)
    cal_mat = np.where(avail_m, np.maximum(0.0, adj_wind_mat - m_bias_shrunk), np.nan)
    y_cal_wmean = _weighted_row_mean(cal_mat, _WIND_PRIOR_WEIGHTS_ARR)

    # Dynamic inverse-variance weights (bounded smooth)
    eff_var = np.where(np.isfinite(m_stdev), m_stdev * m_stdev, 1.5**2) + 0.5**2
    dyn_raw_w = np.where(avail_m, _WIND_PRIOR_WEIGHTS_ARR[None, :] * (1.0 + m_conf) / np.maximum(eff_var, 0.25), 0.0)
    dyn_wsum = np.sum(dyn_raw_w, axis=1)
    dyn_w = np.where(dyn_wsum[:, None] > 0.0, dyn_raw_w / np.where(dyn_wsum[:, None] > 0.0, dyn_wsum[:, None], 1.0), 0.0)
    y_dyn = np.where(dyn_wsum > 0.0, np.sum(np.where(avail_m, cal_mat * dyn_w, 0.0), axis=1), np.nan)
    weighted_noise = np.where(dyn_wsum > 0.0, np.sum(np.where(avail_m, np.sqrt(eff_var) * dyn_w, 0.0), axis=1), np.nan)
    weighted_spread = np.where(
        dyn_wsum > 0.0,
        np.sqrt(np.maximum(0.0, np.sum(np.where(avail_m, dyn_w * (cal_mat - y_dyn[:, None]) ** 2, 0.0), axis=1))),
        0.0,
    )
    max_weight = np.where(dyn_wsum > 0.0, np.max(dyn_w, axis=1), 0.0)

    vts = to_utc_ns(df["forecast_valid_time"])
    vh = vts.dt.hour.to_numpy(dtype=np.float64) + vts.dt.minute.to_numpy(dtype=np.float64) / 60.0
    cos_vh = np.cos(2.0 * np.pi * (vh / 24.0))

    # Enforce strict cold-start mask when cold_neff == 0
    has_hist = np.isfinite(cold_neff) & (cold_neff > 0.0)
    gate = compute_history_gate(cold_neff, gate_k=gate_k)
    cold_bias_shrunk = np.where(has_hist & np.isfinite(cold_bias), cold_alpha * cold_bias, np.nan)
    cold_drift = np.where(
        has_hist & np.isfinite(cold_bias_fast) & np.isfinite(cold_bias),
        cold_bias_fast - cold_bias,
        np.nan,
    )

    h_feats: dict[str, np.ndarray] = {
        "hist_n_eff_wmean": np.where(has_hist, neff_wmean, 0.0),
        "hist_n_eff_cold": np.where(has_hist, cold_neff, 0.0),
        "hist_n_days_wmean": np.where(has_hist, ndays_wmean, 0.0),
        "hist_gate": gate,
        "hist_alpha_wmean": np.where(has_hist, alpha_wmean, 0.0),
        "hist_conf_wmean": np.where(has_hist, conf_wmean, 0.0),
        "hist_ewma_cold_bias": np.where(has_hist, cold_bias, np.nan),
        "hist_ewma_cold_bias_shrunk": cold_bias_shrunk,
        "hist_ewma_cold_stdev": np.where(has_hist, cold_stdev, np.nan),
        "hist_ewma_cold_bias_fast": np.where(has_hist, cold_bias_fast, np.nan),
        "hist_ewma_cold_drift": cold_drift,
        "hist_ewma_prior_bias": np.where(has_hist, prior_bias, np.nan),
        "hist_ewma_cal_shift": np.where(has_hist, y_cal_wmean - y_prior_wind, np.nan),
        "hist_ewma_dyn_shift": np.where(has_hist, y_dyn - y_prior_wind, np.nan),
        "hist_ewma_dyn_vs_cal": np.where(has_hist, y_dyn - y_cal_wmean, np.nan),
        "hist_ewma_weighted_noise": np.where(has_hist, weighted_noise, np.nan),
        "hist_ewma_weighted_spread": np.where(has_hist, weighted_spread, np.nan),
        "hist_ewma_max_weight": np.where(has_hist, max_weight, np.nan),
        "hist_ewma_ifs_bias": np.where(has_hist, m_bias[:, _WIND_MODEL_IDX["IFS"]], np.nan),
        "hist_ewma_aifs_bias": np.where(has_hist, m_bias[:, _WIND_MODEL_IDX["AIFS"]], np.nan),
        "hist_ewma_gfs_bias": np.where(has_hist, m_bias[:, _WIND_MODEL_IDX["GFS"]], np.nan),
        "hist_ewma_cold_bias_x_cos_vh": np.where(has_hist & np.isfinite(cold_bias), cold_bias * cos_vh, np.nan),
    }

    assert list(h_feats.keys()) == list(WIND_HIST_ONLY_FEATURES)
    assert_no_forbidden_features(list(h_feats.keys()), head="hist")
    X_h = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in h_feats.items()}, index=df.index)
    return X_h, np.where(has_hist, cold_neff, 0.0), np.where(has_hist, neff_wmean, 0.0)


def _augment_wind_cold_fold(
    df_tr: pd.DataFrame,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    raw_tr: np.ndarray,
    dz_tr: np.ndarray,
    adj_tr: np.ndarray,
    scale_tr: np.ndarray,
    offset_tr: np.ndarray,
    obs_tr: np.ndarray,
    rng: np.random.Generator,
    subset_prob: float = 0.25,
    aux_prob: float = 0.20,
    subset_copy_weight: float = 0.30,
    aux_copy_weight: float = 0.25,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Augment wind ColdHead training fold with single-model subset & aux-dropout copies."""
    X_parts = [X_tr]
    y_parts = [y_tr]
    w_parts = [w_tr]

    # 1. Model-subset dropout (single-model GFS-only or IFS-only on rows with >=2 models)
    n_avail = np.sum(np.isfinite(raw_tr), axis=1)
    multi_idx = np.flatnonzero(n_avail >= 2)
    if len(multi_idx) > 0 and subset_prob > 0.0:
        pick = multi_idx[rng.random(len(multi_idx)) < subset_prob]
        if len(pick) > 0:
            raw_sub = raw_tr[pick].copy()
            dz_sub = dz_tr[pick].copy()
            adj_sub = adj_tr[pick].copy()
            sc_sub = scale_tr[pick].copy()
            off_sub = offset_tr[pick].copy()
            idx_ifs = _WIND_MODEL_IDX["IFS"]
            idx_gfs = _WIND_MODEL_IDX["GFS"]
            keep_gfs = rng.random(len(pick)) < 0.5
            for r_i in range(len(pick)):
                if keep_gfs[r_i] and np.isfinite(raw_sub[r_i, idx_gfs]):
                    keep_col = idx_gfs
                elif np.isfinite(raw_sub[r_i, idx_ifs]):
                    keep_col = idx_ifs
                else:
                    fin_cols = np.flatnonzero(np.isfinite(raw_sub[r_i]))
                    keep_col = int(fin_cols[0])
                mask_drop = np.ones(len(WIND_MODEL_ORDER), dtype=bool)
                mask_drop[keep_col] = False
                raw_sub[r_i, mask_drop] = np.nan
                dz_sub[r_i, mask_drop] = np.nan
                adj_sub[r_i, mask_drop] = np.nan
                sc_sub[r_i, mask_drop] = np.nan
                off_sub[r_i, mask_drop] = np.nan

            y_prior_sub = _weighted_row_mean(adj_sub, _WIND_PRIOR_WEIGHTS_ARR)
            df_sub = df_tr.iloc[pick]
            X_sub = build_wind_cold_features(df_sub, raw_sub, dz_sub, adj_sub, y_prior_sub, sc_sub, off_sub)
            # Also mask 50% of D7/D5 atmos aux on subset copies (simulating AWS slots!)
            aux_mask_rows = rng.random(len(pick)) < 0.5
            if np.any(aux_mask_rows):
                pos_aux = np.flatnonzero(aux_mask_rows)
                for c in WIND_ATMOS_AUX_COLS:
                    if c in X_sub.columns:
                        X_sub.iloc[pos_aux, X_sub.columns.get_loc(c)] = np.float32(np.nan)
            X_parts.append(X_sub)
            y_parts.append(obs_tr[pick] - y_prior_sub)
            w_parts.append(w_tr[pick] * float(subset_copy_weight))

    # 2. Aux-block dropout
    if aux_prob > 0.0:
        pick_a = np.flatnonzero(rng.random(len(df_tr)) < aux_prob)
        if len(pick_a) > 0:
            X_aux = X_tr.iloc[pick_a].copy()
            for c in WIND_ATMOS_AUX_COLS:
                if c in X_aux.columns:
                    X_aux[c] = np.float32(np.nan)
            X_parts.append(X_aux)
            y_parts.append(y_tr[pick_a])
            w_parts.append(w_tr[pick_a] * float(aux_copy_weight))

    return (
        pd.concat(X_parts, ignore_index=True),
        np.concatenate(y_parts),
        np.concatenate(w_parts),
    )


def _apply_wind_history_dropout(
    df_tr: pd.DataFrame,
    X_hist_tr: pd.DataFrame,
    y_res_tr: np.ndarray,
    n_eff_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    dropout_rate: float = 0.40,
    gate_k: float = WIND_GATE_K,
    full_drop_weight_scale: float = 0.25,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """All-season 40% `(station_id, iso_week)` Station-History Dropout tuned to wind scale (`sd in [0.3, 3.0]`)."""
    X_out = X_hist_tr.copy()
    y_out = np.asarray(y_res_tr, dtype=np.float64).copy()
    ne_arr = np.asarray(n_eff_tr, dtype=np.float64).copy()
    w_out = np.asarray(w_tr, dtype=np.float64).copy()
    gate_train = compute_history_gate(ne_arr, gate_k=gate_k)

    n = len(X_out)
    season_rates: dict[str, float] = {"DJF": 0.0, "MAM": 0.0, "JJA": 0.0, "SON": 0.0, "overall": 0.0}
    if n == 0 or dropout_rate <= 0.0:
        return X_out, y_out, gate_train, w_out, season_rates

    vts = to_utc_ns(df_tr["forecast_valid_time"])
    months = vts.dt.month.to_numpy(dtype=np.int32)
    iso = vts.dt.isocalendar()
    wk_key = (
        df_tr["station_id"].astype(str).to_numpy()
        + "|"
        + iso["year"].astype(str).to_numpy()
        + "W"
        + iso["week"].astype(str).to_numpy()
    )

    has_hist = ne_arr > 0.0
    full_drop = np.zeros(n, dtype=bool)
    part_drop = np.zeros(n, dtype=bool)
    part_scale = np.ones(n, dtype=np.float64)

    season_map = {
        "DJF": np.isin(months, [12, 1, 2]),
        "MAM": np.isin(months, [3, 4, 5]),
        "JJA": np.isin(months, [6, 7, 8]),
        "SON": np.isin(months, [9, 10, 11]),
    }
    p = float(np.clip(dropout_rate, 0.0, 0.90))
    for s_name, s_mask in season_map.items():
        elig = np.flatnonzero(s_mask & has_hist)
        if len(elig) == 0:
            continue
        blk = pd.Series(wk_key[elig])
        groups = list(blk.groupby(blk, sort=True).indices.values())
        draws = rng.random(len(groups))
        for g_i, local_ix in enumerate(groups):
            d = draws[g_i]
            if d < 0.5 * p:
                full_drop[elig[local_ix]] = True
            elif d < p:
                rows_g = elig[local_ix]
                part_drop[rows_g] = True
                part_scale[rows_g] = float(rng.uniform(0.10, 0.55))
        season_rates[s_name] = round(float(((full_drop | part_drop) & s_mask & has_hist).sum() / len(elig)), 4)

    if int(has_hist.sum()) > 0:
        season_rates["overall"] = round(
            float(((full_drop | part_drop) & has_hist).sum() / int(has_hist.sum())), 4
        )

    # Partial attenuation with wind-scale jitter (`sd in [0.3, 3.0] m/s`)
    if np.any(part_drop):
        pm = part_drop
        sc = part_scale[pm]
        ne_sc = np.maximum(0.25, ne_arr[pm] * sc)
        gate_sc = compute_history_gate(ne_sc, gate_k=gate_k)
        gate_train[pm] = gate_sc
        for c in ("hist_n_eff_wmean", "hist_n_eff_cold", "hist_n_days_wmean"):
            if c in X_out.columns:
                X_out.loc[pm, c] = (X_out.loc[pm, c].to_numpy(dtype=np.float64) * sc).astype(np.float32)
        if "hist_gate" in X_out.columns:
            X_out.loc[pm, "hist_gate"] = gate_sc.astype(np.float32)
        if "hist_alpha_wmean" in X_out.columns:
            X_out.loc[pm, "hist_alpha_wmean"] = (ne_sc / (ne_sc + WIND_EWMA_ALPHA_K)).astype(np.float32)
        if "hist_conf_wmean" in X_out.columns:
            X_out.loc[pm, "hist_conf_wmean"] = (ne_sc / (ne_sc + WIND_EWMA_CONF_K)).astype(np.float32)

        sd_base = np.clip(
            pd.to_numeric(X_out.loc[pm, "hist_ewma_cold_stdev"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64),
            0.3,
            3.0,
        )
        jitter = rng.normal(0.0, sd_base / np.sqrt(np.maximum(ne_sc, 1.0))) * 0.5
        for c in ("hist_ewma_cold_bias", "hist_ewma_cold_bias_shrunk", "hist_ewma_prior_bias"):
            if c in X_out.columns:
                vals = pd.to_numeric(X_out.loc[pm, c], errors="coerce").to_numpy(dtype=np.float64)
                X_out.loc[pm, c] = (vals + jitter).astype(np.float32)

    # Full history dropout + naturally zero-history rows
    zero_mask = full_drop | (~has_hist)
    if np.any(zero_mask):
        for c in WIND_HIST_ONLY_FEATURES:
            if c not in X_out.columns:
                continue
            if c in ("hist_n_eff_wmean", "hist_n_eff_cold", "hist_n_days_wmean", "hist_gate", "hist_alpha_wmean", "hist_conf_wmean"):
                X_out.loc[zero_mask, c] = np.float32(0.0)
            else:
                X_out.loc[zero_mask, c] = np.float32(np.nan)
        y_out[zero_mask] = 0.0
        gate_train[zero_mask] = 1.0
        w_out[zero_mask] *= float(full_drop_weight_scale)

    return X_out, y_out, gate_train, w_out, season_rates


class TP07WindDualHeadModel:
    """5-seed pure-CPU Dual-Head 10m wind speed model (`TP07-Ext-Wind10m`)."""

    def __init__(
        self,
        *,
        prior_config: TerrainWindPriorConfig | None = None,
        seeds: Sequence[int] = DEFAULT_SEEDS,
        max_threads: int = 2,
        gate_k: float = WIND_GATE_K,
    ) -> None:
        self.prior: TerrainWindPrior = TerrainWindPrior(config=prior_config)
        self.seeds: tuple[int, ...] = tuple(int(s) for s in seeds)
        self.max_threads: int = int(max_threads)
        self.gate_k: float = float(gate_k)
        self.cold_features_: list[str] = []
        self.hist_features_: list[str] = []
        self.cold_boosters_: dict[int, lgb.Booster] = {}
        self.hist_boosters_: dict[int, lgb.Booster] = {}
        self.fit_summary_: dict[str, Any] = {}
        self.fitted_: bool = False

    def fit(
        self,
        df_full_panel: pd.DataFrame,
        *,
        obs_col: str = "obs_wind_ms",
        max_rounds_cold: int = 400,
        max_rounds_hist: int = 400,
        stopping_rounds: int = 35,
    ) -> "TP07WindDualHeadModel":
        """Train prior + OOF ColdHead + 5-seed ColdHead + 5-seed HistHead strictly on `train` / `val_core`."""
        enforce_pure_cpu(max_threads=self.max_threads)
        t0 = time.perf_counter()

        raw_all, dz_all = extract_wind_model_matrices(df_full_panel)
        has_any_model = np.any(np.isfinite(raw_all), axis=1)
        obs_all = pd.to_numeric(df_full_panel[obs_col], errors="coerce").to_numpy(dtype=np.float64)
        obs_ok = np.isfinite(obs_all) & (obs_all >= 0.0)
        vts_all = to_utc_ns(df_full_panel["forecast_valid_time"])

        tr_mask = (
            (df_full_panel["split"].astype(str) == "train").to_numpy()
            & (vts_all <= pd.Timestamp(TRAIN_VALID_MAX_UTC)).to_numpy()
            & obs_ok
            & has_any_model
        )
        va_mask = (
            (df_full_panel["split"].astype(str) == "val").to_numpy()
            & df_full_panel["station_id"].astype(str).isin(CORE_53_IDS).to_numpy()
            & obs_ok
            & has_any_model
        )
        df_tr = df_full_panel.loc[tr_mask].copy()
        df_va = df_full_panel.loc[va_mask].copy()

        # Hard AL-01 check (zero holdout, zero AWS, strict purge gap!)
        check_al01_holdout_and_aws_isolation(
            df_tr,
            val_df=df_va,
            valid_col="forecast_valid_time",
            max_train_valid_utc=TRAIN_VALID_MAX_UTC,
        ).raise_if_failed()

        # 1. Fit TerrainWindPrior strictly on df_tr
        self.prior.fit(df_tr, obs_col=obs_col, check_leakage=True)
        print(
            f"  [wind-fit] TerrainWindPrior fitted in {time.perf_counter()-t0:.1f}s "
            f"(train={len(df_tr)}, val_core={len(df_va)})",
            flush=True,
        )

        # 2. Apply prior on full unfiltered panel
        y_prior_all, adj_all, scale_all, offset_all = self.prior.apply_prior_arrays(
            df_full_panel, raw_all, dz_all, WIND_PRIOR_WEIGHTS
        )

        # 3. Build ColdHead feature matrices on train & val_core
        X_cold_tr = build_wind_cold_features(
            df_tr,
            raw_all[tr_mask],
            dz_all[tr_mask],
            adj_all[tr_mask],
            y_prior_all[tr_mask],
            scale_all[tr_mask],
            offset_all[tr_mask],
        )
        X_cold_va = build_wind_cold_features(
            df_va,
            raw_all[va_mask],
            dz_all[va_mask],
            adj_all[va_mask],
            y_prior_all[va_mask],
            scale_all[va_mask],
            offset_all[va_mask],
        )
        self.cold_features_ = list(X_cold_tr.columns)
        assert_no_forbidden_features(self.cold_features_, head="cold")

        y_cold_res_tr = obs_all[tr_mask] - y_prior_all[tr_mask]
        y_cold_res_va = obs_all[va_mask] - y_prior_all[va_mask]
        w_cell_tr = compute_cell_weights(df_tr)
        w_cell_va = compute_cell_weights(df_va)

        # Phase A: 5-fold elevation-stratified Station-GroupKFold OOF on train for leak-free HistHead target
        folds = make_station_group_folds(df_tr, n_folds=5)
        oof_res = np.zeros(len(df_tr), dtype=np.float64)
        oof_best_iters: list[int] = []
        raw_tr_sub = raw_all[tr_mask]
        dz_tr_sub = dz_all[tr_mask]
        adj_tr_sub = adj_all[tr_mask]
        sc_tr_sub = scale_all[tr_mask]
        off_tr_sub = offset_all[tr_mask]
        obs_tr_sub = obs_all[tr_mask]

        for f_idx in range(5):
            va_f = folds == f_idx
            tr_f = ~va_f
            rng_f = np.random.default_rng(7100 + f_idx)
            X_aug, y_aug, w_aug = _augment_wind_cold_fold(
                df_tr.iloc[tr_f],
                X_cold_tr.iloc[tr_f],
                y_cold_res_tr[tr_f],
                w_cell_tr[tr_f],
                raw_tr=raw_tr_sub[tr_f],
                dz_tr=dz_tr_sub[tr_f],
                adj_tr=adj_tr_sub[tr_f],
                scale_tr=sc_tr_sub[tr_f],
                offset_tr=off_tr_sub[tr_f],
                obs_tr=obs_tr_sub[tr_f],
                rng=rng_f,
            )
            params = dict(WIND_COLD_LGB_PARAMS)
            params["seed"] = 7100 + f_idx
            params["num_threads"] = self.max_threads
            assert_lgb_cpu_params(params)

            dtr = lgb.Dataset(X_aug, label=y_aug, weight=w_aug, free_raw_data=True)
            dva = lgb.Dataset(X_cold_tr.iloc[va_f], label=y_cold_res_tr[va_f], reference=dtr, free_raw_data=True)
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=max_rounds_cold,
                valid_sets=[dva],
                feval=make_cell_mae_feval(w_cell_tr[va_f]),
                callbacks=[lgb.early_stopping(stopping_rounds, verbose=False)],
            )
            best_it = int(bst.best_iteration) if bst.best_iteration and bst.best_iteration > 0 else max_rounds_cold
            oof_best_iters.append(best_it)
            oof_res[va_f] = bst.predict(X_cold_tr.iloc[va_f], num_iteration=best_it)
            print(f"  [wind-fit] OOF fold {f_idx+1}/5 best_it={best_it} ({time.perf_counter()-t0:.1f}s)", flush=True)
            del bst, dtr, dva, X_aug
            gc.collect()

        # Phase B: Final 5-seed ColdHead ensemble trained on 100% of train, early-stopped strictly on val_core
        self.cold_boosters_ = {}
        cold_best_iters: dict[int, int] = {}
        cold_val_maes: dict[int, float] = {}
        va_cold_preds: list[np.ndarray] = []

        for seed in self.seeds:
            rng_s = np.random.default_rng(seed)
            X_aug, y_aug, w_aug = _augment_wind_cold_fold(
                df_tr,
                X_cold_tr,
                y_cold_res_tr,
                w_cell_tr,
                raw_tr=raw_tr_sub,
                dz_tr=dz_tr_sub,
                adj_tr=adj_tr_sub,
                scale_tr=sc_tr_sub,
                offset_tr=off_tr_sub,
                obs_tr=obs_tr_sub,
                rng=rng_s,
            )
            params = dict(WIND_COLD_LGB_PARAMS)
            params["seed"] = int(seed)
            params["num_threads"] = self.max_threads
            assert_lgb_cpu_params(params)

            dtr = lgb.Dataset(X_aug, label=y_aug, weight=w_aug, free_raw_data=True)
            dva = lgb.Dataset(X_cold_va, label=y_cold_res_va, reference=dtr, free_raw_data=True)
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=max_rounds_cold,
                valid_sets=[dva],
                feval=make_cell_mae_feval(w_cell_va),
                callbacks=[lgb.early_stopping(stopping_rounds, verbose=False)],
            )
            best_it = int(bst.best_iteration) if bst.best_iteration and bst.best_iteration > 0 else max_rounds_cold
            self.cold_boosters_[seed] = bst
            cold_best_iters[seed] = best_it
            pred_va_res = bst.predict(X_cold_va, num_iteration=best_it)
            va_cold_preds.append(pred_va_res)
            pred_va_w = np.maximum(0.0, y_prior_all[va_mask] + pred_va_res)
            cold_val_maes[seed] = float(np.sum(w_cell_va * np.abs(pred_va_w - obs_all[va_mask])) / np.sum(w_cell_va))
            print(f"  [wind-fit] ColdHead seed={seed} best_it={best_it} val_mae={cold_val_maes[seed]:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
            del dtr, dva, X_aug
            gc.collect()

        # Construct leak-free y_cold across the FULL panel (OOF on train rows, 5-seed mean elsewhere)
        X_cold_all = build_wind_cold_features(
            df_full_panel, raw_all, dz_all, adj_all, y_prior_all, scale_all, offset_all
        )
        cold_res_all = np.mean(
            [
                bst.predict(X_cold_all, num_iteration=cold_best_iters[s])
                for s, bst in self.cold_boosters_.items()
            ],
            axis=0,
        )
        cold_res_for_hist = cold_res_all.copy()
        cold_res_for_hist[tr_mask] = oof_res
        y_cold_for_hist = np.maximum(0.0, y_prior_all + cold_res_for_hist)

        # Phase C: Compute separate_valid_hours=True 21d EWMA on FULL panel & train 5-seed HistHead
        X_h_only_all, neff_cold_all, _ = compute_wind_ewma_features(
            df_full_panel,
            adj_all,
            y_prior_all,
            y_cold_for_hist,
            obs_col=obs_col,
            separate_valid_hours=True,
            auto_lock_holdout_and_aws=True,
        )
        X_hist_tr = pd.concat([X_cold_tr, X_h_only_all.loc[tr_mask]], axis=1)
        X_hist_va = pd.concat([X_cold_va, X_h_only_all.loc[va_mask]], axis=1)
        self.hist_features_ = list(X_hist_tr.columns)
        assert_no_forbidden_features(self.hist_features_, head="hist")

        y_hist_res_tr = obs_all[tr_mask] - y_cold_for_hist[tr_mask]
        y_hist_res_va = obs_all[va_mask] - y_cold_for_hist[va_mask]
        neff_tr = neff_cold_all[tr_mask]
        neff_va = neff_cold_all[va_mask]
        gate_va = compute_history_gate(neff_va, gate_k=self.gate_k)

        del X_cold_all, X_h_only_all
        gc.collect()

        self.hist_boosters_ = {}
        hist_best_iters: dict[int, int] = {}
        hist_val_maes: dict[int, float] = {}
        dropout_rates_log: dict[int, dict[str, float]] = {}

        for seed in self.seeds:
            rng_h = np.random.default_rng(seed + 1000)
            X_h_drop, y_h_drop, gate_tr_drop, w_h_drop, s_rates = _apply_wind_history_dropout(
                df_tr,
                X_hist_tr,
                y_hist_res_tr,
                neff_tr,
                w_cell_tr,
                dropout_rate=0.40,
                gate_k=self.gate_k,
                rng=rng_h,
            )
            dropout_rates_log[seed] = s_rates
            params = dict(WIND_HIST_LGB_PARAMS)
            params["seed"] = int(seed)
            params["num_threads"] = self.max_threads
            params["objective"] = _make_gated_huber_objective(gate_tr_drop, w_h_drop, delta=1.0)
            assert_lgb_cpu_params({k: v for k, v in params.items() if k != "objective"})

            dtr = lgb.Dataset(X_h_drop, label=y_h_drop, free_raw_data=True)
            dva = lgb.Dataset(X_hist_va, label=y_hist_res_va, reference=dtr, free_raw_data=True)
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=max_rounds_hist,
                valid_sets=[dva],
                feval=_make_gated_cell_mae_feval(gate_va, w_cell_va),
                callbacks=[lgb.early_stopping(stopping_rounds, verbose=False)],
            )
            best_it = int(bst.best_iteration) if bst.best_iteration and bst.best_iteration > 0 else max_rounds_hist
            self.hist_boosters_[seed] = bst
            hist_best_iters[seed] = best_it
            delta_va = bst.predict(X_hist_va, num_iteration=best_it)
            y_va_hat = np.where(
                neff_va > 0.0,
                np.maximum(0.0, y_cold_for_hist[va_mask] + gate_va * delta_va),
                y_cold_for_hist[va_mask],
            )
            hist_val_maes[seed] = float(np.sum(w_cell_va * np.abs(y_va_hat - obs_all[va_mask])) / np.sum(w_cell_va))
            print(f"  [wind-fit] HistHead seed={seed} best_it={best_it} val_mae={hist_val_maes[seed]:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
            del dtr, dva, X_h_drop
            gc.collect()

        self.fitted_ = True
        self.fit_summary_ = {
            "train_rows": int(len(df_tr)),
            "train_unique_stations": int(df_tr["station_id"].nunique()),
            "train_valid_max_utc": str(to_utc_ns(df_tr["forecast_valid_time"]).max()),
            "val_core_rows": int(len(df_va)),
            "val_core_unique_stations": int(df_va["station_id"].nunique()),
            "holdout_rows_in_fit": 0,
            "aws_rows_in_fit": 0,
            "seeds": list(self.seeds),
            "n_cold_features": len(self.cold_features_),
            "n_hist_features": len(self.hist_features_),
            "oof_best_iterations": oof_best_iters,
            "cold_best_iterations": {str(k): v for k, v in cold_best_iters.items()},
            "cold_val_core_cell_mae": {str(k): round(v, 6) for k, v in cold_val_maes.items()},
            "hist_best_iterations": {str(k): v for k, v in hist_best_iters.items()},
            "hist_val_core_cell_mae": {str(k): round(v, 6) for k, v in hist_val_maes.items()},
            "history_dropout_season_rates_seed0": dropout_rates_log[self.seeds[0]],
            "fit_wall_sec": round(time.perf_counter() - t0, 2),
        }
        return self

    def predict_components(
        self,
        df_panel: pd.DataFrame,
        *,
        obs_col: str = "obs_wind_ms",
        force_cold_start: bool = False,
        separate_valid_hours: bool = True,
        lag_days: int = WIND_EWMA_LAG_DAYS,
    ) -> dict[str, np.ndarray]:
        """Predict `y_prior_wind`, `y_cold`, `y_hat`, `n_eff`, `gate`, `delta_hist`, and per-seed `y_cold_seeds`."""
        if not self.fitted_:
            raise RuntimeError("TP07WindDualHeadModel must be fitted or loaded before predict_components")
        enforce_pure_cpu(max_threads=self.max_threads)

        raw_mat, dz_mat = extract_wind_model_matrices(df_panel)
        y_prior, adj_mat, scale_mat, offset_mat = self.prior.apply_prior_arrays(
            df_panel, raw_mat, dz_mat, WIND_PRIOR_WEIGHTS
        )
        X_cold = build_wind_cold_features(df_panel, raw_mat, dz_mat, adj_mat, y_prior, scale_mat, offset_mat)
        X_cold = X_cold[self.cold_features_]

        cold_seed_res = np.vstack(
            [
                self.cold_boosters_[s].predict(X_cold, num_iteration=self.cold_boosters_[s].best_iteration or None)
                for s in self.seeds
            ]
        )
        cold_res_mean = np.mean(cold_seed_res, axis=0)
        y_cold_raw = y_prior + cold_res_mean
        y_cold = np.where(np.isfinite(y_cold_raw), np.maximum(0.0, y_cold_raw), np.nan)
        y_cold_seeds = np.where(
            np.isfinite(y_prior[None, :] + cold_seed_res),
            np.maximum(0.0, y_prior[None, :] + cold_seed_res),
            np.nan,
        )

        if force_cold_start:
            n = len(df_panel)
            return {
                "y_prior_wind": y_prior,
                "adj_wind_mat": adj_mat,
                "y_cold": y_cold,
                "y_cold_seeds": y_cold_seeds,
                "delta_hist": np.zeros(n, dtype=np.float64),
                "n_eff": np.zeros(n, dtype=np.float64),
                "gate": np.zeros(n, dtype=np.float64),
                "y_hat": y_cold.copy(),
            }

        X_h_only, n_eff, _ = compute_wind_ewma_features(
            df_panel,
            adj_mat,
            y_prior,
            y_cold,
            obs_col=obs_col,
            lag_days=lag_days,
            separate_valid_hours=separate_valid_hours,
            auto_lock_holdout_and_aws=True,
        )
        X_hist = pd.concat([X_cold, X_h_only], axis=1)[self.hist_features_]
        hist_seed_delta = np.vstack(
            [
                self.hist_boosters_[s].predict(X_hist, num_iteration=self.hist_boosters_[s].best_iteration or None)
                for s in self.seeds
            ]
        )
        delta_hist = np.mean(hist_seed_delta, axis=0)

        has_hist = np.isfinite(n_eff) & (n_eff > 0.0)
        gate = np.where(has_hist, n_eff / (n_eff + self.gate_k), 0.0)
        # Bit-for-bit identity y_hat == y_cold whenever n_eff == 0; non-negative everywhere!
        y_hat = np.where(
            has_hist,
            np.where(np.isfinite(y_cold), np.maximum(0.0, y_cold + gate * delta_hist), np.nan),
            y_cold,
        )
        assert not np.any(y_hat[np.isfinite(y_hat)] < 0.0), "TP07WindDualHeadModel produced negative wind!"
        return {
            "y_prior_wind": y_prior,
            "adj_wind_mat": adj_mat,
            "y_cold": y_cold,
            "y_cold_seeds": y_cold_seeds,
            "delta_hist": delta_hist,
            "n_eff": n_eff,
            "gate": gate,
            "y_hat": y_hat,
        }

    def save(self, model_dir: Path | str, *, reload_max_abs_diff: float = 0.0) -> dict[str, Any]:
        """Save prior + 5-seed ColdHead + 5-seed HistHead + `manifest.json` + `SHA256SUMS`."""
        root = Path(model_dir)
        prior_dir = root / "prior"
        cold_dir = root / "cold_head"
        hist_dir = root / "hist_head"
        prior_dir.mkdir(parents=True, exist_ok=True)
        cold_dir.mkdir(parents=True, exist_ok=True)
        hist_dir.mkdir(parents=True, exist_ok=True)

        written: list[Path] = []
        prior_path = self.prior.save(prior_dir / "terrain_wind_prior.json")
        written.append(prior_path)

        cold_meta = {
            "seeds": list(self.seeds),
            "features": list(self.cold_features_),
            "best_iterations": {
                str(s): int(self.cold_boosters_[s].best_iteration or 0) for s in self.seeds
            },
            "params": WIND_COLD_LGB_PARAMS,
        }
        written.append(atomic_write_json(cold_meta, cold_dir / "meta.json"))
        for s in self.seeds:
            txt_p = cold_dir / f"cold_s{s}_f0.txt"
            model_str = self.cold_boosters_[s].model_to_string(
                num_iteration=self.cold_boosters_[s].best_iteration or None
            )
            written.append(atomic_write_text(model_str, txt_p))

        hist_meta = {
            "seeds": list(self.seeds),
            "features": list(self.hist_features_),
            "gate_k": float(self.gate_k),
            "ewma_params": {
                "half_life_days": WIND_EWMA_HALF_LIFE_DAYS,
                "fast_half_life_days": WIND_EWMA_FAST_HALF_LIFE_DAYS,
                "lag_days": WIND_EWMA_LAG_DAYS,
                "err_clip": WIND_EWMA_ERR_CLIP,
                "alpha_k": WIND_EWMA_ALPHA_K,
                "conf_k": WIND_EWMA_CONF_K,
                "separate_valid_hours": True,
                "auto_lock_holdout_and_aws": True,
            },
            "best_iterations": {
                str(s): int(self.hist_boosters_[s].best_iteration or 0) for s in self.seeds
            },
            "params": WIND_HIST_LGB_PARAMS,
        }
        written.append(atomic_write_json(hist_meta, hist_dir / "meta.json"))
        for s in self.seeds:
            txt_p = hist_dir / f"hist_s{s}_f0.txt"
            model_str = self.hist_boosters_[s].model_to_string(
                num_iteration=self.hist_boosters_[s].best_iteration or None
            )
            written.append(atomic_write_text(model_str, txt_p))

        files_sha = {
            p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(written, key=lambda x: x.relative_to(root).as_posix())
        }
        bundle_sha = sha256_bytes(
            "".join(f"{files_sha[k]}  {k}\n" for k in sorted(files_sha)).encode("utf-8")
        )
        manifest = {
            "schema_version": "tp07_ext_wind10m_bundle_v1",
            "model_name": "tp07_ext_wind10m",
            "seeds": list(self.seeds),
            "gate_k": float(self.gate_k),
            "cold_features": list(self.cold_features_),
            "hist_features": list(self.hist_features_),
            "holdout_rows_in_fit": 0,
            "aws_rows_in_fit": 0,
            "train_valid_max_utc": self.fit_summary_.get("train_valid_max_utc"),
            "fit_summary": self.fit_summary_,
            "reload_max_abs_diff": float(reload_max_abs_diff),
            "bundle_sha256": bundle_sha,
            "files_sha256": files_sha,
        }
        man_path = atomic_write_json(manifest, root / "manifest.json")
        all_hashed = sorted([*written, man_path], key=lambda x: x.relative_to(root).as_posix())
        write_dir_sha256sums(root, all_hashed, out_path=root / "SHA256SUMS")
        return manifest

    @classmethod
    def load(cls, model_dir: Path | str, *, verify_sha256: bool = True, max_threads: int = 2) -> "TP07WindDualHeadModel":
        root = Path(model_dir)
        if verify_sha256:
            verify_bundle_sha256sums(root, required=("manifest.json",))

        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        obj = cls(
            seeds=manifest["seeds"],
            max_threads=max_threads,
            gate_k=float(manifest.get("gate_k", WIND_GATE_K)),
        )
        obj.prior = TerrainWindPrior.load(root / "prior" / "terrain_wind_prior.json")
        obj.cold_features_ = list(manifest["cold_features"])
        obj.hist_features_ = list(manifest["hist_features"])
        assert_no_forbidden_features(obj.cold_features_, head="cold")
        assert_no_forbidden_features(obj.hist_features_, head="hist")

        for s in obj.seeds:
            c_txt = (root / "cold_head" / f"cold_s{s}_f0.txt").read_text(encoding="utf-8")
            h_txt = (root / "hist_head" / f"hist_s{s}_f0.txt").read_text(encoding="utf-8")
            obj.cold_boosters_[s] = lgb.Booster(model_str=c_txt)
            obj.hist_boosters_[s] = lgb.Booster(model_str=h_txt)

        obj.fit_summary_ = dict(manifest.get("fit_summary", {}))
        obj.fitted_ = True
        return obj


__all__ = [
    "TP07WindDualHeadModel",
    "WIND_COLD_LGB_PARAMS",
    "WIND_EWMA_ALPHA_K",
    "WIND_EWMA_CONF_K",
    "WIND_EWMA_ERR_CLIP",
    "WIND_EWMA_FAST_HALF_LIFE_DAYS",
    "WIND_EWMA_HALF_LIFE_DAYS",
    "WIND_EWMA_LAG_DAYS",
    "WIND_GATE_K",
    "WIND_HIST_LGB_PARAMS",
    "WIND_HIST_ONLY_FEATURES",
    "build_wind_cold_features",
    "compute_wind_ewma_features",
    "extract_wind_model_matrices",
]
