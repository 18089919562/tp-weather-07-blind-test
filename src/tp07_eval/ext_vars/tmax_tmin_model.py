"""Isomorphic 5-Seed Pure-CPU Dual-Head `TP07-Ext-Tmax` & `TP07-Ext-Tmin` Models for M3 Feature F9.

Implements both Primary Official Daily Extrema (`official`) and Secondary 4-Step Synoptic (`synoptic4`)
Dual-Head residual models mirroring `tp07.models.{cold_head,hist_head,dual_head}`:
- `DailyExtremaLapsePrior` (`GAMMA_MAX = 0.013 °C/m`, strictly `train`-only, zero holdout/AWS)
- `ColdHead`: 5-seed (`7001..7005`) LightGBM Huber (`alpha=1.5`) on ~82 zero-history physical/radiation/
  CAP/D6/GFS-aux features (incl. cross-variable `dtr_prior`), with 5-fold Station-GroupKFold OOF and
  `val_core` early stopping.
- `HistHead`: 5-seed (`7001..7005`) gated pseudo-Huber (`delta=1.5`) on exact daily-dedup causal EWMA
  (`valid_col = "obs_avail_utc"`, `hl=21d, fast_hl=7d, lag=14d, err_clip=17.0, alpha_k=3.0`,
  `auto_lock_holdout_and_aws=True`) + 40% all-season Station-History Dropout, enforcing exact bit-for-bit
  `y_hat == y_cold` whenever `n_eff == 0`.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp07.common.checksums import sha256_bytes, sha256_file, verify_bundle_sha256sums
from tp07.data.history import compute_ewma_history
from tp07.eval.anti_leakage import check_al01_holdout_and_aws_isolation
from tp07.models.cold_head import (
    DEFAULT_COLD_LGB_PARAMS,
    DEFAULT_SEEDS,
    compute_cell_weights,
    make_cell_mae_feval,
    make_station_group_folds,
)
from tp07.models.features import assert_no_forbidden_features
from tp07.models.hist_head import (
    DEFAULT_HIST_LGB_PARAMS,
    _make_gated_cell_mae_feval,
    _make_gated_huber_objective,
    compute_history_gate,
)
from tp07_eval.common.config import (
    CORE_53_IDS,
    DZ_CLIP_M,
    TP06_PRIOR_WEIGHTS,
    assert_lgb_cpu_params,
    atomic_write_json,
    atomic_write_text,
    enforce_pure_cpu,
    to_utc_ns,
    write_dir_sha256sums,
)
from tp07_eval.ext_vars.tmax_tmin_data import (
    DAILY_TRAIN_TARGET_MAX_UTC,
    EXTREMA_D6_44_COLS,
    extrema_obs_availability,
)
from tp07_eval.ext_vars.tmax_tmin_prior import (
    EXTREMA_GAMMA_MAX,
    EXTREMA_GAMMA_MIN,
    EXTREMA_TRAIN_MAX_OBS_END_UTC,
    TMAX_GAMMA_ANCHOR,
    TMIN_GAMMA_ANCHOR,
    DailyExtremaLapsePrior,
    DailyExtremaLapsePriorConfig,
    Seasonal6hToContOffsetPrior,
)

DAILY_EWMA_HALF_LIFE_DAYS: float = 21.0
DAILY_EWMA_FAST_HALF_LIFE_DAYS: float = 7.0
DAILY_EWMA_LAG_DAYS: int = 14
DAILY_EWMA_ERR_CLIP: float = 17.0
DAILY_EWMA_ALPHA_K: float = 3.0
DAILY_EWMA_CONF_K: float = 8.0
DAILY_GATE_K: float = 2.0

EXTREMA_MODEL_ORDER: tuple[str, ...] = ("IFS", "AIFS", "GFS")
_W_IFS: float = float(TP06_PRIOR_WEIGHTS["IFS"])   # 20.0
_W_AIFS: float = float(TP06_PRIOR_WEIGHTS["AIFS"]) # 26.0
_W_GFS: float = float(TP06_PRIOR_WEIGHTS["GFS"])   # 6.0

EXTREMA_HIST_ONLY_FEATURES: tuple[str, ...] = (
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
    "hist_ewma_ifs_bias",
    "hist_ewma_aifs_bias",
    "hist_ewma_gfs_bias",
    "hist_ewma_cold_bias_x_winter",
)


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


def _row_nanrange(mat: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    mx = np.max(np.where(fin, mat, -np.inf), axis=1)
    mn = np.min(np.where(fin, mat, np.inf), axis=1)
    return np.where(cnt >= 2, mx - mn, 0.0)


def compute_extrema_prior_state(
    df: pd.DataFrame,
    prior: DailyExtremaLapsePrior,
    *,
    variable: Literal["tmax", "tmin"],
    rubric: Literal["official", "synoptic4"],
    anchor_mode: Literal["native_ifs_gfs", "big3_debiased", "big3_symmetric"],
    delta_6h_prior: Seasonal6hToContOffsetPrior | None = None,
) -> dict[str, np.ndarray]:
    """Apply `DailyExtremaLapsePrior` to Big-3 columns and build composite anchor `y_prior_adapt`."""
    n = len(df)
    sfx = "" if rubric == "official" else "4"
    col_ifs = f"fc_{variable}{sfx}_IFS"
    col_aifs = f"fc_{variable}{sfx}_AIFS"
    col_gfs = f"fc_{variable}{sfx}_GFS"

    adj_ifs, gam_ifs = prior.apply_prior(df, col_ifs, "dz_IFS")
    adj_aifs_raw, gam_aifs = prior.apply_prior(df, col_aifs, "dz_AIFS")
    adj_gfs, gam_gfs = prior.apply_prior(df, col_gfs, "dz_GFS")

    raw_ifs = pd.to_numeric(df[col_ifs], errors="coerce").to_numpy(dtype=np.float64)
    raw_aifs = pd.to_numeric(df[col_aifs], errors="coerce").to_numpy(dtype=np.float64)
    raw_gfs = pd.to_numeric(df[col_gfs], errors="coerce").to_numpy(dtype=np.float64)

    dz_ifs = pd.to_numeric(df["dz_IFS"], errors="coerce").to_numpy(dtype=np.float64)
    dz_aifs = pd.to_numeric(df["dz_AIFS"], errors="coerce").to_numpy(dtype=np.float64)
    dz_gfs = pd.to_numeric(df["dz_GFS"], errors="coerce").to_numpy(dtype=np.float64)

    # Pure-NWP 6h->cont seasonal debias for AIFS when anchor_mode == "big3_debiased"
    if rubric == "official" and anchor_mode == "big3_debiased" and delta_6h_prior is not None:
        d6 = delta_6h_prior.predict(df, date_col="target_date_utc")
        adj_aifs_use = adj_aifs_raw + d6
        raw_aifs_use = raw_aifs + d6
    else:
        adj_aifs_use = adj_aifs_raw
        raw_aifs_use = raw_aifs

    if anchor_mode == "native_ifs_gfs":
        weights = np.asarray([_W_IFS, 0.0, _W_GFS], dtype=np.float64)
        adj_for_anchor = np.column_stack([adj_ifs, np.full(n, np.nan), adj_gfs])
        raw_for_anchor = np.column_stack([raw_ifs, np.full(n, np.nan), raw_gfs])
    else:
        weights = np.asarray([_W_IFS, _W_AIFS, _W_GFS], dtype=np.float64)
        adj_for_anchor = np.column_stack([adj_ifs, adj_aifs_use, adj_gfs])
        raw_for_anchor = np.column_stack([raw_ifs, raw_aifs_use, raw_gfs])

    adj_mat_all = np.column_stack([adj_ifs, adj_aifs_use, adj_gfs])
    gam_mat = np.column_stack([gam_ifs, gam_aifs, gam_gfs])
    dz_mat = np.column_stack([dz_ifs, dz_aifs, dz_gfs])

    y_prior = _weighted_row_mean(adj_for_anchor, weights)
    y_raw = _weighted_row_mean(raw_for_anchor, weights)
    fin_a = np.isfinite(adj_for_anchor)
    y_gamma = _weighted_row_mean(np.where(fin_a, gam_mat, np.nan), weights)
    mean_dz = _weighted_row_mean(np.where(fin_a, np.clip(dz_mat, -DZ_CLIP_M, DZ_CLIP_M), np.nan), weights)

    return {
        "y_prior_adapt": y_prior,
        "y_raw_wmean": y_raw,
        "y_prior_gamma": y_gamma,
        "mean_dz_wmean": np.where(np.isfinite(mean_dz), mean_dz, 0.0),
        "adj_mat": adj_mat_all,
        "adj_anchor_mat": adj_for_anchor,
        "adj_ifs": adj_ifs,
        "adj_aifs_raw": adj_aifs_raw,
        "adj_aifs_use": adj_aifs_use,
        "adj_gfs": adj_gfs,
        "weights": weights,
    }


def build_extrema_cold_features(
    df: pd.DataFrame,
    prior_state: Mapping[str, np.ndarray],
    *,
    dtr_prior: np.ndarray,
) -> pd.DataFrame:
    """Build ~82 zero-history physical/radiation/CAP/D6/GFS-aux features (AL-02..05 verified)."""
    n = len(df)
    dts = to_utc_ns(df["target_date_utc"])
    doy = dts.dt.day_of_year.to_numpy(dtype=np.float64)
    ang1 = 2.0 * np.pi * (doy / 365.25)
    ang2 = 4.0 * np.pi * (doy / 365.25)
    w_winter = np.maximum(0.0, 0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - 355.0) / 365.25))) ** 1.5

    elev = pd.to_numeric(df["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
    mean_dz = prior_state["mean_dz_wmean"]
    dz_pos = np.maximum(mean_dz, 0.0)
    dz_neg = np.minimum(mean_dz, 0.0)

    y_prior = prior_state["y_prior_adapt"]
    y_raw = prior_state["y_raw_wmean"]
    y_gam = prior_state["y_prior_gamma"]
    adj_mat = prior_state["adj_mat"]
    adj_anc = prior_state["adj_anchor_mat"]

    n_avail = np.sum(np.isfinite(adj_anc), axis=1).astype(np.float64)
    gfs_w00 = pd.to_numeric(df["gfs_wind_00z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_c00 = pd.to_numeric(df["gfs_cloud_00z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_r00 = pd.to_numeric(df["gfs_rh_00z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_w12 = pd.to_numeric(df["gfs_wind_12z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_c12 = pd.to_numeric(df["gfs_cloud_12z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_r12 = pd.to_numeric(df["gfs_rh_12z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_wm = pd.to_numeric(df["gfs_wind_mean"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_cm = pd.to_numeric(df["gfs_cloud_mean"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_rm = pd.to_numeric(df["gfs_rh_mean"], errors="coerce").to_numpy(dtype=np.float64)
    cc00 = pd.to_numeric(df["gfs_clear_calm_00z"], errors="coerce").to_numpy(dtype=np.float64)
    cd12 = pd.to_numeric(df["gfs_clear_day_12z"], errors="coerce").to_numpy(dtype=np.float64)

    pot_rad_ann = pd.to_numeric(df["d6_pot_rad_annual_wm2"], errors="coerce").to_numpy(dtype=np.float64)
    pot_rad_dec = pd.to_numeric(df["d6_pot_rad_dec_sol_wm2"], errors="coerce").to_numpy(dtype=np.float64)
    cap5 = pd.to_numeric(df["d6_cap_potential_5km"], errors="coerce").to_numpy(dtype=np.float64)
    vd5 = pd.to_numeric(df["d6_valley_depth_5km_m"], errors="coerce").to_numpy(dtype=np.float64)
    svf = pd.to_numeric(df["d6_svf"], errors="coerce").to_numpy(dtype=np.float64)
    hdec = pd.to_numeric(df["d6_horizon_loss_dec_sol_min"], errors="coerce").to_numpy(dtype=np.float64)

    feats: dict[str, np.ndarray] = {
        # Cyclic timing (7)
        "forecast_day": pd.to_numeric(df["forecast_day"], errors="coerce").to_numpy(dtype=np.float64),
        "init_cycle_utc": pd.to_numeric(df["init_cycle_utc"], errors="coerce").to_numpy(dtype=np.float64),
        "lead_h_end": pd.to_numeric(df["lead_h_end"], errors="coerce").to_numpy(dtype=np.float64),
        "sin_doy": np.sin(ang1),
        "cos_doy": np.cos(ang1),
        "sin_2doy": np.sin(ang2),
        "cos_2doy": np.cos(ang2),
        # Elevation & Prior state (21)
        "station_elev_m": elev,
        "mean_dz_wmean": mean_dz,
        "dz_pos_m": dz_pos,
        "dz_neg_m": dz_neg,
        "abs_dz_m": np.abs(mean_dz),
        "elev_x_winter": elev * w_winter,
        "dz_pos_x_winter": dz_pos * w_winter,
        "dz_neg_x_winter": dz_neg * w_winter,
        "y_prior_adapt": y_prior,
        "y_prior_gamma": y_gam,
        "y_prior_lapse_adj": y_prior - y_raw,
        "y_raw_wmean": y_raw,
        "cold_regime_below_zero": (y_prior < 0.0).astype(np.float64),
        "dtr_prior": np.asarray(dtr_prior, dtype=np.float64),
        "n_models_avail": n_avail,
        "adj_spread_std": _row_nanstd(adj_anc),
        "adj_range": _row_nanrange(adj_anc),
        "adj_diff_ifs": adj_mat[:, 0] - y_prior,
        "adj_diff_aifs": adj_mat[:, 1] - y_prior,
        "adj_diff_gfs": adj_mat[:, 2] - y_prior,
        "adj_diff_ifs_gfs": adj_mat[:, 0] - adj_mat[:, 2],
        # GFS aux & radiative/CAP interactions (14)
        "gfs_wind_00z": gfs_w00,
        "gfs_cloud_00z": gfs_c00,
        "gfs_rh_00z": gfs_r00,
        "gfs_wind_12z": gfs_w12,
        "gfs_cloud_12z": gfs_c12,
        "gfs_rh_12z": gfs_r12,
        "gfs_wind_mean": gfs_wm,
        "gfs_cloud_mean": gfs_cm,
        "gfs_rh_mean": gfs_rm,
        "gfs_clear_calm_00z": cc00,
        "gfs_clear_day_12z": cd12,
        "gfs_clear_calm_x_dz_pos": cc00 * dz_pos,
        "gfs_wind_x_dz_pos": gfs_w00 * dz_pos,
        "gfs_clear_day_x_pot_rad": cd12 * pot_rad_ann,
        # Key winter terrain interactions (5)
        "d6_cap_5km_x_winter": cap5 * w_winter,
        "d6_valley_depth_5km_x_winter": vd5 * w_winter,
        "d6_svf_x_winter": svf * w_winter,
        "d6_horizon_dec_x_winter": hdec * w_winter,
        "d6_pot_rad_dec_x_winter": pot_rad_dec * w_winter,
    }

    # D6 curated static microclimate & geometry (44 cols + grid offset)
    for col in (*EXTREMA_D6_44_COLS, "d6_dem30_minus_station_elev_m", "d6_grid_offset_km", "d6_dem30_minus_model_elev_m"):
        if col == "d6_dem_30m_elevation_m":
            continue
        feats[col] = (
            pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            if col in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )

    cols = list(feats.keys())
    assert_no_forbidden_features(cols, head="cold")
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in feats.items()}, index=df.index)


def compute_extrema_ewma_features(
    df: pd.DataFrame,
    prior_state: Mapping[str, np.ndarray],
    y_cold: np.ndarray,
    *,
    obs_col: str,
    variable: Literal["tmax", "tmin"] | None = None,
    lag_days: int = DAILY_EWMA_LAG_DAYS,
    half_life_days: float = DAILY_EWMA_HALF_LIFE_DAYS,
    fast_half_life_days: float = DAILY_EWMA_FAST_HALF_LIFE_DAYS,
    auto_lock_holdout_and_aws: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute daily-dedup causal EWMA using source report arrival times."""
    if variable is None:
        variable = "tmin" if "tmin" in obs_col else "tmax"
    n = len(df)
    adj_mat = prior_state["adj_mat"]
    weights = prior_state["weights"]
    y_prior = prior_state["y_prior_adapt"]

    work = pd.DataFrame(
        {
            "station_id": df["station_id"].astype(str).to_numpy(),
            "obs_avail_utc": extrema_obs_availability(df, variable),
            "forecast_init_time": to_utc_ns(df["forecast_init_time"]),
            "lead_h_end": pd.to_numeric(df["lead_h_end"], errors="coerce").to_numpy(dtype=np.float64),
            obs_col: pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64)
            if obs_col in df.columns
            else np.full(n, np.nan, dtype=np.float64),
            "_adj_IFS": adj_mat[:, 0],
            "_adj_AIFS": adj_mat[:, 1],
            "_adj_GFS": adj_mat[:, 2],
            "_y_prior": y_prior,
            "_y_cold": y_cold,
        },
        index=df.index,
    )
    if "split" in df.columns:
        work["split"] = df["split"].astype(str).to_numpy()

    ewma = compute_ewma_history(
        work,
        ["_adj_IFS", "_adj_AIFS", "_adj_GFS", "_y_prior", "_y_cold"],
        valid_col="obs_avail_utc",
        init_col="forecast_init_time",
        lead_col="lead_h_end",
        obs_col=obs_col,
        half_life_days=half_life_days,
        lag_days=lag_days,
        max_window_days=None,
        err_clip=DAILY_EWMA_ERR_CLIP,
        alpha_k=DAILY_EWMA_ALPHA_K,
        conf_k=DAILY_EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        auto_lock_holdout_and_aws=auto_lock_holdout_and_aws,
    )
    ewma_fast = compute_ewma_history(
        work,
        ["_y_cold"],
        valid_col="obs_avail_utc",
        init_col="forecast_init_time",
        lead_col="lead_h_end",
        obs_col=obs_col,
        half_life_days=fast_half_life_days,
        lag_days=lag_days,
        max_window_days=None,
        err_clip=DAILY_EWMA_ERR_CLIP,
        alpha_k=DAILY_EWMA_ALPHA_K,
        conf_k=DAILY_EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        auto_lock_holdout_and_aws=auto_lock_holdout_and_aws,
    )

    m_bias = ewma["ewma_bias"][:, :3]
    m_stdev = ewma["ewma_stdev"][:, :3]
    m_neff = ewma["n_eff"][:, :3]
    m_ndays = ewma["n_days"][:, :3]
    m_alpha = ewma["alpha"][:, :3]
    m_conf = ewma["conf"][:, :3]

    prior_bias = ewma["ewma_bias"][:, 3]
    cold_bias = ewma["ewma_bias"][:, 4]
    cold_stdev = ewma["ewma_stdev"][:, 4]
    cold_neff = ewma["n_eff"][:, 4]
    cold_alpha = ewma["alpha"][:, 4]
    cold_bias_fast = ewma_fast["ewma_bias"][:, 0]

    avail_a = np.isfinite(prior_state["adj_anchor_mat"])
    w_anc = np.where(weights > 0.0, weights, 0.0)
    neff_wmean = np.nan_to_num(_weighted_row_mean(np.where(avail_a, m_neff, np.nan), w_anc), nan=0.0)
    ndays_wmean = np.nan_to_num(_weighted_row_mean(np.where(avail_a, m_ndays, np.nan), w_anc), nan=0.0)
    alpha_wmean = np.nan_to_num(_weighted_row_mean(np.where(avail_a, m_alpha, np.nan), w_anc), nan=0.0)
    conf_wmean = np.nan_to_num(_weighted_row_mean(np.where(avail_a, m_conf, np.nan), w_anc), nan=0.0)

    cal_mat = np.where(
        avail_a,
        prior_state["adj_anchor_mat"] - np.where(np.isfinite(m_bias), m_alpha * m_bias, 0.0),
        np.nan,
    )
    y_cal_wmean = _weighted_row_mean(cal_mat, w_anc)

    eff_var = np.where(np.isfinite(m_stdev), m_stdev * m_stdev, 2.5**2) + 0.8**2
    dyn_raw = np.where(avail_a, w_anc[None, :] * (1.0 + m_conf) / np.maximum(eff_var, 0.5), 0.0)
    dyn_sum = np.sum(dyn_raw, axis=1)
    dyn_w = np.where(dyn_sum[:, None] > 0.0, dyn_raw / np.where(dyn_sum[:, None] > 0.0, dyn_sum[:, None], 1.0), 0.0)
    y_dyn = np.where(dyn_sum > 0.0, np.sum(np.where(avail_a, cal_mat * dyn_w, 0.0), axis=1), np.nan)

    doy = to_utc_ns(df["target_date_utc"]).dt.day_of_year.to_numpy(dtype=np.float64)
    w_winter = np.maximum(0.0, 0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - 355.0) / 365.25))) ** 1.5

    has_hist = np.isfinite(cold_neff) & (cold_neff > 0.0)
    gate = compute_history_gate(cold_neff, gate_k=DAILY_GATE_K)

    h_feats: dict[str, np.ndarray] = {
        "hist_n_eff_wmean": np.where(has_hist, neff_wmean, 0.0),
        "hist_n_eff_cold": np.where(has_hist, cold_neff, 0.0),
        "hist_n_days_wmean": np.where(has_hist, ndays_wmean, 0.0),
        "hist_gate": gate,
        "hist_alpha_wmean": np.where(has_hist, alpha_wmean, 0.0),
        "hist_conf_wmean": np.where(has_hist, conf_wmean, 0.0),
        "hist_ewma_cold_bias": np.where(has_hist, cold_bias, np.nan),
        "hist_ewma_cold_bias_shrunk": np.where(has_hist & np.isfinite(cold_bias), cold_alpha * cold_bias, np.nan),
        "hist_ewma_cold_stdev": np.where(has_hist, cold_stdev, np.nan),
        "hist_ewma_cold_bias_fast": np.where(has_hist, cold_bias_fast, np.nan),
        "hist_ewma_cold_drift": np.where(
            has_hist & np.isfinite(cold_bias_fast) & np.isfinite(cold_bias), cold_bias_fast - cold_bias, np.nan
        ),
        "hist_ewma_prior_bias": np.where(has_hist, prior_bias, np.nan),
        "hist_ewma_cal_shift": np.where(has_hist, y_cal_wmean - y_prior, np.nan),
        "hist_ewma_dyn_shift": np.where(has_hist, y_dyn - y_prior, np.nan),
        "hist_ewma_ifs_bias": np.where(has_hist, m_bias[:, 0], np.nan),
        "hist_ewma_aifs_bias": np.where(has_hist, m_bias[:, 1], np.nan),
        "hist_ewma_gfs_bias": np.where(has_hist, m_bias[:, 2], np.nan),
        "hist_ewma_cold_bias_x_winter": np.where(has_hist & np.isfinite(cold_bias), cold_bias * w_winter, np.nan),
    }
    assert list(h_feats.keys()) == list(EXTREMA_HIST_ONLY_FEATURES)
    assert_no_forbidden_features(list(h_feats.keys()), head="hist")
    X_h = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in h_feats.items()}, index=df.index)
    return X_h, np.where(has_hist, cold_neff, 0.0)


def _apply_daily_history_dropout(
    df_tr: pd.DataFrame,
    X_hist_tr: pd.DataFrame,
    y_res_tr: np.ndarray,
    n_eff_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    dropout_rate: float = 0.40,
    gate_k: float = DAILY_GATE_K,
    full_drop_weight_scale: float = 0.25,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """All-season 40% `(station_id, iso_week)` Station-History Dropout for daily extrema HistHead."""
    X_out = X_hist_tr.copy()
    y_out = np.asarray(y_res_tr, dtype=np.float64).copy()
    ne_arr = np.asarray(n_eff_tr, dtype=np.float64).copy()
    w_out = np.asarray(w_tr, dtype=np.float64).copy()
    gate_train = compute_history_gate(ne_arr, gate_k=gate_k)

    n = len(X_out)
    if n == 0:
        return X_out, y_out, gate_train, w_out

    dts = to_utc_ns(df_tr["target_date_utc"])
    months = dts.dt.month.to_numpy(dtype=np.int32)
    iso = dts.dt.isocalendar()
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

    for months_s in ([12, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]):
        elig = np.flatnonzero(np.isin(months, months_s) & has_hist)
        if len(elig) == 0:
            continue
        blk = pd.Series(wk_key[elig])
        groups = list(blk.groupby(blk, sort=True).indices.values())
        draws = rng.random(len(groups))
        for g_i, local_ix in enumerate(groups):
            d = draws[g_i]
            if d < 0.5 * dropout_rate:
                full_drop[elig[local_ix]] = True
            elif d < dropout_rate:
                rows_g = elig[local_ix]
                part_drop[rows_g] = True
                part_scale[rows_g] = float(rng.uniform(0.10, 0.55))

    if np.any(part_drop):
        pm = part_drop
        sc = part_scale[pm]
        ne_sc = np.maximum(0.25, ne_arr[pm] * sc)
        gate_sc = compute_history_gate(ne_sc, gate_k=gate_k)
        gate_train[pm] = gate_sc
        for c in ("hist_n_eff_wmean", "hist_n_eff_cold", "hist_n_days_wmean"):
            if c in X_out.columns:
                X_out.loc[pm, c] = (X_out.loc[pm, c].to_numpy(dtype=np.float64) * sc).astype(np.float32)
        X_out.loc[pm, "hist_gate"] = gate_sc.astype(np.float32)
        X_out.loc[pm, "hist_alpha_wmean"] = (ne_sc / (ne_sc + DAILY_EWMA_ALPHA_K)).astype(np.float32)
        X_out.loc[pm, "hist_conf_wmean"] = (ne_sc / (ne_sc + DAILY_EWMA_CONF_K)).astype(np.float32)
        sd_base = np.clip(
            pd.to_numeric(X_out.loc[pm, "hist_ewma_cold_stdev"], errors="coerce").fillna(2.0).to_numpy(dtype=np.float64),
            0.5,
            6.0,
        )
        jitter = rng.normal(0.0, sd_base / np.sqrt(np.maximum(ne_sc, 1.0))) * 0.5
        for c in ("hist_ewma_cold_bias", "hist_ewma_cold_bias_shrunk", "hist_ewma_prior_bias"):
            vals = pd.to_numeric(X_out.loc[pm, c], errors="coerce").to_numpy(dtype=np.float64)
            X_out.loc[pm, c] = (vals + jitter).astype(np.float32)

    zero_m = full_drop | (~has_hist)
    if np.any(zero_m):
        for c in EXTREMA_HIST_ONLY_FEATURES:
            if c in ("hist_n_eff_wmean", "hist_n_eff_cold", "hist_n_days_wmean", "hist_gate", "hist_alpha_wmean", "hist_conf_wmean"):
                X_out.loc[zero_m, c] = np.float32(0.0)
            else:
                X_out.loc[zero_m, c] = np.float32(np.nan)
        y_out[zero_m] = 0.0
        gate_train[zero_m] = 1.0
        w_out[zero_m] *= float(full_drop_weight_scale)

    return X_out, y_out, gate_train, w_out


class TP07ExtremaDualHeadModel:
    """5-seed pure-CPU Dual-Head model for `Tmax` or `Tmin` under either `official` or `synoptic4` rubric."""

    def __init__(
        self,
        *,
        variable: Literal["tmax", "tmin"],
        rubric: Literal["official", "synoptic4"],
        anchor_mode: Literal["native_ifs_gfs", "big3_debiased", "big3_symmetric"],
        seeds: Sequence[int] = DEFAULT_SEEDS,
        max_threads: int = 2,
        gate_k: float = DAILY_GATE_K,
    ) -> None:
        self.variable: Literal["tmax", "tmin"] = variable
        self.rubric: Literal["official", "synoptic4"] = rubric
        self.anchor_mode: Literal["native_ifs_gfs", "big3_debiased", "big3_symmetric"] = anchor_mode
        self.seeds: tuple[int, ...] = tuple(int(s) for s in seeds)
        self.max_threads: int = int(max_threads)
        self.gate_k: float = float(gate_k)

        anchor_g = TMAX_GAMMA_ANCHOR if variable == "tmax" else TMIN_GAMMA_ANCHOR
        self.prior: DailyExtremaLapsePrior = DailyExtremaLapsePrior(
            DailyExtremaLapsePriorConfig(
                variable=variable,
                gamma_min=EXTREMA_GAMMA_MIN,
                gamma_max=EXTREMA_GAMMA_MAX,
                gamma_anchor=anchor_g,
            )
        )
        self.delta_6h_prior: Seasonal6hToContOffsetPrior | None = None
        self.cold_features_: list[str] = []
        self.hist_features_: list[str] = []
        self.cold_boosters_: dict[int, lgb.Booster] = {}
        self.hist_boosters_: dict[int, lgb.Booster] = {}
        self.fit_summary_: dict[str, Any] = {}
        self.fitted_: bool = False

    def fit_prior_only(
        self,
        df_panel: pd.DataFrame,
        *,
        obs_col: str,
        delta_6h_prior: Seasonal6hToContOffsetPrior | None = None,
    ) -> "TP07ExtremaDualHeadModel":
        """Fit `DailyExtremaLapsePrior` strictly on `train` non-holdout observations."""
        enforce_pure_cpu(max_threads=self.max_threads)
        self.delta_6h_prior = delta_6h_prior
        tr_m = (
            (df_panel["split"].astype(str) == "train").to_numpy()
            & (to_utc_ns(df_panel["target_date_utc"]) <= DAILY_TRAIN_TARGET_MAX_UTC).to_numpy()
            & df_panel[obs_col].notna().to_numpy()
        )
        df_tr = df_panel.loc[tr_m].copy()
        if self.rubric == "official":
            model_spec = ((f"fc_{self.variable}_GFS", "dz_GFS", 1.0),)
        else:
            model_spec = (
                (f"fc_{self.variable}4_GFS", "dz_GFS", 0.65),
                (f"fc_{self.variable}4_IFS", "dz_IFS", 0.35),
            )
        self.prior.fit(df_tr, obs_col=obs_col, model_spec=model_spec, check_leakage=True)
        return self

    def fit_heads(
        self,
        df_panel: pd.DataFrame,
        *,
        obs_col: str,
        dtr_prior_all: np.ndarray,
        max_rounds: int = 400,
        stopping_rounds: int = 35,
    ) -> "TP07ExtremaDualHeadModel":
        """Fit 5-fold OOF ColdHead, 5-seed ColdHead, and 5-seed HistHead strictly on `train` / `val_core`."""
        if not self.prior.fitted_:
            raise RuntimeError("Call fit_prior_only before fit_heads")
        enforce_pure_cpu(max_threads=self.max_threads)
        t0 = time.perf_counter()

        p_state = compute_extrema_prior_state(
            df_panel,
            self.prior,
            variable=self.variable,
            rubric=self.rubric,
            anchor_mode=self.anchor_mode,
            delta_6h_prior=self.delta_6h_prior,
        )
        y_prior_all = p_state["y_prior_adapt"]
        obs_all = pd.to_numeric(df_panel[obs_col], errors="coerce").to_numpy(dtype=np.float64)
        valid_obs = np.isfinite(obs_all) & np.isfinite(y_prior_all)

        tr_mask = (
            (df_panel["split"].astype(str) == "train").to_numpy()
            & (to_utc_ns(df_panel["target_date_utc"]) <= DAILY_TRAIN_TARGET_MAX_UTC).to_numpy()
            & valid_obs
        )
        va_mask = (
            (df_panel["split"].astype(str) == "val").to_numpy()
            & df_panel["station_id"].astype(str).isin(CORE_53_IDS).to_numpy()
            & valid_obs
        )
        df_tr = df_panel.loc[tr_mask].copy()
        df_va = df_panel.loc[va_mask].copy()

        # Hard AL-01 isolation & purge gap check
        check_al01_holdout_and_aws_isolation(
            df_tr,
            val_df=df_va,
            valid_col="obs_valid_end_utc",
            init_col="forecast_init_time",
            max_train_valid_utc=EXTREMA_TRAIN_MAX_OBS_END_UTC,
        ).raise_if_failed()

        X_cold_all = build_extrema_cold_features(df_panel, p_state, dtr_prior=dtr_prior_all)
        X_cold_tr = X_cold_all.loc[tr_mask]
        X_cold_va = X_cold_all.loc[va_mask]
        self.cold_features_ = list(X_cold_tr.columns)
        assert_no_forbidden_features(self.cold_features_, head="cold")

        y_cold_res_tr = obs_all[tr_mask] - y_prior_all[tr_mask]
        y_cold_res_va = obs_all[va_mask] - y_prior_all[va_mask]
        w_tr = compute_cell_weights(df_tr, lead_col="lead_h_end")
        w_va = compute_cell_weights(df_va, lead_col="lead_h_end")

        # Phase A: 5-fold Station-GroupKFold OOF for leak-free HistHead target
        folds = make_station_group_folds(df_tr, n_folds=5)
        oof_res = np.zeros(len(df_tr), dtype=np.float64)
        for f_idx in range(5):
            va_f = folds == f_idx
            tr_f = ~va_f
            params = dict(DEFAULT_COLD_LGB_PARAMS)
            params["objective"] = "huber"
            params["learning_rate"] = 0.06
            params["max_bin"] = 63
            params["seed"] = 7200 + f_idx
            params["num_threads"] = self.max_threads
            assert_lgb_cpu_params(params)

            dtr = lgb.Dataset(X_cold_tr.iloc[tr_f], label=y_cold_res_tr[tr_f], weight=w_tr[tr_f], free_raw_data=True)
            dva = lgb.Dataset(X_cold_tr.iloc[va_f], label=y_cold_res_tr[va_f], reference=dtr, free_raw_data=True)
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=max_rounds,
                valid_sets=[dva],
                feval=make_cell_mae_feval(w_tr[va_f]),
                callbacks=[lgb.early_stopping(stopping_rounds, verbose=False)],
            )
            bit = int(bst.best_iteration) if bst.best_iteration and bst.best_iteration > 0 else max_rounds
            oof_res[va_f] = bst.predict(X_cold_tr.iloc[va_f], num_iteration=bit)
            del bst, dtr, dva
            gc.collect()

        # Phase B: 5-seed final ColdHead ensemble early-stopped strictly on val_core
        self.cold_boosters_ = {}
        cold_best_iters: dict[int, int] = {}
        for seed in self.seeds:
            params = dict(DEFAULT_COLD_LGB_PARAMS)
            params["objective"] = "huber"
            params["learning_rate"] = 0.06
            params["max_bin"] = 63
            params["seed"] = int(seed)
            params["num_threads"] = self.max_threads
            assert_lgb_cpu_params(params)

            dtr = lgb.Dataset(X_cold_tr, label=y_cold_res_tr, weight=w_tr, free_raw_data=True)
            dva = lgb.Dataset(X_cold_va, label=y_cold_res_va, reference=dtr, free_raw_data=True)
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=max_rounds,
                valid_sets=[dva],
                feval=make_cell_mae_feval(w_va),
                callbacks=[lgb.early_stopping(stopping_rounds, verbose=False)],
            )
            bit = int(bst.best_iteration) if bst.best_iteration and bst.best_iteration > 0 else max_rounds
            self.cold_boosters_[seed] = bst
            cold_best_iters[seed] = bit
            del dtr, dva
            gc.collect()

        cold_res_all = np.mean(
            [self.cold_boosters_[s].predict(X_cold_all, num_iteration=cold_best_iters[s]) for s in self.seeds],
            axis=0,
        )
        cold_res_for_hist = cold_res_all.copy()
        cold_res_for_hist[tr_mask] = oof_res
        y_cold_for_hist = y_prior_all + cold_res_for_hist

        # Phase C: Compute causal daily-dedup EWMA on FULL panel & fit 5-seed HistHead
        X_h_only, neff_all = compute_extrema_ewma_features(
            df_panel, p_state, y_cold_for_hist, obs_col=obs_col, variable=self.variable, auto_lock_holdout_and_aws=True
        )
        X_hist_tr = pd.concat([X_cold_tr, X_h_only.loc[tr_mask]], axis=1)
        X_hist_va = pd.concat([X_cold_va, X_h_only.loc[va_mask]], axis=1)
        self.hist_features_ = list(X_hist_tr.columns)
        assert_no_forbidden_features(self.hist_features_, head="hist")

        y_h_res_tr = obs_all[tr_mask] - y_cold_for_hist[tr_mask]
        y_h_res_va = obs_all[va_mask] - y_cold_for_hist[va_mask]
        neff_tr = neff_all[tr_mask]
        neff_va = neff_all[va_mask]
        gate_va = compute_history_gate(neff_va, gate_k=self.gate_k)

        del X_cold_all, X_h_only
        gc.collect()

        self.hist_boosters_ = {}
        hist_best_iters: dict[int, int] = {}
        for seed in self.seeds:
            rng_h = np.random.default_rng(seed + 2000)
            X_hd, y_hd, gate_tr_d, w_hd = _apply_daily_history_dropout(
                df_tr, X_hist_tr, y_h_res_tr, neff_tr, w_tr, dropout_rate=0.40, gate_k=self.gate_k, rng=rng_h
            )
            params = dict(DEFAULT_HIST_LGB_PARAMS)
            params["learning_rate"] = 0.06
            params["max_bin"] = 63
            params["seed"] = int(seed)
            params["num_threads"] = self.max_threads
            params["objective"] = _make_gated_huber_objective(gate_tr_d, w_hd, delta=1.5)
            assert_lgb_cpu_params({k: v for k, v in params.items() if k != "objective"})

            dtr = lgb.Dataset(X_hd, label=y_hd, free_raw_data=True)
            dva = lgb.Dataset(X_hist_va, label=y_h_res_va, reference=dtr, free_raw_data=True)
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=max_rounds,
                valid_sets=[dva],
                feval=_make_gated_cell_mae_feval(gate_va, w_va),
                callbacks=[lgb.early_stopping(stopping_rounds, verbose=False)],
            )
            bit = int(bst.best_iteration) if bst.best_iteration and bst.best_iteration > 0 else max_rounds
            self.hist_boosters_[seed] = bst
            hist_best_iters[seed] = bit
            del dtr, dva, X_hd
            gc.collect()

        self.fitted_ = True
        self.fit_summary_ = {
            "variable": self.variable,
            "rubric": self.rubric,
            "anchor_mode": self.anchor_mode,
            "train_rows": int(len(df_tr)),
            "train_unique_stations": int(df_tr["station_id"].nunique()),
            "train_target_max_utc": str(to_utc_ns(df_tr["target_date_utc"]).max()),
            "train_valid_max_utc": str(to_utc_ns(df_tr["obs_valid_end_utc"]).max()),
            "val_core_rows": int(len(df_va)),
            "val_core_unique_stations": int(df_va["station_id"].nunique()),
            "holdout_rows_in_fit": 0,
            "aws_rows_in_fit": 0,
            "seeds": list(self.seeds),
            "n_cold_features": len(self.cold_features_),
            "n_hist_features": len(self.hist_features_),
            "cold_best_iterations": {str(k): v for k, v in cold_best_iters.items()},
            "hist_best_iterations": {str(k): v for k, v in hist_best_iters.items()},
            "fit_wall_sec": round(time.perf_counter() - t0, 2),
        }
        return self

    def predict_components(
        self,
        df_panel: pd.DataFrame,
        *,
        obs_col: str,
        dtr_prior_all: np.ndarray,
        force_cold_start: bool = False,
        lag_days: int = DAILY_EWMA_LAG_DAYS,
    ) -> dict[str, np.ndarray]:
        """Predict `y_prior_adapt`, `y_cold`, `y_hat`, `n_eff`, `gate`, `y_cold_seeds`."""
        if not self.fitted_:
            raise RuntimeError("TP07ExtremaDualHeadModel must be fitted or loaded before predict_components")
        enforce_pure_cpu(max_threads=self.max_threads)

        p_state = compute_extrema_prior_state(
            df_panel,
            self.prior,
            variable=self.variable,
            rubric=self.rubric,
            anchor_mode=self.anchor_mode,
            delta_6h_prior=self.delta_6h_prior,
        )
        y_prior = p_state["y_prior_adapt"]
        X_cold = build_extrema_cold_features(df_panel, p_state, dtr_prior=dtr_prior_all)[self.cold_features_]
        cold_seed_res = np.vstack(
            [
                self.cold_boosters_[s].predict(X_cold, num_iteration=self.cold_boosters_[s].best_iteration or None)
                for s in self.seeds
            ]
        )
        y_cold_seeds = y_prior[None, :] + cold_seed_res
        y_cold = y_prior + np.mean(cold_seed_res, axis=0)

        if force_cold_start:
            n = len(df_panel)
            return {
                "y_prior_adapt": y_prior,
                "y_cold": y_cold,
                "y_cold_seeds": y_cold_seeds,
                "delta_hist": np.zeros(n, dtype=np.float64),
                "n_eff": np.zeros(n, dtype=np.float64),
                "gate": np.zeros(n, dtype=np.float64),
                "y_hat": y_cold.copy(),
            }

        X_h_only, n_eff = compute_extrema_ewma_features(
            df_panel, p_state, y_cold, obs_col=obs_col, variable=self.variable,
            lag_days=lag_days, auto_lock_holdout_and_aws=True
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
        # Bit-for-bit y_hat == y_cold when n_eff == 0!
        y_hat = np.where(has_hist, y_cold + gate * delta_hist, y_cold)
        return {
            "y_prior_adapt": y_prior,
            "y_cold": y_cold,
            "y_cold_seeds": y_cold_seeds,
            "delta_hist": delta_hist,
            "n_eff": n_eff,
            "gate": gate,
            "y_hat": y_hat,
        }


def save_single_rubric_submodel(
    model_dir: Path | str,
    *,
    mdl: TP07ExtremaDualHeadModel,
    delta_6h_prior: Seasonal6hToContOffsetPrior | None = None,
) -> Path:
    """Save one rubric (`official` or `synoptic4`) submodel and its prior into `model_dir`."""
    root = Path(model_dir)
    sub_dir = root / mdl.rubric
    sub_dir.mkdir(parents=True, exist_ok=True)
    prior_name = "prior_official.json" if mdl.rubric == "official" else "prior_4step.json"
    mdl.prior.save(root / prior_name)
    if delta_6h_prior is not None:
        atomic_write_json(delta_6h_prior.to_dict(), root / "delta_6h_prior.json")

    meta = {
        "variable": mdl.variable,
        "rubric": mdl.rubric,
        "anchor_mode": mdl.anchor_mode,
        "seeds": list(mdl.seeds),
        "gate_k": float(mdl.gate_k),
        "cold_features": list(mdl.cold_features_),
        "hist_features": list(mdl.hist_features_),
        "fit_summary": mdl.fit_summary_,
    }
    atomic_write_json(meta, sub_dir / "meta.json")
    for s in mdl.seeds:
        atomic_write_text(
            mdl.cold_boosters_[s].model_to_string(
                num_iteration=mdl.cold_boosters_[s].best_iteration or None
            ),
            sub_dir / f"cold_seed_{s}.txt",
        )
        atomic_write_text(
            mdl.hist_boosters_[s].model_to_string(
                num_iteration=mdl.hist_boosters_[s].best_iteration or None
            ),
            sub_dir / f"hist_seed_{s}.txt",
        )
    return sub_dir


def finalize_variable_dual_rubric_manifest(
    model_dir: Path | str,
    *,
    variable: Literal["tmax", "tmin"],
    reload_max_abs_diff: float = 0.0,
) -> dict[str, Any]:
    """Assemble `manifest.json` & `SHA256SUMS` after both `official` and `synoptic4` submodels are saved."""
    root = Path(model_dir)
    off_meta = json.loads((root / "official" / "meta.json").read_text(encoding="utf-8"))
    syn_meta = json.loads((root / "synoptic4" / "meta.json").read_text(encoding="utf-8"))
    sums_p = root / "SHA256SUMS"
    man_p = root / "manifest.json"
    written = sorted(
        (
            p
            for p in root.rglob("*")
            if p.is_file() and p.resolve() not in (sums_p.resolve(), man_p.resolve())
        ),
        key=lambda x: x.relative_to(root).as_posix(),
    )
    files_sha = {p.relative_to(root).as_posix(): sha256_file(p) for p in written}
    bundle_sha = sha256_bytes("".join(f"{files_sha[k]}  {k}\n" for k in sorted(files_sha)).encode("utf-8"))
    manifest = {
        "schema_version": f"tp07_ext_{variable}_bundle_v1",
        "model_name": f"tp07_ext_{variable}",
        "variable": variable,
        "seeds": list(off_meta["seeds"]),
        "cold_features": list(off_meta["cold_features"]),
        "hist_features": list(off_meta["hist_features"]),
        "cold_features_synoptic4": list(syn_meta["cold_features"]),
        "hist_features_synoptic4": list(syn_meta["hist_features"]),
        "holdout_rows_in_fit": 0,
        "aws_rows_in_fit": 0,
        "train_valid_max_utc": off_meta["fit_summary"].get("train_valid_max_utc"),
        "train_target_max_utc": off_meta["fit_summary"].get("train_target_max_utc"),
        "official_anchor_mode": off_meta["anchor_mode"],
        "synoptic4_anchor_mode": syn_meta["anchor_mode"],
        "fit_summary_official": off_meta["fit_summary"],
        "fit_summary_synoptic4": syn_meta["fit_summary"],
        "reload_max_abs_diff": float(reload_max_abs_diff),
        "bundle_sha256": bundle_sha,
        "files_sha256": files_sha,
    }
    atomic_write_json(manifest, man_p)
    all_hashed = sorted([*written, man_p], key=lambda x: x.relative_to(root).as_posix())
    write_dir_sha256sums(root, all_hashed, out_path=sums_p)
    return manifest


def save_variable_dual_rubric_bundle(
    model_dir: Path | str,
    *,
    variable: Literal["tmax", "tmin"],
    model_official: TP07ExtremaDualHeadModel,
    model_synoptic4: TP07ExtremaDualHeadModel,
    delta_6h_prior: Seasonal6hToContOffsetPrior,
    reload_max_abs_diff: float = 0.0,
) -> dict[str, Any]:
    """Save both Official and 4-Step Dual-Head bundles for `tmax` or `tmin` with manifest & SHA256SUMS."""
    save_single_rubric_submodel(model_dir, mdl=model_official, delta_6h_prior=delta_6h_prior)
    save_single_rubric_submodel(model_dir, mdl=model_synoptic4, delta_6h_prior=delta_6h_prior)
    return finalize_variable_dual_rubric_manifest(
        model_dir, variable=variable, reload_max_abs_diff=reload_max_abs_diff
    )


def load_variable_dual_rubric_bundle(
    model_dir: Path | str,
    *,
    rubric: Literal["official", "synoptic4"] = "official",
    verify_sha256: bool = True,
    max_threads: int = 2,
) -> TP07ExtremaDualHeadModel:
    """Load and SHA-256-verify either the `official` or `synoptic4` Dual-Head model for `tmax`/`tmin`."""
    root = Path(model_dir)
    if verify_sha256:
        verify_bundle_sha256sums(root, required=("manifest.json",))

    sub_dir = root / rubric
    meta = json.loads((sub_dir / "meta.json").read_text(encoding="utf-8"))
    mdl = TP07ExtremaDualHeadModel(
        variable=meta["variable"],
        rubric=meta["rubric"],
        anchor_mode=meta["anchor_mode"],
        seeds=meta["seeds"],
        max_threads=max_threads,
        gate_k=float(meta.get("gate_k", DAILY_GATE_K)),
    )
    prior_name = "prior_official.json" if rubric == "official" else "prior_4step.json"
    mdl.prior = DailyExtremaLapsePrior.load(root / prior_name)
    d6_path = root / "delta_6h_prior.json"
    if d6_path.is_file():
        mdl.delta_6h_prior = Seasonal6hToContOffsetPrior.from_dict(json.loads(d6_path.read_text(encoding="utf-8")))
    mdl.cold_features_ = list(meta["cold_features"])
    mdl.hist_features_ = list(meta["hist_features"])
    assert_no_forbidden_features(mdl.cold_features_, head="cold")
    assert_no_forbidden_features(mdl.hist_features_, head="hist")

    for s in mdl.seeds:
        mdl.cold_boosters_[s] = lgb.Booster(model_str=(sub_dir / f"cold_seed_{s}.txt").read_text(encoding="utf-8"))
        mdl.hist_boosters_[s] = lgb.Booster(model_str=(sub_dir / f"hist_seed_{s}.txt").read_text(encoding="utf-8"))
    mdl.fit_summary_ = dict(meta.get("fit_summary", {}))
    mdl.fitted_ = True
    return mdl


__all__ = [
    "DAILY_EWMA_ALPHA_K",
    "DAILY_EWMA_CONF_K",
    "DAILY_EWMA_ERR_CLIP",
    "DAILY_EWMA_FAST_HALF_LIFE_DAYS",
    "DAILY_EWMA_HALF_LIFE_DAYS",
    "DAILY_EWMA_LAG_DAYS",
    "DAILY_GATE_K",
    "EXTREMA_HIST_ONLY_FEATURES",
    "EXTREMA_MODEL_ORDER",
    "TP07ExtremaDualHeadModel",
    "build_extrema_cold_features",
    "compute_extrema_ewma_features",
    "compute_extrema_prior_state",
    "load_variable_dual_rubric_bundle",
    "save_variable_dual_rubric_bundle",
]
