"""TP-0.8 T2m Feature Engineering & Causal Multi-Window History Builder (JOINT_DESIGN_AUDIT.md §4.1).

Cleanly supports every ablation toggle T00..T10:
- `d6_mode`: `"legacy_43"` (T00), `"clean_40"` (drop 3 UTC lon proxies), `"compressed_11"` (§4.1.6: 11 core
  physical D6 + 3 composite terrain indices + 4 model composition features — anti-memorization!).
- `use_d7_pblh_inv` & `use_d7_local_cache`: §4.1.6 lead-decayed initial memory `exp(-L/tau)` + local cache
  `skt-t2m / inv_sfc / u500 / v500 / omega500` (with underground 500 hPa masking where `sp < 520 hPa`!) +
  `gfs_sp_tendency_hpa`.
- `use_d5_snow`: §4.1.6 IMS snow binary/frac/3d-change/duration + freshness-weighted MODIS albedo (ZERO `*_age`).
- `use_diurnal_interactions`: full 4-phase (`sin_vh`, `cos_vh`) diurnal cycle interactions for `00/06/12/18Z`.
- Explicit `G1/G2/G3` protected-anchor history features (`hist_cold_minus_b0`, `hist_cold_minus_bdyn`,
  `hist_cold_phys_adj`, `hist_pool_strength`, `hist_cal_spread`, `hist_fast_slow_bias_diff`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from tp08_t2m.anti_leakage import check_al03_al04_features
from tp08_t2m.constants import (
    BLOCK1_AUX_COLS,
    D6_STATIC_41_CLEAN_COLS,
    D6_STATIC_44_COLS,
    D8_DETRENDED_4,
    DZ_CLIP_M,
    MODEL_IDX,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp08_t2m.history import compute_ewma_history
from tp08_t2m.prior import extract_model_matrices
from tp08_t2m.runtime import to_utc_ns

_AI_MODEL_INDICES: tuple[int, ...] = tuple(MODEL_IDX[c] for c in ("AIFS", "AI_GFS", "AENS", "GRAPHCAST", "FCN"))
_ECMWF_MODEL_INDICES: tuple[int, ...] = tuple(MODEL_IDX[c] for c in ("IFS", "AIFS", "ENS", "AENS"))
_GFS_MODEL_INDICES: tuple[int, ...] = tuple(MODEL_IDX[c] for c in ("GFS", "G_ENS", "AI_GFS", "GRAPHCAST", "FCN"))
_NWP_MODEL_INDICES: tuple[int, ...] = tuple(
    MODEL_IDX[c] for c in ("IFS", "GFS", "ICON", "CMA", "JMA", "GEM", "ARPEGE", "UKMO", "G_ENS", "ENS")
)

BASE_COLD_FEATURES: tuple[str, ...] = (
    "forecast_lead_hours",
    "sin_doy",
    "cos_doy",
    "sin_doy2",
    "cos_doy2",
    "sin_valid_hour",
    "cos_valid_hour",
    "station_elev_m",
    "mean_dz_wmean",
    "dz_pos_m",
    "dz_neg_m",
    "abs_dz_m",
    "elev_x_winter",
    "dz_pos_x_winter",
    "dz_neg_x_winter",
    "y_prior_adapt",
    "y_prior_gamma",
    "y_prior_lapse_adj",
    "y_raw_wmean",
    "cold_regime_below_zero",
    "n_models_avail",
    "adj_spread_std",
    "adj_spread_iqr",
    "adj_range",
    "raw_spread_std",
    "adj_diff_ifs",
    "adj_diff_aifs",
    "adj_diff_gfs",
    "adj_diff_icon",
    "adj_diff_aigfs",
    "adj_diff_cma",
    "adj_diff_ifs_aifs",
    "adj_diff_ifs_gfs",
    "adj_diff_ai_vs_nwp",
)

# Model-agnostic composition context (§4.1.6)
MODEL_COMPOSITION_FEATURES: tuple[str, ...] = (
    "w_frac_gfs",
    "w_frac_ai",
    "w_frac_ecmwf",
    "n_independent_families",
)

BLOCK_A_FEATURES: tuple[str, ...] = (
    *BLOCK1_AUX_COLS,
    "gfs_clear_calm_idx",
    "gfs_clear_calm_x_dz_pos",
    "gfs_wind_x_dz_pos",
    "gfs_rh_x_below_zero",
)

# Compressed 11 core physical D6 cols (§4.1.6) + 3 composite physical terrain indices
D6_COMPRESSED_11_COLS: tuple[str, ...] = (
    "d6_svf",
    "d6_slope_1km_deg",
    "d6_tpi_1km",
    "d6_tpi_5km",
    "d6_tpi_25km",
    "d6_valley_depth_5km_m",
    "d6_relief_5km",
    "d6_cap_potential_5km",
    "d6_cap_sink_depth_m",
    "d6_horizon_loss_dec_sol_min",
    "d6_ridge_dist_km",
)
D6_COMPOSITE_3_FEATURES: tuple[str, ...] = (
    "valley_enclosure",
    "cold_pool_potential",
    "ridge_exposure",
)
D6_CLEAN_MICRO_40: tuple[str, ...] = tuple(
    c for c in D6_STATIC_41_CLEAN_COLS if c != "d6_dem_30m_elevation_m"
)
D6_LEGACY_MICRO_43: tuple[str, ...] = tuple(
    c for c in D6_STATIC_44_COLS if c != "d6_dem_30m_elevation_m"
)
D6_INTERACTION_FEATURES: tuple[str, ...] = (
    "d6_dem30_minus_station_elev_m",
    "d6_cap_5km_x_winter",
    "d6_valley_depth_5km_x_winter",
    "d6_svf_x_winter",
    "d6_horizon_dec_x_winter",
)
D6_GRID_OFFSET_FEATURES: tuple[str, ...] = (
    "d6_grid_offset_km",
    "d6_dem30_minus_model_elev_m",
)

# Surgical D7 decay memory (§4.1.6)
D7_PBLH_INV_FEATURES: tuple[str, ...] = (
    "d7_gfs_pblh_m",
    "d7_gfs_inv_strength_c",
    "d7_gfs_n2_stability_s2",
    "d7_gfs_lapse_rate_c_km",
    "d7_gfs_thermal_adv_k_day",
    "d7_gfs_inv_mem",
    "d7_gfs_pblh_mem",
    "d7_gfs_adv_mem",
    "d7_gfs_lapse_x_dz",
    "d7_gfs_inv_mem_x_dz_pos",
)

# Local un-merged v1.1 cache physics (§4.1.6: skt-t2m, inv_sfc, 500hPa, pressure tendency)
D7_LOCAL_CACHE_FEATURES: tuple[str, ...] = (
    "d7_gfs_skt_minus_t2m_c",
    "d7_gfs_skt_minus_t2m_mem",
    "d7_gfs_inv_strength_sfc_c",
    "d7_gfs_u500_ms",
    "d7_gfs_v500_ms",
    "d7_gfs_wspd500_ms",
    "d7_gfs_omega500_pas",
    "gfs_sp_tendency_hpa",
)

# Surgical D5 snow / albedo (§4.1.6, zero *_age!)
D5_SNOW_FEATURES: tuple[str, ...] = (
    "d5_ims_snow_binary",
    "d5_ims_snow_cover_frac_5km",
    "d5_ims_snow_change_rate_3d",
    "d5_ims_snow_duration_days",
    "d5_modis_surface_albedo_eff",
    "d5_ims_snow_x_clear_calm",
    "d5_ims_snow_x_dz_pos",
)

DIURNAL_EXTRA_COLD_FEATURES: tuple[str, ...] = (
    "dz_pos_x_cos_vh",
    "dz_neg_x_cos_vh",
    "dz_pos_x_sin_vh",
    "dz_neg_x_sin_vh",
    "cos_doy_x_cos_vh",
    "cos_doy_x_sin_vh",
    "gfs_clear_calm_x_cos_vh",
    "gfs_clear_calm_x_sin_vh",
    "d6_cap_5km_x_cos_vh",
    "d6_svf_x_cos_vh",
    "d6_horizon_dec_x_cos_vh",
)

HIST_BASE_FEATURES: tuple[str, ...] = (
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
    "hist_ewma_ifs_minus_aifs_bias",
    "hist_ewma_cold_bias_x_winter",
    "hist_ewma_cal_shift_x_winter",
)

# Explicit protected-anchor & multi-scale features (§2.2 & §4.1.5)
HIST_PROTECTED_EXTRA_FEATURES: tuple[str, ...] = (
    "hist_cold_minus_b0",
    "hist_cold_minus_bdyn",
    "hist_cold_phys_adj",
    "hist_pool_strength",
    "hist_cal_spread",
    "hist_fast_slow_bias_diff",
    "hist_ewma_cold_mae",
    "hist_ewma_cal_shift_fast",
)

HIST_DIURNAL_EXTRA_FEATURES: tuple[str, ...] = (
    "hist_ewma_cold_bias_x_cos_vh",
    "hist_ewma_cal_shift_x_cos_vh",
    "hist_ewma_cold_bias_x_sin_vh",
    "hist_ewma_cal_shift_x_sin_vh",
)


@dataclass(frozen=True)
class FeatureConfig:
    d6_mode: Literal["legacy_43", "clean_40", "compressed_11"] = "compressed_11"
    drop_utc_lon_proxies: bool = True
    use_model_composition: bool = True
    use_d8_detrended: bool = False  # OFF by default until fold-rebuilt D8 (T09) proves independent gain
    use_d7_pblh_inv: bool = False
    use_d7_local_cache: bool = False
    d7_decay_tau_h: float = 36.0
    use_d5_snow: bool = False
    use_diurnal_interactions: bool = False
    # Causal History EWMA settings (§4.1.3)
    ewma_lag_days: int = 0
    obs_latency_hours: float = 0.0
    ewma_half_life_days: float = 21.0
    ewma_fast_half_life_days: float = 7.0
    ewma_max_window_days: int | None = 56
    use_residual_ewma_t3a: bool = True
    use_protected_hist_features: bool = True
    separate_valid_hours: bool = True
    gate_k: float = 2.0
    alpha_k: float = 3.0
    conf_k: float = 8.0


def get_cold_feature_names(cfg: FeatureConfig) -> list[str]:
    if cfg.d6_mode == "legacy_43" and not cfg.drop_utc_lon_proxies:
        d6_cols = list(D6_LEGACY_MICRO_43)
    elif cfg.d6_mode == "compressed_11":
        d6_cols = [*D6_COMPRESSED_11_COLS, *D6_COMPOSITE_3_FEATURES]
    else:
        d6_cols = list(D6_CLEAN_MICRO_40)

    cols: list[str] = [*BASE_COLD_FEATURES]
    if cfg.use_model_composition:
        cols.extend(MODEL_COMPOSITION_FEATURES)
    cols.extend(BLOCK_A_FEATURES)
    cols.extend(d6_cols)
    cols.extend(D6_INTERACTION_FEATURES)
    cols.extend(D6_GRID_OFFSET_FEATURES)
    if cfg.use_d8_detrended:
        cols.extend(D8_DETRENDED_4)
    if cfg.use_d7_pblh_inv:
        cols.extend(D7_PBLH_INV_FEATURES)
    if cfg.use_d7_local_cache:
        cols.extend(D7_LOCAL_CACHE_FEATURES)
    if cfg.use_d5_snow:
        cols.extend(D5_SNOW_FEATURES)
    if cfg.use_diurnal_interactions:
        cols.extend(DIURNAL_EXTRA_COLD_FEATURES)

    ordered = list(dict.fromkeys(cols))
    check_al03_al04_features(
        ordered, head="cold", forbid_utc_lon_proxies=cfg.drop_utc_lon_proxies
    ).raise_if_failed()
    return ordered


def get_hist_only_feature_names(cfg: FeatureConfig) -> list[str]:
    cols = list(HIST_BASE_FEATURES)
    if cfg.use_protected_hist_features:
        cols.extend(HIST_PROTECTED_EXTRA_FEATURES)
    if cfg.use_diurnal_interactions:
        cols.extend(HIST_DIURNAL_EXTRA_FEATURES)
    return list(dict.fromkeys(cols))


def get_hist_feature_names(cfg: FeatureConfig) -> list[str]:
    cols = [*get_cold_feature_names(cfg), *get_hist_only_feature_names(cfg)]
    check_al03_al04_features(
        cols, head="hist", forbid_utc_lon_proxies=cfg.drop_utc_lon_proxies
    ).raise_if_failed()
    return cols


def _safe_num(df: pd.DataFrame, col: str, n: int, fill: float = np.nan) -> np.ndarray:
    if col not in df.columns:
        return np.full(n, fill, dtype=np.float64)
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    return np.where(np.isfinite(arr), arr, fill)


def _weighted_row_mean(mat: np.ndarray, avail: np.ndarray, weights: np.ndarray) -> np.ndarray:
    valid = avail & np.isfinite(mat)
    w = np.where(valid, weights[None, :], 0.0)
    w_sum = w.sum(axis=1)
    has = w_sum > 0.0
    num = np.where(valid, mat * weights[None, :], 0.0).sum(axis=1)
    out = np.full(mat.shape[0], np.nan, dtype=np.float64)
    out[has] = num[has] / w_sum[has]
    return out


def _row_spread_stats(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = mat.shape[0]
    fin = np.isfinite(mat)
    cnt = fin.sum(axis=1)
    std = np.full(n, np.nan, dtype=np.float64)
    iqr = np.full(n, np.nan, dtype=np.float64)
    rng = np.full(n, np.nan, dtype=np.float64)
    ge2 = cnt >= 2
    if np.any(ge2):
        fin_sub = fin[ge2]
        sub = np.where(fin_sub, mat[ge2], np.nan)
        c = cnt[ge2]
        s0 = np.where(fin_sub, sub, 0.0)
        mean = s0.sum(axis=1) / c
        diff = np.where(fin_sub, sub - mean[:, None], 0.0)
        std[ge2] = np.sqrt(np.maximum(0.0, (diff * diff).sum(axis=1) / c))
        srt = np.sort(sub, axis=1)
        rows = np.arange(len(c))
        rng[ge2] = srt[rows, c - 1] - srt[rows, 0]
        p25, p75 = 0.25 * (c - 1), 0.75 * (c - 1)
        l25, h25 = np.floor(p25).astype(np.int64), np.ceil(p25).astype(np.int64)
        l75, h75 = np.floor(p75).astype(np.int64), np.ceil(p75).astype(np.int64)
        q25 = srt[rows, l25] + (p25 - l25) * (srt[rows, h25] - srt[rows, l25])
        q75 = srt[rows, l75] + (p75 - l75) * (srt[rows, h75] - srt[rows, l75])
        iqr[ge2] = q75 - q25
    return std, iqr, rng


def build_cold_feature_matrix(
    df: pd.DataFrame,
    *,
    adjusted_mat: np.ndarray,
    y_prior_adapt: np.ndarray,
    gamma_eff: np.ndarray,
    cfg: FeatureConfig,
    fc_mat: np.ndarray | None = None,
    dz_mat: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build guardrail-verified TP-0.8 Cold-Start feature matrix (`float32`)."""
    n = len(df)
    cols_needed = get_cold_feature_names(cfg)
    need_set = set(cols_needed)

    if fc_mat is None or dz_mat is None:
        fc_r, dz_r = extract_model_matrices(df)
        fc_mat = fc_r if fc_mat is None else fc_mat
        dz_mat = dz_r if dz_mat is None else dz_mat

    fc_mat = np.asarray(fc_mat, dtype=np.float64)
    dz_mat = np.asarray(dz_mat, dtype=np.float64)
    adj_mat = np.asarray(adjusted_mat, dtype=np.float64)
    y_prior = np.asarray(y_prior_adapt, dtype=np.float64)
    gamma_arr = np.asarray(gamma_eff, dtype=np.float64)
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)

    avail = np.isfinite(fc_mat) & np.isfinite(adj_mat)
    n_models = avail.sum(axis=1).astype(np.float64)

    valid_ts = to_utc_ns(df["forecast_valid_time"])
    doy = valid_ts.dt.day_of_year.to_numpy(dtype=np.float64)
    ang = 2.0 * np.pi * (doy - 1.0) / 365.25
    sin_doy, cos_doy = np.sin(ang), np.cos(ang)
    sin_doy2, cos_doy2 = np.sin(2.0 * ang), np.cos(2.0 * ang)

    vhour = valid_ts.dt.hour.to_numpy(dtype=np.float64)
    hang = 2.0 * np.pi * vhour / 24.0
    sin_vh = np.where(np.abs(np.sin(hang)) < 1e-6, 0.0, np.sin(hang))
    cos_vh = np.where(np.abs(np.cos(hang)) < 1e-6, 0.0, np.cos(hang))
    lead_h = _safe_num(df, "forecast_lead_hours", n, fill=24.0)

    elev = _safe_num(df, "station_elev_m", n)
    dem30 = _safe_num(df, "d6_dem_30m_elevation_m", n)
    station_elev = np.where(np.isfinite(elev), elev, dem30)

    mean_dz = _weighted_row_mean(dz_mat, avail, prior_w)
    if "mean_dz_wmean" in df.columns:
        fb = _safe_num(df, "mean_dz_wmean", n)
        mean_dz = np.where(np.isfinite(mean_dz), mean_dz, fb)
    dz_clipped = np.where(np.isfinite(mean_dz), np.clip(mean_dz, -DZ_CLIP_M, DZ_CLIP_M), np.nan)
    dz_pos = np.where(np.isfinite(dz_clipped), np.maximum(dz_clipped, 0.0), np.nan)
    dz_neg = np.where(np.isfinite(dz_clipped), np.minimum(dz_clipped, 0.0), np.nan)
    abs_dz = np.where(np.isfinite(dz_clipped), np.abs(dz_clipped), np.nan)

    y_raw = _weighted_row_mean(fc_mat, avail, prior_w)
    lapse_adj = y_prior - y_raw
    cold_below_zero = np.where(np.isfinite(y_prior), np.minimum(y_prior, 0.0), np.nan)

    adj_std, adj_iqr, adj_rng = _row_spread_stats(np.where(avail, adj_mat, np.nan))
    raw_std, _, _ = _row_spread_stats(np.where(avail, fc_mat, np.nan))

    ai_sub = np.where(avail[:, _AI_MODEL_INDICES], adj_mat[:, _AI_MODEL_INDICES], np.nan)
    nwp_sub = np.where(avail[:, _NWP_MODEL_INDICES], adj_mat[:, _NWP_MODEL_INDICES], np.nan)
    ai_mean = np.full(n, np.nan, dtype=np.float64)
    nwp_mean = np.full(n, np.nan, dtype=np.float64)
    has_ai, has_nwp = np.isfinite(ai_sub).any(axis=1), np.isfinite(nwp_sub).any(axis=1)
    if np.any(has_ai):
        ai_mean[has_ai] = np.nanmean(ai_sub[has_ai], axis=1)
    if np.any(has_nwp):
        nwp_mean[has_nwp] = np.nanmean(nwp_sub[has_nwp], axis=1)

    # Model composition fractions (zero-shot model-family context)
    w_avail = avail * prior_w[None, :]
    w_tot = np.maximum(w_avail.sum(axis=1), 1e-9)
    w_frac_gfs = w_avail[:, _GFS_MODEL_INDICES].sum(axis=1) / w_tot
    w_frac_ai = w_avail[:, _AI_MODEL_INDICES].sum(axis=1) / w_tot
    w_frac_ecmwf = w_avail[:, _ECMWF_MODEL_INDICES].sum(axis=1) / w_tot
    n_indep_fam = (
        avail[:, _ECMWF_MODEL_INDICES].any(axis=1).astype(np.float64)
        + avail[:, _GFS_MODEL_INDICES].any(axis=1).astype(np.float64)
        + avail[:, [MODEL_IDX["ICON"], MODEL_IDX["CMA"], MODEL_IDX["JMA"], MODEL_IDX["GEM"], MODEL_IDX["ARPEGE"], MODEL_IDX["UKMO"]]].sum(axis=1).astype(np.float64)
    )

    rh = _safe_num(df, "fc_rh_pct", n)
    cloud = _safe_num(df, "fc_cloud_pct", n)
    wind = _safe_num(df, "fc_wind_ms", n)
    clear_calm = (1.0 - np.clip(cloud, 0.0, 100.0) / 100.0) * np.exp(-np.maximum(wind, 0.0) / 3.0)

    data: dict[str, np.ndarray] = {
        "forecast_lead_hours": lead_h,
        "sin_doy": sin_doy,
        "cos_doy": cos_doy,
        "sin_doy2": sin_doy2,
        "cos_doy2": cos_doy2,
        "sin_valid_hour": sin_vh,
        "cos_valid_hour": cos_vh,
        "station_elev_m": station_elev,
        "mean_dz_wmean": dz_clipped,
        "dz_pos_m": dz_pos,
        "dz_neg_m": dz_neg,
        "abs_dz_m": abs_dz,
        "elev_x_winter": (station_elev / 1000.0) * cos_doy,
        "dz_pos_x_winter": (dz_pos / 1000.0) * cos_doy,
        "dz_neg_x_winter": (dz_neg / 1000.0) * cos_doy,
        "y_prior_adapt": y_prior,
        "y_prior_gamma": gamma_arr,
        "y_prior_lapse_adj": lapse_adj,
        "y_raw_wmean": y_raw,
        "cold_regime_below_zero": cold_below_zero,
        "n_models_avail": n_models,
        "adj_spread_std": adj_std,
        "adj_spread_iqr": adj_iqr,
        "adj_range": adj_rng,
        "raw_spread_std": raw_std,
        "adj_diff_ifs": np.where(avail[:, MODEL_IDX["IFS"]], adj_mat[:, MODEL_IDX["IFS"]] - y_prior, np.nan),
        "adj_diff_aifs": np.where(avail[:, MODEL_IDX["AIFS"]], adj_mat[:, MODEL_IDX["AIFS"]] - y_prior, np.nan),
        "adj_diff_gfs": np.where(avail[:, MODEL_IDX["GFS"]], adj_mat[:, MODEL_IDX["GFS"]] - y_prior, np.nan),
        "adj_diff_icon": np.where(avail[:, MODEL_IDX["ICON"]], adj_mat[:, MODEL_IDX["ICON"]] - y_prior, np.nan),
        "adj_diff_aigfs": np.where(avail[:, MODEL_IDX["AI_GFS"]], adj_mat[:, MODEL_IDX["AI_GFS"]] - y_prior, np.nan),
        "adj_diff_cma": np.where(avail[:, MODEL_IDX["CMA"]], adj_mat[:, MODEL_IDX["CMA"]] - y_prior, np.nan),
        "adj_diff_ifs_aifs": np.where(
            avail[:, MODEL_IDX["IFS"]] & avail[:, MODEL_IDX["AIFS"]],
            adj_mat[:, MODEL_IDX["IFS"]] - adj_mat[:, MODEL_IDX["AIFS"]],
            np.nan,
        ),
        "adj_diff_ifs_gfs": np.where(
            avail[:, MODEL_IDX["IFS"]] & avail[:, MODEL_IDX["GFS"]],
            adj_mat[:, MODEL_IDX["IFS"]] - adj_mat[:, MODEL_IDX["GFS"]],
            np.nan,
        ),
        "adj_diff_ai_vs_nwp": ai_mean - nwp_mean,
        "w_frac_gfs": w_frac_gfs,
        "w_frac_ai": w_frac_ai,
        "w_frac_ecmwf": w_frac_ecmwf,
        "n_independent_families": n_indep_fam,
        "fc_rh_pct": rh,
        "fc_cloud_pct": cloud,
        "fc_wind_ms": wind,
        "gfs_clear_calm_idx": clear_calm,
        "gfs_clear_calm_x_dz_pos": clear_calm * (dz_pos / 1000.0),
        "gfs_wind_x_dz_pos": wind * (dz_pos / 1000.0),
        "gfs_rh_x_below_zero": (np.clip(rh, 0.0, 100.0) / 100.0) * cold_below_zero,
    }

    # D6 static & composite indices
    all_d6_raw = D6_LEGACY_MICRO_43 if (cfg.d6_mode == "legacy_43" and not cfg.drop_utc_lon_proxies) else D6_CLEAN_MICRO_40
    for c in (*all_d6_raw, *D6_GRID_OFFSET_FEATURES, *D8_DETRENDED_4):
        if c in need_set:
            data[c] = _safe_num(df, c, n)

    svf = _safe_num(df, "d6_svf", n)
    vd5 = _safe_num(df, "d6_valley_depth_5km_m", n)
    tpi5 = _safe_num(df, "d6_tpi_5km", n)
    tpi25 = _safe_num(df, "d6_tpi_25km", n)
    cap5 = _safe_num(df, "d6_cap_potential_5km", n)
    sink = _safe_num(df, "d6_cap_sink_depth_m", n)
    slope = _safe_num(df, "d6_slope_1km_deg", n)
    rdist = _safe_num(df, "d6_ridge_dist_km", n)
    hloss = _safe_num(df, "d6_horizon_loss_dec_sol_min", n)

    if "valley_enclosure" in need_set:
        data["valley_enclosure"] = (1.0 - np.clip(svf, 0.5, 1.0)) * 4.0 + np.log1p(np.maximum(vd5, 0.0)) * 0.2 - np.clip(tpi5 / 300.0, -3.0, 3.0) * 0.4
    if "cold_pool_potential" in need_set:
        data["cold_pool_potential"] = np.log1p(np.clip(cap5, 0.0, 0.1) * 1e4) * 0.5 + np.log1p(np.clip(sink, 0.0, 50.0)) * 0.5
    if "ridge_exposure" in need_set:
        data["ridge_exposure"] = np.clip(tpi25 / 500.0, -3.0, 3.0) + np.clip(tpi5 / 200.0, -3.0, 3.0) - np.log1p(np.maximum(rdist, 0.0)) * 0.3 + np.log1p(np.maximum(slope, 0.0)) * 0.2

    if "d6_dem30_minus_station_elev_m" in need_set:
        data["d6_dem30_minus_station_elev_m"] = dem30 - station_elev
    if "d6_cap_5km_x_winter" in need_set:
        data["d6_cap_5km_x_winter"] = cap5 * cos_doy
    if "d6_valley_depth_5km_x_winter" in need_set:
        data["d6_valley_depth_5km_x_winter"] = (vd5 / 1000.0) * cos_doy
    if "d6_svf_x_winter" in need_set:
        data["d6_svf_x_winter"] = svf * cos_doy
    if "d6_horizon_dec_x_winter" in need_set:
        data["d6_horizon_dec_x_winter"] = hloss * np.maximum(cos_doy, 0.0)

    # Lead-decayed D7 initial atmospheric memory (§4.1.6)
    decay_w = np.exp(-np.maximum(lead_h, 0.0) / float(cfg.d7_decay_tau_h))
    if cfg.use_d7_pblh_inv:
        pblh = _safe_num(df, "d7_gfs_pblh_m", n)
        inv = _safe_num(df, "d7_gfs_inv_strength_c", n)
        n2 = _safe_num(df, "d7_gfs_n2_stability_s2", n)
        lr = _safe_num(df, "d7_gfs_lapse_rate_c_km", n)
        adv = _safe_num(df, "d7_gfs_thermal_adv_k_day", n)
        adv_c = np.where(np.isfinite(adv), np.clip(adv, -35.0, 35.0), np.nan)
        inv_mem = np.where(np.isfinite(inv), np.maximum(inv, 0.0) * decay_w, np.nan)
        data["d7_gfs_pblh_m"] = pblh
        data["d7_gfs_inv_strength_c"] = inv
        data["d7_gfs_n2_stability_s2"] = n2
        data["d7_gfs_lapse_rate_c_km"] = lr
        data["d7_gfs_thermal_adv_k_day"] = adv_c
        data["d7_gfs_inv_mem"] = inv_mem
        data["d7_gfs_pblh_mem"] = np.where(np.isfinite(pblh), np.log1p(np.maximum(pblh, 0.0)) * decay_w, np.nan)
        data["d7_gfs_adv_mem"] = adv_c * decay_w
        data["d7_gfs_lapse_x_dz"] = lr * (dz_clipped / 1000.0)
        data["d7_gfs_inv_mem_x_dz_pos"] = inv_mem * (dz_pos / 1000.0)

    # Local v1.1 cache physics with underground 500 hPa masking (§4.1.6)
    if cfg.use_d7_local_cache:
        skt_m_t2m = _safe_num(df, "d7_gfs_skt_minus_t2m_c", n)
        sp_hpa = _safe_num(df, "d7_gfs_surface_pressure_hpa", n)
        above_500 = (~np.isfinite(sp_hpa)) | (sp_hpa >= 520.0)
        data["d7_gfs_skt_minus_t2m_c"] = skt_m_t2m
        data["d7_gfs_skt_minus_t2m_mem"] = skt_m_t2m * decay_w
        data["d7_gfs_inv_strength_sfc_c"] = _safe_num(df, "d7_gfs_inv_strength_sfc_c", n)
        data["d7_gfs_u500_ms"] = np.where(above_500, _safe_num(df, "d7_gfs_u500_ms", n), np.nan)
        data["d7_gfs_v500_ms"] = np.where(above_500, _safe_num(df, "d7_gfs_v500_ms", n), np.nan)
        data["d7_gfs_wspd500_ms"] = np.where(above_500, _safe_num(df, "d7_gfs_wspd500_ms", n), np.nan)
        data["d7_gfs_omega500_pas"] = np.where(above_500, _safe_num(df, "d7_gfs_omega500_pas", n), np.nan)
        data["gfs_sp_tendency_hpa"] = _safe_num(df, "gfs_sp_tendency_hpa", n)

    # Surgical D5 snow/albedo (freshness-weighted albedo, zero *_age!)
    if cfg.use_d5_snow:
        sb = _safe_num(df, "d5_ims_snow_binary", n)
        alb = _safe_num(df, "d5_modis_surface_albedo", n)
        alb_fw = _safe_num(df, "d5_modis_albedo_freshness_w", n, fill=1.0)
        alb_eff = np.where(np.isfinite(alb) & (alb_fw >= 0.25), alb, np.nan)
        data["d5_ims_snow_binary"] = sb
        data["d5_ims_snow_cover_frac_5km"] = _safe_num(df, "d5_ims_snow_cover_frac_5km", n)
        data["d5_ims_snow_change_rate_3d"] = _safe_num(df, "d5_ims_snow_change_rate_3d", n)
        data["d5_ims_snow_duration_days"] = _safe_num(df, "d5_ims_snow_duration_days", n)
        data["d5_modis_surface_albedo_eff"] = alb_eff
        data["d5_ims_snow_x_clear_calm"] = sb * clear_calm
        data["d5_ims_snow_x_dz_pos"] = sb * (dz_pos / 1000.0)

    if cfg.use_diurnal_interactions:
        data["dz_pos_x_cos_vh"] = (dz_pos / 1000.0) * cos_vh
        data["dz_neg_x_cos_vh"] = (dz_neg / 1000.0) * cos_vh
        data["dz_pos_x_sin_vh"] = (dz_pos / 1000.0) * sin_vh
        data["dz_neg_x_sin_vh"] = (dz_neg / 1000.0) * sin_vh
        data["cos_doy_x_cos_vh"] = cos_doy * cos_vh
        data["cos_doy_x_sin_vh"] = cos_doy * sin_vh
        data["gfs_clear_calm_x_cos_vh"] = clear_calm * cos_vh
        data["gfs_clear_calm_x_sin_vh"] = clear_calm * sin_vh
        data["d6_cap_5km_x_cos_vh"] = cap5 * cos_vh
        data["d6_svf_x_cos_vh"] = svf * cos_vh
        data["d6_horizon_dec_x_cos_vh"] = hloss * cos_vh

    out = {c: np.where(np.isfinite(data[c]), data[c], np.nan).astype(np.float32) for c in cols_needed}
    X = pd.DataFrame(out, index=df.index)
    check_al03_al04_features(X.columns, head="cold", forbid_utc_lon_proxies=cfg.drop_utc_lon_proxies).raise_if_failed()
    return X


def compute_dual_head_ewma_features(
    df: pd.DataFrame,
    *,
    fc_mat: np.ndarray,
    adjusted_mat: np.ndarray,
    y_prior_adapt: np.ndarray,
    y_cold: np.ndarray,
    cfg: FeatureConfig,
    pool_strength: np.ndarray | None = None,
    fuser: Any | None = None,
    dz_mat: np.ndarray | None = None,
    excluded_stations: Iterable[str] | None = None,
    locked_mask: np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """Compute strictly causal physical-residual EWMA features + dynamic fusion `B0`, `B_dyn`, `B_fused`, `gate`."""
    n = len(df)
    fc_arr = np.asarray(fc_mat, dtype=np.float64)
    adj_arr = np.asarray(adjusted_mat, dtype=np.float64)
    y_prior = np.asarray(y_prior_adapt, dtype=np.float64)
    y_c = np.asarray(y_cold, dtype=np.float64)
    dz_arr = np.zeros_like(fc_arr) if dz_mat is None else np.asarray(dz_mat, dtype=np.float64)

    work = pd.DataFrame(
        {
            "station_id": df["station_id"].astype(str).to_numpy(),
            "forecast_valid_time": df["forecast_valid_time"].to_numpy(),
            "forecast_init_time": df["forecast_init_time"].to_numpy(),
            "forecast_lead_hours": pd.to_numeric(df["forecast_lead_hours"]).to_numpy(),
            "observation_value": pd.to_numeric(df["observation_value"], errors="coerce").to_numpy(dtype=np.float64),
        },
        index=df.index,
    )
    for opt_c in ("split", "obs_available_time", "cutoff_utc", "actual_available_time", "fc_available_time"):
        if opt_c in df.columns:
            work[opt_c] = df[opt_c].astype(str).to_numpy() if opt_c == "split" else df[opt_c].to_numpy()

    m_cnt = len(TP06_MODEL_ORDER)
    src_mat = adj_arr if cfg.use_residual_ewma_t3a else fc_arr
    m_cols = []
    for j, code in enumerate(TP06_MODEL_ORDER):
        cn = f"_m_{code}"
        work[cn] = src_mat[:, j]
        m_cols.append(cn)
    work["_m_prior"] = y_prior
    work["_m_cold"] = y_c
    all_cols = [*m_cols, "_m_prior", "_m_cold"]

    ewma_main = compute_ewma_history(
        work,
        all_cols,
        half_life_days=cfg.ewma_half_life_days,
        lag_days=cfg.ewma_lag_days,
        obs_latency_hours=cfg.obs_latency_hours,
        max_window_days=cfg.ewma_max_window_days,
        alpha_k=cfg.alpha_k,
        conf_k=cfg.conf_k,
        separate_valid_hours=cfg.separate_valid_hours,
        excluded_stations=excluded_stations,
        locked_mask=locked_mask,
        auto_lock_holdout_and_aws=True,
    )
    ewma_fast = compute_ewma_history(
        work,
        [*m_cols, "_m_cold"],
        half_life_days=cfg.ewma_fast_half_life_days,
        lag_days=cfg.ewma_lag_days,
        obs_latency_hours=cfg.obs_latency_hours,
        max_window_days=cfg.ewma_max_window_days,
        alpha_k=cfg.alpha_k,
        conf_k=cfg.conf_k,
        separate_valid_hours=cfg.separate_valid_hours,
        excluded_stations=excluded_stations,
        locked_mask=locked_mask,
        auto_lock_holdout_and_aws=True,
    )

    n_days_m = ewma_main["n_days"][:, :m_cnt]
    n_eff_m = ewma_main["n_eff"][:, :m_cnt]
    bias_m = ewma_main["ewma_bias"][:, :m_cnt]
    stdev_m = ewma_main["ewma_stdev"][:, :m_cnt]
    alpha_m = ewma_main["alpha"][:, :m_cnt]
    conf_m = ewma_main["conf"][:, :m_cnt]

    prior_bias = ewma_main["ewma_bias"][:, m_cnt]
    cold_n_eff = ewma_main["n_eff"][:, m_cnt + 1]
    cold_alpha = ewma_main["alpha"][:, m_cnt + 1]
    cold_bias = ewma_main["ewma_bias"][:, m_cnt + 1]
    cold_stdev = ewma_main["ewma_stdev"][:, m_cnt + 1]
    cold_mae = ewma_main["ewma_mae"][:, m_cnt + 1]
    cold_bias_fast = ewma_fast["ewma_bias"][:, m_cnt]

    avail = np.isfinite(fc_arr) & np.isfinite(adj_arr)
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    w_avail = prior_w[None, :] * avail
    w_sum = w_avail.sum(axis=1, keepdims=True)
    has_any = w_sum[:, 0] > 0.0
    w_norm = np.where(w_sum > 0.0, w_avail / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)

    if cfg.use_residual_ewma_t3a:
        has_hm = (n_eff_m > 0.0) & np.isfinite(bias_m)
        z_mat = np.where(avail, adj_arr - np.where(has_hm, alpha_m * np.where(has_hm, bias_m, 0.0), 0.0), np.nan)
    else:
        phys_err = fc_arr - adj_arr
        bias_f = np.where(np.isfinite(bias_m), bias_m, 0.0)
        corr = alpha_m * bias_f + (1.0 - alpha_m) * np.where(np.isfinite(phys_err), phys_err, 0.0)
        z_mat = np.where(avail, fc_arr - corr, np.nan)

    # Layer 4: Dynamic fusion B0, B_dyn, B_fused
    if (
        fuser is not None
        and getattr(fuser, "is_fitted_", False)
        and getattr(getattr(fuser, "config", None), "enabled", False)
    ):
        f_out = fuser.predict(df, z_mat, dz_arr, ewma_main, ewma_fast)
        y_b0 = f_out["B0"]
        y_bdyn = f_out["B_dyn"]
        y_bfused = f_out["B_fused"]
        cal_spread = f_out["cal_spread"]
        max_weight = f_out["max_weight"]
    else:
        y_b0 = np.where(has_any, np.nansum(z_mat * w_norm, axis=1), np.nan)
        stdev_f = np.where(np.isfinite(stdev_m), stdev_m, 3.0)
        noise_m = conf_m * stdev_f + (1.0 - conf_m) * 3.0
        sk_m = np.power(1.2 + noise_m, -1.65) * w_norm
        sk_s = sk_m.sum(axis=1, keepdims=True)
        w_dyn = np.where(sk_s > 0.0, sk_m / np.where(sk_s > 0.0, sk_s, 1.0), w_norm)
        y_bdyn = np.where(has_any, np.nansum(z_mat * w_dyn, axis=1), np.nan)
        y_bfused = y_b0.copy()
        cal_spread = np.where(has_any, np.nansum(np.abs(z_mat - y_bdyn[:, None]) * w_dyn, axis=1), np.nan)
        max_weight = np.where(has_any, w_dyn.max(axis=1), np.nan)

    # Fast-window multi-model residual EWMA shift
    b_mf = ewma_fast["ewma_bias"][:, :m_cnt]
    a_mf = ewma_fast["alpha"][:, :m_cnt]
    ne_mf = ewma_fast["n_eff"][:, :m_cnt]
    has_mf = (ne_mf > 0.0) & np.isfinite(b_mf)
    z_fast = np.where(avail, adj_arr - np.where(has_mf, a_mf * np.where(has_mf, b_mf, 0.0), 0.0), np.nan)
    y_b0_fast = np.where(has_any, np.nansum(z_fast * w_norm, axis=1), np.nan)

    stdev_filled = np.where(np.isfinite(stdev_m), stdev_m, 3.0)
    noise_m = conf_m * stdev_filled + (1.0 - conf_m) * 3.0
    weighted_noise = np.where(has_any, (noise_m * w_norm).sum(axis=1), np.nan)

    n_eff_wmean = np.where(has_any, (n_eff_m * w_norm).sum(axis=1), 0.0)
    n_days_wmean = np.where(has_any, (n_days_m * w_norm).sum(axis=1), 0.0)
    alpha_wmean = np.where(has_any, (alpha_m * w_norm).sum(axis=1), 0.0)
    conf_wmean = np.where(has_any, (conf_m * w_norm).sum(axis=1), 0.0)

    n_eff_gate = np.maximum(n_eff_wmean, cold_n_eff)
    n_eff_gate = np.where(np.isfinite(n_eff_gate) & (n_eff_gate > 0.0), n_eff_gate, 0.0)
    gate = np.where(n_eff_gate > 0.0, n_eff_gate / (n_eff_gate + float(cfg.gate_k)), 0.0)
    has_hist = n_eff_gate > 0.0

    # When n_eff == 0, B0/B_dyn/B_fused cleanly fall back to y_prior
    b0_clean = np.where(has_hist & np.isfinite(y_b0), y_b0, y_prior)
    bdyn_clean = np.where(has_hist & np.isfinite(y_bdyn), y_bdyn, y_prior)
    bfused_clean = np.where(has_hist & np.isfinite(y_bfused), y_bfused, y_prior)

    valid_ts = to_utc_ns(df["forecast_valid_time"])
    cos_doy = np.cos(2.0 * np.pi * (valid_ts.dt.day_of_year.to_numpy(dtype=np.float64) - 1.0) / 365.25)
    vh = valid_ts.dt.hour.to_numpy(dtype=np.float64)
    hang = 2.0 * np.pi * vh / 24.0
    sin_vh = np.where(np.abs(np.sin(hang)) < 1e-6, 0.0, np.sin(hang))
    cos_vh = np.where(np.abs(np.cos(hang)) < 1e-6, 0.0, np.cos(hang))

    cold_bias_clean = np.where(has_hist, cold_bias, np.nan)
    cold_bias_shrunk = np.where(has_hist & np.isfinite(cold_bias), -cold_alpha * cold_bias, 0.0)
    cal_shift = np.where(has_hist, b0_clean - y_c, 0.0)
    dyn_shift = np.where(has_hist, bdyn_clean - y_c, 0.0)
    drift_c = np.where(has_hist & np.isfinite(cold_bias_fast) & np.isfinite(cold_bias), cold_bias_fast - cold_bias, np.nan)

    ifs_b = np.where(has_hist, bias_m[:, MODEL_IDX["IFS"]], np.nan)
    aifs_b = np.where(has_hist, bias_m[:, MODEL_IDX["AIFS"]], np.nan)
    gfs_b = np.where(has_hist, bias_m[:, MODEL_IDX["GFS"]], np.nan)
    p_str = np.zeros(n, dtype=np.float64) if pool_strength is None else np.asarray(pool_strength, dtype=np.float64)

    hist_data: dict[str, np.ndarray] = {
        "hist_n_eff_wmean": np.where(has_hist, n_eff_wmean, 0.0),
        "hist_n_eff_cold": np.where(has_hist, cold_n_eff, 0.0),
        "hist_n_days_wmean": np.where(has_hist, n_days_wmean, 0.0),
        "hist_gate": gate,
        "hist_alpha_wmean": np.where(has_hist, alpha_wmean, 0.0),
        "hist_conf_wmean": np.where(has_hist, conf_wmean, 0.0),
        "hist_ewma_cold_bias": cold_bias_clean,
        "hist_ewma_cold_bias_shrunk": cold_bias_shrunk,
        "hist_ewma_cold_stdev": np.where(has_hist, cold_stdev, np.nan),
        "hist_ewma_cold_bias_fast": np.where(has_hist, cold_bias_fast, np.nan),
        "hist_ewma_cold_drift": drift_c,
        "hist_ewma_prior_bias": np.where(has_hist, prior_bias, np.nan),
        "hist_ewma_cal_shift": cal_shift,
        "hist_ewma_dyn_shift": dyn_shift,
        "hist_ewma_dyn_vs_cal": np.where(has_hist, bdyn_clean - b0_clean, 0.0),
        "hist_ewma_weighted_noise": np.where(has_hist, weighted_noise, np.nan),
        "hist_ewma_weighted_spread": np.where(has_hist, cal_spread, np.nan),
        "hist_ewma_max_weight": np.where(has_hist, max_weight, np.nan),
        "hist_ewma_ifs_bias": ifs_b,
        "hist_ewma_aifs_bias": aifs_b,
        "hist_ewma_gfs_bias": gfs_b,
        "hist_ewma_ifs_minus_aifs_bias": np.where(has_hist & np.isfinite(ifs_b) & np.isfinite(aifs_b), ifs_b - aifs_b, np.nan),
        "hist_ewma_cold_bias_x_winter": np.where(has_hist & np.isfinite(cold_bias_clean), cold_bias_clean * cos_doy, np.nan),
        "hist_ewma_cal_shift_x_winter": np.where(has_hist, cal_shift * cos_doy, 0.0),
        # Explicit protected-anchor features (§2.2 & §4.1.5)
        "hist_cold_minus_b0": np.where(has_hist, y_c - b0_clean, 0.0),
        "hist_cold_minus_bdyn": np.where(has_hist, y_c - bdyn_clean, 0.0),
        "hist_cold_phys_adj": np.where(has_hist, y_c - y_prior, 0.0),
        "hist_pool_strength": np.where(has_hist, p_str, 0.0),
        "hist_cal_spread": np.where(has_hist, cal_spread, np.nan),
        "hist_fast_slow_bias_diff": drift_c,
        "hist_ewma_cold_mae": np.where(has_hist, cold_mae, np.nan),
        "hist_ewma_cal_shift_fast": np.where(has_hist, y_b0_fast - y_c, 0.0),
        "hist_ewma_cold_bias_x_cos_vh": np.where(has_hist & np.isfinite(cold_bias_clean), cold_bias_clean * cos_vh, np.nan),
        "hist_ewma_cal_shift_x_cos_vh": np.where(has_hist, cal_shift * cos_vh, 0.0),
        "hist_ewma_cold_bias_x_sin_vh": np.where(has_hist & np.isfinite(cold_bias_clean), cold_bias_clean * sin_vh, np.nan),
        "hist_ewma_cal_shift_x_sin_vh": np.where(has_hist, cal_shift * sin_vh, 0.0),
    }

    hist_cols = get_hist_only_feature_names(cfg)
    out_dict = {c: np.where(np.isfinite(hist_data[c]), hist_data[c], np.nan).astype(np.float32) for c in hist_cols}
    hist_df = pd.DataFrame(out_dict, index=df.index)
    return {
        "hist_df": hist_df,
        "n_eff_gate": n_eff_gate.astype(np.float64),
        "gate": gate.astype(np.float64),
        "B0": b0_clean.astype(np.float64),
        "B_dyn": bdyn_clean.astype(np.float64),
        "B_fused": bfused_clean.astype(np.float64),
        "z_mat": z_mat,
        "ewma_main": ewma_main,
        "ewma_fast": ewma_fast,
        "cold_stdev": np.where(has_hist, cold_stdev, np.nan),
    }


def mask_history_features_inplace(hist_df: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    out = hist_df.copy()
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return out
    zero_cols = {
        "hist_n_eff_wmean",
        "hist_n_eff_cold",
        "hist_n_days_wmean",
        "hist_gate",
        "hist_alpha_wmean",
        "hist_conf_wmean",
        "hist_ewma_cold_bias_shrunk",
        "hist_ewma_cal_shift",
        "hist_ewma_dyn_shift",
        "hist_ewma_dyn_vs_cal",
        "hist_ewma_cal_shift_x_winter",
        "hist_cold_minus_b0",
        "hist_cold_minus_bdyn",
        "hist_cold_phys_adj",
        "hist_pool_strength",
        "hist_ewma_cal_shift_fast",
        "hist_ewma_cal_shift_x_cos_vh",
        "hist_ewma_cal_shift_x_sin_vh",
    }
    for c in out.columns:
        if c in zero_cols:
            out.loc[m, c] = np.float32(0.0)
        else:
            out.loc[m, c] = np.float32(np.nan)
    return out
