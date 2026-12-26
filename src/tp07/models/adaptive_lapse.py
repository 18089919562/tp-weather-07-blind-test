"""Terrain x Microclimate x Season Adaptive Lapse-Rate Prior (TP-Weather 0.7 Upgrade ①).

Implements a strongly regularized, smooth, location-invariant physical prior for the
effective elevation lapse rate:

    gamma(sign(dz_model_m), station_elev_m, D6 microclimate/terrain, sin/cos(doy), optional wx)
        in [0.0, 0.008] C/m

Enforces the canonical TP-Weather 0.7 sign contract (`PROJECT.md` §1):
    station_elev_m = COALESCE(elevation, d6_dem_30m_elevation_m)
    dz_model_m     = model_grid_elevation_m - station_elev_m  (>0 valley, <=0 ridge/peak)
    dz_clip        = clip(dz_model_m, -2000.0, 2000.0)
    phys_err       = -gamma * dz_clip
    adjusted       = forecast_value - phys_err = forecast_value + gamma * dz_clip

Architecture & Anti-Leakage Design:
- Two-stage smooth bounded (logistic link onto [0.0, 0.008] C/m) pseudo-Huber regression
  fitted via deterministic L-BFGS-B on pure CPU:
    Stage 1 (Always-available Terrain x Microclimate x Elevation x Season):
        Regime-conditioned on sign(dz_model_m). The valley branch (dz > 0) uses smooth
        depth-regime gates separating shallow high-plateau cold-air basins (collapsing
        toward ~0.0022 C/m in winter) from steep ventilated drainage gorges (staying near
        ~0.0050-0.0058 C/m). The ridge/peak branch (dz <= 0) is intentionally parsimonious
        (seasonal harmonics only, zero unconstrained linear elevation extrapolation) so
        winter high-altitude glacier ridges (>=4,500-5,600 m) receive safe moderate cooling.
    Stage 2 (Optional Weather-Regime Modulation with Exact NaN Fallback):
        Fitted on top of frozen Stage 1 using zero-centered standardized surface wind,
        cloud cover, and relative humidity, separated into cold-season vs warm-season
        terms. Missing or NaN weather variables evaluate to 0.0 deviation, guaranteeing
        exact fallback to the Stage-1 terrain-season prior on low-aux slots.
- Strictly forbids station_id, lat/lon, support, trust, timestamps, *_age, all D8 cols,
  and any holdout-9 or Research AWS observations during fitting.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from tp07.common.checksums import sha256_file, write_sha256sums
from tp07.common.constants import (
    ARTIFACTS_ROOT,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    DEFAULT_DATA_ROOT,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    GAMMA_MAX,
    GAMMA_MIN,
    GATE1_INIT_CYCLES,
    GATE1_LEADS,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    RESEARCH_AWS_30_IDS,
    TIBET_14_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
    TRAIN_VALID_MAX_UTC,
)
from tp07.common.runtime import enforce_pure_cpu, to_utc_ns
from tp07.eval.anti_leakage import (
    check_al01_holdout_and_aws_isolation,
    check_al03_cold_start_features,
    check_al04_global_age_and_timestamp_ban,
    run_al02_holdout_perturbation_canary,
)

DEFAULT_ARTIFACT_DIR: Path = ARTIFACTS_ROOT / "models" / "adaptive_lapse"
DEFAULT_MODEL_FILENAME: str = "adaptive_lapse_prior.json"
DEFAULT_DIAGNOSTICS_FILENAME: str = "adaptive_lapse_cv_diagnostics.json"
ARTIFACT_FORMAT_VERSION: str = "tp07_adaptive_lapse_v1"

# Strict allowlist of raw physical/cyclic input features (verified against AL-03 & AL-04)
LAPSE_TOPO_INPUT_FEATURES: tuple[str, ...] = (
    "dz_sign_valley",
    "sin_doy",
    "cos_doy",
    "sin_2doy",
    "cos_2doy",
    "station_elev_m",
    "d6_slope_1km_deg",
    "d6_relief_5km",
    "d6_valley_depth_5km_m",
    "d6_valley_depth_25km_m",
    "d6_tpi_5km",
    "d6_tpi_25km",
    "d6_svf",
    "d6_horizon_loss_dec_sol_min",
    "d6_cap_potential_5km",
    "d6_cap_sink_depth_m",
)
LAPSE_WX_INPUT_FEATURES: tuple[str, ...] = (
    "fc_wind_ms",
    "fc_cloud_pct",
    "fc_rh_pct",
)
LAPSE_ALLOWED_INPUT_FEATURES: tuple[str, ...] = (
    *LAPSE_TOPO_INPUT_FEATURES,
    *LAPSE_WX_INPUT_FEATURES,
)

_SCALE_KEYS: tuple[str, ...] = (
    "elev_norm",
    "slope",
    "relief",
    "vdepth5",
    "vdepth25",
    "tpi5",
    "tpi25",
    "svf_open",
    "hloss_dec",
    "cap5",
    "sink",
    "wind",
    "cloud",
    "rh",
)

_STAGE1_BASIS_NAMES: tuple[str, ...] = (
    # Seasonal baselines (valley vs ridge)
    "val_intercept",
    "rdg_intercept",
    "val_sin1",
    "val_cos1",
    "val_sin2",
    "val_cos2",
    "rdg_sin1",
    "rdg_cos1",
    # Year-round valley terrain/elevation (strongly regularized so summer stays stable)
    "val_elev",
    "val_relief",
    "val_vd5",
    "val_vd25",
    "val_slope_in_deep",
    "val_tpi5",
    "val_tpi25",
    "val_svf",
    "val_hloss",
    "val_cap5",
    "val_sink",
    # Cold-season valley cold-air pooling vs drainage ventilation interactions
    "val_wcold_elev",
    "val_wcold_relief",
    "val_wcold_vd5",
    "val_wcold_slope_in_deep",
    "val_wcold_slope_in_shallow",
    "val_wcold_shallow_hi_basin",
    "val_wcold_tpi5",
    "val_wcold_svf",
    "val_wcold_hloss",
    "val_wcold_cap5",
    "val_wcold_sink",
)

_STAGE2_BASIS_NAMES: tuple[str, ...] = (
    "val_wcold_wind",
    "val_wcold_cloud",
    "val_wcold_rh",
    "val_warm_wind",
    "val_warm_cloud",
    "val_warm_rh",
    "rdg_wcold_wind",
    "rdg_wcold_cloud",
    "rdg_wcold_rh",
)


@dataclass(frozen=True)
class AdaptiveLapseConfig:
    """Hyperparameters and physical bounds for `AdaptiveLapsePrior`."""

    gamma_min: float = GAMMA_MIN
    gamma_max: float = GAMMA_MAX
    gamma_anchor: float = FIXED_LAPSE_GAMMA
    dz_clip_m: float = DZ_CLIP_M
    huber_delta_c: float = 0.5
    reg_intercept_val: float = 0.005
    reg_intercept_rdg: float = 0.005
    reg_season_1: float = 0.015
    reg_season_2: float = 0.04
    reg_season_rdg: float = 0.015
    reg_topo_main: float = 0.06
    reg_topo_winter: float = 0.015
    reg_wx_cold: float = 0.03
    reg_wx_warm: float = 0.12
    reg_wx_ridge: float = 0.06
    winter_solstice_doy: float = 355.0
    winter_focus_power: float = 1.5
    z_clip: float = 3.5
    use_weather_aux: bool = True
    train_target_mode: Literal["ifs_gfs_plus_comp", "composite", "ifs_gfs_only"] = "ifs_gfs_plus_comp"
    max_iter: int = 400
    ftol: float = 1e-11

    def __post_init__(self) -> None:
        if not (0.0 <= self.gamma_min < self.gamma_anchor < self.gamma_max):
            raise ValueError(
                f"Expected 0 <= gamma_min ({self.gamma_min}) < gamma_anchor ({self.gamma_anchor}) "
                f"< gamma_max ({self.gamma_max})"
            )
        if self.dz_clip_m <= 0.0:
            raise ValueError(f"dz_clip_m must be > 0, got {self.dz_clip_m}")
        if self.huber_delta_c <= 0.0:
            raise ValueError(f"huber_delta_c must be > 0, got {self.huber_delta_c}")


def _atomic_write_json(payload: Mapping[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _assert_no_holdout_or_aws_rows(df: pd.DataFrame) -> None:
    """Strictly reject any holdout-9 or Research AWS rows in fitting data."""
    if df.empty:
        raise ValueError("Cannot fit AdaptiveLapsePrior on an empty DataFrame")

    if "station_id" in df.columns:
        s = df["station_id"].astype(str)
        h9 = sorted(set(s.unique()) & set(HOLDOUT_9_IDS))
        if h9:
            raise ValueError(f"Anti-leakage violation: holdout-9 stations in fit data: {h9}")
        wmo5 = s.str.extract(r"(\d{5})")[0]
        h9_wmo = sorted(set(wmo5.dropna()) & set(HOLDOUT_9_WMOS))
        if h9_wmo:
            raise ValueError(f"Anti-leakage violation: holdout-9 WMO codes in fit data: {h9_wmo}")
        aws = sorted(set(s[s.isin(RESEARCH_AWS_30_IDS) | s.str.startswith("RES_")].unique()))
        if aws:
            raise ValueError(f"Anti-leakage violation: Research AWS stations in fit data: {aws[:5]}")

    if "is_holdout_9" in df.columns and bool(df["is_holdout_9"].fillna(False).astype(bool).any()):
        raise ValueError("Anti-leakage violation: is_holdout_9=True rows in fit data")

    if "is_research_aws" in df.columns and bool(df["is_research_aws"].fillna(False).astype(bool).any()):
        raise ValueError("Anti-leakage violation: is_research_aws=True rows in fit data")

    if "split" in df.columns:
        bad_splits = sorted(set(df["split"].astype(str).unique()) & {"holdout_test", "research_aws"})
        if bad_splits:
            raise ValueError(f"Anti-leakage violation: forbidden split values in fit data: {bad_splits}")


def _resolve_station_elev(df: pd.DataFrame) -> np.ndarray:
    """Resolve canonical `station_elev_m = COALESCE(elevation, d6_dem_30m_elevation_m)`."""
    n = len(df)
    if "station_elev_m" in df.columns:
        out = pd.to_numeric(df["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(out)) and "d6_dem_30m_elevation_m" in df.columns:
            dem = pd.to_numeric(df["d6_dem_30m_elevation_m"], errors="coerce").to_numpy(dtype=np.float64)
            out = np.where(np.isfinite(out), out, dem)
        return out
    if "elevation" in df.columns:
        elev = pd.to_numeric(df["elevation"], errors="coerce").to_numpy(dtype=np.float64)
        if "d6_dem_30m_elevation_m" in df.columns:
            dem = pd.to_numeric(df["d6_dem_30m_elevation_m"], errors="coerce").to_numpy(dtype=np.float64)
            return np.where(np.isfinite(elev), elev, dem)
        return elev
    if "d6_dem_30m_elevation_m" in df.columns:
        return pd.to_numeric(df["d6_dem_30m_elevation_m"], errors="coerce").to_numpy(dtype=np.float64)
    return np.full(n, np.nan, dtype=np.float64)


def _resolve_doy(df: pd.DataFrame) -> np.ndarray:
    """Extract cyclic day-of-year (1..366) without using raw timestamps as features."""
    for col in ("forecast_valid_time", "valid", "valid_time_utc", "forecast_valid_time_utc"):
        if col in df.columns:
            ts = to_utc_ns(df[col])
            return ts.dt.day_of_year.to_numpy(dtype=np.float64)
    for col in ("day_of_year", "doy"):
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(182.5).to_numpy(dtype=np.float64)
    if "sin_doy" in df.columns and "cos_doy" in df.columns:
        s = pd.to_numeric(df["sin_doy"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        c = pd.to_numeric(df["cos_doy"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
        ang = np.mod(np.arctan2(s, c), 2.0 * np.pi)
        return 1.0 + ang * (365.25 / (2.0 * np.pi))
    return np.full(len(df), 182.5, dtype=np.float64)


def _resolve_1d_dz(
    df: pd.DataFrame,
    *,
    dz: np.ndarray | pd.Series | None = None,
    dz_col: str | None = None,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
    prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
) -> np.ndarray:
    """Resolve 1D `dz_model_m = model_grid_elevation_m - station_elev_m` from wide or long frames."""
    if dz is not None:
        arr = np.asarray(dz, dtype=np.float64)
        if arr.shape != (len(df),):
            raise ValueError(f"Expected 1D dz shape ({len(df)},), got {arr.shape}")
        return arr

    if dz_col is not None:
        if dz_col not in df.columns:
            raise KeyError(f"Requested dz_col={dz_col!r} not in DataFrame")
        return pd.to_numeric(df[dz_col], errors="coerce").to_numpy(dtype=np.float64)

    if "dz_model_m" in df.columns:
        return pd.to_numeric(df["dz_model_m"], errors="coerce").to_numpy(dtype=np.float64)

    if "mean_dz_wmean" in df.columns:
        return pd.to_numeric(df["mean_dz_wmean"], errors="coerce").to_numpy(dtype=np.float64)

    if "model_grid_elevation_m" in df.columns:
        me = pd.to_numeric(df["model_grid_elevation_m"], errors="coerce").to_numpy(dtype=np.float64)
        se = _resolve_station_elev(df)
        return me - se

    present_dz = [(i, c) for i, c in enumerate(model_order) if f"dz_{c}" in df.columns]
    if present_dz:
        pw = np.asarray(prior_weights, dtype=np.float64)
        num = np.zeros(len(df), dtype=np.float64)
        den = np.zeros(len(df), dtype=np.float64)
        for i, code in present_dz:
            d_arr = pd.to_numeric(df[f"dz_{code}"], errors="coerce").to_numpy(dtype=np.float64)
            fc_col = f"fc_{code}"
            if fc_col in df.columns:
                ok = np.isfinite(d_arr) & np.isfinite(
                    pd.to_numeric(df[fc_col], errors="coerce").to_numpy(dtype=np.float64)
                )
            else:
                ok = np.isfinite(d_arr)
            w_i = float(pw[i]) if i < len(pw) else 1.0
            num += np.where(ok, d_arr * w_i, 0.0)
            den += np.where(ok, w_i, 0.0)
        return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)

    raise KeyError(
        "Could not resolve elevation difference `dz_model_m`: provide `dz`, `dz_col`, "
        "`dz_model_m`, `mean_dz_wmean`, `model_grid_elevation_m`, or `dz_<MODEL>` columns."
    )


def _cell_equal_weights(df: pd.DataFrame) -> np.ndarray:
    """Compute TP06 cell-equal `(station, lead)` weights normalized to mean 1.0."""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    stn_c = "station_id" if "station_id" in df.columns else ("station" if "station" in df.columns else None)
    lead_c = (
        "forecast_lead_hours"
        if "forecast_lead_hours" in df.columns
        else ("lead" if "lead" in df.columns else None)
    )
    if stn_c is not None and lead_c is not None:
        cnt = df.groupby([stn_c, lead_c], sort=False)[stn_c].transform("size").to_numpy(dtype=np.float64)
        w = 1.0 / np.maximum(cnt, 1.0)
        return w / float(np.mean(w))
    if stn_c is not None:
        cnt = df.groupby(stn_c, sort=False)[stn_c].transform("size").to_numpy(dtype=np.float64)
        w = 1.0 / np.maximum(cnt, 1.0)
        return w / float(np.mean(w))
    return np.ones(n, dtype=np.float64)


def _has_wide_model_cols(df: pd.DataFrame, model_order: Sequence[str] = TP06_MODEL_ORDER) -> bool:
    return any((f"fc_{m}" in df.columns) for m in model_order)


def _extract_wide_matrices(
    df: pd.DataFrame,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
    prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
    dz_clip_m: float = DZ_CLIP_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(fc_mat, dz_clip_mat, avail_mat, w_norm_mat)` from a wide slot DataFrame."""
    n = len(df)
    m_len = len(model_order)
    fc_mat = np.full((n, m_len), np.nan, dtype=np.float64)
    dz_mat = np.zeros((n, m_len), dtype=np.float64)
    for j, code in enumerate(model_order):
        fc_c = f"fc_{code}"
        dz_c = f"dz_{code}"
        if fc_c in df.columns:
            fc_mat[:, j] = pd.to_numeric(df[fc_c], errors="coerce").to_numpy(dtype=np.float64)
        if dz_c in df.columns:
            d_raw = pd.to_numeric(df[dz_c], errors="coerce").to_numpy(dtype=np.float64)
            dz_mat[:, j] = np.clip(np.nan_to_num(d_raw, nan=0.0), -dz_clip_m, dz_clip_m)

    avail = np.isfinite(fc_mat)
    pw = np.asarray(prior_weights, dtype=np.float64)
    if pw.shape != (m_len,):
        raise ValueError(f"prior_weights shape {pw.shape} != ({m_len},)")
    w = avail * pw[None, :]
    w_sum = w.sum(axis=1, keepdims=True)
    w_norm = np.where(w_sum > 0.0, w / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)
    return fc_mat, dz_mat, avail, w_norm


def apply_static_lapse_prior(
    df: pd.DataFrame,
    *,
    gamma: float = FIXED_LAPSE_GAMMA,
    forecast_col: str | None = None,
    dz_col: str | None = None,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
    prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
    dz_clip_m: float = DZ_CLIP_M,
) -> pd.DataFrame:
    """Apply canonical constant lapse-rate prior `adjusted = fc + gamma * clip(dz, -2000, 2000)`."""
    g_val = float(np.clip(gamma, GAMMA_MIN, GAMMA_MAX))
    use_long = (forecast_col is not None) or (
        ("forecast_value" in df.columns) and (not _has_wide_model_cols(df, model_order))
    )
    if use_long:
        fc_c = forecast_col if forecast_col is not None else "forecast_value"
        fc = pd.to_numeric(df[fc_c], errors="coerce").to_numpy(dtype=np.float64)
        dz = _resolve_1d_dz(df, dz_col=dz_col, model_order=model_order, prior_weights=prior_weights)
        dz_c = np.clip(np.nan_to_num(dz, nan=0.0), -dz_clip_m, dz_clip_m)
        g_arr = np.full(len(df), g_val, dtype=np.float64)
        phys_err = -g_arr * dz_c
        adj = fc - phys_err
        return pd.DataFrame(
            {
                "gamma": g_arr,
                "dz_clipped_m": dz_c,
                "phys_err": phys_err,
                "y_prior_adapt": adj,
                "adjusted": adj,
            },
            index=df.index,
        )

    fc_mat, dz_mat, avail, w_norm = _extract_wide_matrices(
        df, model_order=model_order, prior_weights=prior_weights, dz_clip_m=dz_clip_m
    )
    phys_mat = -g_val * dz_mat
    adj_mat = fc_mat - phys_mat
    has_any = avail.any(axis=1)
    y_blend = np.where(has_any, np.nansum(adj_mat * w_norm, axis=1), np.nan)
    phys_blend = np.where(has_any, np.sum(phys_mat * w_norm, axis=1), np.nan)
    dz_blend = np.where(has_any, np.sum(dz_mat * w_norm, axis=1), np.nan)
    out: dict[str, np.ndarray] = {
        "gamma": np.full(len(df), g_val, dtype=np.float64),
        "dz_clipped_m": dz_blend,
        "phys_err": phys_blend,
        "y_prior_adapt": y_blend,
        "adjusted": y_blend,
    }
    for j, code in enumerate(model_order):
        out[f"gamma_{code}"] = np.full(len(df), g_val, dtype=np.float64)
        out[f"phys_err_{code}"] = phys_mat[:, j]
        out[f"adj_{code}"] = adj_mat[:, j]
    return pd.DataFrame(out, index=df.index)


class SimpleWinterLapsePrior:
    """Two-scalar DJF vs non-DJF comparator baseline fitted strictly on train_fit."""

    def __init__(self, *, dz_clip_m: float = DZ_CLIP_M, huber_delta_c: float = 0.5) -> None:
        self.dz_clip_m = float(dz_clip_m)
        self.huber_delta_c = float(huber_delta_c)
        self.gamma_winter_: float = FIXED_LAPSE_GAMMA
        self.gamma_non_winter_: float = FIXED_LAPSE_GAMMA
        self.is_fitted_: bool = False

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        obs_col: str = "observation_value",
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
    ) -> SimpleWinterLapsePrior:
        _assert_no_holdout_or_aws_rows(df_train)
        obs = pd.to_numeric(df_train[obs_col], errors="coerce").to_numpy(dtype=np.float64)
        if _has_wide_model_cols(df_train, model_order):
            fc_mat, dz_mat, avail, w_norm = _extract_wide_matrices(
                df_train, model_order=model_order, prior_weights=prior_weights, dz_clip_m=self.dz_clip_m
            )
            has_any = avail.any(axis=1)
            raw = np.where(has_any, np.nansum(fc_mat * w_norm, axis=1), np.nan)
            dz = np.where(has_any, np.sum(dz_mat * w_norm, axis=1), 0.0)
        else:
            raw = pd.to_numeric(df_train["forecast_value"], errors="coerce").to_numpy(dtype=np.float64)
            dz = np.clip(
                np.nan_to_num(_resolve_1d_dz(df_train), nan=0.0), -self.dz_clip_m, self.dz_clip_m
            )

        cw = _cell_equal_weights(df_train)
        ts = to_utc_ns(df_train["forecast_valid_time"])
        is_win = ts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
        ok = np.isfinite(obs) & np.isfinite(raw)

        def _fit_scalar(mask: np.ndarray) -> float:
            m = ok & mask
            if not np.any(m):
                return FIXED_LAPSE_GAMMA
            dz_km = dz[m] / 1000.0
            dt = obs[m] - raw[m]
            w = cw[m]
            ws = float(np.sum(w))
            hd = self.huber_delta_c

            def _obj(g_arr: np.ndarray) -> tuple[float, np.ndarray]:
                g_km = float(g_arr[0])
                r = g_km * dz_km - dt
                q = np.sqrt(1.0 + (r / hd) ** 2)
                loss = float(np.sum(w * hd * (q - 1.0)) / ws)
                grad = float(np.sum(w * (r / (hd * q)) * dz_km) / ws)
                return loss, np.array([grad], dtype=np.float64)

            res = minimize(
                _obj,
                np.array([FIXED_LAPSE_GAMMA * 1000.0], dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(GAMMA_MIN * 1000.0, GAMMA_MAX * 1000.0)],
            )
            return float(np.clip(res.x[0] / 1000.0, GAMMA_MIN, GAMMA_MAX))

        self.gamma_winter_ = _fit_scalar(is_win)
        self.gamma_non_winter_ = _fit_scalar(~is_win)
        self.is_fitted_ = True
        return self

    def predict_gamma(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("SimpleWinterLapsePrior must be fitted before predict_gamma()")
        ts = to_utc_ns(df["forecast_valid_time"])
        is_win = ts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
        return np.where(is_win, self.gamma_winter_, self.gamma_non_winter_).astype(np.float64)

    def apply_prior(
        self,
        df: pd.DataFrame,
        *,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
    ) -> pd.DataFrame:
        g = self.predict_gamma(df)
        if _has_wide_model_cols(df, model_order):
            fc_mat, dz_mat, avail, w_norm = _extract_wide_matrices(
                df, model_order=model_order, prior_weights=prior_weights, dz_clip_m=self.dz_clip_m
            )
            phys_mat = -g[:, None] * dz_mat
            adj_mat = fc_mat - phys_mat
            has_any = avail.any(axis=1)
            y_blend = np.where(has_any, np.nansum(adj_mat * w_norm, axis=1), np.nan)
            phys_blend = np.where(has_any, np.sum(phys_mat * w_norm, axis=1), np.nan)
            dz_blend = np.where(has_any, np.sum(dz_mat * w_norm, axis=1), np.nan)
            return pd.DataFrame(
                {
                    "gamma": g,
                    "dz_clipped_m": dz_blend,
                    "phys_err": phys_blend,
                    "y_prior_adapt": y_blend,
                    "adjusted": y_blend,
                },
                index=df.index,
            )
        fc = pd.to_numeric(df["forecast_value"], errors="coerce").to_numpy(dtype=np.float64)
        dz_c = np.clip(np.nan_to_num(_resolve_1d_dz(df), nan=0.0), -self.dz_clip_m, self.dz_clip_m)
        phys_err = -g * dz_c
        adj = fc - phys_err
        return pd.DataFrame(
            {
                "gamma": g,
                "dz_clipped_m": dz_c,
                "phys_err": phys_err,
                "y_prior_adapt": adj,
                "adjusted": adj,
            },
            index=df.index,
        )


class AdaptiveLapsePrior:
    """Terrain x Microclimate x Season Adaptive Lapse-Rate Prior (`gamma in [0, 0.008]` C/m).

    Clean, stable public API:
      - `fit(df_train, ...)`
      - `predict_gamma(df, dz=None, ...)`
      - `predict_gamma_matrix(df, model_order=TP06_MODEL_ORDER, ...)`
      - `apply_prior(df, ...)`
      - `apply_prior_arrays(df, raw, dz, ...)`
      - `save(path)` / `AdaptiveLapsePrior.load(path)`
      - `feature_name()` (anti-leakage audit compatible)
    """

    def __init__(self, config: AdaptiveLapseConfig | None = None, **kwargs: Any) -> None:
        if config is not None and kwargs:
            raise ValueError("Pass either `config` or keyword arguments, not both")
        self.config: AdaptiveLapseConfig = config if config is not None else AdaptiveLapseConfig(**kwargs)
        self.feature_names_: list[str] = list(
            LAPSE_ALLOWED_INPUT_FEATURES if self.config.use_weather_aux else LAPSE_TOPO_INPUT_FEATURES
        )
        self.scale_stats_: dict[str, tuple[float, float]] = {}
        self.beta_stage1_: np.ndarray = np.zeros(len(_STAGE1_BASIS_NAMES), dtype=np.float64)
        self.beta_stage2_: np.ndarray = np.zeros(len(_STAGE2_BASIS_NAMES), dtype=np.float64)
        self.fit_metadata_: dict[str, Any] = {}
        self.artifact_sha256_: str | None = None
        self.is_fitted_: bool = False

    def feature_name(self) -> list[str]:
        """Return strictly allowed physical feature names (compatible with `check_al03`/`check_al04`)."""
        return list(self.feature_names_)

    def _anchor_logit(self) -> float:
        cfg = self.config
        p = (cfg.gamma_anchor - cfg.gamma_min) / (cfg.gamma_max - cfg.gamma_min)
        p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
        return math.log(p / (1.0 - p))

    def _eta_to_gamma_km(self, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Smooth logistic link mapping unconstrained `eta` to `[gamma_min, gamma_max]` in C/km."""
        cfg = self.config
        span_km = (cfg.gamma_max - cfg.gamma_min) * 1000.0
        lo_km = cfg.gamma_min * 1000.0
        sig = 1.0 / (1.0 + np.exp(-np.clip(eta, -20.0, 20.0)))
        g_km = lo_km + span_km * sig
        dg_deta = span_km * sig * (1.0 - sig)
        return g_km, dg_deta

    def _extract_raw_signals(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Extract strictly physical, bounded, location-invariant input transforms."""
        n = len(df)
        doy = _resolve_doy(df)
        ang = 2.0 * np.pi * (doy - 1.0) / 365.25
        sin1 = np.sin(ang)
        cos1 = np.cos(ang)
        sin2 = np.sin(2.0 * ang)
        cos2 = np.cos(2.0 * ang)
        win_sol = 0.5 * (
            1.0 + np.cos(2.0 * np.pi * (doy - self.config.winter_solstice_doy) / 365.25)
        )
        wcold = np.power(np.clip(win_sol, 0.0, 1.0), self.config.winter_focus_power)

        def _col(name: str) -> np.ndarray:
            if name not in df.columns:
                return np.full(n, np.nan, dtype=np.float64)
            return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)

        elev = _resolve_station_elev(df)
        # Smoothly saturated elevation features prevent unbounded extrapolation at >=5,000 m
        elev_norm = np.where(np.isfinite(elev), np.clip((elev - 2500.0) / 1500.0, -1.5, 1.5), np.nan)
        elev_plateau = np.where(np.isfinite(elev), np.clip((elev - 2200.0) / 2000.0, 0.0, 1.2), 0.0)

        slope_raw = _col("d6_slope_1km_deg")
        relief_raw = _col("d6_relief_5km")
        vd5_raw = _col("d6_valley_depth_5km_m")
        vd25_raw = _col("d6_valley_depth_25km_m")
        tpi5_raw = _col("d6_tpi_5km")
        tpi25_raw = _col("d6_tpi_25km")
        svf_raw = _col("d6_svf")
        hloss_raw = _col("d6_horizon_loss_dec_sol_min")
        cap5_raw = _col("d6_cap_potential_5km")
        sink_raw = _col("d6_cap_sink_depth_m")

        slope = np.where(np.isfinite(slope_raw), np.log1p(np.clip(slope_raw, 0.0, 60.0)), np.nan)
        relief = np.where(np.isfinite(relief_raw), np.log1p(np.clip(relief_raw, 0.0, 4000.0)), np.nan)
        vdepth5 = np.where(np.isfinite(vd5_raw), np.log1p(np.clip(vd5_raw, 0.0, 3500.0)), np.nan)
        vdepth25 = np.where(np.isfinite(vd25_raw), np.log1p(np.clip(vd25_raw, 0.0, 5000.0)), np.nan)
        tpi5 = np.where(np.isfinite(tpi5_raw), np.clip(tpi5_raw / 300.0, -3.0, 3.0), np.nan)
        tpi25 = np.where(np.isfinite(tpi25_raw), np.clip(tpi25_raw / 800.0, -3.0, 3.0), np.nan)
        svf_open = np.where(np.isfinite(svf_raw), np.clip((svf_raw - 0.90) / 0.10, -2.0, 1.0), np.nan)
        hloss_dec = np.where(np.isfinite(hloss_raw), np.log1p(np.clip(hloss_raw, 0.0, 600.0)), np.nan)
        cap5 = np.where(np.isfinite(cap5_raw), np.log1p(np.clip(cap5_raw, 0.0, 0.1) * 1e4), np.nan)
        sink = np.where(np.isfinite(sink_raw), np.log1p(np.clip(sink_raw, 0.0, 50.0)), np.nan)

        wind_raw = _col("fc_wind_ms")
        cloud_raw = _col("fc_cloud_pct")
        rh_raw = _col("fc_rh_pct")
        wind = np.where(np.isfinite(wind_raw), np.log1p(np.clip(wind_raw, 0.0, 30.0)), np.nan)
        cloud = np.where(np.isfinite(cloud_raw), np.clip(cloud_raw / 100.0, 0.0, 1.0), np.nan)
        rh = np.where(np.isfinite(rh_raw), np.clip(rh_raw / 100.0, 0.0, 1.0), np.nan)

        return {
            "sin1": sin1,
            "cos1": cos1,
            "sin2": sin2,
            "cos2": cos2,
            "win_sol": win_sol,
            "wcold": wcold,
            "elev_norm": elev_norm,
            "elev_plateau": elev_plateau,
            "slope": slope,
            "relief": relief,
            "vdepth5": vdepth5,
            "vdepth25": vdepth25,
            "tpi5": tpi5,
            "tpi25": tpi25,
            "svf_open": svf_open,
            "hloss_dec": hloss_dec,
            "cap5": cap5,
            "sink": sink,
            "wind": wind,
            "cloud": cloud,
            "rh": rh,
        }

    def _fit_scale_stats(self, signals: Mapping[str, np.ndarray]) -> dict[str, tuple[float, float]]:
        stats: dict[str, tuple[float, float]] = {}
        for k in _SCALE_KEYS:
            arr = signals[k]
            fin = np.isfinite(arr)
            if np.any(fin):
                med = float(np.median(arr[fin]))
                sd = float(np.std(arr[fin]))
                if not np.isfinite(sd) or sd < 1e-6:
                    sd = 1.0
            else:
                med, sd = 0.0, 1.0
            stats[k] = (med, sd)
        return stats

    def _build_design_matrices(
        self,
        signals: Mapping[str, np.ndarray],
        is_valley: np.ndarray,
        stats: Mapping[str, tuple[float, float]],
        *,
        use_weather_aux: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct Stage-1 (topo x season) and Stage-2 (zero-centered optional wx) matrices."""
        val = np.asarray(is_valley, dtype=np.float64)
        rdg = 1.0 - val
        sin1 = signals["sin1"]
        cos1 = signals["cos1"]
        sin2 = signals["sin2"]
        cos2 = signals["cos2"]
        wcold = signals["wcold"]
        warm = 1.0 - wcold
        elev_p = signals["elev_plateau"]
        zlim = float(self.config.z_clip)

        def _z(key: str) -> np.ndarray:
            med, sd = stats[key]
            arr = signals[key]
            fin = np.isfinite(arr)
            return np.where(fin, np.clip((arr - med) / sd, -zlim, zlim), 0.0)

        z_elev = _z("elev_norm")
        z_slope = _z("slope")
        z_relief = _z("relief")
        z_vd5 = _z("vdepth5")
        z_vd25 = _z("vdepth25")
        z_tpi5 = _z("tpi5")
        z_tpi25 = _z("tpi25")
        z_svf = _z("svf_open")
        z_hloss = _z("hloss_dec")
        z_cap5 = _z("cap5")
        z_sink = _z("sink")

        # Smooth depth-regime gate separating shallow plateau basins vs deep incised valleys
        depth_score = 0.5 * (z_relief + z_vd5)
        deep_gate = 1.0 / (1.0 + np.exp(-np.clip(2.0 * depth_score, -20.0, 20.0)))
        shallow_gate = 1.0 - deep_gate
        shallow_hi_basin = shallow_gate * elev_p * (0.5 + 0.5 * np.tanh(z_svf))
        slope_in_deep = deep_gate * z_slope
        slope_in_shallow = shallow_gate * z_slope

        x1 = np.column_stack(
            [
                val,
                rdg,
                val * sin1,
                val * cos1,
                val * sin2,
                val * cos2,
                rdg * sin1,
                rdg * cos1,
                val * z_elev,
                val * z_relief,
                val * z_vd5,
                val * z_vd25,
                val * slope_in_deep,
                val * z_tpi5,
                val * z_tpi25,
                val * z_svf,
                val * z_hloss,
                val * z_cap5,
                val * z_sink,
                val * wcold * z_elev,
                val * wcold * z_relief,
                val * wcold * z_vd5,
                val * wcold * slope_in_deep,
                val * wcold * slope_in_shallow,
                val * wcold * shallow_hi_basin,
                val * wcold * z_tpi5,
                val * wcold * z_svf,
                val * wcold * z_hloss,
                val * wcold * z_cap5,
                val * wcold * z_sink,
            ]
        )

        if use_weather_aux and self.config.use_weather_aux:
            z_wind = _z("wind")
            z_cloud = _z("cloud")
            z_rh = _z("rh")
            x2 = np.column_stack(
                [
                    val * wcold * z_wind,
                    val * wcold * z_cloud,
                    val * wcold * z_rh,
                    val * warm * z_wind,
                    val * warm * z_cloud,
                    val * warm * z_rh,
                    rdg * wcold * z_wind,
                    rdg * wcold * z_cloud,
                    rdg * wcold * z_rh,
                ]
            )
        else:
            x2 = np.zeros((len(val), len(_STAGE2_BASIS_NAMES)), dtype=np.float64)

        return x1, x2

    def _stage1_reg_vector(self) -> np.ndarray:
        cfg = self.config
        seas = np.array(
            [
                cfg.reg_intercept_val,
                cfg.reg_intercept_rdg,
                cfg.reg_season_1,
                cfg.reg_season_1,
                cfg.reg_season_2,
                cfg.reg_season_2,
                cfg.reg_season_rdg,
                cfg.reg_season_rdg,
            ],
            dtype=np.float64,
        )
        main = np.full(11, cfg.reg_topo_main, dtype=np.float64)
        win = np.full(11, cfg.reg_topo_winter, dtype=np.float64)
        vec = np.concatenate([seas, main, win])
        assert vec.shape == (len(_STAGE1_BASIS_NAMES),)
        return vec

    def _stage2_reg_vector(self) -> np.ndarray:
        cfg = self.config
        vec = np.array(
            [
                cfg.reg_wx_cold,
                cfg.reg_wx_cold,
                cfg.reg_wx_cold,
                cfg.reg_wx_warm,
                cfg.reg_wx_warm,
                cfg.reg_wx_warm,
                cfg.reg_wx_ridge,
                cfg.reg_wx_ridge,
                cfg.reg_wx_ridge,
            ],
            dtype=np.float64,
        )
        assert vec.shape == (len(_STAGE2_BASIS_NAMES),)
        return vec

    def _solve_stage(
        self,
        x_mat: np.ndarray,
        base_eta: np.ndarray,
        dz_km: np.ndarray,
        delta_t: np.ndarray,
        weights: np.ndarray,
        reg_vec: np.ndarray,
    ) -> np.ndarray:
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0 or x_mat.shape[0] == 0:
            return np.zeros(x_mat.shape[1], dtype=np.float64)
        hd = float(self.config.huber_delta_c)
        w_norm = weights / w_sum

        def _obj_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = base_eta + x_mat @ beta
            g_km, dg_deta = self._eta_to_gamma_km(eta)
            r = g_km * dz_km - delta_t
            q = np.sqrt(1.0 + (r / hd) ** 2)
            loss = float(np.sum(w_norm * hd * (q - 1.0)) + 0.5 * np.sum(reg_vec * (beta ** 2)))
            dloss_deta = w_norm * (r / (hd * q)) * dz_km * dg_deta
            grad = x_mat.T @ dloss_deta + reg_vec * beta
            return loss, grad

        res = minimize(
            _obj_and_grad,
            np.zeros(x_mat.shape[1], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(self.config.max_iter), "ftol": float(self.config.ftol)},
        )
        return np.asarray(res.x, dtype=np.float64)

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        obs_col: str = "observation_value",
        forecast_col: str | None = None,
        dz_col: str | None = None,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
        check_leakage: bool = True,
    ) -> AdaptiveLapsePrior:
        """Fit two-stage regularized AdaptiveLapsePrior strictly on non-holdout training rows."""
        t0 = time.monotonic()
        enforce_pure_cpu(max_threads=2)

        if check_leakage:
            _assert_no_holdout_or_aws_rows(df_train)
            check_al03_cold_start_features(self.feature_names_).raise_if_failed()
            check_al04_global_age_and_timestamp_ban(self.feature_names_).raise_if_failed()

        obs_c = obs_col if obs_col in df_train.columns else ("obs" if "obs" in df_train.columns else obs_col)
        if obs_c not in df_train.columns:
            raise KeyError(f"Observation column {obs_col!r} not found in df_train")

        obs = pd.to_numeric(df_train[obs_c], errors="coerce").to_numpy(dtype=np.float64)
        cw = _cell_equal_weights(df_train)
        base_signals = self._extract_raw_signals(df_train)
        self.scale_stats_ = self._fit_scale_stats(base_signals)

        use_long = (forecast_col is not None) or (
            ("forecast_value" in df_train.columns) and (not _has_wide_model_cols(df_train, model_order))
        )

        if use_long:
            fc_c = forecast_col if forecast_col is not None else "forecast_value"
            fc = pd.to_numeric(df_train[fc_c], errors="coerce").to_numpy(dtype=np.float64)
            dz = np.clip(
                np.nan_to_num(
                    _resolve_1d_dz(df_train, dz_col=dz_col, model_order=model_order, prior_weights=prior_weights),
                    nan=0.0,
                ),
                -self.config.dz_clip_m,
                self.config.dz_clip_m,
            )
            ok = np.isfinite(obs) & np.isfinite(fc)
            fit_signals = {k: v[ok] for k, v in base_signals.items()}
            dz_1d = dz[ok]
            dt_1d = obs[ok] - fc[ok]
            w_1d = cw[ok]
            resolved_mode = "long"
        else:
            fc_mat, dz_mat, avail, w_norm = _extract_wide_matrices(
                df_train,
                model_order=model_order,
                prior_weights=prior_weights,
                dz_clip_m=self.config.dz_clip_m,
            )
            has_any = avail.any(axis=1)
            raw_blend = np.where(has_any, np.nansum(fc_mat * w_norm, axis=1), np.nan)
            dz_blend = np.where(has_any, np.sum(dz_mat * w_norm, axis=1), 0.0)

            has_ifs = ("IFS" in model_order) and bool(np.any(avail[:, list(model_order).index("IFS")]))
            has_gfs = ("GFS" in model_order) and bool(np.any(avail[:, list(model_order).index("GFS")]))
            mode = self.config.train_target_mode

            parts_idx: list[np.ndarray] = []
            parts_dz: list[np.ndarray] = []
            parts_dt: list[np.ndarray] = []
            parts_w: list[np.ndarray] = []

            if mode == "ifs_gfs_plus_comp" and has_ifs and has_gfs:
                mi = list(model_order).index("IFS")
                mg = list(model_order).index("GFS")
                ok_c = np.isfinite(obs) & np.isfinite(raw_blend)
                ok_i = np.isfinite(obs) & avail[:, mi]
                ok_g = np.isfinite(obs) & avail[:, mg]
                for ok_m, d_m, f_m, alpha_m in (
                    (ok_c, dz_blend, raw_blend, 0.50),
                    (ok_i, dz_mat[:, mi], fc_mat[:, mi], 0.25),
                    (ok_g, dz_mat[:, mg], fc_mat[:, mg], 0.25),
                ):
                    idx = np.flatnonzero(ok_m)
                    parts_idx.append(idx)
                    parts_dz.append(d_m[idx])
                    parts_dt.append(obs[idx] - f_m[idx])
                    parts_w.append(alpha_m * cw[idx])
                resolved_mode = "ifs_gfs_plus_comp"
            elif mode == "ifs_gfs_only" and has_ifs and has_gfs:
                mi = list(model_order).index("IFS")
                mg = list(model_order).index("GFS")
                ok_i = np.isfinite(obs) & avail[:, mi]
                ok_g = np.isfinite(obs) & avail[:, mg]
                for ok_m, d_m, f_m, alpha_m in (
                    (ok_i, dz_mat[:, mi], fc_mat[:, mi], 0.65),
                    (ok_g, dz_mat[:, mg], fc_mat[:, mg], 0.35),
                ):
                    idx = np.flatnonzero(ok_m)
                    parts_idx.append(idx)
                    parts_dz.append(d_m[idx])
                    parts_dt.append(obs[idx] - f_m[idx])
                    parts_w.append(alpha_m * cw[idx])
                resolved_mode = "ifs_gfs_only"
            else:
                ok_c = np.isfinite(obs) & np.isfinite(raw_blend)
                idx = np.flatnonzero(ok_c)
                parts_idx.append(idx)
                parts_dz.append(dz_blend[idx])
                parts_dt.append(obs[idx] - raw_blend[idx])
                parts_w.append(cw[idx])
                resolved_mode = "composite"

            all_idx = np.concatenate(parts_idx)
            fit_signals = {k: v[all_idx] for k, v in base_signals.items()}
            dz_1d = np.concatenate(parts_dz)
            dt_1d = np.concatenate(parts_dt)
            w_1d = np.concatenate(parts_w)

        if len(dz_1d) == 0:
            raise ValueError("No finite (observation, forecast) pairs found in df_train")

        is_valley = (dz_1d > 0.0).astype(np.float64)
        x1, x2 = self._build_design_matrices(
            fit_signals, is_valley, self.scale_stats_, use_weather_aux=self.config.use_weather_aux
        )

        dz_km = dz_1d / 1000.0
        anchor_eta = np.full(len(dz_km), self._anchor_logit(), dtype=np.float64)
        self.beta_stage1_ = self._solve_stage(
            x1, anchor_eta, dz_km, dt_1d, w_1d, self._stage1_reg_vector()
        )
        eta1 = anchor_eta + x1 @ self.beta_stage1_
        if self.config.use_weather_aux:
            self.beta_stage2_ = self._solve_stage(
                x2, eta1, dz_km, dt_1d, w_1d, self._stage2_reg_vector()
            )
        else:
            self.beta_stage2_ = np.zeros(len(_STAGE2_BASIS_NAMES), dtype=np.float64)

        self.is_fitted_ = True
        self.fit_metadata_ = {
            "n_input_rows": int(len(df_train)),
            "n_fit_examples": int(len(dz_1d)),
            "n_stations": int(df_train["station_id"].astype(str).nunique())
            if "station_id" in df_train.columns
            else None,
            "resolved_train_mode": resolved_mode,
            "train_valid_min_utc": str(to_utc_ns(df_train["forecast_valid_time"]).min())
            if "forecast_valid_time" in df_train.columns
            else None,
            "train_valid_max_utc": str(to_utc_ns(df_train["forecast_valid_time"]).max())
            if "forecast_valid_time" in df_train.columns
            else None,
            "fit_seconds": round(time.monotonic() - t0, 4),
            "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        return self

    def _predict_valley_and_ridge_gamma(
        self,
        df: pd.DataFrame,
        *,
        use_weather_aux: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("AdaptiveLapsePrior must be fitted or loaded before prediction")
        n = len(df)
        if n == 0:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty

        signals = self._extract_raw_signals(df)
        anchor = self._anchor_logit()
        use_wx = bool(use_weather_aux and self.config.use_weather_aux)

        x1_v, x2_v = self._build_design_matrices(
            signals, np.ones(n, dtype=np.float64), self.scale_stats_, use_weather_aux=use_wx
        )
        x1_r, x2_r = self._build_design_matrices(
            signals, np.zeros(n, dtype=np.float64), self.scale_stats_, use_weather_aux=use_wx
        )

        eta_v = anchor + x1_v @ self.beta_stage1_ + (x2_v @ self.beta_stage2_ if use_wx else 0.0)
        eta_r = anchor + x1_r @ self.beta_stage1_ + (x2_r @ self.beta_stage2_ if use_wx else 0.0)

        gv_km, _ = self._eta_to_gamma_km(eta_v)
        gr_km, _ = self._eta_to_gamma_km(eta_r)
        gv = np.clip(gv_km / 1000.0, self.config.gamma_min, self.config.gamma_max)
        gr = np.clip(gr_km / 1000.0, self.config.gamma_min, self.config.gamma_max)
        return gv, gr

    def predict_gamma(
        self,
        df: pd.DataFrame,
        *,
        dz: np.ndarray | pd.Series | None = None,
        dz_col: str | None = None,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
        use_weather_aux: bool = True,
    ) -> np.ndarray:
        """Predict effective lapse rate `gamma` strictly in `[0.0, 0.008]` C/m.

        Supports both 1D (`dz` shape `(N,)` or resolved from `df`) and 2D (`dz` shape `(N, M)`).
        """
        gv, gr = self._predict_valley_and_ridge_gamma(df, use_weather_aux=use_weather_aux)
        if dz is not None:
            dz_arr = np.asarray(dz, dtype=np.float64)
            if dz_arr.ndim == 2:
                if dz_arr.shape[0] != len(df):
                    raise ValueError(f"2D dz rows {dz_arr.shape[0]} != len(df) {len(df)}")
                is_val = np.nan_to_num(dz_arr, nan=0.0) > 0.0
                return np.where(is_val, gv[:, None], gr[:, None]).astype(np.float64)
            if dz_arr.shape != (len(df),):
                raise ValueError(f"1D dz shape {dz_arr.shape} != ({len(df)},)")
            is_val = np.nan_to_num(dz_arr, nan=0.0) > 0.0
            return np.where(is_val, gv, gr).astype(np.float64)

        dz_1d = _resolve_1d_dz(df, dz_col=dz_col, model_order=model_order, prior_weights=prior_weights)
        is_val = np.nan_to_num(dz_1d, nan=0.0) > 0.0
        return np.where(is_val, gv, gr).astype(np.float64)

    def predict_gamma_matrix(
        self,
        df: pd.DataFrame,
        *,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        use_weather_aux: bool = True,
    ) -> np.ndarray:
        """Predict per-model `(N, len(model_order))` effective lapse rate matrix for wide frames."""
        _, dz_mat, _, _ = _extract_wide_matrices(
            df, model_order=model_order, prior_weights=np.ones(len(model_order)), dz_clip_m=self.config.dz_clip_m
        )
        return self.predict_gamma(df, dz=dz_mat, use_weather_aux=use_weather_aux)

    def apply_prior_arrays(
        self,
        df: pd.DataFrame,
        raw: np.ndarray,
        dz: np.ndarray,
        *,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
        use_weather_aux: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast NumPy helper applying `AdaptiveLapsePrior` to `(N, M)` `raw` and `dz` matrices.

        Returns `(y_prior_adapt, adjusted_mat, gamma_mat)` with shapes `((N,), (N, M), (N, M))`.
        """
        raw_arr = np.asarray(raw, dtype=np.float64)
        dz_arr = np.clip(
            np.nan_to_num(np.asarray(dz, dtype=np.float64), nan=0.0),
            -self.config.dz_clip_m,
            self.config.dz_clip_m,
        )
        if raw_arr.ndim != 2 or dz_arr.shape != raw_arr.shape:
            raise ValueError(f"Expected matching 2D arrays, got raw={raw_arr.shape}, dz={dz_arr.shape}")
        pw = np.asarray(prior_weights, dtype=np.float64)
        if pw.shape != (raw_arr.shape[1],):
            raise ValueError(f"prior_weights shape {pw.shape} != ({raw_arr.shape[1]},)")

        gamma_mat = self.predict_gamma(df, dz=dz_arr, use_weather_aux=use_weather_aux)
        phys_err = -gamma_mat * dz_arr
        adjusted_mat = raw_arr - phys_err

        avail = np.isfinite(raw_arr)
        w = avail * pw[None, :]
        w_sum = w.sum(axis=1, keepdims=True)
        has_any = w_sum[:, 0] > 0.0
        w_norm = np.where(w_sum > 0.0, w / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)
        y_prior = np.where(has_any, np.nansum(adjusted_mat * w_norm, axis=1), np.nan)
        return y_prior, adjusted_mat, gamma_mat

    def apply_prior(
        self,
        df: pd.DataFrame,
        *,
        forecast_col: str | None = None,
        dz_col: str | None = None,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
        use_weather_aux: bool = True,
    ) -> pd.DataFrame:
        """Apply canonical adaptive lapse prior to wide or long DataFrame.

        Enforces:
            phys_err      = -gamma * clip(dz_model_m, -2000, 2000)
            y_prior_adapt = forecast_value - phys_err = forecast_value + gamma * clip(dz_model_m, -2000, 2000)

        Returns a DataFrame indexed identically to `df` containing `gamma`, `dz_clipped_m`,
        `phys_err`, `y_prior_adapt`, `adjusted` (plus per-model `gamma_<M>`, `phys_err_<M>`,
        `adj_<M>` for wide DataFrames).
        """
        use_long = (forecast_col is not None) or (
            ("forecast_value" in df.columns) and (not _has_wide_model_cols(df, model_order))
        )
        if use_long:
            fc_c = forecast_col if forecast_col is not None else "forecast_value"
            if fc_c not in df.columns:
                raise KeyError(f"Forecast column {fc_c!r} not found in DataFrame")
            fc = pd.to_numeric(df[fc_c], errors="coerce").to_numpy(dtype=np.float64)
            dz = _resolve_1d_dz(df, dz_col=dz_col, model_order=model_order, prior_weights=prior_weights)
            dz_c = np.clip(np.nan_to_num(dz, nan=0.0), -self.config.dz_clip_m, self.config.dz_clip_m)
            gamma = self.predict_gamma(df, dz=dz_c, use_weather_aux=use_weather_aux)
            phys_err = -gamma * dz_c
            adj = fc - phys_err
            return pd.DataFrame(
                {
                    "gamma": gamma,
                    "dz_clipped_m": dz_c,
                    "phys_err": phys_err,
                    "y_prior_adapt": adj,
                    "adjusted": adj,
                },
                index=df.index,
            )

        fc_mat, dz_mat, avail, w_norm = _extract_wide_matrices(
            df, model_order=model_order, prior_weights=prior_weights, dz_clip_m=self.config.dz_clip_m
        )
        y_prior, adj_mat, gamma_mat = self.apply_prior_arrays(
            df, fc_mat, dz_mat, prior_weights=prior_weights, use_weather_aux=use_weather_aux
        )
        phys_mat = -gamma_mat * dz_mat
        has_any = avail.any(axis=1)
        gamma_blend = np.where(has_any, np.sum(gamma_mat * w_norm, axis=1), np.nan)
        phys_blend = np.where(has_any, np.sum(phys_mat * w_norm, axis=1), np.nan)
        dz_blend = np.where(has_any, np.sum(dz_mat * w_norm, axis=1), np.nan)

        out: dict[str, np.ndarray] = {
            "gamma": gamma_blend,
            "dz_clipped_m": dz_blend,
            "phys_err": phys_blend,
            "y_prior_adapt": y_prior,
            "adjusted": y_prior,
        }
        for j, code in enumerate(model_order):
            out[f"gamma_{code}"] = gamma_mat[:, j]
            out[f"phys_err_{code}"] = phys_mat[:, j]
            out[f"adj_{code}"] = adj_mat[:, j]
        return pd.DataFrame(out, index=df.index)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted parameters to a pure JSON-compatible dictionary (zero pickle)."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted AdaptiveLapsePrior")
        return {
            "format_version": ARTIFACT_FORMAT_VERSION,
            "config": asdict(self.config),
            "feature_names": list(self.feature_names_),
            "scale_stats": {k: [float(v[0]), float(v[1])] for k, v in self.scale_stats_.items()},
            "stage1_basis_names": list(_STAGE1_BASIS_NAMES),
            "beta_stage1": [float(x) for x in self.beta_stage1_.tolist()],
            "stage2_basis_names": list(_STAGE2_BASIS_NAMES),
            "beta_stage2": [float(x) for x in self.beta_stage2_.tolist()],
            "fit_metadata": dict(self.fit_metadata_),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AdaptiveLapsePrior:
        """Reconstruct an exact `AdaptiveLapsePrior` instance from a dictionary."""
        if payload.get("format_version") != ARTIFACT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported format_version={payload.get('format_version')!r}; "
                f"expected {ARTIFACT_FORMAT_VERSION!r}"
            )
        cfg = AdaptiveLapseConfig(**dict(payload["config"]))
        obj = cls(config=cfg)
        obj.feature_names_ = [str(f) for f in payload["feature_names"]]
        check_al03_cold_start_features(obj.feature_names_).raise_if_failed()
        check_al04_global_age_and_timestamp_ban(obj.feature_names_).raise_if_failed()

        obj.scale_stats_ = {
            str(k): (float(v[0]), float(v[1])) for k, v in dict(payload["scale_stats"]).items()
        }
        b1 = np.asarray(payload["beta_stage1"], dtype=np.float64)
        b2 = np.asarray(payload["beta_stage2"], dtype=np.float64)
        if b1.shape != (len(_STAGE1_BASIS_NAMES),) or b2.shape != (len(_STAGE2_BASIS_NAMES),):
            raise ValueError(
                f"Coefficient shape mismatch: stage1={b1.shape}, stage2={b2.shape}"
            )
        obj.beta_stage1_ = b1
        obj.beta_stage2_ = b2
        obj.fit_metadata_ = dict(payload.get("fit_metadata", {}))
        obj.is_fitted_ = True
        return obj

    def save(self, path: str | Path) -> Path:
        """Atomically persist fitted prior as deterministic JSON and record SHA-256."""
        p = Path(path)
        dest = p if p.suffix.lower() == ".json" else (p / DEFAULT_MODEL_FILENAME)
        _atomic_write_json(self.to_dict(), dest)
        self.artifact_sha256_ = sha256_file(dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> AdaptiveLapsePrior:
        """Load fitted `AdaptiveLapsePrior` from a `.json` file or artifact directory."""
        p = Path(path)
        src = p / DEFAULT_MODEL_FILENAME if p.is_dir() else p
        if not src.is_file():
            raise FileNotFoundError(f"AdaptiveLapsePrior artifact not found: {src}")
        payload = json.loads(src.read_text(encoding="utf-8"))
        obj = cls.from_dict(payload)
        obj.artifact_sha256_ = sha256_file(src)
        return obj


def _evaluate_physical_archetypes(prior: AdaptiveLapsePrior) -> dict[str, dict[str, float]]:
    """Evaluate predicted gamma across canonical Tibetan Plateau microclimate archetypes."""
    rows = [
        (
            "winter_enclosed_plateau_basin_clear_calm",
            dict(
                forecast_valid_time=pd.Timestamp("2025-01-05T00:00:00Z"),
                station_elev_m=3800.0,
                dz_model_m=300.0,
                d6_slope_1km_deg=2.0,
                d6_relief_5km=300.0,
                d6_valley_depth_5km_m=280.0,
                d6_valley_depth_25km_m=600.0,
                d6_tpi_5km=-60.0,
                d6_tpi_25km=-150.0,
                d6_svf=0.995,
                d6_horizon_loss_dec_sol_min=20.0,
                d6_cap_potential_5km=0.001,
                d6_cap_sink_depth_m=2.0,
                fc_wind_ms=0.7,
                fc_cloud_pct=5.0,
                fc_rh_pct=45.0,
            ),
        ),
        (
            "winter_enclosed_plateau_basin_nan_aux",
            dict(
                forecast_valid_time=pd.Timestamp("2025-01-05T00:00:00Z"),
                station_elev_m=3800.0,
                dz_model_m=300.0,
                d6_slope_1km_deg=2.0,
                d6_relief_5km=300.0,
                d6_valley_depth_5km_m=280.0,
                d6_valley_depth_25km_m=600.0,
                d6_tpi_5km=-60.0,
                d6_tpi_25km=-150.0,
                d6_svf=0.995,
                d6_horizon_loss_dec_sol_min=20.0,
                d6_cap_potential_5km=0.001,
                d6_cap_sink_depth_m=2.0,
                fc_wind_ms=np.nan,
                fc_cloud_pct=np.nan,
                fc_rh_pct=np.nan,
            ),
        ),
        (
            "winter_steep_drainage_gorge_mod_wx",
            dict(
                forecast_valid_time=pd.Timestamp("2025-01-05T00:00:00Z"),
                station_elev_m=3300.0,
                dz_model_m=800.0,
                d6_slope_1km_deg=25.0,
                d6_relief_5km=1600.0,
                d6_valley_depth_5km_m=1300.0,
                d6_valley_depth_25km_m=2500.0,
                d6_tpi_5km=-300.0,
                d6_tpi_25km=-700.0,
                d6_svf=0.87,
                d6_horizon_loss_dec_sol_min=200.0,
                d6_cap_potential_5km=0.0,
                d6_cap_sink_depth_m=0.0,
                fc_wind_ms=2.0,
                fc_cloud_pct=60.0,
                fc_rh_pct=70.0,
            ),
        ),
        (
            "winter_steep_drainage_gorge_nan_aux",
            dict(
                forecast_valid_time=pd.Timestamp("2025-01-05T00:00:00Z"),
                station_elev_m=3300.0,
                dz_model_m=800.0,
                d6_slope_1km_deg=25.0,
                d6_relief_5km=1600.0,
                d6_valley_depth_5km_m=1300.0,
                d6_valley_depth_25km_m=2500.0,
                d6_tpi_5km=-300.0,
                d6_tpi_25km=-700.0,
                d6_svf=0.87,
                d6_horizon_loss_dec_sol_min=200.0,
                d6_cap_potential_5km=0.0,
                d6_cap_sink_depth_m=0.0,
                fc_wind_ms=np.nan,
                fc_cloud_pct=np.nan,
                fc_rh_pct=np.nan,
            ),
        ),
        (
            "winter_high_glacier_ridge_5200m_nan_aux",
            dict(
                forecast_valid_time=pd.Timestamp("2025-01-05T00:00:00Z"),
                station_elev_m=5200.0,
                dz_model_m=-600.0,
                d6_slope_1km_deg=22.0,
                d6_relief_5km=1500.0,
                d6_valley_depth_5km_m=200.0,
                d6_valley_depth_25km_m=600.0,
                d6_tpi_5km=350.0,
                d6_tpi_25km=700.0,
                d6_svf=0.96,
                d6_horizon_loss_dec_sol_min=30.0,
                d6_cap_potential_5km=0.0,
                d6_cap_sink_depth_m=0.0,
                fc_wind_ms=np.nan,
                fc_cloud_pct=np.nan,
                fc_rh_pct=np.nan,
            ),
        ),
        (
            "winter_high_glacier_ridge_5200m_clear",
            dict(
                forecast_valid_time=pd.Timestamp("2025-01-05T00:00:00Z"),
                station_elev_m=5200.0,
                dz_model_m=-600.0,
                d6_slope_1km_deg=22.0,
                d6_relief_5km=1500.0,
                d6_valley_depth_5km_m=200.0,
                d6_valley_depth_25km_m=600.0,
                d6_tpi_5km=350.0,
                d6_tpi_25km=700.0,
                d6_svf=0.96,
                d6_horizon_loss_dec_sol_min=30.0,
                d6_cap_potential_5km=0.0,
                d6_cap_sink_depth_m=0.0,
                fc_wind_ms=2.0,
                fc_cloud_pct=10.0,
                fc_rh_pct=45.0,
            ),
        ),
        (
            "summer_plateau_basin_nan_aux",
            dict(
                forecast_valid_time=pd.Timestamp("2025-07-15T00:00:00Z"),
                station_elev_m=3800.0,
                dz_model_m=300.0,
                d6_slope_1km_deg=2.0,
                d6_relief_5km=300.0,
                d6_valley_depth_5km_m=280.0,
                d6_valley_depth_25km_m=600.0,
                d6_tpi_5km=-60.0,
                d6_tpi_25km=-150.0,
                d6_svf=0.995,
                d6_horizon_loss_dec_sol_min=20.0,
                d6_cap_potential_5km=0.001,
                d6_cap_sink_depth_m=2.0,
                fc_wind_ms=np.nan,
                fc_cloud_pct=np.nan,
                fc_rh_pct=np.nan,
            ),
        ),
        (
            "summer_high_glacier_ridge_5200m_nan_aux",
            dict(
                forecast_valid_time=pd.Timestamp("2025-07-15T00:00:00Z"),
                station_elev_m=5200.0,
                dz_model_m=-600.0,
                d6_slope_1km_deg=22.0,
                d6_relief_5km=1500.0,
                d6_valley_depth_5km_m=200.0,
                d6_valley_depth_25km_m=600.0,
                d6_tpi_5km=350.0,
                d6_tpi_25km=700.0,
                d6_svf=0.96,
                d6_horizon_loss_dec_sol_min=30.0,
                d6_cap_potential_5km=0.0,
                d6_cap_sink_depth_m=0.0,
                fc_wind_ms=np.nan,
                fc_cloud_pct=np.nan,
                fc_rh_pct=np.nan,
            ),
        ),
    ]
    names = [r[0] for r in rows]
    arch_df = pd.DataFrame([r[1] for r in rows])
    gam = prior.predict_gamma(arch_df)
    return {
        nm: {"gamma_c_per_m": round(float(g), 6), "gamma_c_per_km": round(float(g * 1000.0), 3)}
        for nm, g in zip(names, gam)
    }


def _clean_score_summary(entry: Mapping[str, Any]) -> dict[str, Any]:
    keep = (
        "n",
        "cells",
        "stations",
        "weeks",
        "mae",
        "bias",
        "rmse",
        "mean_abs_station_bias",
        "max_abs_station_bias",
        "mae_row",
    )
    return {k: entry[k] for k in keep if k in entry}


def run_adaptive_lapse_fit_and_cv(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    output_dir: Path = DEFAULT_ARTIFACT_DIR,
    config: AdaptiveLapseConfig | None = None,
    n_splits: int = 5,
    bootstrap_draws: int = 2000,
) -> dict[str, Any]:
    """Run full internal CV (Station-GroupKFold + Leave-Tibet-Out + val_core) and save artifacts.

    Strictly loads ONLY `splits=('train', 'val')` and enforces ZERO holdout-9 / Research AWS access.
    """
    from tp07.data.loader import load_operational_wide
    from tp07.eval.cohorts import operational_cohort_masks
    from tp07.eval.scoring import score_paired_comparison, score_single_model

    t0 = time.monotonic()
    enforce_pure_cpu(max_threads=2)
    cfg = config if config is not None else AdaptiveLapseConfig()

    # Load ONLY train & val — NEVER holdout_test, test, or research_aws!
    df = load_operational_wide(
        data_root,
        init_cycles=GATE1_INIT_CYCLES,
        leads=GATE1_LEADS,
        splits=("train", "val"),
        include_d5=False,
        include_d7=False,
        include_d6=True,
        include_d8_detrended=False,
    )
    _assert_no_holdout_or_aws_rows(df)

    masks = operational_cohort_masks(df)
    tr = df.loc[masks["train_fit"]].copy().reset_index(drop=True)
    va = df.loc[masks["val_core"]].copy().reset_index(drop=True)

    al01 = check_al01_holdout_and_aws_isolation(
        tr,
        val_df=va,
        governance_log={"selection_cohorts": ["train_fit_gkf5", "leave_tibet_out", "val_core"]},
    )
    al01.raise_if_failed()

    # Baselines: raw (gamma=0), static 0.005, simple winter scalar
    tr["pred_raw"] = apply_static_lapse_prior(tr, gamma=0.0)["y_prior_adapt"]
    tr["pred_static_005"] = apply_static_lapse_prior(tr, gamma=FIXED_LAPSE_GAMMA)["y_prior_adapt"]
    va["pred_raw"] = apply_static_lapse_prior(va, gamma=0.0)["y_prior_adapt"]
    va["pred_static_005"] = apply_static_lapse_prior(va, gamma=FIXED_LAPSE_GAMMA)["y_prior_adapt"]

    # 1. 5-fold Station-GroupKFold on train_fit (out-of-fold evaluation)
    gkf = GroupKFold(n_splits=int(n_splits))
    groups = tr["station_id"].astype(str).to_numpy()
    oof_adapt = np.full(len(tr), np.nan, dtype=np.float64)
    oof_adapt_noaux = np.full(len(tr), np.nan, dtype=np.float64)
    oof_wscalar = np.full(len(tr), np.nan, dtype=np.float64)
    oof_gamma = np.full(len(tr), np.nan, dtype=np.float64)

    for tr_idx, te_idx in gkf.split(tr, groups=groups):
        fold_tr = tr.iloc[tr_idx]
        fold_te = tr.iloc[te_idx]
        m_fold = AdaptiveLapsePrior(config=cfg).fit(fold_tr)
        p_te = m_fold.apply_prior(fold_te, use_weather_aux=True)
        p_te_na = m_fold.apply_prior(fold_te, use_weather_aux=False)
        oof_adapt[te_idx] = p_te["y_prior_adapt"].to_numpy(dtype=np.float64)
        oof_adapt_noaux[te_idx] = p_te_na["y_prior_adapt"].to_numpy(dtype=np.float64)
        oof_gamma[te_idx] = p_te["gamma"].to_numpy(dtype=np.float64)

        w_fold = SimpleWinterLapsePrior().fit(fold_tr)
        oof_wscalar[te_idx] = w_fold.apply_prior(fold_te)["y_prior_adapt"].to_numpy(dtype=np.float64)

    tr["pred_adaptive"] = oof_adapt
    tr["pred_adaptive_noaux"] = oof_adapt_noaux
    tr["pred_winter_scalar"] = oof_wscalar

    tr_djf = tr["forecast_valid_time"].dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
    tr_jja = tr["forecast_valid_time"].dt.month.isin([6, 7, 8]).to_numpy(dtype=bool)
    tr_dz = tr["mean_dz_wmean"].to_numpy(dtype=np.float64)
    tr_elev = tr["station_elev_m"].to_numpy(dtype=np.float64)

    gkf_subsets: dict[str, np.ndarray] = {
        "all": np.ones(len(tr), dtype=bool),
        "djf": tr_djf,
        "jja": tr_jja,
        "valley_dz_gt0": tr_dz > 0.0,
        "ridge_dz_le0": tr_dz <= 0.0,
        "djf_high_plateau_ge3000m": tr_djf & (tr_elev >= 3000.0) & (tr_dz > 0.0),
    }

    gkf_report: dict[str, Any] = {}
    for sub_name, smask in gkf_subsets.items():
        sub = tr.loc[smask]
        gkf_report[sub_name] = {
            "raw": _clean_score_summary(score_single_model(sub, "pred_raw")),
            "static_005": _clean_score_summary(score_single_model(sub, "pred_static_005")),
            "winter_scalar": _clean_score_summary(score_single_model(sub, "pred_winter_scalar")),
            "adaptive_lapse": _clean_score_summary(score_single_model(sub, "pred_adaptive")),
            "adaptive_lapse_noaux": _clean_score_summary(score_single_model(sub, "pred_adaptive_noaux")),
            "adaptive_vs_static_005": score_paired_comparison(
                sub, "pred_static_005", "pred_adaptive", draws=bootstrap_draws
            ),
            "adaptive_vs_winter_scalar": score_paired_comparison(
                sub, "pred_winter_scalar", "pred_adaptive", draws=bootstrap_draws
            ),
            "adaptive_noaux_vs_static_005": score_paired_comparison(
                sub, "pred_static_005", "pred_adaptive_noaux", draws=bootstrap_draws
            ),
        }

    # 2. Leave-Tibet-Out (fit strictly on non-Tibet train_fit -> eval on train Tibet & val Tibet DJF)
    tr_is_tibet = tr["station_id"].isin(TIBET_14_IDS).to_numpy(dtype=bool)
    va_is_tibet = va["station_id"].isin(TIBET_14_IDS).to_numpy(dtype=bool)
    va_djf = va["forecast_valid_time"].dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)

    tr_non_tibet = tr.loc[~tr_is_tibet].reset_index(drop=True)
    m_lto = AdaptiveLapsePrior(config=cfg).fit(tr_non_tibet)
    w_lto = SimpleWinterLapsePrior().fit(tr_non_tibet)

    lto_report: dict[str, Any] = {}
    for lto_name, lto_df in (
        ("train_tibet_all", tr.loc[tr_is_tibet].copy()),
        ("train_tibet_djf", tr.loc[tr_is_tibet & tr_djf].copy()),
        ("val_tibet_all", va.loc[va_is_tibet].copy()),
        ("val_tibet_djf", va.loc[va_is_tibet & va_djf].copy()),
    ):
        lto_df["pred_adaptive"] = m_lto.apply_prior(lto_df, use_weather_aux=True)["y_prior_adapt"]
        lto_df["pred_adaptive_noaux"] = m_lto.apply_prior(lto_df, use_weather_aux=False)["y_prior_adapt"]
        lto_df["pred_winter_scalar"] = w_lto.apply_prior(lto_df)["y_prior_adapt"]
        lto_report[lto_name] = {
            "raw": _clean_score_summary(score_single_model(lto_df, "pred_raw")),
            "static_005": _clean_score_summary(score_single_model(lto_df, "pred_static_005")),
            "winter_scalar": _clean_score_summary(score_single_model(lto_df, "pred_winter_scalar")),
            "adaptive_lapse": _clean_score_summary(score_single_model(lto_df, "pred_adaptive")),
            "adaptive_lapse_noaux": _clean_score_summary(score_single_model(lto_df, "pred_adaptive_noaux")),
            "adaptive_vs_static_005": score_paired_comparison(
                lto_df, "pred_static_005", "pred_adaptive", draws=bootstrap_draws
            ),
            "adaptive_vs_winter_scalar": score_paired_comparison(
                lto_df, "pred_winter_scalar", "pred_adaptive", draws=bootstrap_draws
            ),
            "adaptive_noaux_vs_static_005": score_paired_comparison(
                lto_df, "pred_static_005", "pred_adaptive_noaux", draws=bootstrap_draws
            ),
        }

    # 3. Full train_fit model -> val_core evaluation & artifact save
    full_model = AdaptiveLapsePrior(config=cfg).fit(tr)
    full_wscalar = SimpleWinterLapsePrior().fit(tr)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = full_model.save(out_dir / DEFAULT_MODEL_FILENAME)
    reloaded = AdaptiveLapsePrior.load(model_path)

    va_adapt = full_model.apply_prior(va, use_weather_aux=True)
    va_adapt_reload = reloaded.apply_prior(va, use_weather_aux=True)
    reload_max_diff = float(
        np.max(
            np.abs(
                va_adapt["y_prior_adapt"].to_numpy(dtype=np.float64)
                - va_adapt_reload["y_prior_adapt"].to_numpy(dtype=np.float64)
            )
        )
    )
    if reload_max_diff != 0.0:
        raise AssertionError(f"Reload determinism violated: max_abs_diff={reload_max_diff}")

    va_noaux = full_model.apply_prior(va, use_weather_aux=False)
    va_ws = full_wscalar.apply_prior(va)
    va_fix5_wide = apply_static_lapse_prior(va, gamma=FIXED_LAPSE_GAMMA)

    va["pred_adaptive"] = va_adapt["y_prior_adapt"]
    va["pred_adaptive_noaux"] = va_noaux["y_prior_adapt"]
    va["pred_winter_scalar"] = va_ws["y_prior_adapt"]

    va_jja = va["forecast_valid_time"].dt.month.isin([6, 7, 8]).to_numpy(dtype=bool)
    va_27 = va["station_id"].isin(CORE_27_YR_IDS).to_numpy(dtype=bool)
    va_26 = va["station_id"].isin(CORE_26_SHORT_IDS).to_numpy(dtype=bool)
    va_elev = va["station_elev_m"].to_numpy(dtype=np.float64)
    va_dz = va["mean_dz_wmean"].to_numpy(dtype=np.float64)

    val_subsets: dict[str, np.ndarray] = {
        "val_core": np.ones(len(va), dtype=bool),
        "val_core_27yr": va_27,
        "val_core_26short": va_26,
        "val_core_djf": va_djf,
        "val_core_jja": va_jja,
        "val_core_djf_ge3000m": va_djf & (va_elev >= 3000.0) & (va_dz > 0.0),
    }

    val_report: dict[str, Any] = {}
    for sub_name, smask in val_subsets.items():
        sub = va.loc[smask]
        val_report[sub_name] = {
            "raw": _clean_score_summary(score_single_model(sub, "pred_raw")),
            "static_005": _clean_score_summary(score_single_model(sub, "pred_static_005")),
            "winter_scalar": _clean_score_summary(score_single_model(sub, "pred_winter_scalar")),
            "adaptive_lapse": _clean_score_summary(score_single_model(sub, "pred_adaptive")),
            "adaptive_lapse_noaux": _clean_score_summary(score_single_model(sub, "pred_adaptive_noaux")),
            "adaptive_vs_static_005": score_paired_comparison(
                sub, "pred_static_005", "pred_adaptive", draws=bootstrap_draws
            ),
            "adaptive_vs_winter_scalar": score_paired_comparison(
                sub, "pred_winter_scalar", "pred_adaptive", draws=bootstrap_draws
            ),
            "adaptive_noaux_vs_static_005": score_paired_comparison(
                sub, "pred_static_005", "pred_adaptive_noaux", draws=bootstrap_draws
            ),
        }

    # Single-model validation check on val_core (IFS, GFS, AIFS)
    single_model_val: dict[str, Any] = {}
    for mcode in ("IFS", "GFS", "AIFS"):
        ok = va[f"fc_{mcode}"].notna().to_numpy(dtype=bool)
        if not np.any(ok):
            continue
        sub = va.loc[ok].copy()
        sub["m_fix5"] = va_fix5_wide.loc[ok, f"adj_{mcode}"].to_numpy(dtype=np.float64)
        sub["m_adapt"] = va_adapt.loc[ok, f"adj_{mcode}"].to_numpy(dtype=np.float64)
        sub["m_adapt_noaux"] = va_noaux.loc[ok, f"adj_{mcode}"].to_numpy(dtype=np.float64)
        single_model_val[mcode] = {
            "static_005": _clean_score_summary(score_single_model(sub, "m_fix5")),
            "adaptive_lapse": _clean_score_summary(score_single_model(sub, "m_adapt")),
            "adaptive_lapse_noaux": _clean_score_summary(score_single_model(sub, "m_adapt_noaux")),
            "adaptive_vs_static_005": score_paired_comparison(
                sub, "m_fix5", "m_adapt", draws=bootstrap_draws
            ),
        }

    # 4. Anti-leakage verification including live synthetic holdout +9999 C canary
    al03 = check_al03_cold_start_features(reloaded)
    al04 = check_al04_global_age_and_timestamp_ban(reloaded)
    al03.raise_if_failed()
    al04.raise_if_failed()

    # Synthetic holdout row appended strictly for inference invariance canary (obs NEVER read in predict!)
    canary_df = pd.concat([va.iloc[:64], va.iloc[:8].assign(station_id=HOLDOUT_9_IDS[0], split="holdout_test")], ignore_index=True)
    holdout_canary = run_al02_holdout_perturbation_canary(
        canary_df,
        lambda frame: reloaded.apply_prior(frame)["y_prior_adapt"].to_numpy(dtype=np.float64),
    )
    holdout_canary.raise_if_failed()

    gam_tr_oof = oof_gamma[np.isfinite(oof_gamma)]
    gam_va = va_adapt["gamma"].to_numpy(dtype=np.float64)

    diagnostics: dict[str, Any] = {
        "artifact_format": ARTIFACT_FORMAT_VERSION,
        "model_artifact_path": str(model_path),
        "model_artifact_sha256": reloaded.artifact_sha256_,
        "config": asdict(cfg),
        "feature_names": reloaded.feature_name(),
        "simple_winter_scalar_gammas": {
            "winter_djf": round(full_wscalar.gamma_winter_, 6),
            "non_winter": round(full_wscalar.gamma_non_winter_, 6),
        },
        "gamma_bounds_verified": {
            "oof_min": round(float(np.min(gam_tr_oof)), 6),
            "oof_median": round(float(np.median(gam_tr_oof)), 6),
            "oof_max": round(float(np.max(gam_tr_oof)), 6),
            "val_core_min": round(float(np.min(gam_va)), 6),
            "val_core_median": round(float(np.median(gam_va)), 6),
            "val_core_max": round(float(np.max(gam_va)), 6),
            "within_0_008": bool(
                np.all((gam_tr_oof >= GAMMA_MIN) & (gam_tr_oof <= GAMMA_MAX))
                and np.all((gam_va >= GAMMA_MIN) & (gam_va <= GAMMA_MAX))
            ),
        },
        "physical_archetypes": _evaluate_physical_archetypes(reloaded),
        "station_group_kfold": {
            "n_splits": int(n_splits),
            "train_fit_rows": int(len(tr)),
            "train_fit_stations": int(tr["station_id"].nunique()),
            "subsets": gkf_report,
        },
        "leave_tibet_out": lto_report,
        "val_core": val_report,
        "val_core_single_models": single_model_val,
        "anti_leakage_audit": {
            "zero_holdout_or_aws_peeking": True,
            "al01": al01.to_dict(),
            "al03": al03.to_dict(),
            "al04": al04.to_dict(),
            "holdout_9999c_canary": holdout_canary.to_dict(),
            "reload_determinism_max_abs_diff": reload_max_diff,
        },
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    diag_path = _atomic_write_json(diagnostics, out_dir / DEFAULT_DIAGNOSTICS_FILENAME)
    write_sha256sums(out_dir, [model_path, diag_path], out_dir / "SHA256SUMS")
    diagnostics["diagnostics_path"] = str(diag_path)
    diagnostics["diagnostics_sha256"] = sha256_file(diag_path)
    return diagnostics


if __name__ == "__main__":
    report = run_adaptive_lapse_fit_and_cv()
    gkf_all = report["station_group_kfold"]["subsets"]["all"]
    gkf_djf = report["station_group_kfold"]["subsets"]["djf"]
    lto_djf = report["leave_tibet_out"]["val_tibet_djf"]
    vc = report["val_core"]["val_core"]
    vc_djf = report["val_core"]["val_core_djf"]
    print(
        f"ADAPTIVE_LAPSE_OK | model={report['model_artifact_path']} sha256={report['model_artifact_sha256'][:16]}..."
    )
    print(
        f"  GKF-5 ALL : static_005={gkf_all['static_005']['mae']:.4f} | winter_scalar={gkf_all['winter_scalar']['mae']:.4f} "
        f"| adapt={gkf_all['adaptive_lapse']['mae']:.4f} (gain={gkf_all['adaptive_vs_static_005']['gain']:+.4f}, "
        f"CI=[{gkf_all['adaptive_vs_static_005']['ci_lo']:+.4f}, {gkf_all['adaptive_vs_static_005']['ci_hi']:+.4f}])"
    )
    print(
        f"  GKF-5 DJF : static_005={gkf_djf['static_005']['mae']:.4f} | winter_scalar={gkf_djf['winter_scalar']['mae']:.4f} "
        f"| adapt={gkf_djf['adaptive_lapse']['mae']:.4f} (gain={gkf_djf['adaptive_vs_static_005']['gain']:+.4f}, "
        f"CI=[{gkf_djf['adaptive_vs_static_005']['ci_lo']:+.4f}, {gkf_djf['adaptive_vs_static_005']['ci_hi']:+.4f}])"
    )
    print(
        f"  LTO vDJF  : static_005={lto_djf['static_005']['mae']:.4f} | winter_scalar={lto_djf['winter_scalar']['mae']:.4f} "
        f"| adapt={lto_djf['adaptive_lapse']['mae']:.4f} (gain={lto_djf['adaptive_vs_static_005']['gain']:+.4f}, "
        f"CI=[{lto_djf['adaptive_vs_static_005']['ci_lo']:+.4f}, {lto_djf['adaptive_vs_static_005']['ci_hi']:+.4f}])"
    )
    print(
        f"  val_core  : static_005={vc['static_005']['mae']:.4f} | winter_scalar={vc['winter_scalar']['mae']:.4f} "
        f"| adapt={vc['adaptive_lapse']['mae']:.4f} | noaux={vc['adaptive_lapse_noaux']['mae']:.4f} "
        f"(gain={vc['adaptive_vs_static_005']['gain']:+.4f}, CI=[{vc['adaptive_vs_static_005']['ci_lo']:+.4f}, {vc['adaptive_vs_static_005']['ci_hi']:+.4f}])"
    )
    print(
        f"  val_DJF   : static_005={vc_djf['static_005']['mae']:.4f} | winter_scalar={vc_djf['winter_scalar']['mae']:.4f} "
        f"| adapt={vc_djf['adaptive_lapse']['mae']:.4f} | noaux={vc_djf['adaptive_lapse_noaux']['mae']:.4f} "
        f"(gain={vc_djf['adaptive_vs_static_005']['gain']:+.4f}, CI=[{vc_djf['adaptive_vs_static_005']['ci_lo']:+.4f}, {vc_djf['adaptive_vs_static_005']['ci_hi']:+.4f}])"
    )
    print("  Archetypes:", json.dumps(report["physical_archetypes"], indent=2))
