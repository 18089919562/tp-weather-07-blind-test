"""Constrained Physical Stratified Prior for TP-0.8 T2m (JOINT_DESIGN_AUDIT.md §4.1.1).

Implements:
    P_m = F_m + gamma_m(x) * clip(dz_m, -2000, 2000) + A_pool(x) + A_ridge(x)
with:
- Non-negative base lapse rate `gamma_m in [0, 0.008]` (or `[0, 0.012]` for diurnal 4-phase mode)
- Clean removal of anti-physical positive CAP/sink terms from base `gamma_m` when `enable_cold_pool=True`
- Independent strictly non-positive cold-pool cooling anomaly:
    A_pool(x) = -M_p * Q_pool(x) * sigmoid(f_p(x)) in [-M_p, 0]
- Conservative negative-dz ridge anomaly `A_ridge(x) = s_rdg * M_r * tanh(f_r(x)/M_r)` with
  independent negative-dz WMO-5 station support shrinkage `s_rdg = N_rdg / (N_rdg + k_rdg)`.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from tp08_t2m.anti_leakage import assert_no_holdout_or_aws_or_test, check_al03_al04_features
from tp08_t2m.constants import (
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    GAMMA_MAX,
    GAMMA_MIN,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp08_t2m.runtime import DEFAULT_MAX_THREADS, atomic_write_json, enforce_pure_cpu, to_utc_ns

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
LAPSE_WX_INPUT_FEATURES: tuple[str, ...] = ("fc_wind_ms", "fc_cloud_pct", "fc_rh_pct")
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


@dataclass(frozen=True)
class AdaptiveLapseConfig:
    mode: Literal["tp07_00z", "diurnal"] = "tp07_00z"
    gamma_min: float = GAMMA_MIN
    gamma_max: float = GAMMA_MAX
    gamma_anchor: float = FIXED_LAPSE_GAMMA
    dz_clip_pos_m: float = DZ_CLIP_M
    dz_clip_neg_m: float = DZ_CLIP_M
    # TP-0.8 §4.1.1 physical upgrades (all cleanly toggleable for T00..T05 ablations)
    remove_cap_from_gamma: bool = False  # True removes anti-physical positive CAP/sink terms from gamma
    enable_cold_pool: bool = False       # True adds independent non-positive A_pool(x) <= 0
    pool_max_c: float = 3.0              # M_p max cold-pool cooling (C)
    enable_ridge_shrink: bool = False    # True shrinks negative-dz gamma delta & ridge anomaly by N_rdg/(N_rdg+k_rdg)
    ridge_support_k: float = 12.0
    ridge_max_c: float = 1.5
    ridge_winter_gamma_cap: float | None = None
    low_dz_shrink_scale_m: float = 0.0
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
    reg_pool: float = 0.05
    reg_ridge_anom: float = 0.08
    winter_solstice_doy: float = 355.0
    winter_focus_power: float = 1.5
    z_clip: float = 3.5
    use_weather_aux: bool = True
    train_target_mode: Literal["ifs_gfs_plus_comp", "ifs_only", "composite"] = "ifs_gfs_plus_comp"
    max_iter: int = 300
    ftol: float = 1e-9


def _resolve_station_elev(df: pd.DataFrame) -> np.ndarray:
    if "station_elev_m" in df.columns:
        out = pd.to_numeric(df["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(out)) and "d6_dem_30m_elevation_m" in df.columns:
            dem = pd.to_numeric(df["d6_dem_30m_elevation_m"], errors="coerce").to_numpy(dtype=np.float64)
            out = np.where(np.isfinite(out), out, dem)
        return out
    elev = pd.to_numeric(df["elevation"], errors="coerce").to_numpy(dtype=np.float64)
    if "d6_dem_30m_elevation_m" in df.columns:
        dem = pd.to_numeric(df["d6_dem_30m_elevation_m"], errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(elev), elev, dem)
    return elev


def _cell_equal_weights(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    cnt = (
        df.groupby(["station_id", "forecast_lead_hours"], sort=False)["station_id"]
        .transform("size")
        .to_numpy(dtype=np.float64)
    )
    w = 1.0 / np.maximum(cnt, 1.0)
    return w / float(np.mean(w))


def extract_model_matrices(
    df: pd.DataFrame,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
) -> tuple[np.ndarray, np.ndarray]:
    n, m = len(df), len(model_order)
    fc_mat = np.full((n, m), np.nan, dtype=np.float64)
    dz_mat = np.full((n, m), np.nan, dtype=np.float64)
    for j, code in enumerate(model_order):
        if f"fc_{code}" in df.columns:
            arr = pd.to_numeric(df[f"fc_{code}"], errors="coerce").to_numpy(dtype=np.float64)
            fc_mat[:, j] = np.where(np.isfinite(arr), arr, np.nan)
        if f"dz_{code}" in df.columns:
            arr = pd.to_numeric(df[f"dz_{code}"], errors="coerce").to_numpy(dtype=np.float64)
            dz_mat[:, j] = np.where(np.isfinite(arr), arr, np.nan)
    return fc_mat, dz_mat


class AdaptiveLapsePrior:
    """Constrained Physical Stratified Prior (`gamma >= 0` + independent `A_pool <= 0` + `A_ridge`)."""

    def __init__(self, config: AdaptiveLapseConfig | None = None, **kwargs: Any) -> None:
        self.config: AdaptiveLapseConfig = config if config is not None else AdaptiveLapseConfig(**kwargs)
        base_feats = list(LAPSE_TOPO_INPUT_FEATURES)
        if self.config.mode == "diurnal":
            base_feats.extend(["sin_valid_hour", "cos_valid_hour"])
        if self.config.use_weather_aux:
            base_feats.extend(LAPSE_WX_INPUT_FEATURES)
        self.feature_names_: list[str] = base_feats
        self.scale_stats_: dict[str, tuple[float, float]] = {}
        self.beta_stage1_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.beta_stage2_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.beta_pool_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.beta_ridge_anom_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.n_ridge_wmo_groups_: int = 0
        self.ridge_support_shrink_: float = 1.0
        self.fit_metadata_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    def feature_name(self) -> list[str]:
        return list(self.feature_names_)

    def _anchor_logit(self) -> float:
        cfg = self.config
        p = float(np.clip((cfg.gamma_anchor - cfg.gamma_min) / (cfg.gamma_max - cfg.gamma_min), 1e-6, 1.0 - 1e-6))
        return math.log(p / (1.0 - p))

    def _eta_to_gamma_km(self, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        span_km = (cfg.gamma_max - cfg.gamma_min) * 1000.0
        lo_km = cfg.gamma_min * 1000.0
        sig = 1.0 / (1.0 + np.exp(-np.clip(eta, -20.0, 20.0)))
        return lo_km + span_km * sig, span_km * sig * (1.0 - sig)

    def _extract_raw_signals(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        n = len(df)
        ts = to_utc_ns(df["forecast_valid_time"])
        doy = ts.dt.day_of_year.to_numpy(dtype=np.float64)
        ang = 2.0 * np.pi * (doy - 1.0) / 365.25
        win_sol = 0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - self.config.winter_solstice_doy) / 365.25))
        wcold = np.power(np.clip(win_sol, 0.0, 1.0), self.config.winter_focus_power)

        vh = ts.dt.hour.to_numpy(dtype=np.float64) + ts.dt.minute.to_numpy(dtype=np.float64) / 60.0
        hang = 2.0 * np.pi * vh / 24.0
        sin_vh = np.where(np.abs(np.sin(hang)) < 1e-12, 0.0, np.sin(hang))
        cos_vh = np.where(np.abs(np.cos(hang)) < 1e-12, 0.0, np.cos(hang))

        def _col(name: str) -> np.ndarray:
            if name not in df.columns:
                return np.full(n, np.nan, dtype=np.float64)
            return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)

        elev = _resolve_station_elev(df)
        elev_norm = np.where(np.isfinite(elev), np.clip((elev - 2500.0) / 1500.0, -1.5, 1.5), np.nan)
        elev_plateau = np.where(np.isfinite(elev), np.clip((elev - 2200.0) / 2000.0, 0.0, 1.2), 0.0)

        slope_r = _col("d6_slope_1km_deg")
        relief_r = _col("d6_relief_5km")
        vd5_r = _col("d6_valley_depth_5km_m")
        vd25_r = _col("d6_valley_depth_25km_m")
        tpi5_r = _col("d6_tpi_5km")
        tpi25_r = _col("d6_tpi_25km")
        svf_r = _col("d6_svf")
        hloss_r = _col("d6_horizon_loss_dec_sol_min")
        cap5_r = _col("d6_cap_potential_5km")
        sink_r = _col("d6_cap_sink_depth_m")

        slope = np.where(np.isfinite(slope_r), np.log1p(np.clip(slope_r, 0.0, 60.0)), np.nan)
        relief = np.where(np.isfinite(relief_r), np.log1p(np.clip(relief_r, 0.0, 4000.0)), np.nan)
        vd5 = np.where(np.isfinite(vd5_r), np.log1p(np.clip(vd5_r, 0.0, 3500.0)), np.nan)
        vd25 = np.where(np.isfinite(vd25_r), np.log1p(np.clip(vd25_r, 0.0, 5000.0)), np.nan)
        tpi5 = np.where(np.isfinite(tpi5_r), np.clip(tpi5_r / 300.0, -3.0, 3.0), np.nan)
        tpi25 = np.where(np.isfinite(tpi25_r), np.clip(tpi25_r / 800.0, -3.0, 3.0), np.nan)
        svf_open = np.where(np.isfinite(svf_r), np.clip((svf_r - 0.90) / 0.10, -2.0, 1.0), np.nan)
        hloss = np.where(np.isfinite(hloss_r), np.log1p(np.clip(hloss_r, 0.0, 600.0)), np.nan)
        cap5 = np.where(np.isfinite(cap5_r), np.log1p(np.clip(cap5_r, 0.0, 0.1) * 1e4), np.nan)
        sink = np.where(np.isfinite(sink_r), np.log1p(np.clip(sink_r, 0.0, 50.0)), np.nan)

        wind_r = _col("fc_wind_ms")
        cloud_r = _col("fc_cloud_pct")
        rh_r = _col("fc_rh_pct")
        wind = np.where(np.isfinite(wind_r), np.log1p(np.clip(wind_r, 0.0, 30.0)), np.nan)
        cloud = np.where(np.isfinite(cloud_r), np.clip(cloud_r / 100.0, 0.0, 1.0), np.nan)
        rh = np.where(np.isfinite(rh_r), np.clip(rh_r / 100.0, 0.0, 1.0), np.nan)
        inv_r = _col("d7_gfs_inv_strength_c")

        return {
            "sin1": np.sin(ang),
            "cos1": np.cos(ang),
            "sin2": np.sin(2.0 * ang),
            "cos2": np.cos(2.0 * ang),
            "wcold": wcold,
            "sin_vh": sin_vh,
            "cos_vh": cos_vh,
            "elev_norm": elev_norm,
            "elev_plateau": elev_plateau,
            "slope": slope,
            "relief": relief,
            "vdepth5": vd5,
            "vdepth25": vd25,
            "tpi5": tpi5,
            "tpi25": tpi25,
            "svf_open": svf_open,
            "hloss_dec": hloss,
            "cap5": cap5,
            "sink": sink,
            "wind": wind,
            "cloud": cloud,
            "rh": rh,
            "wind_raw": wind_r,
            "cloud_raw": cloud_r,
            "inv_raw": inv_r,
        }

    def _fit_scale_stats(self, signals: Mapping[str, np.ndarray]) -> dict[str, tuple[float, float]]:
        stats: dict[str, tuple[float, float]] = {}
        for k in _SCALE_KEYS:
            arr = signals[k]
            fin = np.isfinite(arr)
            if np.any(fin):
                med = float(np.median(arr[fin]))
                sd = float(np.std(arr[fin]))
                sd = 1.0 if (not np.isfinite(sd) or sd < 1e-6) else sd
            else:
                med, sd = 0.0, 1.0
            stats[k] = (med, sd)
        return stats

    def _z_sig(self, signals: Mapping[str, np.ndarray], stats: Mapping[str, tuple[float, float]], key: str) -> np.ndarray:
        med, sd = stats[key]
        arr = signals[key]
        zlim = float(self.config.z_clip)
        return np.where(np.isfinite(arr), np.clip((arr - med) / sd, -zlim, zlim), 0.0)

    def _compute_pool_gate_and_features(
        self,
        signals: Mapping[str, np.ndarray],
        stats: Mapping[str, tuple[float, float]],
        *,
        use_weather_aux: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute physical cold-pool gate `Q_pool in [0, 1]` and basis `X_pool`."""
        z_cap5 = self._z_sig(signals, stats, "cap5")
        z_sink = self._z_sig(signals, stats, "sink")
        z_vd5 = self._z_sig(signals, stats, "vdepth5")
        z_tpi5 = self._z_sig(signals, stats, "tpi5")
        z_svf = self._z_sig(signals, stats, "svf_open")
        z_elev = self._z_sig(signals, stats, "elev_norm")
        wcold = signals["wcold"]
        cos_vh = signals["cos_vh"]
        sin_vh = signals["sin_vh"]

        # Sheltered valley/basin terrain enclosure V_terrain in [0, 1]
        v_terrain = 1.0 / (1.0 + np.exp(-np.clip(0.8 * z_cap5 + 0.5 * z_vd5 - 0.5 * z_tpi5 - 0.3 * z_svf, -10.0, 10.0)))

        if use_weather_aux and self.config.use_weather_aux:
            c_r = signals["cloud_raw"]
            w_r = signals["wind_raw"]
            c_clear = np.where(np.isfinite(c_r), 1.0 - np.clip(c_r, 0.0, 100.0) / 100.0, 0.5)
            w_calm = np.where(np.isfinite(w_r), np.exp(-np.maximum(w_r, 0.0) / 3.0), 0.5)
        else:
            c_clear = np.full(len(wcold), 0.5, dtype=np.float64)
            w_calm = np.full(len(wcold), 0.5, dtype=np.float64)

        inv_r = signals["inv_raw"]
        s_inv = np.where(np.isfinite(inv_r), 1.0 / (1.0 + np.exp(-np.clip(inv_r / 2.0, -8.0, 8.0))), 0.5)
        s_stable = np.clip(0.25 + 0.55 * wcold + 0.20 * s_inv, 0.0, 1.0)

        # Nocturnal/morning cold-pool phase gate: 00Z (08 BJT) & 18Z (02 BJT) = 1.0; 06Z (14 BJT) & 12Z (20 BJT) = 0.08
        if self.config.mode == "diurnal":
            n_night = np.clip(0.5 + 0.5 * cos_vh - 0.5 * sin_vh, 0.08, 1.0)
        else:
            n_night = np.ones(len(wcold), dtype=np.float64)

        q_pool = np.clip(v_terrain * c_clear * w_calm * s_stable * n_night, 0.0, 1.0)
        x_pool = np.column_stack(
            [
                np.ones(len(wcold), dtype=np.float64),
                z_cap5,
                z_sink,
                z_vd5,
                -z_tpi5,
                z_elev,
                wcold,
                c_clear * w_calm,
            ]
        )
        return q_pool, x_pool

    def _build_design(
        self,
        signals: Mapping[str, np.ndarray],
        is_valley: np.ndarray,
        stats: Mapping[str, tuple[float, float]],
        *,
        use_weather_aux: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        val = np.asarray(is_valley, dtype=np.float64)
        rdg = 1.0 - val
        sin1, cos1, sin2, cos2 = signals["sin1"], signals["cos1"], signals["sin2"], signals["cos2"]
        wcold = signals["wcold"]
        warm = 1.0 - wcold
        elev_p = signals["elev_plateau"]

        z_elev = self._z_sig(signals, stats, "elev_norm")
        z_slope = self._z_sig(signals, stats, "slope")
        z_relief = self._z_sig(signals, stats, "relief")
        z_vd5 = self._z_sig(signals, stats, "vdepth5")
        z_vd25 = self._z_sig(signals, stats, "vdepth25")
        z_tpi5 = self._z_sig(signals, stats, "tpi5")
        z_tpi25 = self._z_sig(signals, stats, "tpi25")
        z_svf = self._z_sig(signals, stats, "svf_open")
        z_hloss = self._z_sig(signals, stats, "hloss_dec")
        z_cap5 = self._z_sig(signals, stats, "cap5")
        z_sink = self._z_sig(signals, stats, "sink")

        depth_score = 0.5 * (z_relief + z_vd5)
        deep_gate = 1.0 / (1.0 + np.exp(-np.clip(2.0 * depth_score, -20.0, 20.0)))
        shallow_gate = 1.0 - deep_gate
        shallow_hi_basin = shallow_gate * elev_p * (0.5 + 0.5 * np.tanh(z_svf))
        slope_in_deep = deep_gate * z_slope
        slope_in_shallow = shallow_gate * z_slope

        cap_mult = 0.0 if (self.config.remove_cap_from_gamma or self.config.enable_cold_pool) else 1.0

        cols1 = [
            val, rdg,
            val * sin1, val * cos1, val * sin2, val * cos2,
            rdg * sin1, rdg * cos1,
            val * z_elev, val * z_relief, val * z_vd5, val * z_vd25,
            val * slope_in_deep, val * z_tpi5, val * z_tpi25,
            val * z_svf, val * z_hloss,
            val * cap_mult * z_cap5, val * cap_mult * z_sink,
            val * wcold * z_elev, val * wcold * z_relief, val * wcold * z_vd5,
            val * wcold * slope_in_deep, val * wcold * slope_in_shallow,
            val * wcold * shallow_hi_basin,
            val * wcold * z_tpi5, val * wcold * z_svf, val * wcold * z_hloss,
            val * wcold * cap_mult * z_cap5, val * wcold * cap_mult * z_sink,
        ]
        if self.config.mode == "diurnal":
            sin_vh, cos_vh = signals["sin_vh"], signals["cos_vh"]
            vc, vs = val * cos_vh, val * sin_vh
            vwc, vws = val * wcold * cos_vh, val * wcold * sin_vh
            cols1.extend([
                vc, vs, vc * sin1, vc * cos1, vwc, vws,
                rdg * cos_vh, rdg * sin_vh, rdg * cos_vh * cos1, rdg * sin_vh * cos1,
                vc * z_elev, vc * z_relief, vc * z_vd5, vc * slope_in_deep,
                vc * shallow_hi_basin, vc * z_tpi5, vc * z_svf, vc * z_hloss,
                vc * cap_mult * z_cap5, vc * cap_mult * z_sink,
                vs * z_elev, vs * z_relief, vs * z_vd5, vs * shallow_hi_basin, vs * z_svf,
                vs * cap_mult * z_cap5,
                vwc * z_elev, vwc * z_relief, vwc * z_vd5, vwc * shallow_hi_basin, vwc * z_svf,
                vwc * cap_mult * z_cap5,
            ])
        x1 = np.column_stack(cols1)

        n2 = 9 if self.config.mode == "tp07_00z" else 27
        if use_weather_aux and self.config.use_weather_aux:
            z_wind = self._z_sig(signals, stats, "wind")
            z_cloud = self._z_sig(signals, stats, "cloud")
            z_rh = self._z_sig(signals, stats, "rh")
            cols2 = [
                val * wcold * z_wind, val * wcold * z_cloud, val * wcold * z_rh,
                val * warm * z_wind, val * warm * z_cloud, val * warm * z_rh,
                rdg * wcold * z_wind, rdg * wcold * z_cloud, rdg * wcold * z_rh,
            ]
            if self.config.mode == "diurnal":
                sin_vh, cos_vh = signals["sin_vh"], signals["cos_vh"]
                cols2.extend([
                    val * wcold * cos_vh * z_wind, val * wcold * cos_vh * z_cloud, val * wcold * cos_vh * z_rh,
                    val * warm * cos_vh * z_wind, val * warm * cos_vh * z_cloud, val * warm * cos_vh * z_rh,
                    rdg * cos_vh * z_wind, rdg * cos_vh * z_cloud, rdg * cos_vh * z_rh,
                    val * wcold * sin_vh * z_wind, val * wcold * sin_vh * z_cloud, val * wcold * sin_vh * z_rh,
                    val * warm * sin_vh * z_wind, val * warm * sin_vh * z_cloud, val * warm * sin_vh * z_rh,
                    rdg * sin_vh * z_wind, rdg * sin_vh * z_cloud, rdg * sin_vh * z_rh,
                ])
            x2 = np.column_stack(cols2)
        else:
            x2 = np.zeros((len(val), n2), dtype=np.float64)
        return x1, x2

    def _reg_vectors(self, p1: int, p2: int) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        r1 = [
            cfg.reg_intercept_val, cfg.reg_intercept_rdg,
            cfg.reg_season_1, cfg.reg_season_1, cfg.reg_season_2, cfg.reg_season_2,
            cfg.reg_season_rdg, cfg.reg_season_rdg,
            *([cfg.reg_topo_main] * 11),
            *([cfg.reg_topo_winter] * 11),
        ]
        if p1 > 30:
            r1.extend([
                0.005, 0.008, 0.015, 0.015, 0.02, 0.02,
                0.01, 0.015, 0.02, 0.025,
                *([0.04] * 10),
                *([0.04] * 6),
                *([0.025] * 6),
            ])
        r2 = [
            cfg.reg_wx_cold, cfg.reg_wx_cold, cfg.reg_wx_cold,
            cfg.reg_wx_warm, cfg.reg_wx_warm, cfg.reg_wx_warm,
            cfg.reg_wx_ridge, cfg.reg_wx_ridge, cfg.reg_wx_ridge,
        ]
        if p2 > 9:
            r2.extend([0.03, 0.03, 0.03, 0.05, 0.05, 0.05, 0.06, 0.06, 0.06] * 2)
        return np.asarray(r1[:p1], dtype=np.float64), np.asarray(r2[:p2], dtype=np.float64)

    def _solve_stage(
        self,
        x_mat: np.ndarray,
        base_eta: np.ndarray,
        dz_km: np.ndarray,
        dt: np.ndarray,
        weights: np.ndarray,
        reg_vec: np.ndarray,
    ) -> tuple[np.ndarray, bool, int]:
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0 or len(x_mat) == 0:
            return np.zeros(x_mat.shape[1], dtype=np.float64), True, 0
        hd = float(self.config.huber_delta_c)
        w_norm = weights / w_sum

        def _obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = base_eta + x_mat @ beta
            g_km, dg_deta = self._eta_to_gamma_km(eta)
            r = g_km * dz_km - dt
            q = np.sqrt(1.0 + (r / hd) ** 2)
            loss = float(np.sum(w_norm * hd * (q - 1.0)) + 0.5 * np.sum(reg_vec * (beta ** 2)))
            grad = x_mat.T @ (w_norm * (r / (hd * q)) * dz_km * dg_deta) + reg_vec * beta
            return loss, grad

        res = minimize(
            _obj,
            np.zeros(x_mat.shape[1], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(self.config.max_iter), "ftol": float(self.config.ftol)},
        )
        return np.asarray(res.x, dtype=np.float64), bool(res.success), int(res.nit)

    def _fit_cold_pool_stage(
        self,
        q_pool: np.ndarray,
        x_pool: np.ndarray,
        resid_after_gamma: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        """Fit strictly non-positive `A_pool(x) = -M_p * Q_pool * sigmoid(x_pool @ beta) <= 0`."""
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0 or len(x_pool) == 0:
            return np.zeros(x_pool.shape[1], dtype=np.float64)
        w_norm = weights / w_sum
        hd = float(self.config.huber_delta_c)
        mp = float(self.config.pool_max_c)
        reg = np.full(x_pool.shape[1], float(self.config.reg_pool), dtype=np.float64)
        reg[0] = 0.01

        def _obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
            lin = np.clip(x_pool @ beta, -15.0, 15.0)
            sig = 1.0 / (1.0 + np.exp(-lin))
            a_pool = -mp * q_pool * sig  # strictly in [-mp, 0]
            r = a_pool - resid_after_gamma
            q = np.sqrt(1.0 + (r / hd) ** 2)
            loss = float(np.sum(w_norm * hd * (q - 1.0)) + 0.5 * np.sum(reg * (beta ** 2)))
            da_dlin = -mp * q_pool * sig * (1.0 - sig)
            grad = x_pool.T @ (w_norm * (r / (hd * q)) * da_dlin) + reg * beta
            return loss, grad

        init = np.zeros(x_pool.shape[1], dtype=np.float64)
        init[0] = -2.0  # conservative start near 0 cooling
        res = minimize(_obj, init, jac=True, method="L-BFGS-B", options={"maxiter": 150})
        return np.asarray(res.x, dtype=np.float64)

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
    ) -> AdaptiveLapsePrior:
        t0 = time.monotonic()
        enforce_pure_cpu(max_threads=DEFAULT_MAX_THREADS)
        assert_no_holdout_or_aws_or_test(df_train, label="AdaptiveLapsePrior.fit", forbid_test_split=True)
        check_al03_al04_features(self.feature_names_, head="cold").raise_if_failed()

        obs = pd.to_numeric(df_train["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
        cw = _cell_equal_weights(df_train)
        base_signals = self._extract_raw_signals(df_train)
        self.scale_stats_ = self._fit_scale_stats(base_signals)

        fc_mat, dz_raw = extract_model_matrices(df_train, model_order=model_order)
        dz_mat = np.clip(np.nan_to_num(dz_raw, nan=0.0), -self.config.dz_clip_neg_m, self.config.dz_clip_pos_m)
        avail = np.isfinite(fc_mat)
        pw = np.asarray(prior_weights, dtype=np.float64)
        w_m = avail * pw[None, :]
        w_s = w_m.sum(axis=1, keepdims=True)
        w_norm = np.where(w_s > 0.0, w_m / np.where(w_s > 0.0, w_s, 1.0), 0.0)
        has_any = avail.any(axis=1)
        raw_blend = np.where(has_any, np.nansum(fc_mat * w_norm, axis=1), np.nan)
        dz_blend = np.where(has_any, np.sum(dz_mat * w_norm, axis=1), 0.0)

        # Count independent negative-dz (<-100m) WMO-5 station groups for conservative ridge support shrinkage
        stns = df_train["station_id"].astype(str)
        wmo5 = stns.str.extract(r"(\d{5})")[0].fillna(stns)
        rdg_groups = set(wmo5[dz_blend < -100.0].unique().tolist())
        self.n_ridge_wmo_groups_ = len(rdg_groups)
        self.ridge_support_shrink_ = (
            float(self.n_ridge_wmo_groups_ / (self.n_ridge_wmo_groups_ + float(self.config.ridge_support_k)))
            if self.config.enable_ridge_shrink
            else 1.0
        )

        idx_i, idx_g = list(model_order).index("IFS"), list(model_order).index("GFS")
        has_ifs, has_gfs = bool(np.any(avail[:, idx_i])), bool(np.any(avail[:, idx_g]))
        parts_idx, parts_dz, parts_dt, parts_w = [], [], [], []
        if self.config.train_target_mode == "ifs_only" and has_ifs:
            ix = np.flatnonzero(np.isfinite(obs) & avail[:, idx_i])
            parts_idx.append(ix)
            parts_dz.append(dz_mat[ix, idx_i])
            parts_dt.append(obs[ix] - fc_mat[ix, idx_i])
            parts_w.append(cw[ix])
        elif self.config.train_target_mode == "ifs_gfs_plus_comp" and has_ifs and has_gfs:
            for ok_m, d_m, f_m, a_m in (
                (np.isfinite(obs) & np.isfinite(raw_blend), dz_blend, raw_blend, 0.50),
                (np.isfinite(obs) & avail[:, idx_i], dz_mat[:, idx_i], fc_mat[:, idx_i], 0.25),
                (np.isfinite(obs) & avail[:, idx_g], dz_mat[:, idx_g], fc_mat[:, idx_g], 0.25),
            ):
                ix = np.flatnonzero(ok_m)
                parts_idx.append(ix)
                parts_dz.append(d_m[ix])
                parts_dt.append(obs[ix] - f_m[ix])
                parts_w.append(a_m * cw[ix])
        else:
            ix = np.flatnonzero(np.isfinite(obs) & np.isfinite(raw_blend))
            parts_idx.append(ix)
            parts_dz.append(dz_blend[ix])
            parts_dt.append(obs[ix] - raw_blend[ix])
            parts_w.append(cw[ix])

        all_ix = np.concatenate(parts_idx)
        fit_signals = {k: v[all_ix] for k, v in base_signals.items()}
        dz_1d = np.concatenate(parts_dz)
        dt_1d = np.concatenate(parts_dt)
        w_1d = np.concatenate(parts_w)

        is_valley = (dz_1d > 0.0).astype(np.float64)
        x1, x2 = self._build_design(fit_signals, is_valley, self.scale_stats_, use_weather_aux=self.config.use_weather_aux)
        r1, r2 = self._reg_vectors(x1.shape[1], x2.shape[1])

        dz_km = dz_1d / 1000.0
        anchor_eta = np.full(len(dz_km), self._anchor_logit(), dtype=np.float64)
        self.beta_stage1_, ok1, nit1 = self._solve_stage(x1, anchor_eta, dz_km, dt_1d, w_1d, r1)
        eta1 = anchor_eta + x1 @ self.beta_stage1_
        if self.config.use_weather_aux:
            self.beta_stage2_, ok2, nit2 = self._solve_stage(x2, eta1, dz_km, dt_1d, w_1d, r2)
        else:
            self.beta_stage2_ = np.zeros(x2.shape[1], dtype=np.float64)
            ok2, nit2 = True, 0

        # Stage 3: Independent non-positive Cold-Pool cooling anomaly A_pool(x) <= 0
        if self.config.enable_cold_pool:
            eta_tot = eta1 + x2 @ self.beta_stage2_
            g_km, _ = self._eta_to_gamma_km(eta_tot)
            resid_after_g = dt_1d - g_km * dz_km
            q_pool, x_pool = self._compute_pool_gate_and_features(
                fit_signals, self.scale_stats_, use_weather_aux=self.config.use_weather_aux
            )
            self.beta_pool_ = self._fit_cold_pool_stage(q_pool, x_pool, resid_after_g, w_1d)
        else:
            self.beta_pool_ = np.zeros(0, dtype=np.float64)

        self.is_fitted_ = True
        self.fit_metadata_ = {
            "mode": self.config.mode,
            "n_rows": int(len(df_train)),
            "n_stations": int(stns.nunique()),
            "n_ridge_wmo_groups": self.n_ridge_wmo_groups_,
            "ridge_support_shrink": round(self.ridge_support_shrink_, 4),
            "stage1_converged": ok1,
            "stage1_nit": nit1,
            "stage2_converged": ok2,
            "stage2_nit": nit2,
            "enable_cold_pool": self.config.enable_cold_pool,
            "fit_seconds": round(time.monotonic() - t0, 4),
            "fitted_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        return self

    def predict_pool_anomaly(self, df: pd.DataFrame, *, use_weather_aux: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Return `(a_pool, q_pool)` where `a_pool <= 0` identically."""
        signals = self._extract_raw_signals(df)
        q_pool, x_pool = self._compute_pool_gate_and_features(
            signals, self.scale_stats_, use_weather_aux=bool(use_weather_aux and self.config.use_weather_aux)
        )
        if not self.config.enable_cold_pool or len(self.beta_pool_) == 0:
            return np.zeros(len(df), dtype=np.float64), q_pool
        lin = np.clip(x_pool @ self.beta_pool_, -15.0, 15.0)
        sig = 1.0 / (1.0 + np.exp(-lin))
        a_pool = -float(self.config.pool_max_c) * q_pool * sig
        return a_pool, q_pool

    def apply_prior_arrays(
        self,
        df: pd.DataFrame,
        fc_mat: np.ndarray,
        dz_mat: np.ndarray,
        *,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
        use_weather_aux: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("AdaptiveLapsePrior is not fitted")
        n, m = fc_mat.shape
        signals = self._extract_raw_signals(df)
        anchor = self._anchor_logit()
        use_wx = bool(use_weather_aux and self.config.use_weather_aux)

        x1_v, x2_v = self._build_design(signals, np.ones(n), self.scale_stats_, use_weather_aux=use_wx)
        x1_r, x2_r = self._build_design(signals, np.zeros(n), self.scale_stats_, use_weather_aux=use_wx)
        g_val = self._eta_to_gamma_km(anchor + x1_v @ self.beta_stage1_ + x2_v @ self.beta_stage2_)[0] / 1000.0
        eta_r_delta = x1_r @ self.beta_stage1_ + x2_r @ self.beta_stage2_
        if self.config.enable_ridge_shrink:
            # Conservative ridge shrinkage toward lower winter ridge lapse anchor when independent support is small
            g_rdg_raw = self._eta_to_gamma_km(anchor + self.ridge_support_shrink_ * eta_r_delta)[0] / 1000.0
            wc = signals["wcold"]
            g_rdg = (1.0 - 0.35 * wc) * g_rdg_raw + (0.35 * wc) * np.minimum(g_rdg_raw, 0.0025)
        else:
            g_rdg = self._eta_to_gamma_km(anchor + eta_r_delta)[0] / 1000.0

        if self.config.ridge_winter_gamma_cap is not None:
            wc = signals["wcold"]
            cap_eff = (1.0 - wc) * self.config.gamma_max + wc * float(self.config.ridge_winter_gamma_cap)
            g_rdg = np.minimum(g_rdg, cap_eff)

        dz_clip = np.clip(np.nan_to_num(dz_mat, nan=0.0), -self.config.dz_clip_neg_m, self.config.dz_clip_pos_m)
        gamma_mat = np.where(dz_clip > 0.0, g_val[:, None], g_rdg[:, None])

        if self.config.low_dz_shrink_scale_m > 0.0:
            shrink = np.abs(dz_clip) / (np.abs(dz_clip) + float(self.config.low_dz_shrink_scale_m))
            gamma_mat = shrink * gamma_mat + (1.0 - shrink) * float(self.config.gamma_anchor)

        # Add independent strictly non-positive cold-pool cooling A_pool <= 0 (for valley/basin slots dz >= -50m)
        if self.config.enable_cold_pool and len(self.beta_pool_) > 0:
            a_pool, _ = self.predict_pool_anomaly(df, use_weather_aux=use_wx)
            pool_mat = np.where(dz_clip >= -50.0, a_pool[:, None], 0.0)
        else:
            pool_mat = 0.0

        adj_mat = np.where(np.isfinite(fc_mat), fc_mat + gamma_mat * dz_clip + pool_mat, np.nan)
        avail = np.isfinite(fc_mat)
        pw = np.asarray(prior_weights, dtype=np.float64)
        w = avail * pw[None, :]
        w_sum = w.sum(axis=1)
        has_any = w_sum > 0.0
        y_prior = np.full(n, np.nan, dtype=np.float64)
        y_prior[has_any] = np.nansum(adj_mat[has_any] * w[has_any], axis=1) / w_sum[has_any]
        return y_prior, adj_mat, gamma_mat

    def save(self, path: Path) -> Path:
        payload = {
            "format_version": "tp08_adaptive_lapse_v2",
            "config": asdict(self.config),
            "feature_names": list(self.feature_names_),
            "scale_stats": {k: [float(v[0]), float(v[1])] for k, v in self.scale_stats_.items()},
            "beta_stage1": [float(x) for x in self.beta_stage1_],
            "beta_stage2": [float(x) for x in self.beta_stage2_],
            "beta_pool": [float(x) for x in self.beta_pool_],
            "n_ridge_wmo_groups": int(self.n_ridge_wmo_groups_),
            "ridge_support_shrink": float(self.ridge_support_shrink_),
            "fit_metadata": self.fit_metadata_,
        }
        return atomic_write_json(payload, Path(path))

    @classmethod
    def load(cls, path: Path) -> AdaptiveLapsePrior:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdaptiveLapsePrior:
        """Restore the fitted prior from a decoded artifact."""
        cfg = AdaptiveLapseConfig(**data["config"])
        obj = cls(cfg)
        obj.feature_names_ = list(data["feature_names"])
        obj.scale_stats_ = {k: (float(v[0]), float(v[1])) for k, v in data["scale_stats"].items()}
        obj.beta_stage1_ = np.asarray(data["beta_stage1"], dtype=np.float64)
        obj.beta_stage2_ = np.asarray(data["beta_stage2"], dtype=np.float64)
        obj.beta_pool_ = np.asarray(data.get("beta_pool", []), dtype=np.float64)
        obj.n_ridge_wmo_groups_ = int(data.get("n_ridge_wmo_groups", 0))
        obj.ridge_support_shrink_ = float(data.get("ridge_support_shrink", 1.0))
        obj.fit_metadata_ = dict(data.get("fit_metadata", {}))
        obj.is_fitted_ = True
        return obj
