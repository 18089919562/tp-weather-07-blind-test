"""Diurnal-Aware Terrain x Microclimate x Season Adaptive Lapse-Rate Prior for M2 Track B.

Extends TP-0.7's `AdaptiveLapsePrior` to the full diurnal cycle (`00Z/06Z/12Z/18Z` UTC = `08/14/20/02` BJT)
without modifying any read-only legacy `tp07` code:
- Raises upper logistic bound from `0.008` to `0.012 °C/m` (`12.0 °C/km`, anchor `0.006 °C/m` => `anchor_logit = 0.0`)
  to cure evening `12Z` valley lapse-rate saturation (`~10.3 °C/km` empirical on the Tibetan Plateau).
- Stage 1 (54 basis terms): seasonal + cyclic diurnal (`cos_vh`, `sin_vh`) valley/ridge baselines,
  year-round & winter valley terrain terms, plus diurnal x terrain and winter x diurnal x terrain interactions.
- Stage 2 (18 basis terms): original 9 weather aux terms + 9 diurnal `cos_vh`-modulated weather aux terms
  capturing the verified sign reversal of cloud/wind modulation between morning (`00Z`) cold-pool breakup
  and afternoon/evening (`12Z`) radiative heating suppression — with exact `0.0` fallback on `NaN` weather aux.
- Strictly enforces `_assert_no_holdout_or_aws_rows(df_train)`, `check_al03_cold_start_features`,
  `check_al04_global_age_and_timestamp_ban`, and pure RFC 8259 JSON serialization (zero pickle).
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

from tp07.common.checksums import sha256_file
from tp07.eval.anti_leakage import (
    check_al03_cold_start_features,
    check_al04_global_age_and_timestamp_ban,
)
from tp07.models.adaptive_lapse import (
    LAPSE_TOPO_INPUT_FEATURES,
    LAPSE_WX_INPUT_FEATURES,
    _SCALE_KEYS,
    _assert_no_holdout_or_aws_rows,
    _cell_equal_weights,
    _extract_wide_matrices,
    _has_wide_model_cols,
    _resolve_1d_dz,
    _resolve_doy,
    _resolve_station_elev,
)

from tp07_eval.common.config import (
    DEFAULT_MAX_THREADS,
    DZ_CLIP_M,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
    atomic_write_json,
    enforce_pure_cpu,
    to_utc_ns,
)

GAMMA_MIN_DIURNAL: float = 0.0
GAMMA_MAX_DIURNAL: float = 0.012       # 12.0 C/km (cures 0.008 saturation at 12Z)
GAMMA_ANCHOR_DIURNAL: float = 0.006    # exact midpoint -> anchor_logit == 0.0
DIURNAL_LAPSE_FORMAT_VERSION: str = "tp07_diurnal_adaptive_lapse_v1"
DEFAULT_DIURNAL_PRIOR_FILENAME: str = "diurnal_adaptive_lapse.json"

DIURNAL_TOPO_INPUT_FEATURES: tuple[str, ...] = (
    *LAPSE_TOPO_INPUT_FEATURES,
    "sin_valid_hour",
    "cos_valid_hour",
)
DIURNAL_ALLOWED_INPUT_FEATURES: tuple[str, ...] = (
    *DIURNAL_TOPO_INPUT_FEATURES,
    *LAPSE_WX_INPUT_FEATURES,
)

_DIURNAL_STAGE1_BASIS_NAMES: tuple[str, ...] = (
    # 1. Base seasonal + diurnal intercepts (16)
    "val_intercept",
    "rdg_intercept",
    "val_sin1",
    "val_cos1",
    "val_sin2",
    "val_cos2",
    "rdg_sin1",
    "rdg_cos1",
    "val_cos_vh",
    "val_sin_vh",
    "val_cos_vh_sin1",
    "val_cos_vh_cos1",
    "val_cos_vh_wcold",
    "rdg_cos_vh",
    "rdg_sin_vh",
    "rdg_cos_vh_cos1",
    # 2. Year-round valley terrain (11)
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
    # 3. Cold-season valley terrain (11)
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
    # 4. Diurnal x valley terrain (10)
    "val_cos_vh_elev",
    "val_cos_vh_relief",
    "val_cos_vh_vd5",
    "val_cos_vh_slope_in_deep",
    "val_cos_vh_shallow_hi_basin",
    "val_cos_vh_tpi5",
    "val_cos_vh_svf",
    "val_cos_vh_hloss",
    "val_cos_vh_cap5",
    "val_cos_vh_sink",
    # 5. Cold-season x diurnal x valley terrain (6)
    "val_wcold_cos_vh_elev",
    "val_wcold_cos_vh_relief",
    "val_wcold_cos_vh_vd5",
    "val_wcold_cos_vh_shallow_hi_basin",
    "val_wcold_cos_vh_svf",
    "val_wcold_cos_vh_cap5",
)

_DIURNAL_STAGE2_BASIS_NAMES: tuple[str, ...] = (
    # Original 9 weather terms
    "val_wcold_wind",
    "val_wcold_cloud",
    "val_wcold_rh",
    "val_warm_wind",
    "val_warm_cloud",
    "val_warm_rh",
    "rdg_wcold_wind",
    "rdg_wcold_cloud",
    "rdg_wcold_rh",
    # Diurnal cos_vh-modulated 9 weather terms
    "val_wcold_cos_vh_wind",
    "val_wcold_cos_vh_cloud",
    "val_wcold_cos_vh_rh",
    "val_warm_cos_vh_wind",
    "val_warm_cos_vh_cloud",
    "val_warm_cos_vh_rh",
    "rdg_cos_vh_wind",
    "rdg_cos_vh_cloud",
    "rdg_cos_vh_rh",
)

assert len(_DIURNAL_STAGE1_BASIS_NAMES) == 54
assert len(_DIURNAL_STAGE2_BASIS_NAMES) == 18


@dataclass(frozen=True)
class DiurnalAdaptiveLapseConfig:
    """Hyperparameters and physical bounds for `DiurnalAdaptiveLapsePrior`."""

    gamma_min: float = GAMMA_MIN_DIURNAL
    gamma_max: float = GAMMA_MAX_DIURNAL
    gamma_anchor: float = GAMMA_ANCHOR_DIURNAL
    dz_clip_m: float = DZ_CLIP_M
    huber_delta_c: float = 0.5
    reg_intercept_val: float = 0.005
    reg_intercept_rdg: float = 0.005
    reg_season_1: float = 0.015
    reg_season_2: float = 0.04
    reg_season_rdg: float = 0.015
    reg_diurnal_val_cos: float = 0.005
    reg_diurnal_sin: float = 0.02
    reg_diurnal_val_season: float = 0.015
    reg_diurnal_val_wcold: float = 0.02
    reg_diurnal_rdg_cos: float = 0.01
    reg_diurnal_rdg_season: float = 0.02
    reg_topo_main: float = 0.06
    reg_topo_winter: float = 0.015
    reg_topo_diurnal: float = 0.04
    reg_topo_winter_diurnal: float = 0.025
    reg_wx_cold: float = 0.03
    reg_wx_warm: float = 0.08
    reg_wx_ridge: float = 0.06
    reg_wx_cold_diurnal: float = 0.03
    reg_wx_warm_diurnal: float = 0.05
    reg_wx_ridge_diurnal: float = 0.06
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


def _resolve_diurnal_harmonics(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract cyclic `(sin_valid_hour, cos_valid_hour)` cleanly snapping floating-point `~1e-16` to `0.0`."""
    for col in ("forecast_valid_time", "valid", "valid_time_utc", "forecast_valid_time_utc"):
        if col in df.columns:
            ts = to_utc_ns(df[col])
            vh = ts.dt.hour.to_numpy(dtype=np.float64) + ts.dt.minute.to_numpy(dtype=np.float64) / 60.0
            h_ang = 2.0 * np.pi * vh / 24.0
            sin_vh = np.where(np.abs(np.sin(h_ang)) < 1e-12, 0.0, np.sin(h_ang))
            cos_vh = np.where(np.abs(np.cos(h_ang)) < 1e-12, 0.0, np.cos(h_ang))
            return sin_vh.astype(np.float64), cos_vh.astype(np.float64)
    for col in ("valid_hour_utc", "valid_hour"):
        if col in df.columns:
            vh = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            h_ang = 2.0 * np.pi * vh / 24.0
            sin_vh = np.where(np.abs(np.sin(h_ang)) < 1e-12, 0.0, np.sin(h_ang))
            cos_vh = np.where(np.abs(np.cos(h_ang)) < 1e-12, 0.0, np.cos(h_ang))
            return sin_vh.astype(np.float64), cos_vh.astype(np.float64)
    if "sin_valid_hour" in df.columns and "cos_valid_hour" in df.columns:
        s = pd.to_numeric(df["sin_valid_hour"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        c = pd.to_numeric(df["cos_valid_hour"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
        return np.where(np.abs(s) < 1e-12, 0.0, s), np.where(np.abs(c) < 1e-12, 0.0, c)
    n = len(df)
    return np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)


class DiurnalAdaptiveLapsePrior:
    """Diurnal-aware Terrain x Microclimate x Season Adaptive Lapse-Rate Prior (`gamma in [0.0, 0.012]` C/m)."""

    def __init__(self, config: DiurnalAdaptiveLapseConfig | None = None, **kwargs: Any) -> None:
        if config is not None and kwargs:
            raise ValueError("Pass either `config` or keyword arguments, not both")
        self.config: DiurnalAdaptiveLapseConfig = (
            config if config is not None else DiurnalAdaptiveLapseConfig(**kwargs)
        )
        self.feature_names_: list[str] = list(
            DIURNAL_ALLOWED_INPUT_FEATURES if self.config.use_weather_aux else DIURNAL_TOPO_INPUT_FEATURES
        )
        self.scale_stats_: dict[str, tuple[float, float]] = {}
        self.beta_stage1_: np.ndarray = np.zeros(len(_DIURNAL_STAGE1_BASIS_NAMES), dtype=np.float64)
        self.beta_stage2_: np.ndarray = np.zeros(len(_DIURNAL_STAGE2_BASIS_NAMES), dtype=np.float64)
        self.fit_metadata_: dict[str, Any] = {}
        self.artifact_sha256_: str | None = None
        self.is_fitted_: bool = False

    def feature_name(self) -> list[str]:
        """Return strictly allowed physical/cyclic input feature names (AL-03/AL-04 compliant)."""
        return list(self.feature_names_)

    def _anchor_logit(self) -> float:
        cfg = self.config
        p = (cfg.gamma_anchor - cfg.gamma_min) / (cfg.gamma_max - cfg.gamma_min)
        p = float(np.clip(p, 1e-6, 1.0 - 1e-6))
        return math.log(p / (1.0 - p))

    def _eta_to_gamma_km(self, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        span_km = (cfg.gamma_max - cfg.gamma_min) * 1000.0
        lo_km = cfg.gamma_min * 1000.0
        sig = 1.0 / (1.0 + np.exp(-np.clip(eta, -20.0, 20.0)))
        g_km = lo_km + span_km * sig
        dg_deta = span_km * sig * (1.0 - sig)
        return g_km, dg_deta

    def _extract_raw_signals(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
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
        sin_vh, cos_vh = _resolve_diurnal_harmonics(df)

        def _col(name: str) -> np.ndarray:
            if name not in df.columns:
                return np.full(n, np.nan, dtype=np.float64)
            return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)

        elev = _resolve_station_elev(df)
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
            "wcold": wcold,
            "sin_vh": sin_vh,
            "cos_vh": cos_vh,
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
        val = np.asarray(is_valley, dtype=np.float64)
        rdg = 1.0 - val
        sin1 = signals["sin1"]
        cos1 = signals["cos1"]
        sin2 = signals["sin2"]
        cos2 = signals["cos2"]
        wcold = signals["wcold"]
        warm = 1.0 - wcold
        sin_vh = signals["sin_vh"]
        cos_vh = signals["cos_vh"]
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

        depth_score = 0.5 * (z_relief + z_vd5)
        deep_gate = 1.0 / (1.0 + np.exp(-np.clip(2.0 * depth_score, -20.0, 20.0)))
        shallow_gate = 1.0 - deep_gate
        shallow_hi_basin = shallow_gate * elev_p * (0.5 + 0.5 * np.tanh(z_svf))
        slope_in_deep = deep_gate * z_slope
        slope_in_shallow = shallow_gate * z_slope

        val_cos_vh = val * cos_vh
        val_wcold = val * wcold
        val_wcold_cos_vh = val_wcold * cos_vh

        x1 = np.column_stack(
            [
                # 1. Base seasonal + diurnal intercepts (16)
                val,
                rdg,
                val * sin1,
                val * cos1,
                val * sin2,
                val * cos2,
                rdg * sin1,
                rdg * cos1,
                val_cos_vh,
                val * sin_vh,
                val_cos_vh * sin1,
                val_cos_vh * cos1,
                val_wcold_cos_vh,
                rdg * cos_vh,
                rdg * sin_vh,
                rdg * cos_vh * cos1,
                # 2. Year-round valley terrain (11)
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
                # 3. Cold-season valley terrain (11)
                val_wcold * z_elev,
                val_wcold * z_relief,
                val_wcold * z_vd5,
                val_wcold * slope_in_deep,
                val_wcold * slope_in_shallow,
                val_wcold * shallow_hi_basin,
                val_wcold * z_tpi5,
                val_wcold * z_svf,
                val_wcold * z_hloss,
                val_wcold * z_cap5,
                val_wcold * z_sink,
                # 4. Diurnal x valley terrain (10)
                val_cos_vh * z_elev,
                val_cos_vh * z_relief,
                val_cos_vh * z_vd5,
                val_cos_vh * slope_in_deep,
                val_cos_vh * shallow_hi_basin,
                val_cos_vh * z_tpi5,
                val_cos_vh * z_svf,
                val_cos_vh * z_hloss,
                val_cos_vh * z_cap5,
                val_cos_vh * z_sink,
                # 5. Cold-season x diurnal x valley terrain (6)
                val_wcold_cos_vh * z_elev,
                val_wcold_cos_vh * z_relief,
                val_wcold_cos_vh * z_vd5,
                val_wcold_cos_vh * shallow_hi_basin,
                val_wcold_cos_vh * z_svf,
                val_wcold_cos_vh * z_cap5,
            ]
        )
        assert x1.shape[1] == len(_DIURNAL_STAGE1_BASIS_NAMES)

        if use_weather_aux and self.config.use_weather_aux:
            z_wind = _z("wind")
            z_cloud = _z("cloud")
            z_rh = _z("rh")
            val_warm = val * warm
            val_warm_cos_vh = val_warm * cos_vh
            rdg_wcold = rdg * wcold
            rdg_cos_vh = rdg * cos_vh
            x2 = np.column_stack(
                [
                    val_wcold * z_wind,
                    val_wcold * z_cloud,
                    val_wcold * z_rh,
                    val_warm * z_wind,
                    val_warm * z_cloud,
                    val_warm * z_rh,
                    rdg_wcold * z_wind,
                    rdg_wcold * z_cloud,
                    rdg_wcold * z_rh,
                    val_wcold_cos_vh * z_wind,
                    val_wcold_cos_vh * z_cloud,
                    val_wcold_cos_vh * z_rh,
                    val_warm_cos_vh * z_wind,
                    val_warm_cos_vh * z_cloud,
                    val_warm_cos_vh * z_rh,
                    rdg_cos_vh * z_wind,
                    rdg_cos_vh * z_cloud,
                    rdg_cos_vh * z_rh,
                ]
            )
            assert x2.shape[1] == len(_DIURNAL_STAGE2_BASIS_NAMES)
        else:
            x2 = np.zeros((len(val), len(_DIURNAL_STAGE2_BASIS_NAMES)), dtype=np.float64)

        return x1, x2

    def _stage1_reg_vector(self) -> np.ndarray:
        cfg = self.config
        base = np.array(
            [
                cfg.reg_intercept_val,
                cfg.reg_intercept_rdg,
                cfg.reg_season_1,
                cfg.reg_season_1,
                cfg.reg_season_2,
                cfg.reg_season_2,
                cfg.reg_season_rdg,
                cfg.reg_season_rdg,
                cfg.reg_diurnal_val_cos,
                cfg.reg_diurnal_sin,
                cfg.reg_diurnal_val_season,
                cfg.reg_diurnal_val_season,
                cfg.reg_diurnal_val_wcold,
                cfg.reg_diurnal_rdg_cos,
                cfg.reg_diurnal_sin,
                cfg.reg_diurnal_rdg_season,
            ],
            dtype=np.float64,
        )
        topo_main = np.full(11, cfg.reg_topo_main, dtype=np.float64)
        topo_win = np.full(11, cfg.reg_topo_winter, dtype=np.float64)
        topo_diur = np.full(10, cfg.reg_topo_diurnal, dtype=np.float64)
        topo_win_diur = np.full(6, cfg.reg_topo_winter_diurnal, dtype=np.float64)
        vec = np.concatenate([base, topo_main, topo_win, topo_diur, topo_win_diur])
        assert vec.shape == (len(_DIURNAL_STAGE1_BASIS_NAMES),)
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
                cfg.reg_wx_cold_diurnal,
                cfg.reg_wx_cold_diurnal,
                cfg.reg_wx_cold_diurnal,
                cfg.reg_wx_warm_diurnal,
                cfg.reg_wx_warm_diurnal,
                cfg.reg_wx_warm_diurnal,
                cfg.reg_wx_ridge_diurnal,
                cfg.reg_wx_ridge_diurnal,
                cfg.reg_wx_ridge_diurnal,
            ],
            dtype=np.float64,
        )
        assert vec.shape == (len(_DIURNAL_STAGE2_BASIS_NAMES),)
        return vec

    def _solve_stage(
        self,
        x_mat: np.ndarray,
        base_eta: np.ndarray,
        dz_km: np.ndarray,
        delta_t: np.ndarray,
        weights: np.ndarray,
        reg_vec: np.ndarray,
    ) -> tuple[np.ndarray, bool, int]:
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0 or x_mat.shape[0] == 0:
            return np.zeros(x_mat.shape[1], dtype=np.float64), True, 0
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
        return np.asarray(res.x, dtype=np.float64), bool(res.success), int(res.nit)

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
    ) -> DiurnalAdaptiveLapsePrior:
        """Fit two-stage regularized `DiurnalAdaptiveLapsePrior` strictly on non-holdout `train_fit` rows."""
        t0 = time.monotonic()
        enforce_pure_cpu(max_threads=DEFAULT_MAX_THREADS)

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
        self.beta_stage1_, ok1, nit1 = self._solve_stage(
            x1, anchor_eta, dz_km, dt_1d, w_1d, self._stage1_reg_vector()
        )
        eta1 = anchor_eta + x1 @ self.beta_stage1_
        if self.config.use_weather_aux:
            self.beta_stage2_, ok2, nit2 = self._solve_stage(
                x2, eta1, dz_km, dt_1d, w_1d, self._stage2_reg_vector()
            )
        else:
            self.beta_stage2_ = np.zeros(len(_DIURNAL_STAGE2_BASIS_NAMES), dtype=np.float64)
            ok2, nit2 = True, 0

        idx_val_sin = _DIURNAL_STAGE1_BASIS_NAMES.index("val_sin_vh")
        idx_rdg_sin = _DIURNAL_STAGE1_BASIS_NAMES.index("rdg_sin_vh")

        self.is_fitted_ = True
        self.fit_metadata_ = {
            "n_input_rows": int(len(df_train)),
            "n_fit_examples": int(len(dz_1d)),
            "n_stations": int(df_train["station_id"].astype(str).nunique())
            if "station_id" in df_train.columns
            else None,
            "resolved_train_mode": resolved_mode,
            "stage1_n_terms": len(_DIURNAL_STAGE1_BASIS_NAMES),
            "stage2_n_terms": len(_DIURNAL_STAGE2_BASIS_NAMES),
            "stage1_converged": bool(ok1),
            "stage1_nit": int(nit1),
            "stage2_converged": bool(ok2),
            "stage2_nit": int(nit2),
            "beta_val_sin_vh": float(self.beta_stage1_[idx_val_sin]),
            "beta_rdg_sin_vh": float(self.beta_stage1_[idx_rdg_sin]),
            "gamma_min": float(self.config.gamma_min),
            "gamma_max": float(self.config.gamma_max),
            "gamma_anchor": float(self.config.gamma_anchor),
            "anchor_logit": float(self._anchor_logit()),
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
            raise RuntimeError("DiurnalAdaptiveLapsePrior must be fitted or loaded before prediction")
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
        """Predict effective lapse rate `gamma` strictly in `[gamma_min, gamma_max]` (`[0.0, 0.012]` C/m)."""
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
        _, dz_mat, _, _ = _extract_wide_matrices(
            df,
            model_order=model_order,
            prior_weights=np.ones(len(model_order)),
            dz_clip_m=self.config.dz_clip_m,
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
        """Apply `DiurnalAdaptiveLapsePrior` to `(N, M)` `raw` and `dz` matrices (duck-typed with M1 T2)."""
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
            df,
            model_order=model_order,
            prior_weights=prior_weights,
            dz_clip_m=self.config.dz_clip_m,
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
        if not self.is_fitted_:
            raise RuntimeError("Cannot serialize an unfitted DiurnalAdaptiveLapsePrior")
        return {
            "format_version": DIURNAL_LAPSE_FORMAT_VERSION,
            "config": asdict(self.config),
            "feature_names": list(self.feature_names_),
            "scale_stats": {k: [float(v[0]), float(v[1])] for k, v in self.scale_stats_.items()},
            "stage1_basis_names": list(_DIURNAL_STAGE1_BASIS_NAMES),
            "beta_stage1": [float(x) for x in self.beta_stage1_.tolist()],
            "stage2_basis_names": list(_DIURNAL_STAGE2_BASIS_NAMES),
            "beta_stage2": [float(x) for x in self.beta_stage2_.tolist()],
            "fit_metadata": dict(self.fit_metadata_),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DiurnalAdaptiveLapsePrior:
        if payload.get("format_version") != DIURNAL_LAPSE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported format_version={payload.get('format_version')!r}; "
                f"expected {DIURNAL_LAPSE_FORMAT_VERSION!r}"
            )
        cfg = DiurnalAdaptiveLapseConfig(**dict(payload["config"]))
        obj = cls(config=cfg)
        obj.feature_names_ = [str(f) for f in payload["feature_names"]]
        check_al03_cold_start_features(obj.feature_names_).raise_if_failed()
        check_al04_global_age_and_timestamp_ban(obj.feature_names_).raise_if_failed()

        obj.scale_stats_ = {
            str(k): (float(v[0]), float(v[1])) for k, v in dict(payload["scale_stats"]).items()
        }
        b1 = np.asarray(payload["beta_stage1"], dtype=np.float64)
        b2 = np.asarray(payload["beta_stage2"], dtype=np.float64)
        if b1.shape != (len(_DIURNAL_STAGE1_BASIS_NAMES),) or b2.shape != (len(_DIURNAL_STAGE2_BASIS_NAMES),):
            raise ValueError(f"Coefficient shape mismatch: stage1={b1.shape}, stage2={b2.shape}")
        obj.beta_stage1_ = b1
        obj.beta_stage2_ = b2
        obj.fit_metadata_ = dict(payload.get("fit_metadata", {}))
        obj.is_fitted_ = True
        return obj

    def save(self, path: str | Path, *, allow_tmp: bool = True) -> Path:
        p = Path(path)
        dest = p if p.suffix.lower() == ".json" else (p / DEFAULT_DIURNAL_PRIOR_FILENAME)
        atomic_write_json(self.to_dict(), dest, allow_tmp=allow_tmp)
        self.artifact_sha256_ = sha256_file(dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> DiurnalAdaptiveLapsePrior:
        p = Path(path)
        src = p / DEFAULT_DIURNAL_PRIOR_FILENAME if p.is_dir() else p
        if not src.is_file():
            raise FileNotFoundError(f"DiurnalAdaptiveLapsePrior artifact not found: {src}")
        payload = json.loads(src.read_text(encoding="utf-8"))
        obj = cls.from_dict(payload)
        obj.artifact_sha256_ = sha256_file(src)
        return obj


__all__ = [
    "DEFAULT_DIURNAL_PRIOR_FILENAME",
    "DIURNAL_ALLOWED_INPUT_FEATURES",
    "DIURNAL_LAPSE_FORMAT_VERSION",
    "DIURNAL_TOPO_INPUT_FEATURES",
    "DiurnalAdaptiveLapseConfig",
    "DiurnalAdaptiveLapsePrior",
    "GAMMA_ANCHOR_DIURNAL",
    "GAMMA_MAX_DIURNAL",
    "GAMMA_MIN_DIURNAL",
]
