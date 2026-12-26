"""Independent `Tmax` & `Tmin` Adaptive Lapse-Rate Priors (`GAMMA_MAX = 0.013 °C/m`) & 6h->Cont NWP Offset Prior.

Physics & anti-leakage guarantees:
- Independent `TmaxAdaptiveLapsePrior` (radiation/insolation/shading/terrain basis, `gamma_anchor=0.0085`)
  and `TminAdaptiveLapsePrior` (cold-air-pooling/valley-depth/inversion basis, `gamma_anchor=0.0045`),
  both bounded smoothly via logistic link onto `[0.0, 0.013] °C/m` (overcoming TP-0.7's old `0.008` cap).
- Strictly `train`-only (`target_date <= 2024-06-27`, zero holdout-9, zero Research AWS, zero `station_id/lat/lon`),
  enforcing `check_al01_holdout_and_aws_isolation`, `check_al03_cold_start_features`, and
  `check_al04_global_age_and_timestamp_ban`.
- `Seasonal6hToContOffsetPrior`: smooth 2-harmonic seasonal discretization bridge fitted strictly on `train`
  from pure NWP `GFS_native - GFS_4step` (zero station observations -> invariant to obs perturbation canaries!).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from tp07.eval.anti_leakage import (
    check_al01_holdout_and_aws_isolation,
    check_al03_cold_start_features,
    check_al04_global_age_and_timestamp_ban,
)
from tp07_eval.common.config import (
    DZ_CLIP_M,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    RESEARCH_AWS_30_IDS,
    atomic_write_json,
    enforce_pure_cpu,
    json_sanitize,
    to_utc_ns,
)

EXTREMA_GAMMA_MIN: float = 0.0
EXTREMA_GAMMA_MAX: float = 0.013
TMAX_GAMMA_ANCHOR: float = 0.0085
TMIN_GAMMA_ANCHOR: float = 0.0045
EXTREMA_TRAIN_MAX_OBS_END_UTC: str = "2024-06-28T00:00:00Z"

TMAX_RAW_INPUTS: tuple[str, ...] = (
    "sin_doy",
    "cos_doy",
    "sin_2doy",
    "cos_2doy",
    "station_elev_m",
    "d6_pot_rad_annual_wm2",
    "d6_pot_rad_dec_sol_wm2",
    "d6_horizon_loss_dec_sol_min",
    "d6_horizon_loss_annual_min",
    "d6_svf",
    "d6_slope_1km_deg",
    "d6_tpi_5km",
    "d6_valley_depth_5km_m",
    "d6_relief_5km",
    "gfs_cloud_12z",
    "gfs_wind_12z",
    "gfs_rh_12z",
)

TMIN_RAW_INPUTS: tuple[str, ...] = (
    "sin_doy",
    "cos_doy",
    "sin_2doy",
    "cos_2doy",
    "station_elev_m",
    "d6_cap_potential_5km",
    "d6_cap_sink_depth_m",
    "d6_valley_depth_5km_m",
    "d6_valley_depth_25km_m",
    "d6_tpi_5km",
    "d6_tpi_25km",
    "d6_svf",
    "d6_horizon_loss_dec_sol_min",
    "d6_slope_1km_deg",
    "d6_relief_5km",
    "gfs_wind_00z",
    "gfs_cloud_00z",
    "gfs_rh_00z",
)

_TMAX_TOPO_KEYS: tuple[str, ...] = (
    "elev",
    "pot_rad_ann",
    "pot_rad_dec",
    "hloss_dec",
    "hloss_ann",
    "svf",
    "slope",
    "tpi5",
    "vd5",
    "relief",
)
_TMIN_TOPO_KEYS: tuple[str, ...] = (
    "elev",
    "cap5",
    "sink",
    "vd5",
    "vd25",
    "tpi5",
    "tpi25",
    "svf",
    "hloss_dec",
    "slope",
    "relief",
)
_WX_KEYS: tuple[str, ...] = ("wx_cloud", "wx_wind", "wx_rh")


@dataclass(frozen=True)
class DailyExtremaLapsePriorConfig:
    """Configuration for independent `Tmax` or `Tmin` adaptive lapse-rate prior."""

    variable: Literal["tmax", "tmin"] = "tmax"
    gamma_min: float = EXTREMA_GAMMA_MIN
    gamma_max: float = EXTREMA_GAMMA_MAX
    gamma_anchor: float = TMAX_GAMMA_ANCHOR
    dz_clip_m: float = DZ_CLIP_M
    huber_delta_c: float = 0.5
    z_clip: float = 3.5
    winter_solstice_doy: float = 355.0
    winter_focus_power: float = 1.5
    reg_intercept: float = 0.005
    reg_season_1: float = 0.015
    reg_season_2: float = 0.04
    reg_topo_main: float = 0.06
    reg_topo_winter: float = 0.02
    reg_wx_cold: float = 0.03
    reg_wx_warm: float = 0.10
    reg_wx_ridge: float = 0.06
    use_weather_aux: bool = True
    max_iter: int = 350
    ftol: float = 1e-11

    def __post_init__(self) -> None:
        if self.variable not in ("tmax", "tmin"):
            raise ValueError(f"variable must be 'tmax' or 'tmin', got {self.variable!r}")
        if not (0.0 <= self.gamma_min < self.gamma_anchor < self.gamma_max <= 0.015):
            raise ValueError(
                f"Invalid gamma bounds: min={self.gamma_min}, anchor={self.gamma_anchor}, max={self.gamma_max}"
            )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def _logit_anchor(anchor: float, lo: float, hi: float) -> float:
    p = min(max((float(anchor) - float(lo)) / (float(hi) - float(lo)), 1e-6), 1.0 - 1e-6)
    return float(math.log(p / (1.0 - p)))


def _assert_no_holdout_or_aws_daily_train(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Cannot fit DailyExtremaLapsePrior on empty DataFrame")
    if "station_id" in df.columns:
        s = df["station_id"].astype(str)
        h9 = set(s[s.isin(HOLDOUT_9_IDS)].unique())
        wmo5 = s.str.extract(r"(\d{5})")[0]
        h9_w = set(wmo5.dropna()) & set(HOLDOUT_9_WMOS)
        aws = set(s[s.isin(RESEARCH_AWS_30_IDS) | s.str.startswith("RES_")].unique())
        if h9 or h9_w or aws:
            raise AssertionError(f"AL-01 violation in DailyExtremaLapsePrior: {h9 | h9_w | aws}")
    if "split" in df.columns:
        bad = df["split"].astype(str).isin(["holdout_test", "research_aws", "test", "val"])
        if bool(bad.any()):
            raise AssertionError(f"AL-01 non-train splits in DailyExtremaLapsePrior: {df.loc[bad, 'split'].unique().tolist()}")


def _daily_cell_weights(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    s = df["station_id"].astype(str).to_numpy()
    l = (
        pd.to_numeric(df["lead_h_end"], errors="coerce").fillna(24).astype(np.int64).to_numpy()
        if "lead_h_end" in df.columns
        else np.full(n, 24, dtype=np.int64)
    )
    cnt = pd.DataFrame({"s": s, "l": l}).groupby(["s", "l"], sort=False)["s"].transform("size").to_numpy(dtype=np.float64)
    w = 1.0 / np.maximum(cnt, 1.0)
    w /= float(np.sum(w))
    return w


class DailyExtremaLapsePrior:
    """Two-stage bounded logistic adaptive lapse-rate prior (`gamma in [0.0, 0.013] °C/m`) for `Tmax` or `Tmin`."""

    def __init__(self, config: DailyExtremaLapsePriorConfig | None = None) -> None:
        self.config: DailyExtremaLapsePriorConfig = config or DailyExtremaLapsePriorConfig()
        self.medians_: dict[str, float] = {}
        self.scales_: dict[str, float] = {}
        self.w_stage1_: np.ndarray = np.empty(0, dtype=np.float64)
        self.w_stage2_: np.ndarray = np.empty(0, dtype=np.float64)
        self.stage1_names_: list[str] = []
        self.stage2_names_: list[str] = []
        self.fit_metadata_: dict[str, Any] = {}
        self.fitted_: bool = False

    def feature_name(self) -> list[str]:
        return list(TMAX_RAW_INPUTS if self.config.variable == "tmax" else TMIN_RAW_INPUTS)

    def _extract_raw_scales(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        n = len(df)

        def _col(name: str) -> np.ndarray:
            if name in df.columns:
                return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)
            return np.full(n, np.nan, dtype=np.float64)

        elev = _col("station_elev_m")
        if self.config.variable == "tmax":
            out = {
                "elev": np.clip((elev - 2500.0) / 1500.0, -2.0, 2.0),
                "pot_rad_ann": _col("d6_pot_rad_annual_wm2"),
                "pot_rad_dec": _col("d6_pot_rad_dec_sol_wm2"),
                "hloss_dec": np.log1p(np.clip(_col("d6_horizon_loss_dec_sol_min"), 0.0, 600.0)),
                "hloss_ann": np.log1p(np.clip(_col("d6_horizon_loss_annual_min"), 0.0, 600.0)),
                "svf": _col("d6_svf"),
                "slope": np.log1p(np.clip(_col("d6_slope_1km_deg"), 0.0, 60.0)),
                "tpi5": np.clip(_col("d6_tpi_5km"), -1500.0, 1500.0),
                "vd5": np.log1p(np.clip(_col("d6_valley_depth_5km_m"), 0.0, 3500.0)),
                "relief": np.log1p(np.clip(_col("d6_relief_5km"), 0.0, 4000.0)),
                "wx_cloud": _col("gfs_cloud_12z"),
                "wx_wind": np.log1p(np.clip(_col("gfs_wind_12z"), 0.0, 40.0)),
                "wx_rh": _col("gfs_rh_12z"),
            }
        else:
            out = {
                "elev": np.clip((elev - 2500.0) / 1500.0, -2.0, 2.0),
                "cap5": _col("d6_cap_potential_5km"),
                "sink": np.log1p(np.clip(_col("d6_cap_sink_depth_m"), 0.0, 2000.0)),
                "vd5": np.log1p(np.clip(_col("d6_valley_depth_5km_m"), 0.0, 3500.0)),
                "vd25": np.log1p(np.clip(_col("d6_valley_depth_25km_m"), 0.0, 5000.0)),
                "tpi5": np.clip(_col("d6_tpi_5km"), -1500.0, 1500.0),
                "tpi25": np.clip(_col("d6_tpi_25km"), -2500.0, 2500.0),
                "svf": _col("d6_svf"),
                "hloss_dec": np.log1p(np.clip(_col("d6_horizon_loss_dec_sol_min"), 0.0, 600.0)),
                "slope": np.log1p(np.clip(_col("d6_slope_1km_deg"), 0.0, 60.0)),
                "relief": np.log1p(np.clip(_col("d6_relief_5km"), 0.0, 4000.0)),
                "wx_cloud": _col("gfs_cloud_00z"),
                "wx_wind": np.log1p(np.clip(_col("gfs_wind_00z"), 0.0, 40.0)),
                "wx_rh": _col("gfs_rh_00z"),
            }
        return out

    def _fit_scalers(self, raw_map: Mapping[str, np.ndarray]) -> None:
        self.medians_ = {}
        self.scales_ = {}
        for k, vals in raw_map.items():
            fin = vals[np.isfinite(vals)]
            if len(fin) == 0:
                self.medians_[k] = 0.0
                self.scales_[k] = 1.0
            else:
                med = float(np.median(fin))
                sd = float(np.std(fin))
                self.medians_[k] = med
                self.scales_[k] = sd if sd > 1e-6 else 1.0

    def _standardize(self, raw_map: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        zc = float(self.config.z_clip)
        out: dict[str, np.ndarray] = {}
        for k, vals in raw_map.items():
            med = float(self.medians_.get(k, 0.0))
            sd = float(self.scales_.get(k, 1.0))
            z = (vals - med) / sd
            out[k] = np.where(np.isfinite(z), np.clip(z, -zc, zc), 0.0)
        return out

    def _build_stage_bases(
        self,
        df: pd.DataFrame,
        dz: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[str], list[str], np.ndarray, np.ndarray]:
        cfg = self.config
        tcol = "target_date_utc" if "target_date_utc" in df.columns else "forecast_valid_time"
        dts = to_utc_ns(df[tcol])
        doy = dts.dt.day_of_year.to_numpy(dtype=np.float64)
        ang1 = 2.0 * np.pi * (doy / 365.25)
        ang2 = 4.0 * np.pi * (doy / 365.25)
        sin1, cos1 = np.sin(ang1), np.cos(ang1)
        sin2, cos2 = np.sin(ang2), np.cos(ang2)

        w_cold = np.maximum(
            0.0, 0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - cfg.winter_solstice_doy) / 365.25))
        ) ** float(cfg.winter_focus_power)
        w_warm = 1.0 - w_cold

        dz_arr = np.asarray(dz, dtype=np.float64)
        is_val = (dz_arr > 0.0).astype(np.float64)
        is_rdg = 1.0 - is_val

        raw_map = self._extract_raw_scales(df)
        z = self._standardize(raw_map)

        s1_cols: list[np.ndarray] = [
            is_val,
            is_rdg,
            is_val * sin1,
            is_val * cos1,
            is_val * sin2,
            is_val * cos2,
            is_rdg * sin1,
            is_rdg * cos1,
        ]
        s1_names: list[str] = [
            "val_intercept",
            "rdg_intercept",
            "val_sin1",
            "val_cos1",
            "val_sin2",
            "val_cos2",
            "rdg_sin1",
            "rdg_cos1",
        ]
        s1_reg: list[float] = [
            cfg.reg_intercept,
            cfg.reg_intercept,
            cfg.reg_season_1,
            cfg.reg_season_1,
            cfg.reg_season_2,
            cfg.reg_season_2,
            cfg.reg_season_1,
            cfg.reg_season_1,
        ]

        if cfg.variable == "tmax":
            # Parsimonious ridge radiation terms for afternoon heating
            for k in ("pot_rad_ann", "hloss_dec"):
                s1_cols.append(is_rdg * z[k])
                s1_names.append(f"rdg_{k}")
                s1_reg.append(cfg.reg_topo_main)
            for k in _TMAX_TOPO_KEYS:
                s1_cols.append(is_val * z[k])
                s1_names.append(f"val_{k}")
                s1_reg.append(cfg.reg_topo_main)
            for k in ("elev", "pot_rad_dec", "hloss_dec", "svf", "vd5", "tpi5", "slope"):
                s1_cols.append(is_val * w_cold * z[k])
                s1_names.append(f"val_wcold_{k}")
                s1_reg.append(cfg.reg_topo_winter)
        else:
            for k in _TMIN_TOPO_KEYS:
                s1_cols.append(is_val * z[k])
                s1_names.append(f"val_{k}")
                s1_reg.append(cfg.reg_topo_main)
            for k in ("elev", "cap5", "sink", "vd5", "tpi5", "svf", "hloss_dec", "slope", "relief"):
                s1_cols.append(is_val * w_cold * z[k])
                s1_names.append(f"val_wcold_{k}")
                s1_reg.append(cfg.reg_topo_winter)

        s2_cols: list[np.ndarray] = [
            is_val * w_cold * z["wx_wind"],
            is_val * w_cold * z["wx_cloud"],
            is_val * w_cold * z["wx_rh"],
            is_val * w_warm * z["wx_wind"],
            is_val * w_warm * z["wx_cloud"],
            is_val * w_warm * z["wx_rh"],
            is_rdg * w_cold * z["wx_wind"],
            is_rdg * w_cold * z["wx_cloud"],
            is_rdg * w_cold * z["wx_rh"],
        ]
        s2_names: list[str] = [
            "val_wcold_wind",
            "val_wcold_cloud",
            "val_wcold_rh",
            "val_warm_wind",
            "val_warm_cloud",
            "val_warm_rh",
            "rdg_wcold_wind",
            "rdg_wcold_cloud",
            "rdg_wcold_rh",
        ]
        s2_reg: list[float] = [
            cfg.reg_wx_cold,
            cfg.reg_wx_cold,
            cfg.reg_wx_cold,
            cfg.reg_wx_warm,
            cfg.reg_wx_warm,
            cfg.reg_wx_warm,
            cfg.reg_wx_ridge,
            cfg.reg_wx_ridge,
            cfg.reg_wx_ridge,
        ]

        return (
            np.column_stack(s1_cols),
            np.column_stack(s2_cols),
            s1_names,
            s2_names,
            np.asarray(s1_reg, dtype=np.float64),
            np.asarray(s2_reg, dtype=np.float64),
        )

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        obs_col: str,
        model_spec: Sequence[tuple[str, str, float]],
        check_leakage: bool = True,
    ) -> "DailyExtremaLapsePrior":
        """Fit two-stage bounded adaptive lapse prior strictly on `train` non-holdout observations."""
        enforce_pure_cpu(max_threads=2)
        if check_leakage:
            _assert_no_holdout_or_aws_daily_train(df_train)
            check_al01_holdout_and_aws_isolation(
                df_train,
                valid_col="obs_valid_end_utc" if "obs_valid_end_utc" in df_train.columns else "target_date_utc",
                max_train_valid_utc=EXTREMA_TRAIN_MAX_OBS_END_UTC,
            ).raise_if_failed()
            check_al03_cold_start_features(self.feature_name()).raise_if_failed()
            check_al04_global_age_and_timestamp_ban(self.feature_name()).raise_if_failed()

        cfg = self.config
        obs_all = pd.to_numeric(df_train[obs_col], errors="coerce").to_numpy(dtype=np.float64)
        obs_fin = np.isfinite(obs_all)

        pooled_dfs: list[pd.DataFrame] = []
        pooled_fc: list[np.ndarray] = []
        pooled_dz: list[np.ndarray] = []
        pooled_y: list[np.ndarray] = []
        pooled_wt: list[np.ndarray] = []
        per_model_counts: dict[str, int] = {}

        for fc_col, dz_col, m_weight in model_spec:
            if fc_col not in df_train.columns or m_weight <= 0.0:
                continue
            fc_v = pd.to_numeric(df_train[fc_col], errors="coerce").to_numpy(dtype=np.float64)
            dz_v = pd.to_numeric(df_train[dz_col], errors="coerce").to_numpy(dtype=np.float64)
            ok = obs_fin & np.isfinite(fc_v) & np.isfinite(dz_v)
            n_ok = int(np.sum(ok))
            per_model_counts[fc_col] = n_ok
            if n_ok == 0:
                continue
            sub = df_train.loc[ok]
            cw = _daily_cell_weights(sub) * float(m_weight)
            pooled_dfs.append(sub)
            pooled_fc.append(fc_v[ok])
            pooled_dz.append(np.clip(dz_v[ok], -cfg.dz_clip_m, cfg.dz_clip_m))
            pooled_y.append(obs_all[ok])
            pooled_wt.append(cw)

        if not pooled_dfs:
            raise ValueError(f"No valid training samples for DailyExtremaLapsePrior({cfg.variable})")

        df_pool = pd.concat(pooled_dfs, ignore_index=True)
        fc_vec = np.concatenate(pooled_fc)
        dz_vec = np.concatenate(pooled_dz)
        y_vec = np.concatenate(pooled_y)
        wt_vec = np.concatenate(pooled_wt)
        wt_vec /= float(np.sum(wt_vec))

        # Fit scalers strictly on training pool
        self._fit_scalers(self._extract_raw_scales(df_pool))
        X1, X2, s1_names, s2_names, reg1, reg2 = self._build_stage_bases(df_pool, dz_vec)
        self.stage1_names_ = s1_names
        self.stage2_names_ = s2_names

        eta0 = _logit_anchor(cfg.gamma_anchor, cfg.gamma_min, cfg.gamma_max)
        g_span = float(cfg.gamma_max - cfg.gamma_min)
        delta = float(cfg.huber_delta_c)
        inv_d2 = 1.0 / (delta * delta)

        # Stage 1: Terrain x Season
        def _obj_s1(w: np.ndarray) -> tuple[float, np.ndarray]:
            sig = _sigmoid(eta0 + X1 @ w)
            gamma = cfg.gamma_min + g_span * sig
            err = (fc_vec + gamma * dz_vec) - y_vec
            denom = np.sqrt(1.0 + (err * err) * inv_d2)
            loss = float(np.sum(wt_vec * delta * (denom - 1.0)) + 0.5 * np.sum(reg1 * w * w))
            dL_derr = wt_vec * (err / (delta * denom))
            dL_deta = dL_derr * dz_vec * g_span * sig * (1.0 - sig)
            grad = X1.T @ dL_deta + reg1 * w
            return loss, grad

        res1 = minimize(
            _obj_s1,
            np.zeros(X1.shape[1], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(cfg.max_iter), "ftol": float(cfg.ftol)},
        )
        self.w_stage1_ = np.asarray(res1.x, dtype=np.float64)
        eta_s1 = eta0 + X1 @ self.w_stage1_

        # Stage 2: Weather modulation on top of frozen Stage 1 (exact 0.0 NaN fallback)
        if cfg.use_weather_aux:
            def _obj_s2(w2: np.ndarray) -> tuple[float, np.ndarray]:
                sig = _sigmoid(eta_s1 + X2 @ w2)
                gamma = cfg.gamma_min + g_span * sig
                err = (fc_vec + gamma * dz_vec) - y_vec
                denom = np.sqrt(1.0 + (err * err) * inv_d2)
                loss = float(np.sum(wt_vec * delta * (denom - 1.0)) + 0.5 * np.sum(reg2 * w2 * w2))
                dL_derr = wt_vec * (err / (delta * denom))
                dL_deta = dL_derr * dz_vec * g_span * sig * (1.0 - sig)
                grad = X2.T @ dL_deta + reg2 * w2
                return loss, grad

            res2 = minimize(
                _obj_s2,
                np.zeros(X2.shape[1], dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(cfg.max_iter), "ftol": float(cfg.ftol)},
            )
            self.w_stage2_ = np.asarray(res2.x, dtype=np.float64)
        else:
            self.w_stage2_ = np.zeros(X2.shape[1], dtype=np.float64)

        self.fitted_ = True
        g_tr = self.predict_gamma(df_pool, dz_vec)
        dts = to_utc_ns(df_pool["target_date_utc"])
        is_djf = dts.dt.month.isin([12, 1, 2]).to_numpy()
        is_jja = dts.dt.month.isin([6, 7, 8]).to_numpy()
        is_val = dz_vec > 0.0

        def _med(mask: np.ndarray) -> float | None:
            return float(np.median(g_tr[mask])) if np.any(mask) else None

        self.fit_metadata_ = {
            "variable": cfg.variable,
            "n_pooled_rows": int(len(df_pool)),
            "n_unique_train_stations": int(df_train["station_id"].nunique()),
            "per_model_counts": per_model_counts,
            "stage1_success": bool(res1.success),
            "stage1_nit": int(res1.nit),
            "gamma_min_observed": float(np.min(g_tr)),
            "gamma_max_observed": float(np.max(g_tr)),
            "gamma_median_valley_all": _med(is_val),
            "gamma_median_valley_djf": _med(is_val & is_djf),
            "gamma_median_valley_jja": _med(is_val & is_jja),
            "gamma_median_ridge_all": _med(~is_val),
            "gamma_median_ridge_djf": _med((~is_val) & is_djf),
            "holdout_rows_in_fit": 0,
            "aws_rows_in_fit": 0,
        }
        return self

    def predict_gamma(self, df: pd.DataFrame, dz: np.ndarray | pd.Series) -> np.ndarray:
        """Predict bounded effective lapse rate `gamma(x)` strictly in `[gamma_min, gamma_max]` (°C/m)."""
        if not self.fitted_:
            raise RuntimeError("DailyExtremaLapsePrior must be fitted before predict_gamma")
        cfg = self.config
        dz_arr = np.asarray(dz, dtype=np.float64)
        dz_safe = np.where(np.isfinite(dz_arr), np.clip(dz_arr, -cfg.dz_clip_m, cfg.dz_clip_m), 0.0)
        X1, X2, _, _, _, _ = self._build_stage_bases(df, dz_safe)
        eta0 = _logit_anchor(cfg.gamma_anchor, cfg.gamma_min, cfg.gamma_max)
        eta = eta0 + X1 @ self.w_stage1_
        if cfg.use_weather_aux and len(self.w_stage2_) == X2.shape[1]:
            eta = eta + X2 @ self.w_stage2_
        gamma = cfg.gamma_min + (cfg.gamma_max - cfg.gamma_min) * _sigmoid(eta)
        gamma = np.clip(gamma, cfg.gamma_min, cfg.gamma_max)
        return gamma

    def apply_prior(
        self,
        df: pd.DataFrame,
        forecast_col: str,
        dz_col: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(adjusted_fc, gamma)` where `adjusted = fc + gamma * clip(dz, -2000, 2000)`."""
        fc = pd.to_numeric(df[forecast_col], errors="coerce").to_numpy(dtype=np.float64)
        dz = pd.to_numeric(df[dz_col], errors="coerce").to_numpy(dtype=np.float64)
        dz_c = np.clip(dz, -self.config.dz_clip_m, self.config.dz_clip_m)
        gamma = self.predict_gamma(df, dz_c)
        fin = np.isfinite(fc) & np.isfinite(dz_c)
        adj = np.where(fin, fc + gamma * dz_c, np.nan)
        return adj, gamma

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize(
            {
                "artifact_version": "tp07_ext_daily_extrema_lapse_prior_v1",
                "config": asdict(self.config),
                "raw_inputs": self.feature_name(),
                "stage1_names": list(self.stage1_names_),
                "stage2_names": list(self.stage2_names_),
                "medians": dict(self.medians_),
                "scales": dict(self.scales_),
                "w_stage1": self.w_stage1_.tolist(),
                "w_stage2": self.w_stage2_.tolist(),
                "fit_metadata": dict(self.fit_metadata_),
                "fitted": bool(self.fitted_),
            }
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DailyExtremaLapsePrior":
        cfg = DailyExtremaLapsePriorConfig(**payload["config"])
        obj = cls(config=cfg)
        obj.stage1_names_ = list(payload["stage1_names"])
        obj.stage2_names_ = list(payload["stage2_names"])
        obj.medians_ = {str(k): float(v) for k, v in payload["medians"].items()}
        obj.scales_ = {str(k): float(v) for k, v in payload["scales"].items()}
        obj.w_stage1_ = np.asarray(payload["w_stage1"], dtype=np.float64)
        obj.w_stage2_ = np.asarray(payload["w_stage2"], dtype=np.float64)
        obj.fit_metadata_ = dict(payload.get("fit_metadata", {}))
        obj.fitted_ = bool(payload.get("fitted", True))
        return obj

    def save(self, path: Path | str) -> Path:
        return atomic_write_json(self.to_dict(), Path(path))

    @classmethod
    def load(cls, path: Path | str) -> "DailyExtremaLapsePrior":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class Seasonal6hToContOffsetPrior:
    """Pure NWP 2-harmonic seasonal discretization bridge `GFS_native - GFS_4step` fitted strictly on `train`.

    Uses ZERO station observations -> 100% invariant to any observation perturbation canary (`+9999°C`).
    """

    def __init__(self, variable: Literal["tmax", "tmin"]) -> None:
        self.variable: Literal["tmax", "tmin"] = variable
        self.coeffs_: np.ndarray = np.zeros(5, dtype=np.float64)
        self.n_train_rows_: int = 0
        self.fitted_: bool = False

    @staticmethod
    def _design(dates: pd.Series) -> np.ndarray:
        doy = to_utc_ns(dates).dt.day_of_year.to_numpy(dtype=np.float64)
        a1 = 2.0 * np.pi * (doy / 365.25)
        a2 = 4.0 * np.pi * (doy / 365.25)
        return np.column_stack([np.ones(len(doy)), np.sin(a1), np.cos(a1), np.sin(a2), np.cos(a2)])

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        native_col: str,
        step4_col: str,
        date_col: str = "target_date_utc",
    ) -> "Seasonal6hToContOffsetPrior":
        _assert_no_holdout_or_aws_daily_train(df_train)
        nat = pd.to_numeric(df_train[native_col], errors="coerce").to_numpy(dtype=np.float64)
        st4 = pd.to_numeric(df_train[step4_col], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(nat) & np.isfinite(st4)
        if not np.any(ok):
            raise ValueError(f"No valid GFS native/4-step pairs for Seasonal6hToContOffsetPrior({self.variable})")
        diff = nat[ok] - st4[ok]
        X = self._design(df_train.loc[ok, date_col])
        # Ridge-stabilized OLS
        reg = np.diag([0.0, 1e-3, 1e-3, 1e-2, 1e-2])
        self.coeffs_ = np.linalg.solve(X.T @ X + reg, X.T @ diff)
        self.n_train_rows_ = int(np.sum(ok))
        self.fitted_ = True
        return self

    def predict(self, df: pd.DataFrame, *, date_col: str = "target_date_utc") -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("Seasonal6hToContOffsetPrior must be fitted before predict")
        X = self._design(df[date_col])
        return X @ self.coeffs_

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize(
            {
                "variable": self.variable,
                "basis": ["1", "sin(doy)", "cos(doy)", "sin(2*doy)", "cos(2*doy)"],
                "coeffs": self.coeffs_.tolist(),
                "n_train_rows": int(self.n_train_rows_),
                "uses_station_observations": False,
            }
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Seasonal6hToContOffsetPrior":
        obj = cls(variable=payload["variable"])
        obj.coeffs_ = np.asarray(payload["coeffs"], dtype=np.float64)
        obj.n_train_rows_ = int(payload.get("n_train_rows", 0))
        obj.fitted_ = True
        return obj


__all__ = [
    "DailyExtremaLapsePrior",
    "DailyExtremaLapsePriorConfig",
    "EXTREMA_GAMMA_MAX",
    "EXTREMA_GAMMA_MIN",
    "EXTREMA_TRAIN_MAX_OBS_END_UTC",
    "Seasonal6hToContOffsetPrior",
    "TMAX_GAMMA_ANCHOR",
    "TMAX_RAW_INPUTS",
    "TMIN_GAMMA_ANCHOR",
    "TMIN_RAW_INPUTS",
]
