"""Bounded Terrain-Exposure & Diurnal `TerrainWindPrior` for M3 Feature F8 (10m Wind Speed).

Physical formulation (strictly `train`-only, zero holdout/AWS/station_id/lat/lon):
    w_hat_prior(w_fc, x) = max(0.0, a(x) * w_fc + b(x))
where:
    a(x) = a_min + (a_max - a_min) * sigmoid(eta_a0 + Phi(x) @ beta_a)  in [0.35, 2.00]
    b(x) = b_min + (b_max - b_min) * sigmoid(eta_b0 + Phi(x) @ beta_b)  in [-1.50, 2.50] m/s

Fitted via deterministic pure-CPU L-BFGS-B minimizing cell-equal weighted pseudo-Huber loss
(delta = 1.0 m/s) + structured L2 ridge penalty over model-agnostic pooled IFS (65%) + GFS (35%)
training observations (`split == 'train'`, `valid_time <= 2024-06-27`, zero holdout/AWS).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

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
    TRAIN_VALID_MAX_UTC,
    atomic_write_json,
    enforce_pure_cpu,
    json_sanitize,
    to_utc_ns,
)

WIND_PRIOR_ARTIFACT_VERSION: str = "tp07_ext_wind_prior_v1"

# Strict physical allowlist (verified against AL-03 / AL-04: zero station_id/lat/lon/timestamps/*_age/D8)
WIND_PRIOR_RAW_INPUTS: tuple[str, ...] = (
    "sin_doy",
    "cos_doy",
    "sin_valid_hour",
    "cos_valid_hour",
    "d6_svf",
    "d6_tpi_1km",
    "d6_tpi_5km",
    "d6_tpi_25km",
    "d6_slope_1km_deg",
    "d6_valley_depth_1km_m",
    "d6_valley_depth_5km_m",
    "d6_valley_depth_25km_m",
    "d6_ridge_dist_km",
    "dz_model_m",
    "station_elev_m",
    "d6_lc_forest_1km",
    "d6_lc_built_1km",
)

_TERRAIN_STD_KEYS: tuple[str, ...] = (
    "svf",
    "tpi1",
    "tpi5",
    "tpi25",
    "slope",
    "vd1",
    "vd5",
    "vd25",
    "ridge",
    "dz",
    "elev",
    "forest",
    "built",
)

WIND_PRIOR_BASIS_NAMES: tuple[str, ...] = (
    # Cyclic (6)
    "intercept",
    "sin_doy",
    "cos_doy",
    "sin_valid_hour",
    "cos_valid_hour",
    "cos_vh_x_cos_doy",
    # Standardized bounded terrain / roughness / elevation (13)
    "z_svf",
    "z_tpi1",
    "z_tpi5",
    "z_tpi25",
    "z_slope",
    "z_vd1",
    "z_vd5",
    "z_vd25",
    "z_ridge",
    "z_dz",
    "z_elev",
    "z_forest",
    "z_built",
    # Diurnal x terrain interactions (3)
    "cos_vh_x_z_svf",
    "cos_vh_x_z_vd5",
    "cos_vh_x_z_dz",
)


@dataclass(frozen=True)
class TerrainWindPriorConfig:
    """Hyperparameters and physical bounds for `TerrainWindPrior`."""

    a_min: float = 0.35
    a_max: float = 2.00
    a_anchor: float = 1.00
    b_min: float = -1.50
    b_max: float = 2.50
    b_anchor: float = 0.00
    dz_clip_m: float = DZ_CLIP_M
    huber_delta_ms: float = 1.0
    z_clip: float = 3.5
    reg_intercept: float = 0.005
    reg_cyc: float = 0.015
    reg_topo: float = 0.05
    ifs_pool_weight: float = 0.65
    gfs_pool_weight: float = 0.35
    pure_multiplicative: bool = False
    max_iter: int = 350
    ftol: float = 1e-11

    def __post_init__(self) -> None:
        if not (0.0 < self.a_min < self.a_anchor < self.a_max):
            raise ValueError(
                f"Expected 0 < a_min ({self.a_min}) < a_anchor ({self.a_anchor}) < a_max ({self.a_max})"
            )
        if not (self.b_min < self.b_anchor < self.b_max):
            raise ValueError(
                f"Expected b_min ({self.b_min}) < b_anchor ({self.b_anchor}) < b_max ({self.b_max})"
            )
        if self.huber_delta_ms <= 0.0:
            raise ValueError(f"huber_delta_ms must be > 0, got {self.huber_delta_ms}")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _logit_anchor(anchor: float, lo: float, hi: float) -> float:
    p = (float(anchor) - float(lo)) / (float(hi) - float(lo))
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return float(math.log(p / (1.0 - p)))


def _assert_no_holdout_or_aws_train_df(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Cannot fit TerrainWindPrior on empty DataFrame")
    if "station_id" in df.columns:
        s = df["station_id"].astype(str)
        bad_h9 = set(s[s.isin(HOLDOUT_9_IDS)].unique())
        wmo5 = s.str.extract(r"(\d{5})")[0]
        bad_wmo = set(wmo5.dropna()) & set(HOLDOUT_9_WMOS)
        bad_aws = set(s[s.isin(RESEARCH_AWS_30_IDS) | s.str.startswith("RES_")].unique())
        if bad_h9 or bad_wmo or bad_aws:
            raise AssertionError(
                f"TerrainWindPrior AL-01 violation: holdout={sorted(bad_h9 | bad_wmo)}, aws={sorted(bad_aws)[:5]}"
            )
    if "split" in df.columns:
        bad_sp = df["split"].astype(str).isin(["holdout_test", "research_aws", "test", "val"])
        if bool(bad_sp.any()):
            raise AssertionError(
                f"TerrainWindPrior AL-01 violation: non-train split rows found: {df.loc[bad_sp, 'split'].unique().tolist()}"
            )


def _extract_raw_terrain_dict(df: pd.DataFrame, dz: np.ndarray) -> dict[str, np.ndarray]:
    n = len(df)

    def _col(name: str) -> np.ndarray:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)
        return np.full(n, np.nan, dtype=np.float64)

    elev = _col("station_elev_m")
    if np.all(np.isnan(elev)):
        elev = _col("elevation")
        dem = _col("d6_dem_30m_elevation_m")
        elev = np.where(np.isfinite(elev), elev, dem)

    dz_arr = np.asarray(dz, dtype=np.float64)
    return {
        "svf": np.clip((_col("d6_svf") - 0.90) / 0.10, -2.0, 1.0),
        "tpi1": np.clip(_col("d6_tpi_1km") / 100.0, -3.0, 3.0),
        "tpi5": np.clip(_col("d6_tpi_5km") / 300.0, -3.0, 3.0),
        "tpi25": np.clip(_col("d6_tpi_25km") / 800.0, -3.0, 3.0),
        "slope": np.log1p(np.clip(_col("d6_slope_1km_deg"), 0.0, 60.0)),
        "vd1": np.log1p(np.clip(_col("d6_valley_depth_1km_m"), 0.0, 1500.0)),
        "vd5": np.log1p(np.clip(_col("d6_valley_depth_5km_m"), 0.0, 3500.0)),
        "vd25": np.log1p(np.clip(_col("d6_valley_depth_25km_m"), 0.0, 5000.0)),
        "ridge": np.log1p(np.clip(_col("d6_ridge_dist_km"), 0.0, 50.0)),
        "dz": np.clip(dz_arr / 1000.0, -2.0, 2.0),
        "elev": np.clip((elev - 2500.0) / 1500.0, -1.5, 1.5),
        "forest": np.clip(_col("d6_lc_forest_1km"), 0.0, 1.0),
        "built": np.clip(_col("d6_lc_built_1km"), 0.0, 1.0),
    }


def _extract_cyclic_time(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "forecast_valid_time" in df.columns:
        vts = to_utc_ns(df["forecast_valid_time"])
    elif "valid" in df.columns:
        vts = to_utc_ns(df["valid"])
    else:
        raise KeyError("TerrainWindPrior requires 'forecast_valid_time' (or 'valid') column")
    doy = vts.dt.day_of_year.to_numpy(dtype=np.float64)
    vh = (
        vts.dt.hour.to_numpy(dtype=np.float64)
        + vts.dt.minute.to_numpy(dtype=np.float64) / 60.0
    )
    ang_doy = 2.0 * np.pi * (doy / 365.25)
    ang_vh = 2.0 * np.pi * (vh / 24.0)
    return np.sin(ang_doy), np.cos(ang_doy), np.sin(ang_vh), np.cos(ang_vh)


def _cell_equal_weights(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    scol = "station_id" if "station_id" in df.columns else "station"
    lcol = "forecast_lead_hours" if "forecast_lead_hours" in df.columns else "lead"
    s = df[scol].astype(str).to_numpy()
    l = pd.to_numeric(df[lcol], errors="coerce").fillna(24).astype(np.int64).to_numpy() if lcol in df.columns else np.full(n, 24, dtype=np.int64)
    cnt = pd.DataFrame({"s": s, "l": l}).groupby(["s", "l"], sort=False)["s"].transform("size").to_numpy(dtype=np.float64)
    w = 1.0 / np.maximum(cnt, 1.0)
    w /= float(np.sum(w))
    return w


class TerrainWindPrior:
    """Smooth bounded multiplicative + additive 10m wind speed prior (`w_hat >= 0`)."""

    def __init__(self, config: TerrainWindPriorConfig | None = None) -> None:
        self.config: TerrainWindPriorConfig = config or TerrainWindPriorConfig()
        self.medians_: dict[str, float] = {}
        self.scales_: dict[str, float] = {}
        self.beta_a_: np.ndarray = np.zeros(len(WIND_PRIOR_BASIS_NAMES), dtype=np.float64)
        self.beta_b_: np.ndarray = np.zeros(len(WIND_PRIOR_BASIS_NAMES), dtype=np.float64)
        self.fit_metadata_: dict[str, Any] = {}
        self.fitted_: bool = False

    def feature_name(self) -> list[str]:
        return list(WIND_PRIOR_RAW_INPUTS)

    def _reg_vector(self) -> np.ndarray:
        cfg = self.config
        reg = np.full(len(WIND_PRIOR_BASIS_NAMES), float(cfg.reg_topo), dtype=np.float64)
        reg[0] = float(cfg.reg_intercept)
        reg[1:6] = float(cfg.reg_cyc)
        return reg

    def _fit_scalers(self, raw_dict: Mapping[str, np.ndarray]) -> None:
        self.medians_ = {}
        self.scales_ = {}
        for k in _TERRAIN_STD_KEYS:
            vals = raw_dict[k]
            fin = vals[np.isfinite(vals)]
            if len(fin) == 0:
                self.medians_[k] = 0.0
                self.scales_[k] = 1.0
            else:
                med = float(np.median(fin))
                sd = float(np.std(fin))
                self.medians_[k] = med
                self.scales_[k] = sd if sd > 1e-6 else 1.0

    def _build_basis(self, df: pd.DataFrame, dz: np.ndarray) -> np.ndarray:
        n = len(df)
        sin_doy, cos_doy, sin_vh, cos_vh = _extract_cyclic_time(df)
        raw_t = _extract_raw_terrain_dict(df, dz)
        z_clip = float(self.config.z_clip)

        z_map: dict[str, np.ndarray] = {}
        for k in _TERRAIN_STD_KEYS:
            arr = raw_t[k]
            med = float(self.medians_.get(k, 0.0))
            sd = float(self.scales_.get(k, 1.0))
            z = (arr - med) / sd
            z = np.where(np.isfinite(z), np.clip(z, -z_clip, z_clip), 0.0)
            z_map[k] = z

        cols = [
            np.ones(n, dtype=np.float64),
            sin_doy,
            cos_doy,
            sin_vh,
            cos_vh,
            cos_vh * cos_doy,
            *[z_map[k] for k in _TERRAIN_STD_KEYS],
            cos_vh * z_map["svf"],
            cos_vh * z_map["vd5"],
            cos_vh * z_map["dz"],
        ]
        return np.column_stack(cols)

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        obs_col: str = "obs_wind_ms",
        model_spec: Sequence[tuple[str, str, float]] | None = None,
        check_leakage: bool = True,
    ) -> "TerrainWindPrior":
        """Fit strictly on `train` non-holdout observations pooling IFS (65%) + GFS (35%) by default.

        `model_spec`: sequence of `(fc_wind_col, dz_col, pool_weight)`.
        """
        enforce_pure_cpu(max_threads=2)
        if check_leakage:
            _assert_no_holdout_or_aws_train_df(df_train)
            check_al01_holdout_and_aws_isolation(
                df_train,
                valid_col="forecast_valid_time",
                max_train_valid_utc=TRAIN_VALID_MAX_UTC,
            ).raise_if_failed()
            check_al03_cold_start_features(WIND_PRIOR_RAW_INPUTS).raise_if_failed()
            check_al04_global_age_and_timestamp_ban(WIND_PRIOR_RAW_INPUTS).raise_if_failed()

        cfg = self.config
        if model_spec is None:
            model_spec = (
                ("w_IFS", "dz_IFS", float(cfg.ifs_pool_weight)),
                ("w_GFS", "dz_GFS", float(cfg.gfs_pool_weight)),
            )

        obs_all = pd.to_numeric(df_train[obs_col], errors="coerce").to_numpy(dtype=np.float64)
        obs_fin = np.isfinite(obs_all) & (obs_all >= 0.0)

        # Gather pooled training rows across specified models
        pooled_dfs: list[pd.DataFrame] = []
        pooled_w_fc: list[np.ndarray] = []
        pooled_dz: list[np.ndarray] = []
        pooled_y: list[np.ndarray] = []
        pooled_wt: list[np.ndarray] = []
        per_model_counts: dict[str, int] = {}

        for fc_col, dz_col, m_weight in model_spec:
            if fc_col not in df_train.columns or m_weight <= 0.0:
                continue
            w_fc = pd.to_numeric(df_train[fc_col], errors="coerce").to_numpy(dtype=np.float64)
            dz_v = (
                pd.to_numeric(df_train[dz_col], errors="coerce").to_numpy(dtype=np.float64)
                if dz_col in df_train.columns
                else np.zeros(len(df_train), dtype=np.float64)
            )
            ok = obs_fin & np.isfinite(w_fc) & (w_fc >= 0.0)
            n_ok = int(np.sum(ok))
            per_model_counts[fc_col] = n_ok
            if n_ok == 0:
                continue
            sub = df_train.loc[ok]
            cw = _cell_equal_weights(sub) * float(m_weight)
            pooled_dfs.append(sub)
            pooled_w_fc.append(w_fc[ok])
            pooled_dz.append(np.where(np.isfinite(dz_v[ok]), dz_v[ok], 0.0))
            pooled_y.append(obs_all[ok])
            pooled_wt.append(cw)

        if not pooled_dfs:
            raise ValueError(f"No valid training samples found for TerrainWindPrior (model_spec={model_spec})")

        df_pool = pd.concat(pooled_dfs, ignore_index=True)
        w_fc_vec = np.concatenate(pooled_w_fc)
        dz_vec = np.concatenate(pooled_dz)
        y_vec = np.concatenate(pooled_y)
        wt_vec = np.concatenate(pooled_wt)
        wt_vec /= float(np.sum(wt_vec))

        # Fit scalers strictly on pooled training set
        raw_t = _extract_raw_terrain_dict(df_pool, dz_vec)
        self._fit_scalers(raw_t)
        Phi = self._build_basis(df_pool, dz_vec)
        n_feat = Phi.shape[1]

        eta_a0 = _logit_anchor(cfg.a_anchor, cfg.a_min, cfg.a_max)
        eta_b0 = _logit_anchor(cfg.b_anchor, cfg.b_min, cfg.b_max)
        a_span = float(cfg.a_max - cfg.a_min)
        b_span = float(cfg.b_max - cfg.b_min)
        delta = float(cfg.huber_delta_ms)
        inv_d2 = 1.0 / (delta * delta)
        reg = self._reg_vector()

        if cfg.pure_multiplicative:
            def _loss_and_grad_mult(theta: np.ndarray) -> tuple[float, np.ndarray]:
                sig_a = _sigmoid(eta_a0 + Phi @ theta)
                a = cfg.a_min + a_span * sig_a
                pred = a * w_fc_vec
                err = pred - y_vec
                denom = np.sqrt(1.0 + (err * err) * inv_d2)
                loss = float(np.sum(wt_vec * delta * (denom - 1.0)) + 0.5 * np.sum(reg * theta * theta))
                dL_dpred = wt_vec * (err / (delta * denom))
                dL_deta_a = dL_dpred * w_fc_vec * a_span * sig_a * (1.0 - sig_a)
                grad_a = Phi.T @ dL_deta_a + reg * theta
                return loss, grad_a

            res = minimize(
                _loss_and_grad_mult,
                np.zeros(n_feat, dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(cfg.max_iter), "ftol": float(cfg.ftol)},
            )
            self.beta_a_ = np.asarray(res.x, dtype=np.float64)
            self.beta_b_ = np.zeros(n_feat, dtype=np.float64)
        else:
            def _loss_and_grad_both(theta: np.ndarray) -> tuple[float, np.ndarray]:
                ba = theta[:n_feat]
                bb = theta[n_feat:]
                sig_a = _sigmoid(eta_a0 + Phi @ ba)
                sig_b = _sigmoid(eta_b0 + Phi @ bb)
                a = cfg.a_min + a_span * sig_a
                b = cfg.b_min + b_span * sig_b
                lin = a * w_fc_vec + b
                pos = lin > 0.0
                pred = np.where(pos, lin, 0.0)
                err = pred - y_vec
                denom = np.sqrt(1.0 + (err * err) * inv_d2)
                loss = float(
                    np.sum(wt_vec * delta * (denom - 1.0))
                    + 0.5 * np.sum(reg * ba * ba)
                    + 0.5 * np.sum(reg * bb * bb)
                )
                dL_dlin = np.where(pos, wt_vec * (err / (delta * denom)), 0.0)
                dL_deta_a = dL_dlin * w_fc_vec * a_span * sig_a * (1.0 - sig_a)
                dL_deta_b = dL_dlin * b_span * sig_b * (1.0 - sig_b)
                grad_a = Phi.T @ dL_deta_a + reg * ba
                grad_b = Phi.T @ dL_deta_b + reg * bb
                return loss, np.concatenate([grad_a, grad_b])

            res = minimize(
                _loss_and_grad_both,
                np.zeros(2 * n_feat, dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(cfg.max_iter), "ftol": float(cfg.ftol)},
            )
            self.beta_a_ = np.asarray(res.x[:n_feat], dtype=np.float64)
            self.beta_b_ = np.asarray(res.x[n_feat:], dtype=np.float64)

        self.fitted_ = True
        a_tr, b_tr = self.predict_scale_offset(df_pool, dz_vec)
        self.fit_metadata_ = {
            "n_pooled_rows": int(len(df_pool)),
            "n_unique_train_stations": int(df_train["station_id"].nunique()) if "station_id" in df_train.columns else 0,
            "per_model_counts": per_model_counts,
            "optimizer_success": bool(res.success),
            "optimizer_nit": int(res.nit),
            "optimizer_fun": float(res.fun),
            "train_a_min": float(np.min(a_tr)),
            "train_a_median": float(np.median(a_tr)),
            "train_a_max": float(np.max(a_tr)),
            "train_b_min": float(np.min(b_tr)),
            "train_b_median": float(np.median(b_tr)),
            "train_b_max": float(np.max(b_tr)),
            "holdout_rows_in_fit": 0,
            "aws_rows_in_fit": 0,
        }
        return self

    def predict_scale_offset(
        self,
        df: pd.DataFrame,
        dz: np.ndarray | pd.Series,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict bounded `(a(x), b(x))` vectors for `df` and model-specific `dz`."""
        if not self.fitted_:
            raise RuntimeError("TerrainWindPrior must be fitted before calling predict_scale_offset")
        cfg = self.config
        dz_arr = np.asarray(dz, dtype=np.float64)
        Phi = self._build_basis(df, np.where(np.isfinite(dz_arr), dz_arr, 0.0))
        eta_a0 = _logit_anchor(cfg.a_anchor, cfg.a_min, cfg.a_max)
        a = cfg.a_min + (cfg.a_max - cfg.a_min) * _sigmoid(eta_a0 + Phi @ self.beta_a_)
        if cfg.pure_multiplicative:
            b = np.zeros(len(df), dtype=np.float64)
        else:
            eta_b0 = _logit_anchor(cfg.b_anchor, cfg.b_min, cfg.b_max)
            b = cfg.b_min + (cfg.b_max - cfg.b_min) * _sigmoid(eta_b0 + Phi @ self.beta_b_)
        return a, b

    def apply_prior(
        self,
        df: pd.DataFrame,
        forecast_col: str,
        dz_col: str | None = None,
    ) -> np.ndarray:
        """Apply bounded wind prior to a single model's forecast column, strictly clipped `>= 0.0`."""
        w_fc = pd.to_numeric(df[forecast_col], errors="coerce").to_numpy(dtype=np.float64)
        dz_arr = (
            pd.to_numeric(df[dz_col], errors="coerce").to_numpy(dtype=np.float64)
            if (dz_col is not None and dz_col in df.columns)
            else np.zeros(len(df), dtype=np.float64)
        )
        a, b = self.predict_scale_offset(df, dz_arr)
        fin = np.isfinite(w_fc)
        adj = np.where(fin, np.maximum(0.0, a * w_fc + b), np.nan)
        assert not np.any(adj[np.isfinite(adj)] < 0.0), "TerrainWindPrior produced negative wind!"
        return adj

    def apply_prior_arrays(
        self,
        df: pd.DataFrame,
        raw_wind_mat: np.ndarray,
        dz_mat: np.ndarray,
        prior_weights: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply prior per model column and compute weighted multi-model wind prior `y_prior_wind >= 0`."""
        raw = np.asarray(raw_wind_mat, dtype=np.float64)
        dzs = np.asarray(dz_mat, dtype=np.float64)
        n_rows, n_models = raw.shape
        pw = np.asarray(prior_weights, dtype=np.float64)
        if pw.shape != (n_models,):
            raise ValueError(f"prior_weights shape {pw.shape} != ({n_models},)")

        adj_mat = np.full((n_rows, n_models), np.nan, dtype=np.float64)
        scale_mat = np.full((n_rows, n_models), np.nan, dtype=np.float64)
        offset_mat = np.full((n_rows, n_models), np.nan, dtype=np.float64)

        for j in range(n_models):
            a_j, b_j = self.predict_scale_offset(df, dzs[:, j])
            fin_j = np.isfinite(raw[:, j])
            scale_mat[:, j] = a_j
            offset_mat[:, j] = b_j
            adj_mat[:, j] = np.where(fin_j, np.maximum(0.0, a_j * raw[:, j] + b_j), np.nan)

        fin = np.isfinite(adj_mat)
        w_eff = np.where(fin, pw[None, :], 0.0)
        w_sum = np.sum(w_eff, axis=1)
        num = np.sum(np.where(fin, adj_mat * w_eff, 0.0), axis=1)
        y_prior = np.where(w_sum > 0.0, np.maximum(0.0, num / np.where(w_sum > 0.0, w_sum, 1.0)), np.nan)

        assert not np.any(adj_mat[np.isfinite(adj_mat)] < 0.0)
        assert not np.any(y_prior[np.isfinite(y_prior)] < 0.0)
        return y_prior, adj_mat, scale_mat, offset_mat

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize(
            {
                "artifact_version": WIND_PRIOR_ARTIFACT_VERSION,
                "config": asdict(self.config),
                "basis_names": list(WIND_PRIOR_BASIS_NAMES),
                "raw_inputs": list(WIND_PRIOR_RAW_INPUTS),
                "medians": dict(self.medians_),
                "scales": dict(self.scales_),
                "beta_a": self.beta_a_.tolist(),
                "beta_b": self.beta_b_.tolist(),
                "fit_metadata": dict(self.fit_metadata_),
                "fitted": bool(self.fitted_),
            }
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TerrainWindPrior":
        cfg = TerrainWindPriorConfig(**payload["config"])
        obj = cls(config=cfg)
        obj.medians_ = {str(k): float(v) for k, v in payload["medians"].items()}
        obj.scales_ = {str(k): float(v) for k, v in payload["scales"].items()}
        obj.beta_a_ = np.asarray(payload["beta_a"], dtype=np.float64)
        obj.beta_b_ = np.asarray(payload["beta_b"], dtype=np.float64)
        obj.fit_metadata_ = dict(payload.get("fit_metadata", {}))
        obj.fitted_ = bool(payload.get("fitted", True))
        return obj

    def save(self, path: Path | str) -> Path:
        return atomic_write_json(self.to_dict(), Path(path))

    @classmethod
    def load(cls, path: Path | str) -> "TerrainWindPrior":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


__all__ = [
    "TerrainWindPrior",
    "TerrainWindPriorConfig",
    "WIND_PRIOR_ARTIFACT_VERSION",
    "WIND_PRIOR_BASIS_NAMES",
    "WIND_PRIOR_RAW_INPUTS",
]
