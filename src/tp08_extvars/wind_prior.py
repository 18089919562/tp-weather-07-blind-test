"""Fold-local, support-shrunk terrain priors for TP-0.8 wind speed (W-P0..W-P4)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from tp07.models.cold_head import compute_cell_weights
from tp07_eval.ext_vars.wind_prior import (
    WIND_PRIOR_BASIS_NAMES,
    WIND_PRIOR_RAW_INPUTS,
    TerrainWindPrior,
    _extract_raw_terrain_dict,
)
from tp08_extvars.anti_leakage import (
    assert_no_holdout_aws_or_test_in_dev,
    assert_tp08_features_clean,
)
from tp08_extvars.config import atomic_write_json, enforce_pure_cpu, to_utc_ns
from tp08_extvars.data_loaders import TRAIN_END_EXCLUSIVE, WIND_MODEL_ORDER, WIND_PRIOR_WEIGHTS

PriorMode = Literal["legacy_linear", "high_amin_linear", "piecewise_v4"]
Transform = Literal["identity", "log1p", "sqrt"]
_LOW_BOUNDS = {"legacy_linear": (0.35, 2.0), "high_amin_linear": (0.70, 1.80),
               "piecewise_v4": (0.35, 1.60)}
_N_BASIS = len(WIND_PRIOR_BASIS_NAMES)


def transform_speed(v: np.ndarray, kind: Transform) -> np.ndarray:
    if kind == "identity":
        return v
    if kind == "log1p":
        return np.log1p(v)
    if kind == "sqrt":
        return np.sqrt(v)
    raise ValueError(f"Unknown target transform {kind!r}")


def column(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def weighted_mean(values: np.ndarray, weights=WIND_PRIOR_WEIGHTS) -> np.ndarray:
    """Renormalize on available values, preserving missingness for empty sets."""
    valid = np.isfinite(values)
    w = np.where(valid, weights, 0.0)
    total = w.sum(axis=1)
    return np.divide((np.where(valid, values, 0) * w).sum(axis=1), total,
                     out=np.full(len(values), np.nan), where=total > 0)


@dataclass(frozen=True)
class TP08WindPriorConfig:
    prior_mode: PriorMode = "piecewise_v4"
    target_transform: Transform = "identity"
    v_knot: float = 4.0
    k_model_support: float = 5000.0
    reg_low: float = 0.02
    reg_high: float = 0.25
    reg_offset: float = 0.05
    reg_model: float = 0.1
    max_iter: int = 45

    def __post_init__(self):
        if self.prior_mode not in _LOW_BOUNDS or self.v_knot != 4.0:
            raise ValueError("Invalid wind prior mode or knot")
        if not (self.k_model_support > 0 and self.reg_high > self.reg_low >= 0
                and self.reg_model > 0 and self.reg_offset >= 0 and self.max_iter > 0):
            raise ValueError("Invalid support or regularization parameters")


class TP08WindPrior:
    """Use M3's terrain basis only. All scalers and coefficients are fitted locally.

    Columns of theta are the two slope logits and the intercept predictor.
    The final rows are bounded per-model changes to the three intercepts.
    """

    def __init__(self, config: TP08WindPriorConfig | None = None):
        self.config = config or TP08WindPriorConfig()
        self._basis = TerrainWindPrior()
        self.model_counts_ = dict.fromkeys(WIND_MODEL_ORDER, 0)
        self.rho_ = dict.fromkeys(WIND_MODEL_ORDER, 0.0)
        self.theta_ = np.zeros((_N_BASIS + len(WIND_MODEL_ORDER), 3))
        self.fit_metadata_ = {}
        self.fitted_ = False

    def feature_name(self) -> list[str]:
        return list(WIND_PRIOR_RAW_INPUTS)

    def _parameters(self, z):
        """Return (a_l, a_h, b) and their diagonal derivatives w.r.t. z."""
        mode = self.config.prior_mode

        def slope(eta, lo, hi):
            s = expit(eta + np.log((1 - lo) / (hi - 1)))
            return lo + (hi - lo) * s, (hi - lo) * s * (1 - s)

        al, dl = slope(z[:, 0], *_LOW_BOUNDS[mode])
        if mode == "piecewise_v4":
            ah, dh = slope(z[:, 1], 0.70, 1.60)
        else:
            ah, dh = al, np.zeros_like(al)
        if mode == "legacy_linear":
            s = expit(z[:, 2] + np.log(1.5 / 2.5))
            b, db = 4 * s - 1.5, 4 * s * (1 - s)
        else:
            b = 0.5 * np.tanh(z[:, 2])
            db = 0.5 - 2 * b**2
        return (al, ah, b), (dl, dh, db)

    def _segments(self, v):
        if self.config.prior_mode != "piecewise_v4":
            return v, 0.0
        return np.minimum(v, self.config.v_knot), np.maximum(v - self.config.v_knot, 0)

    def fit(self, df_train: pd.DataFrame, *, obs_col="obs_wind_ms") -> "TP08WindPrior":
        enforce_pure_cpu(max_threads=2)
        assert_no_holdout_aws_or_test_in_dev(df_train, allow_val=False, context="wind prior")
        assert_tp08_features_clean(self.feature_name(), head="prior")
        valid = to_utc_ns(df_train["forecast_valid_time"])
        if not (df_train["split"].eq("train").fillna(False) & (valid < TRAIN_END_EXCLUSIVE)).all():
            raise ValueError("TP08WindPrior requires strictly truncated train_fit rows")
        cfg = self.config
        y = column(df_train, obs_col)
        rows, speeds, heights, weights, models = [], [], [], [], []
        # Preserve the M3 IFS/GFS pooling ratio independently of the blend weights.
        pool = {"IFS": 0.65, "GFS": 0.35}
        for j, code in enumerate(WIND_MODEL_ORDER):
            v = column(df_train, f"w_{code}")
            idx = np.flatnonzero(np.isfinite(v) & (v >= 0) & np.isfinite(y) & (y >= 0))
            n = self.model_counts_[code] = len(idx)
            self.rho_[code] = n / (n + cfg.k_model_support)
            if not n:
                continue
            rows.append(idx)
            models.append(np.full(n, j))
            speeds.append(v[idx])
            heights.append(column(df_train, f"dz_{code}")[idx])
            cells = df_train[["station_id", "forecast_lead_hours"]].iloc[idx]
            weights.append(compute_cell_weights(cells) * (pool.get(code, 0.35) / n))
        if not rows:
            raise ValueError("No valid wind observations and forecasts in train_fit")

        idx = np.concatenate(rows)
        model = np.concatenate(models)
        rho = np.array(list(self.rho_.values()))[model, None]
        w = np.concatenate(weights)
        w /= w.sum()
        dz = np.nan_to_num(np.concatenate(heights), nan=0.0)
        inputs = [*self.feature_name(), "forecast_valid_time", "elevation", "d6_dem_30m_elevation_m"]
        frame = df_train[df_train.columns.intersection(inputs)].iloc[idx]
        self._basis._fit_scalers(_extract_raw_terrain_dict(frame, dz))
        phi = self._basis._build_basis(frame, dz)
        del frame
        low, high = self._segments(np.concatenate(speeds))
        target = transform_speed(y[idx], cfg.target_transform)
        ridge = np.full_like(self.theta_, 0.05)
        ridge[0] = 0.005
        ridge[1:6] = 0.015
        ridge[_N_BASIS:] = cfg.reg_model
        reg_h = cfg.reg_high if cfg.prior_mode == "piecewise_v4" else 0.0

        def loss_grad(flat):
            theta = flat.reshape(ridge.shape)
            z = phi @ theta[:_N_BASIS] + rho * theta[_N_BASIS + model]
            (al, ah, b), (dl, dh, db) = self._parameters(z)
            linear = al * low + ah * high + b
            pred = np.maximum(0, linear)
            err = transform_speed(pred, cfg.target_transform) - target
            den = np.sqrt(1 + err**2)
            penalty = cfg.reg_low * (al - 1)**2 + reg_h * (ah - 1)**2 + cfg.reg_offset * b**2
            loss = np.sum(w * (den - 1 + penalty / 2)) + np.sum(ridge * theta**2) / 2
            d = (linear > 0) * err / den
            if cfg.target_transform == "log1p":
                d /= 1 + pred
            elif cfg.target_transform == "sqrt":
                d /= 2 * np.sqrt(np.maximum(pred, 1e-12))
            dz_loss = np.column_stack((
                w * (d * low + cfg.reg_low * (al - 1)) * dl,
                w * (d * high + reg_h * (ah - 1)) * dh,
                w * (d + cfg.reg_offset * b) * db,
            ))
            grad = ridge * theta
            grad[:_N_BASIS] += phi.T @ dz_loss
            for j in range(3):
                grad[_N_BASIS:, j] += np.bincount(
                    model, weights=rho[:, 0] * dz_loss[:, j], minlength=len(WIND_MODEL_ORDER)
                )
            return loss, grad.ravel()

        bounds = [(None, None)] * (3 * _N_BASIS) + [(-0.5, 0.5)] * (3 * len(WIND_MODEL_ORDER))
        with threadpool_limits(limits=2, user_api="blas"):
            result = minimize(loss_grad, np.zeros(self.theta_.size), method="L-BFGS-B",
                              jac=True, bounds=bounds, options={"maxiter": cfg.max_iter})
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            raise ArithmeticError("Non-finite wind prior fit")
        self.theta_ = result.x.reshape(ridge.shape)
        self.fit_metadata_ = dict(per_model_counts=self.model_counts_, optimizer_nit=result.nit,
                                  optimizer_success=result.success, optimizer_fun=result.fun)
        self.fitted_ = True
        return self

    def predict_scale_offset(self, df, dz, model: str | None = None):
        """Return low slope, high slope and offset. None selects the shared parameters."""
        if not self.fitted_:
            raise RuntimeError("Wind prior has not been fitted")
        phi = self._basis._build_basis(df, np.nan_to_num(np.asarray(dz, dtype=float), nan=0.0))
        beta = self.theta_[:_N_BASIS].copy()
        if model in WIND_MODEL_ORDER:
            beta[0] += self.rho_[model] * self.theta_[_N_BASIS + WIND_MODEL_ORDER.index(model)]
        return self._parameters(phi @ beta)[0]

    def _apply(self, df, v, dz, model):
        al, ah, b = self.predict_scale_offset(df, dz, model)
        low, high = self._segments(v)
        adj = np.maximum(0.0, b + al * low + ah * high)
        adj[~np.isfinite(v)] = np.nan
        assert np.all(adj[np.isfinite(v)] >= 0.0)
        return adj, np.where(v > self.config.v_knot, ah, al), b

    def apply_prior(self, df, forecast_col, dz_col=None):
        code = forecast_col.removeprefix("w_")
        return self._apply(df, column(df, forecast_col), column(df, dz_col or f"dz_{code}"), code)[0]

    def apply_prior_arrays(self, df, raw_wind_mat, dz_mat,
                           prior_weights: Sequence[float] = WIND_PRIOR_WEIGHTS):
        """Return fixed blend, per-model adjusted speeds, local slopes and intercepts."""
        raw = np.asarray(raw_wind_mat, dtype=float)
        if raw.shape != (len(df), len(prior_weights)) or raw.shape != np.shape(dz_mat):
            raise ValueError("Misaligned wind, height or weight arrays")
        adj, slope, offset = (np.full_like(raw, np.nan) for _ in range(3))
        for j, code in enumerate(WIND_MODEL_ORDER[:raw.shape[1]]):
            mask = np.isfinite(raw[:, j])
            if mask.any():
                adj[mask, j], slope[mask, j], offset[mask, j] = self._apply(
                    df.iloc[mask], raw[mask, j], dz_mat[mask, j], code
                )
        blend = weighted_mean(adj, prior_weights)
        assert np.all(blend[np.isfinite(raw).any(axis=1)] >= 0.0)
        return blend, adj, slope, offset

    def save(self, path: Path | str) -> Path:
        if not self.fitted_:
            raise RuntimeError("Cannot save unfitted prior")
        return atomic_write_json(dict(config=asdict(self.config), inputs=self.feature_name(),
                                      basis=list(WIND_PRIOR_BASIS_NAMES), models=list(WIND_MODEL_ORDER),
                                      medians=self._basis.medians_, scales=self._basis.scales_,
                                      theta=self.theta_, rho=self.rho_, fit=self.fit_metadata_), path)

    @classmethod
    def load(cls, path: Path | str) -> "TP08WindPrior":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TP08WindPrior:
        """Restore the fitted prior from a decoded artifact."""
        obj = cls(TP08WindPriorConfig(**data["config"]))
        assert_tp08_features_clean(data["inputs"], head="prior")
        theta = np.asarray(data["theta"], dtype=float)
        if (data["inputs"] != obj.feature_name() or data["basis"] != list(WIND_PRIOR_BASIS_NAMES)
                or data["models"] != list(WIND_MODEL_ORDER) or theta.shape != obj.theta_.shape
                or not np.isfinite(theta).all()):
            raise ValueError("Invalid TP08 wind prior schema")
        obj.theta_, obj.rho_ = theta, data["rho"]
        obj._basis.medians_, obj._basis.scales_ = data["medians"], data["scales"]
        obj.fit_metadata_ = data["fit"]
        obj.model_counts_ = obj.fit_metadata_["per_model_counts"]
        obj.fitted_ = True
        obj.is_fitted_ = True
        return obj
