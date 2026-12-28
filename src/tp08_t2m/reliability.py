"""Layer 2 (Fold-Internal Paired GFS->IFS Alignment) & Layer 4 (Shared-Reliability Dynamic Fusion B_hist).

Both components obey strict zero-leakage and model-identity-agnostic zero-shot generalization:
- `PairedModelAligner`: fitted strictly on `(IFS ∩ m)` paired forecast differences (ZERO observation labels!)
  inside each training fold, removing GFS's winter low-|dz| warm shift relative to ECMWF IFS before cold-start.
- `SharedReliabilityFuser`: learns permutation-invariant per-model risk weights `w_m` from model-agnostic
  reliability features (relative EWMA MAE/std, drift, deviation from median, |dz|, family flag, lead),
  enabling zero-shot generalization to unseen training-period models (AIFS, AI-GFS, ICON, CMA).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

from tp08_t2m.constants import MODEL_IDX, TP06_MODEL_ORDER, TP06_PRIOR_WEIGHTS_ARRAY
from tp08_t2m.runtime import atomic_write_json, to_utc_ns

_AI_MODELS: frozenset[str] = frozenset({"AIFS", "AI_GFS", "AENS", "GRAPHCAST", "FCN"})
_ENS_MODELS: frozenset[str] = frozenset({"ENS", "G_ENS", "AENS"})


@dataclass(frozen=True)
class AlignerConfig:
    enabled: bool = True
    lambda_align: float = 1.0  # {0.0, 0.5, 1.0}
    support_k: float = 500.0
    ridge_alpha: float = 200.0
    clip_c: float = 4.0
    align_models: tuple[str, ...] = ("GFS", "G_ENS", "GRAPHCAST", "FCN")
    anchor_model: str = "IFS"


class PairedModelAligner:
    """Fold-internal paired `(anchor ∩ model)` forecast-difference aligner (ZERO obs labels used!)."""

    def __init__(self, config: AlignerConfig | None = None) -> None:
        self.config: AlignerConfig = config if config is not None else AlignerConfig()
        self.models_: dict[str, dict[str, Any]] = {}
        self.is_fitted_: bool = False

    def _build_pair_features(
        self,
        df: pd.DataFrame,
        dz_m: np.ndarray,
        dz_anc: np.ndarray,
    ) -> np.ndarray:
        n = len(df)
        ts = to_utc_ns(df["forecast_valid_time"])
        doy = ts.dt.day_of_year.to_numpy(dtype=np.float64)
        ang = 2.0 * np.pi * (doy - 1.0) / 365.25
        sin1, cos1 = np.sin(ang), np.cos(ang)
        win_sol = 0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - 355.0) / 365.25))
        wcold = np.power(np.clip(win_sol, 0.0, 1.0), 1.5)

        vh = ts.dt.hour.to_numpy(dtype=np.float64)
        hang = 2.0 * np.pi * vh / 24.0
        sin_vh = np.where(np.abs(np.sin(hang)) < 1e-6, 0.0, np.sin(hang))
        cos_vh = np.where(np.abs(np.cos(hang)) < 1e-6, 0.0, np.cos(hang))

        def _num(col: str, default: float = 0.0) -> np.ndarray:
            if col not in df.columns:
                return np.full(n, default, dtype=np.float64)
            v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            return np.where(np.isfinite(v), v, default)

        wind = np.log1p(np.clip(_num("fc_wind_ms", 2.0), 0.0, 30.0))
        cloud = np.clip(_num("fc_cloud_pct", 50.0) / 100.0, 0.0, 1.0)
        rh = np.clip(_num("fc_rh_pct", 50.0) / 100.0, 0.0, 1.0)
        inv = np.clip(_num("d7_gfs_inv_strength_c", 0.0), -5.0, 15.0)
        pblh = np.log1p(np.clip(_num("d7_gfs_pblh_m", 200.0), 0.0, 5000.0))
        dz_m_km = np.clip(np.nan_to_num(dz_m, nan=0.0), -2000.0, 2000.0) / 1000.0
        dz_a_km = np.clip(np.nan_to_num(dz_anc, nan=0.0), -2000.0, 2000.0) / 1000.0
        low_dz_win = wcold * np.exp(-np.abs(dz_m_km) / 0.25)

        return np.column_stack(
            [
                sin1,
                cos1,
                wcold,
                sin_vh,
                cos_vh,
                wind,
                cloud,
                rh,
                inv,
                pblh,
                dz_m_km,
                dz_a_km,
                low_dz_win,
                wcold * (1.0 - cloud),
            ]
        )

    def fit(
        self,
        df_train: pd.DataFrame,
        adj_mat: np.ndarray,
        dz_mat: np.ndarray,
        *,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
    ) -> PairedModelAligner:
        self.models_ = {}
        if not self.config.enabled or self.config.lambda_align <= 0.0:
            self.is_fitted_ = True
            return self

        idx_map = {code: j for j, code in enumerate(model_order)}
        j_anc = idx_map[self.config.anchor_model]
        anc_val = adj_mat[:, j_anc]
        dz_anc = dz_mat[:, j_anc]

        for mcode in self.config.align_models:
            if mcode not in idx_map or mcode == self.config.anchor_model:
                continue
            jm = idx_map[mcode]
            m_val = adj_mat[:, jm]
            ok = np.isfinite(m_val) & np.isfinite(anc_val)
            n_supp = int(np.sum(ok))
            if n_supp < 200:
                continue
            diff = np.clip(m_val[ok] - anc_val[ok], -12.0, 12.0)
            X_raw = self._build_pair_features(df_train.loc[ok], dz_mat[ok, jm], dz_anc[ok])
            mu = np.mean(X_raw, axis=0)
            sd = np.std(X_raw, axis=0)
            sd = np.where(sd > 1e-6, sd, 1.0)
            Z = np.clip((X_raw - mu[None, :]) / sd[None, :], -3.5, 3.5)
            reg = Ridge(alpha=float(self.config.ridge_alpha), fit_intercept=True).fit(Z, diff)
            shrink = float(n_supp / (n_supp + float(self.config.support_k)))
            self.models_[mcode] = {
                "n_supp": n_supp,
                "shrink": shrink,
                "mu": [float(x) for x in mu],
                "sd": [float(x) for x in sd],
                "coef": [float(x) for x in reg.coef_],
                "intercept": float(reg.intercept_),
            }
        self.is_fitted_ = True
        return self

    def transform(
        self,
        df: pd.DataFrame,
        adj_mat: np.ndarray,
        dz_mat: np.ndarray,
        *,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(y_prior_aligned, adj_mat_aligned)`."""
        adj_out = np.asarray(adj_mat, dtype=np.float64).copy()
        if not self.is_fitted_ or not self.config.enabled or self.config.lambda_align <= 0.0 or not self.models_:
            return self._compose(adj_out, prior_weights), adj_out

        idx_map = {code: j for j, code in enumerate(model_order)}
        j_anc = idx_map[self.config.anchor_model]
        dz_anc = dz_mat[:, j_anc]
        lam = float(self.config.lambda_align)
        clip_c = float(self.config.clip_c)

        for mcode, st in self.models_.items():
            jm = idx_map[mcode]
            fin = np.isfinite(adj_out[:, jm])
            if not np.any(fin):
                continue
            X_raw = self._build_pair_features(df.loc[fin], dz_mat[fin, jm], dz_anc[fin])
            mu = np.asarray(st["mu"], dtype=np.float64)
            sd = np.asarray(st["sd"], dtype=np.float64)
            coef = np.asarray(st["coef"], dtype=np.float64)
            Z = np.clip((X_raw - mu[None, :]) / sd[None, :], -3.5, 3.5)
            d_hat = np.clip(float(st["intercept"]) + Z @ coef, -clip_c, clip_c)
            adj_out[fin, jm] = adj_out[fin, jm] - lam * float(st["shrink"]) * d_hat

        return self._compose(adj_out, prior_weights), adj_out

    @staticmethod
    def _compose(adj_mat: np.ndarray, prior_weights: Sequence[float]) -> np.ndarray:
        avail = np.isfinite(adj_mat)
        pw = np.asarray(prior_weights, dtype=np.float64)
        w = avail * pw[None, :]
        ws = w.sum(axis=1)
        has = ws > 0.0
        out = np.full(adj_mat.shape[0], np.nan, dtype=np.float64)
        out[has] = np.nansum(adj_mat[has] * w[has], axis=1) / ws[has]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"config": asdict(self.config), "models": self.models_}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PairedModelAligner:
        cfg_d = dict(d["config"])
        cfg_d["align_models"] = tuple(cfg_d["align_models"])
        obj = cls(AlignerConfig(**cfg_d))
        obj.models_ = dict(d.get("models", {}))
        obj.is_fitted_ = True
        return obj


@dataclass(frozen=True)
class ReliabilityConfig:
    enabled: bool = True
    score_clip: float = 2.0
    lambda_blend: float = 1.0  # B = B0 + lambda_blend * (B_dyn - B0), auto-calibrated on OOF
    l2_reg: float = 1.0
    huber_delta: float = 1.5
    max_iter: int = 120


class SharedReliabilityFuser:
    """Model-identity-agnostic permutation-invariant dynamic multi-model fusion `B_hist`.

    Computes `w_m ∝ a_m * pi_m * exp(clip(phi_m @ theta, -c, c))` over causally residual-calibrated
    per-model predictions `Z_m = P_m* - alpha_m * b_hat_m`, generalizing zero-shot to unseen models (AIFS).
    """

    SHARED_FEATURE_NAMES: tuple[str, ...] = (
        "dev_med",
        "abs_dev_med",
        "abs_dz_km",
        "is_ens_family",
        "ewma_mae_rel",
        "ewma_std_rel",
        "abs_ewma_drift",
        "conf_rel",
        "abs_dev_x_spread",
        "lead_x_abs_dev",
        "inv_mem_x_abs_dz",
    )

    def __init__(self, config: ReliabilityConfig | None = None) -> None:
        self.config: ReliabilityConfig = config if config is not None else ReliabilityConfig()
        self.theta_: np.ndarray = np.zeros(len(self.SHARED_FEATURE_NAMES), dtype=np.float64)
        self.lambda_blend_: float = float(self.config.lambda_blend)
        self.is_fitted_: bool = False

    def _build_tensor(
        self,
        df: pd.DataFrame,
        z_mat: np.ndarray,
        dz_mat: np.ndarray,
        ewma_main: Mapping[str, np.ndarray],
        ewma_fast: Mapping[str, np.ndarray] | None,
        *,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build `(N, M, F)` permutation-invariant shared reliability tensor and `(N, M)` availability mask."""
        z = np.asarray(z_mat, dtype=np.float64)
        n, m = z.shape
        avail = np.isfinite(z)

        # Row-wise median & spread across available calibrated models
        z_masked = np.where(avail, z, np.nan)
        has_any = avail.any(axis=1)
        med = np.zeros(n, dtype=np.float64)
        spread = np.zeros(n, dtype=np.float64)
        if np.any(has_any):
            med[has_any] = np.nanmedian(z_masked[has_any], axis=1)
            cnt = np.maximum(avail[has_any].sum(axis=1), 1)
            diff0 = np.where(avail[has_any], z_masked[has_any] - med[has_any, None], 0.0)
            spread[has_any] = np.sqrt(np.maximum(0.0, (diff0 * diff0).sum(axis=1) / cnt))

        dev_med = np.where(avail, np.clip(z - med[:, None], -8.0, 8.0), 0.0)
        abs_dev = np.abs(dev_med)
        abs_dz_km = np.where(
            avail & np.isfinite(dz_mat),
            np.abs(np.clip(np.nan_to_num(dz_mat, nan=0.0), -2000.0, 2000.0)) / 1000.0,
            0.0,
        )

        is_ai = np.array([1.0 if code in _AI_MODELS else 0.0 for code in model_order], dtype=np.float64)[None, :]
        is_ens = np.array([1.0 if code in _ENS_MODELS else 0.0 for code in model_order], dtype=np.float64)[None, :]
        is_ai_mat = np.broadcast_to(is_ai, (n, m)).copy()
        is_ens_mat = np.broadcast_to(is_ens, (n, m)).copy()

        conf = np.asarray(ewma_main["conf"], dtype=np.float64)[:, :m]
        mae_raw = np.asarray(ewma_main["ewma_mae"], dtype=np.float64)[:, :m]
        std_raw = np.asarray(ewma_main["ewma_stdev"], dtype=np.float64)[:, :m]
        bias_m = np.asarray(ewma_main["ewma_bias"], dtype=np.float64)[:, :m]

        mae_shrunk = conf * np.where(np.isfinite(mae_raw), mae_raw, 2.0) + (1.0 - conf) * 2.0
        std_shrunk = conf * np.where(np.isfinite(std_raw), std_raw, 2.5) + (1.0 - conf) * 2.5

        def _row_center(mat: np.ndarray) -> np.ndarray:
            s = np.where(avail, mat, 0.0).sum(axis=1, keepdims=True)
            c = np.maximum(avail.sum(axis=1, keepdims=True), 1)
            return np.where(avail, np.clip(mat - s / c, -4.0, 4.0), 0.0)

        mae_rel = _row_center(mae_shrunk)
        std_rel = _row_center(std_shrunk)
        conf_rel = _row_center(conf)

        if ewma_fast is not None and ewma_fast["ewma_bias"].shape[1] >= m:
            bf = np.asarray(ewma_fast["ewma_bias"], dtype=np.float64)[:, :m]
            ok_d = avail & np.isfinite(bf) & np.isfinite(bias_m)
            abs_drift = np.where(ok_d, conf * np.clip(np.abs(bf - bias_m), 0.0, 6.0), 0.0)
        else:
            abs_drift = np.zeros((n, m), dtype=np.float64)

        lead_norm = (pd.to_numeric(df["forecast_lead_hours"], errors="coerce").fillna(24.0).to_numpy(dtype=np.float64) / 72.0)[:, None]
        if "d7_gfs_inv_strength_c" in df.columns:
            inv_raw = pd.to_numeric(df["d7_gfs_inv_strength_c"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            lead_h = pd.to_numeric(df["forecast_lead_hours"], errors="coerce").fillna(24.0).to_numpy(dtype=np.float64)
            inv_mem = (np.maximum(inv_raw, 0.0) * np.exp(-lead_h / 36.0) / 5.0)[:, None]
        else:
            inv_mem = np.zeros((n, 1), dtype=np.float64)

        phi = np.stack(
            [
                dev_med,
                abs_dev,
                abs_dz_km,
                is_ens_mat,
                mae_rel,
                std_rel,
                abs_drift,
                conf_rel,
                abs_dev * np.clip(spread[:, None], 0.0, 5.0),
                lead_norm * abs_dev,
                inv_mem * abs_dz_km,
            ],
            axis=2,
        )
        return phi, avail

    @staticmethod
    def _softmax_weights(
        scores: np.ndarray,
        avail: np.ndarray,
        prior_w: np.ndarray,
        score_clip: float,
    ) -> np.ndarray:
        sc = np.clip(scores, -score_clip, score_clip)
        sc = np.where(avail, sc, -1e9)
        sc_max = np.max(sc, axis=1, keepdims=True)
        sc_max = np.where(avail.any(axis=1, keepdims=True), sc_max, 0.0)
        ex = np.where(avail, prior_w[None, :] * np.exp(sc - sc_max), 0.0)
        den = ex.sum(axis=1, keepdims=True)
        return np.where(den > 0.0, ex / np.where(den > 0.0, den, 1.0), 0.0)

    def fit(
        self,
        df_train: pd.DataFrame,
        z_mat: np.ndarray,
        dz_mat: np.ndarray,
        ewma_main: Mapping[str, np.ndarray],
        ewma_fast: Mapping[str, np.ndarray] | None,
        obs: np.ndarray,
        weights: np.ndarray,
        *,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
    ) -> SharedReliabilityFuser:
        if not self.config.enabled:
            self.theta_ = np.zeros(len(self.SHARED_FEATURE_NAMES), dtype=np.float64)
            self.lambda_blend_ = 0.0
            self.is_fitted_ = True
            return self

        phi, avail = self._build_tensor(df_train, z_mat, dz_mat, ewma_main, ewma_fast, model_order=model_order)
        pw = np.asarray(prior_weights, dtype=np.float64)
        ok = (avail.sum(axis=1) >= 2) & np.isfinite(obs)
        if int(np.sum(ok)) < 50:
            self.theta_ = np.zeros(len(self.SHARED_FEATURE_NAMES), dtype=np.float64)
            self.lambda_blend_ = 0.0
            self.is_fitted_ = True
            return self

        phi_ok = phi[ok]
        av_ok = avail[ok]
        z_ok = np.where(av_ok, z_mat[ok], 0.0)
        y_ok = obs[ok]
        w_ok = weights[ok]
        w_norm = w_ok / float(np.sum(w_ok))
        hd = float(self.config.huber_delta)
        c_lim = float(self.config.score_clip)
        reg = float(self.config.l2_reg)

        def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            raw_s = np.einsum("nmf,f->nm", phi_ok, theta)
            s_clip = np.clip(raw_s, -c_lim, c_lim)
            w_m = self._softmax_weights(s_clip, av_ok, pw, c_lim)
            b_hat = np.sum(w_m * z_ok, axis=1)
            r = b_hat - y_ok
            q = np.sqrt(1.0 + (r / hd) ** 2)
            loss = float(np.sum(w_norm * hd * (q - 1.0)) + 0.5 * reg * np.sum(theta * theta))
            dloss_db = w_norm * (r / (hd * q))
            # Softmax Jacobian: dB/ds_m = w_m * (z_m - B) * 1(|raw_s| < c_lim)
            in_clip = (np.abs(raw_s) < c_lim) & av_ok
            ds = dloss_db[:, None] * w_m * (z_ok - b_hat[:, None]) * in_clip
            grad = np.einsum("nm,nmf->f", ds, phi_ok) + reg * theta
            return loss, grad

        res = minimize(
            _obj_and_grad,
            np.zeros(phi.shape[2], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(self.config.max_iter)},
        )
        self.theta_ = np.asarray(res.x, dtype=np.float64)
        self.lambda_blend_ = float(self.config.lambda_blend)
        self.is_fitted_ = True
        return self

    def predict(
        self,
        df: pd.DataFrame,
        z_mat: np.ndarray,
        dz_mat: np.ndarray,
        ewma_main: Mapping[str, np.ndarray],
        ewma_fast: Mapping[str, np.ndarray] | None,
        *,
        model_order: Sequence[str] = TP06_MODEL_ORDER,
        prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
    ) -> dict[str, np.ndarray]:
        """Return `B0`, `B_dyn`, `B_fused`, `weights_dyn`, `max_weight`, `cal_spread`."""
        z = np.asarray(z_mat, dtype=np.float64)
        avail = np.isfinite(z)
        pw = np.asarray(prior_weights, dtype=np.float64)
        w0_raw = avail * pw[None, :]
        w0_sum = w0_raw.sum(axis=1, keepdims=True)
        has_any = w0_sum[:, 0] > 0.0
        w0 = np.where(w0_sum > 0.0, w0_raw / np.where(w0_sum > 0.0, w0_sum, 1.0), 0.0)
        z0 = np.where(avail, z, 0.0)
        b0 = np.where(has_any, np.sum(w0 * z0, axis=1), np.nan)

        if not self.is_fitted_ or not self.config.enabled or self.lambda_blend_ <= 0.0:
            w_dyn = w0
            b_dyn = b0.copy()
            b_fused = b0.copy()
        else:
            phi, _ = self._build_tensor(df, z, dz_mat, ewma_main, ewma_fast, model_order=model_order)
            scores = np.einsum("nmf,f->nm", phi, self.theta_)
            w_dyn = self._softmax_weights(scores, avail, pw, float(self.config.score_clip))
            b_dyn = np.where(has_any, np.sum(w_dyn * z0, axis=1), np.nan)
            b_fused = b0 + float(self.lambda_blend_) * (b_dyn - b0)

        cal_spread = np.where(
            has_any, np.sum(w_dyn * np.abs(z0 - np.nan_to_num(b_fused, nan=0.0)[:, None]) * avail, axis=1), np.nan
        )
        max_w = np.where(has_any, w_dyn.max(axis=1), np.nan)
        return {
            "B0": b0,
            "B_dyn": b_dyn,
            "B_fused": b_fused,
            "weights_dyn": w_dyn,
            "max_weight": max_w,
            "cal_spread": cal_spread,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "feature_names": list(self.SHARED_FEATURE_NAMES),
            "theta": [float(x) for x in self.theta_],
            "lambda_blend": float(self.lambda_blend_),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SharedReliabilityFuser:
        obj = cls(ReliabilityConfig(**d["config"]))
        obj.theta_ = np.asarray(d["theta"], dtype=np.float64)
        obj.lambda_blend_ = float(d["lambda_blend"])
        obj.is_fitted_ = True
        return obj
