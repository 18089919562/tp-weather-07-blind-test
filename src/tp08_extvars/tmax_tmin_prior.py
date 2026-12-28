"""Train-only daily lapse priors and observation-independent NWP bridges."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from tp07.models.cold_head import compute_cell_weights
from tp08_extvars.anti_leakage import (
    assert_no_holdout_aws_or_test_in_dev,
    assert_tp08_features_clean,
)
from tp08_extvars.config import (
    HOLDOUT_9_IDS, HOLDOUT_9_WMOS, RESEARCH_AWS_30_IDS,
    atomic_write_json, enforce_pure_cpu, json_sanitize, to_utc_ns,
)
from tp08_extvars.cv_eval import canonical_wmo_group
from tp08_extvars.data_loaders import DAILY_TRAIN_TARGET_MAX_UTC, TRAIN_END_EXCLUSIVE

Variable = Literal["tmax", "tmin"]
EXTREMA_GAMMA_MIN = 0.0
EXTREMA_GAMMA_MAX = 0.013
TMAX_GAMMA_ANCHOR = 0.0085
TMIN_GAMMA_ANCHOR = 0.0045
ANCHORS = {"tmax": TMAX_GAMMA_ANCHOR, "tmin": TMIN_GAMMA_ANCHOR}
_HARMONICS = ("sin_doy", "cos_doy", "sin_2doy", "cos_2doy")
_POOL = ("d6_cap_potential_5km", "d6_cap_sink_depth_m")
_INV = "d7_gfs_inv_strength_c_00z"


def values(df, col):
    """Missing forecast channels stay missing, including on GFS-only folds."""
    if col not in df:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def locked_stations(df):
    st = df.station_id.astype(str)
    wmo = st.str.extract(r"(\d{5})", expand=False)
    return (df.station_id.isna() | st.isin(HOLDOUT_9_IDS) | wmo.isin(HOLDOUT_9_WMOS)
            | st.isin(RESEARCH_AWS_30_IDS) | st.str.startswith("RES_")).to_numpy(dtype=bool)


def train_fit_mask(df):
    return ((df["split"] == "train")
            & (to_utc_ns(df.target_date_utc) <= DAILY_TRAIN_TARGET_MAX_UTC)
            & (to_utc_ns(df.obs_valid_end_utc) <= TRAIN_END_EXCLUSIVE)
            ).to_numpy(dtype=bool, na_value=False) & ~locked_stations(df)


def assert_train_fit(df):
    assert_no_holdout_aws_or_test_in_dev(df, allow_val=False, context="extrema train_fit")
    if not train_fit_mask(df).all():
        raise ValueError("Expected only train_fit rows through 2024-06-27 (end <= June 28 00Z)")


def harmonics(df):
    a = to_utc_ns(df.target_date_utc).dt.day_of_year.to_numpy(dtype=float) * (2 * np.pi / 365.25)
    return np.column_stack((np.ones(len(df)), np.sin(a), np.cos(a), np.sin(2*a), np.cos(2*a)))


def _dot(x, w):
    # Same reduction order for one row, a batch or a reloaded bundle.
    return np.einsum("ij,j->i", x, w)


class _JsonPrior:
    def save(self, path: Path | str) -> Path:
        return atomic_write_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: Path | str):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class TP08ExtremaLapsePriorConfig:
    variable: Variable = "tmax"
    enable_cold_pool_term: bool = True
    use_extra_aux: bool = True
    pool_bound_m: float = 3.0
    ridge_bound_m: float = 1.0
    ridge_support_k: float = 10.0
    l2: float = 0.04
    max_iter: int = 70

    def __post_init__(self):
        if self.variable not in ANCHORS:
            raise ValueError(self.variable)
        if not all(np.isfinite(v) and v > 0 for v in (
            self.l2, self.pool_bound_m, self.ridge_bound_m, self.ridge_support_k, self.max_iter
        )):
            raise ValueError("Invalid lapse prior parameters")

    @property
    def gamma_anchor(self):
        return ANCHORS[self.variable]


class TP08ExtremaLapsePrior(_JsonPrior):
    """Joint robust fit. CAP and sink enter only the non-positive pool envelope."""

    def __init__(self, config: TP08ExtremaLapsePriorConfig | None = None):
        self.config = config or TP08ExtremaLapsePriorConfig()
        self.pool_enabled = self.config.variable == "tmin" and self.config.enable_cold_pool_term
        hour = "00z" if self.config.variable == "tmin" else "12z"
        self.gamma_features_ = [
            "station_elev_m", "d6_svf", "d6_valley_depth_5km_m", "d6_tpi_5km",
            "d6_relief_5km", "d6_horizon_loss_dec_sol_min",
            f"gfs_wind_{hour}", f"gfs_cloud_{hour}", f"gfs_rh_{hour}",
        ]
        if self.config.variable == "tmax":
            self.gamma_features_.append("d6_pot_rad_annual_wm2")
        self.fit_metadata_ = {}
        self.fitted_ = False

    def feature_name(self):
        names = [*_HARMONICS, *self.gamma_features_]
        if self.pool_enabled:
            names.extend(_POOL)
            if self.config.use_extra_aux:
                names.append(_INV)
        return names

    def _basis(self, df, dz, *, fit=False):
        season = harmonics(df)
        ridge = (dz < 0).astype(float)
        raw = np.column_stack([values(df, c) for c in self.gamma_features_])
        if fit:
            self.center_ = np.array([np.median(x[np.isfinite(x)]) if np.isfinite(x).any()
                                     else 0. for x in raw.T])
            self.scale_ = np.array([np.std(x[np.isfinite(x)]) if np.isfinite(x).any()
                                    else 1. for x in raw.T])
            self.scale_[self.scale_ < 1e-6] = 1.
        z = np.clip(np.where(np.isfinite(raw), (raw - self.center_) / self.scale_, 0.), -3.5, 3.5)
        gamma_x = np.column_stack((season, ridge, z, z * season[:, 2:3]))
        small_x = np.column_stack((season[:, :3], z[:, -3:]))
        q = np.zeros(len(df))
        if self.pool_enabled:
            cap, sink = (np.nan_to_num(values(df, c), nan=0.) for c in _POOL)
            terrain = .5 * (np.clip(cap, 0., 1.) + np.tanh(np.maximum(sink, 0.) / 100.))
            clear = 1. - np.clip(values(df, "gfs_cloud_00z") / 100., 0., 1.)
            calm = np.exp(-np.maximum(values(df, "gfs_wind_00z"), 0.) / 3.)
            stable = expit(np.nan_to_num(values(df, _INV)) / 2.) if self.config.use_extra_aux else .5
            # Missing cloud or wind gives no evidence for cooling. Winter weight = 1.
            q = np.nan_to_num(terrain * clear * calm * stable)
        return gamma_x, small_x, q, ridge * self.support_shrink_

    def _terms(self, basis, coef):
        x, small, q, ridge = basis
        g, p, r = np.split(coef, [x.shape[1], x.shape[1] + small.shape[1]])
        cfg = self.config
        gamma = EXTREMA_GAMMA_MAX * expit(logit(cfg.gamma_anchor / EXTREMA_GAMMA_MAX) + _dot(x, g))
        strength = expit(_dot(small, p))
        pool = -cfg.pool_bound_m * q * strength
        anomaly = np.tanh(_dot(small, r) / cfg.ridge_bound_m)
        return gamma, pool, ridge * cfg.ridge_bound_m * anomaly, strength, anomaly

    def fit(self, df_train, *, obs_col=None, model_spec=None):
        enforce_pure_cpu(2)
        assert_train_fit(df_train)
        assert_tp08_features_clean(self.feature_name(), head="prior")
        cfg = self.config
        obs = values(df_train, obs_col or f"obs_{cfg.variable}_official")
        if model_spec is None:
            model_spec = [(f"fc_{cfg.variable}_GFS", "dz_GFS", 1.)]
        parts = []
        counts = {}
        for fc_col, dz_col, weight in model_spec:
            fc, dz = values(df_train, fc_col), values(df_train, dz_col)
            keep = np.isfinite(obs) & np.isfinite(fc) & np.isfinite(dz)
            counts[fc_col] = int(keep.sum())
            if not keep.any() or weight <= 0:
                continue
            w = compute_cell_weights(df_train.loc[keep], lead_col="lead_h_end")
            parts.append((np.flatnonzero(keep), fc[keep] - obs[keep], dz[keep], weight * w))
        if not parts:
            raise ValueError("No finite forecast/observation pairs for lapse fit")
        ix, base, dz, wt = (np.concatenate(a) for a in zip(*parts))
        wt /= wt.sum()
        dz = dz.clip(-2000., 2000.)
        sub = df_train.iloc[ix]
        n_ridge = len({canonical_wmo_group(s) for s in sub.station_id[dz < 0].unique()})
        self.support_shrink_ = n_ridge / (n_ridge + cfg.ridge_support_k) if n_ridge >= 3 else 0.
        basis = self._basis(sub, dz, fit=True)
        x, small, _, ridge = basis
        reg = np.full(x.shape[1] + 2 * small.shape[1], cfg.l2)
        reg[0] *= .125

        def objective(coef):
            gamma, pool, anomaly, sig, tanh = self._terms(basis, coef)
            err = base + gamma * dz + pool + anomaly
            denom = np.hypot(1., err)
            loss = wt @ (denom - 1.) + .5 * np.sum(reg * coef**2)
            grad = wt * err / denom
            jac = np.concatenate((
                x.T @ (grad * dz * gamma * (1. - gamma / EXTREMA_GAMMA_MAX)),
                small.T @ (grad * pool * (1. - sig)),
                small.T @ (grad * ridge * (1. - tanh**2)),
            ))
            return loss, jac + reg * coef

        with threadpool_limits(limits=2, user_api="blas"):
            res = minimize(objective, np.zeros(len(reg)), jac=True, method="L-BFGS-B",
                           options={"maxiter": cfg.max_iter, "ftol": 1e-10})
        if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
            raise ValueError("Non-finite lapse fit")
        self.coef_ = res.x
        self.fit_metadata_ = dict(n_pooled_rows=len(ix), per_model_counts=counts,
                                  ridge_groups=n_ridge, converged=bool(res.success), iterations=res.nit)
        self.fitted_ = True
        return self

    def predict_components(self, df, dz):
        if not self.fitted_:
            raise RuntimeError("Fit the lapse prior first")
        basis = self._basis(df, np.asarray(dz, dtype=float))
        gamma, pool, ridge, _, _ = self._terms(basis, self.coef_)
        return dict(gamma=gamma, Q_pool=basis[2], A_pool=pool, A_ridge=ridge)

    def predict_gamma(self, df, dz):
        return self.predict_components(df, dz)["gamma"]

    def apply_prior(self, df, forecast_col, dz_col):
        fc, dz = values(df, forecast_col), values(df, dz_col)
        c = self.predict_components(df, dz)
        adj = fc + c["gamma"] * dz.clip(-2000., 2000.) + c["A_pool"] + c["A_ridge"]
        return np.where(np.isfinite(dz) & np.isfinite(fc), adj, np.nan), c["gamma"]

    def to_dict(self):
        return json_sanitize(dict(config=asdict(self.config), features=self.feature_name(),
                                  coef=self.coef_, center=self.center_, scale=self.scale_,
                                  support_shrink=self.support_shrink_, fit_metadata=self.fit_metadata_))

    @classmethod
    def from_dict(cls, payload):
        obj = cls(TP08ExtremaLapsePriorConfig(**payload["config"]))
        assert_tp08_features_clean(payload["features"], head="prior")
        if obj.feature_name() != payload["features"]:
            raise ValueError("Lapse feature schema mismatch")
        for key in ("center", "scale", "coef"):
            arr = np.asarray(payload[key], dtype=float)
            if not np.isfinite(arr).all():
                raise ValueError(f"Corrupt prior {key}")
            setattr(obj, key + "_", arr)
        obj.support_shrink_ = float(payload["support_shrink"])
        obj.fit_metadata_ = payload["fit_metadata"]
        obj.fitted_ = True
        return obj


class Seasonal6hToContOffsetPrior(_JsonPrior):
    """Two seasonal harmonics, using forecast pairs even on unlabelled rows."""

    def __init__(self, variable: Variable):
        if variable not in ANCHORS:
            raise ValueError(variable)
        self.variable = variable

    def fit(self, df_train, *, native_col=None, step4_col=None):
        assert_train_fit(df_train)
        native = f"fc_{self.variable}_GFS"
        step = f"fc_{self.variable}4_GFS"
        if native_col not in (None, native) or step4_col not in (None, step):
            raise ValueError("Only GFS native and four-step NWP inputs are allowed")
        diff = values(df_train, native) - values(df_train, step)
        ok = np.isfinite(diff)
        self.n_train_rows_ = int(ok.sum())
        x = harmonics(df_train.loc[ok])
        reg = np.diag([0., .001, .001, .01, .01])
        self.coeffs_ = (np.linalg.solve(x.T @ x + reg, x.T @ diff[ok])
                        if ok.any() else np.zeros(5))
        return self

    def predict(self, df):
        return _dot(harmonics(df), self.coeffs_)

    def to_dict(self):
        return dict(variable=self.variable, coeffs=self.coeffs_.tolist(),
                    n_train_rows=self.n_train_rows_, uses_station_observations=False)

    @classmethod
    def from_dict(cls, payload):
        obj = cls(payload["variable"])
        obj.coeffs_ = np.asarray(payload["coeffs"], dtype=float)
        obj.n_train_rows_ = payload["n_train_rows"]
        return obj


class PureNWPCrossModelOffsetPrior(_JsonPrior):
    """Estimate GFS minus IFS with fixed lapse anchors, never label-fitted gamma.

    Each paired station-day has unit total weight regardless of lead multiplicity.
    With no paired support the alignment is exactly the identity.
    """

    def __init__(self, variable: Variable, lambda_gfs_align: float = 0., k: float = 100.):
        if variable not in ANCHORS or lambda_gfs_align not in (0., .5, 1.) or not k > 0:
            raise ValueError("Invalid GFS alignment parameters")
        self.variable, self.lambda_gfs_align, self.k = variable, lambda_gfs_align, k

    @staticmethod
    def _design(df):
        dz = np.nan_to_num(values(df, "dz_GFS")).clip(-2000., 2000.)
        lead = np.nan_to_num(values(df, "lead_h_end"), nan=48.)
        return np.column_stack((harmonics(df)[:, :3], dz / 1000., (lead - 48.) / 24.))

    def fit(self, df_train):
        assert_train_fit(df_train)
        diff = values(df_train, f"fc_{self.variable}4_GFS") - values(df_train, f"fc_{self.variable}4_IFS")
        if "dz_GFS" in df_train and "dz_IFS" in df_train:
            diff += ANCHORS[self.variable] * (values(df_train, "dz_GFS").clip(-2000., 2000.)
                                              - values(df_train, "dz_IFS").clip(-2000., 2000.))
        ok = np.isfinite(diff)
        pairs = df_train.loc[ok]
        days = pairs.groupby(["station_id", "target_date_utc"], sort=False)
        self.n_station_days_ = days.ngroups
        self.support_shrink_ = self.n_station_days_ / (self.n_station_days_ + self.k)
        self.coeffs_ = np.zeros(5)
        if ok.any():
            w = 1. / days.station_id.transform("size").to_numpy(dtype=float)
            x = self._design(pairs)
            xtw = x.T * w
            reg = np.diag([0., 10., 10., 10., 10.])
            self.coeffs_ = np.linalg.solve(xtw @ x + reg, xtw @ diff[ok])
        return self

    def predict(self, df):
        """Return support-shrunk D_GI before the ablation multiplier."""
        return self.support_shrink_ * _dot(self._design(df), self.coeffs_)

    def adjust(self, df, gfs_prior):
        return np.asarray(gfs_prior, dtype=float) - self.lambda_gfs_align * self.predict(df)

    def to_dict(self):
        return dict(variable=self.variable, lambda_gfs_align=self.lambda_gfs_align, k=self.k,
                    n_station_days=self.n_station_days_, coeffs=self.coeffs_.tolist(),
                    uses_station_observations=False)

    @classmethod
    def from_dict(cls, payload):
        obj = cls(payload["variable"], payload["lambda_gfs_align"], payload["k"])
        obj.n_station_days_ = payload["n_station_days"]
        obj.support_shrink_ = obj.n_station_days_ / (obj.n_station_days_ + obj.k)
        obj.coeffs_ = np.asarray(payload["coeffs"], dtype=float)
        return obj
