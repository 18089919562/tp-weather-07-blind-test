"""Daily extrema reconstruction. All fitted decisions are internal to train_fit."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from tp07.data.history import compute_ewma_history
from tp07.models.cold_head import DEFAULT_SEEDS, compute_cell_weights
from tp08_extvars.anti_leakage import (
    CLEAN_EXTREMA_D6_41_COLS, assert_cold_start_identity, assert_tp08_features_clean,
)
from tp08_extvars.config import (
    TP06_PRIOR_WEIGHTS, assert_lgb_cpu_params, assert_safe_output_path, atomic_write_json,
    atomic_write_text, enforce_pure_cpu, sha256_file, to_utc_ns, write_dir_sha256sums,
)
from tp08_extvars.cv_eval import make_dev_station_group_folds, make_purged_temporal_blocks
from tp08_extvars.pk_contract import OOFConformalQuantileCalibrator, verify_bundle_sha256sums
from tp08_extvars.tmax_tmin_prior import (
    ANCHORS, PureNWPCrossModelOffsetPrior, Seasonal6hToContOffsetPrior,
    TP08ExtremaLapsePrior, TP08ExtremaLapsePriorConfig, Variable,
    assert_train_fit, harmonics, locked_stations, train_fit_mask, values,
)

MODELS = ("IFS", "AIFS", "GFS")
WEIGHTS = np.array([TP06_PRIOR_WEIGHTS[m] for m in MODELS])
EXTRA_AUX = (
    "d5_ims_snow_binary", "d5_modis_surface_albedo", "d7_tp_thermal_skt_minus_t2m_raw_k",
    *(f"d7_gfs_{var}_{hour}z" for var in ("pblh_m", "inv_strength_c", "lapse_rate_c_km")
      for hour in ("00", "12")),
)


@dataclass(frozen=True)
class TP08ExtremaConfig:
    variable: Variable = "tmax"
    rubric: Literal["official", "synoptic4"] = "official"
    history_policy: Literal["causal_lag0", "causal_lag14"] = "causal_lag0"
    half_life_days: float = 21.
    fast_half_life_days: float = 7.
    max_window_days: int = 56
    gate_mode: Literal["G0_legacy", "G1_protected", "G2_direct_anchor"] = "G1_protected"
    gate_k: float = 2.
    lambda_w_dyn: float = .5
    fast_bias_weight: float = 0.
    lambda_c_grid: tuple[float, ...] = (0., .25, .5, .75, 1.)
    lambda_h_grid: tuple[float, ...] = (1.,)
    hist_feature_mode: Literal["full", "compact_model_agnostic"] = "full"
    cold_bound_m: float | None = None
    hist_bound_m: float = 2.5
    allow_dtr_prior: bool | None = None
    use_trajectories: bool = True
    use_extra_aux: bool = True
    enable_cold_pool_prior: bool = True
    lambda_gfs_align: float = 0.
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    max_depth: int = 4
    num_leaves: int = 11
    min_data_in_leaf: int = 100
    lambda_l2: float = 20.
    lambda_l1: float = 1.
    learning_rate: float = .05
    max_rounds: int = 150
    stopping_rounds: int = 25
    max_bin: int = 63
    num_threads: int = 2
    deterministic: bool = True

    def __post_init__(self):
        if self.variable not in ANCHORS or self.rubric not in ("official", "synoptic4"):
            raise ValueError("Invalid daily target")
        if self.history_policy not in ("causal_lag0", "causal_lag14"):
            raise ValueError("Invalid history policy")
        if self.gate_mode not in ("G0_legacy", "G1_protected", "G2_direct_anchor"):
            raise ValueError("Invalid history gate")
        if self.hist_feature_mode not in ("full", "compact_model_agnostic"):
            raise ValueError("Invalid hist_feature_mode")
        if self.cold_bound_m is None:
            object.__setattr__(self, "cold_bound_m", 1. if self.variable == "tmax" else 2.)
        if self.allow_dtr_prior is None:
            object.__setattr__(self, "allow_dtr_prior", self.variable == "tmin")
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(self, "lambda_c_grid", tuple(sorted(set(self.lambda_c_grid))))
        object.__setattr__(self, "lambda_h_grid", tuple(sorted(set(self.lambda_h_grid))))
        if not self.seeds or len(set(self.seeds)) != len(self.seeds) or not all(
                type(s) is int and s >= 0 for s in self.seeds):
            raise ValueError("Expected distinct integer seeds")
        if self.num_threads != 2 or not self.deterministic or not 1 <= self.max_rounds <= 150:
            raise ValueError("Expected deterministic two-thread training with 1..150 rounds")
        if self.lambda_gfs_align not in (0., .5, 1.) or not self.lambda_c_grid or not self.lambda_h_grid or not all(
                0 <= v <= 1 for v in (*self.lambda_c_grid, *self.lambda_h_grid, self.lambda_w_dyn, self.fast_bias_weight)):
            raise ValueError("Invalid blend coefficient")
        if not all(v > 0 and np.isfinite(v) for v in (
            self.gate_k, self.cold_bound_m, self.hist_bound_m, self.stopping_rounds,
            self.half_life_days, self.fast_half_life_days, self.max_window_days,
        )):
            raise ValueError("Invalid gate, bounds or history window")

    @property
    def lag_days(self):
        return 14 if self.history_policy == "causal_lag14" else 0

    @property
    def suffix(self):
        return "4" if self.rubric == "synoptic4" else ""

    @property
    def obs_col(self):
        return f"obs_{self.variable}{self.suffix or '_official'}"

    @property
    def avail_col(self):
        return "obs_syn4_avail_utc" if self.suffix else f"obs_{self.variable}_avail_utc"


def _clean(cols, head):
    assert_tp08_features_clean(cols, head=head)
    if any(c.startswith("obs_") or c.endswith("_avail_utc") for c in cols):
        raise ValueError("Observation audit columns cannot be model features")


def _blend(mat, weights=WEIGHTS):
    ok = np.isfinite(mat)
    w = np.where(ok, weights, 0.)
    total = w.sum(axis=1)
    return np.divide((np.where(ok, mat, 0.) * w).sum(axis=1), total,
                     out=np.full(len(mat), np.nan), where=total > 0.)


def _forecasts(df, var, suffix):
    return np.column_stack([values(df, f"fc_{var}{suffix}_{m}") for m in MODELS])


def _spread(mat):
    avg = _blend(mat, np.ones(3))
    return np.sqrt(_blend((mat - avg[:, None])**2, np.ones(3)))


def _trajectories(df, var):
    out = {}
    for m in ("GFS", "IFS"):
        out[f"native_minus_syn4_{m.lower()}"] = values(df, f"fc_{var}_{m}") - values(df, f"fc_{var}4_{m}")
    steps = np.stack([np.column_stack([values(df, f"fc_t2m_{hh}z_{m}") for hh in ("06", "12", "18", "24")])
                      for m in MODELS], axis=1)
    # Use the same models at all phases. A change in model mix is not a temperature tendency.
    complete = np.isfinite(steps).all(axis=2)
    path = np.column_stack([_blend(np.where(complete, step, np.nan)) for step in steps.transpose(2, 0, 1)])
    a, b, c, d = path.T
    out.update(trajectory_rise_06_12=b-a, trajectory_fall_12_18=b-c,
               trajectory_fall_18_24=c-d, trajectory_range=np.ptp(path, axis=1),
               trajectory_curvature=b+c-a-d,
               peak_phase=np.where(np.isfinite(a), path.argmax(axis=1), np.nan),
               trough_phase=np.where(np.isfinite(a), path.argmin(axis=1), np.nan))
    return out


@dataclass
class _ColdData:
    x: pd.DataFrame
    prior: np.ndarray
    physical: np.ndarray


class _Physics:
    def __init__(self, cfg):
        self.cfg = cfg
        self.prior = TP08ExtremaLapsePrior(TP08ExtremaLapsePriorConfig(
            cfg.variable, enable_cold_pool_term=cfg.enable_cold_pool_prior,
            use_extra_aux=cfg.use_extra_aux))
        self.bridge = Seasonal6hToContOffsetPrior(cfg.variable)
        self.align = (PureNWPCrossModelOffsetPrior(cfg.variable, cfg.lambda_gfs_align)
                      if cfg.lambda_gfs_align else None)

    def fit(self, df):
        cfg = self.cfg
        # Both bridges see the entire legal NWP panel, including unlabelled pairs.
        self.bridge.fit(df)
        if self.align:
            self.align.fit(df)
        spec = [(f"fc_{cfg.variable}{cfg.suffix}_{m}", f"dz_{m}", WEIGHTS[j])
                for j, m in enumerate(MODELS)]
        self.prior.fit(df, obs_col=cfg.obs_col, model_spec=spec)
        return self

    def transform(self, df):
        cfg = self.cfg
        raw = _forecasts(df, cfg.variable, cfg.suffix)
        dz = np.column_stack([values(df, f"dz_{m}") for m in MODELS]).clip(-2000., 2000.)
        if cfg.rubric == "official":
            raw[:, 1] += self.bridge.predict(df)
        gamma = np.full_like(raw, np.nan)
        phys = np.full_like(raw, np.nan)
        pool = np.zeros(len(df))
        for j in range(len(MODELS)):
            valid = np.isfinite(raw[:, j]) & np.isfinite(dz[:, j])
            if not valid.any():
                continue
            terms = self.prior.predict_components(df, dz[:, j])
            gamma[valid, j] = terms["gamma"][valid]
            pool = -terms["A_pool"]
            phys[:, j] = raw[:, j] + gamma[:, j] * dz[:, j] - pool + terms["A_ridge"]
        if self.align:
            phys[:, 2] = self.align.adjust(df, phys[:, 2])
        avail = np.isfinite(phys)
        prior = _blend(phys)
        mean_dz = _blend(np.where(avail, dz, np.nan))
        _, sin, cos, sin2, cos2 = harmonics(df).T
        features = dict(sin_doy=sin, cos_doy=cos, sin_2doy=sin2, cos_2doy=cos2,
                        mean_dz_wmean=mean_dz, abs_dz_m=np.abs(mean_dz),
                        y_prior_adapt=prior, y_prior_gamma=_blend(gamma),
                        y_prior_lapse_adj=prior-_blend(np.where(avail, raw, np.nan)),
                        n_models_avail=avail.sum(axis=1), adj_spread_std=_spread(phys),
                        pool_strength=pool)
        for c in ("station_elev_m", "forecast_day", "init_cycle_utc", "lead_h_end",
                  "aux_00z_missing", "aux_12z_missing", *CLEAN_EXTREMA_D6_41_COLS):
            features[c] = values(df, c)
        for hour in ("00z", "12z"):
            for name in ("wind", "cloud", "rh"):
                c = f"gfs_{name}_{hour}"
                features[c] = values(df, c)
        features["clear_calm_00z"] = (1 - np.clip(features["gfs_cloud_00z"]/100, 0, 1)) * np.exp(
            -np.maximum(0., features["gfs_wind_00z"]) / 3)
        features["clear_day_12z"] = 1 - np.clip(features["gfs_cloud_12z"]/100, 0, 1)
        if cfg.allow_dtr_prior:
            # Fixed anchors for the paired DTR avoid borrowing the other target's labels.
            dtr = _forecasts(df, "tmax", cfg.suffix) - _forecasts(df, "tmin", cfg.suffix)
            features["dtr_prior"] = _blend(dtr + (ANCHORS["tmax"] - ANCHORS["tmin"]) * dz)
        if cfg.use_trajectories:
            features.update(_trajectories(df, cfg.variable))
        if cfg.use_extra_aux:
            features.update({c: values(df, c) for c in EXTRA_AUX})
        _clean(features, "cold")
        return _ColdData(pd.DataFrame(features, dtype=np.float32), prior, phys)


COMPACT_HIST_STATIC_COLS: tuple[str, ...] = (
    "sin_doy", "cos_doy", "sin_2doy", "cos_2doy",
    "forecast_day", "init_cycle_utc", "lead_h_end",
    "station_elev_m", "mean_dz_wmean", "abs_dz_m", "y_prior_lapse_adj", "adj_spread_std",
    "d6_svf", "d6_slope_1km_deg", "d6_tpi_5km", "d6_valley_depth_5km_m", "d6_relief_5km",
    "d6_horizon_loss_dec_sol_min", "d5_ims_snow_binary", "d5_modis_surface_albedo",
    "d7_tp_thermal_skt_minus_t2m_raw_k",
)


@dataclass
class _History:
    x: pd.DataFrame
    n_eff: np.ndarray
    gate: np.ndarray
    reference: np.ndarray
    B0: np.ndarray
    Bdyn: np.ndarray
    B: np.ndarray
    calibrated: np.ndarray
    n_static_cols: int = 0


def _max_utc_ns(a: pd.Series, b: pd.Series) -> pd.Series:
    a_ns = a.astype("int64").to_numpy()
    b_ns = b.astype("int64").to_numpy()
    inat = np.iinfo(np.int64).min
    out = np.where((a_ns == inat) | (b_ns == inat), inat, np.maximum(a_ns, b_ns))
    return pd.Series(pd.to_datetime(out, utc=True, unit="ns"), index=a.index)


def _min_utc_ns(a: pd.Series, b: pd.Series) -> pd.Series:
    a_ns = a.astype("int64").to_numpy()
    b_ns = b.astype("int64").to_numpy()
    inat = np.iinfo(np.int64).min
    out = np.where((a_ns == inat) | (b_ns == inat), inat, np.minimum(a_ns, b_ns))
    return pd.Series(pd.to_datetime(out, utc=True, unit="ns"), index=a.index)


_EXTREMA_OBS_AVAIL_EXTRA = ("obs_available_time", "obs_actual_available_time")
_EXTREMA_FC_AVAIL_COLS = (
    "actual_available_time", "fc_available_time",
    "forecast_available_time", "forecast_actual_available_time",
)


def _history(df, data, cold, cfg):
    """EWMA of physical errors by station. 03Z reports still describe a 00Z day end."""
    obs = values(df, cfg.obs_col)
    end = to_utc_ns(df.obs_valid_end_utc)
    avail = to_utc_ns(df[cfg.avail_col])
    ready = _max_utc_ns(end, avail)
    for col in _EXTREMA_OBS_AVAIL_EXTRA:
        if col in df and col != cfg.avail_col:
            ready = _max_utc_ns(ready, to_utc_ns(df[col]))
    for col in _EXTREMA_FC_AVAIL_COLS:
        if col in df:
            ready = _max_utc_ns(ready, to_utc_ns(df[col]))
    init = to_utc_ns(df.forecast_init_time)
    if "cutoff_utc" in df:
        init = _min_utc_ns(init, to_utc_ns(df.cutoff_utc))
    locked = locked_stations(df) | init.isna().to_numpy()
    if "split" in df:
        locked |= df["split"].isin(["holdout_test", "research_aws"]).to_numpy()
    work = pd.DataFrame(dict(
        station_id=df.station_id.to_numpy(),
        forecast_init_time=init.array,
        obs_valid_end_utc=end.array,
        obs_first_seen_utc=ready.array,
        lead_h_end=values(df, "lead_h_end"),
        label=np.where(ready.notna(), obs, np.nan),
    ))
    work[list(MODELS)] = data.physical
    kwargs = dict(valid_col="obs_valid_end_utc", lead_col="lead_h_end", obs_col="label", lag_days=cfg.lag_days,
                  max_window_days=cfg.max_window_days, separate_valid_hours=False, dedup_policy="mean",
                  locked_mask=locked, auto_lock_holdout_and_aws=True, err_clip=17., alpha_k=3.)
    slow = compute_ewma_history(work, MODELS, half_life_days=cfg.half_life_days, **kwargs)
    fast = compute_ewma_history(work, MODELS, half_life_days=cfg.fast_half_life_days, **kwargs)
    bias, sd, n = slow["ewma_bias"], slow["ewma_stdev"], slow["n_eff"]
    fbias = fast["ewma_bias"]
    avail = np.isfinite(data.physical)
    if cfg.fast_bias_weight > 0.0:
        w_f = float(cfg.fast_bias_weight)
        eff_bias = np.where(
            np.isfinite(fbias) & np.isfinite(bias),
            (1.0 - w_f) * bias + w_f * fbias,
            np.where(np.isfinite(bias), bias, fbias),
        )
    else:
        eff_bias = bias
    calibrated = data.physical - slow["alpha"] * np.nan_to_num(eff_bias)
    b0 = _blend(calibrated)
    # Back off unreliable variance estimates toward a common 2.5 C scale.
    conf = slow["conf"]
    variance = conf * np.nan_to_num(sd)**2 + (1.-conf) * 2.5**2 + .8**2
    dyn = _blend(calibrated, WEIGHTS / variance)
    b = b0 + cfg.lambda_w_dyn * (dyn - b0)
    ne = np.nan_to_num(_blend(np.where(avail, n, np.nan)))
    active = np.isfinite(ne) & (ne > 0.)
    g = ne / (ne + cfg.gate_k)
    ref = cold.copy()
    if cfg.gate_mode == "G1_protected":
        ref[active] = (1.-g[active]) * cold[active] + g[active] * b[active]
    elif cfg.gate_mode == "G2_direct_anchor":
        ref[active] = b[active]
    if cfg.hist_feature_mode == "compact_model_agnostic":
        static_cols = [c for c in COMPACT_HIST_STATIC_COLS if c in data.x.columns]
        base_x = data.x[static_cols]
        feats = dict(
            hist_gate=g,
            hist_n_eff=ne,
            calibrated_spread=_spread(calibrated),
            fast_slow_bias_diff=_blend(np.where(avail, fbias - bias, np.nan)),
            Bdyn_minus_B0=dyn - b0,
        )
    else:
        base_x = data.x
        feats = dict(
            hist_gate=g,
            hist_n_eff=ne,
            cold_minus_B0=cold - b0,
            cold_minus_Bdyn=cold - dyn,
            cold_physical_adj=cold - data.prior,
            calibrated_spread=_spread(calibrated),
            fast_slow_bias_diff=_blend(np.where(avail, fbias - bias, np.nan)),
        )
    for j, m in enumerate(MODELS):
        feats[f"hist_ewma_{m.lower()}_bias"] = bias[:, j]
        feats[f"hist_ewma_{m.lower()}_stdev"] = sd[:, j]
        feats[f"hist_ewma_{m.lower()}_n_eff"] = n[:, j]
    x = pd.concat([base_x, pd.DataFrame(feats, dtype=np.float32)], axis=1)
    _clean(x.columns, "hist")
    return _History(x, ne, g, ref, b0, dyn, b, calibrated, n_static_cols=base_x.shape[1])


def _bound(x, m):
    return m * np.tanh(x / m)


def _weights(df):
    return compute_cell_weights(df, lead_col="lead_h_end")


def _median(iters, cfg):
    return min(cfg.max_rounds, max(10, int(np.median(iters))))


def _dropout(df, x, target, gate, w, seed, n_cold):
    """Drop whole station-weeks year-round. Train a weak zero-residual target there."""
    stamp = to_utc_ns(df.target_date_utc)
    monday = stamp - pd.to_timedelta(stamp.dt.day_of_week, unit="D")
    group = df.groupby(["station_id", monday], sort=True).ngroup().to_numpy()
    drop = np.random.default_rng(seed).random(group.max() + 1)[group] < .40
    drop |= gate <= 0.
    x.iloc[drop, n_cold:] = np.nan
    x.loc[drop, ["hist_gate", "hist_n_eff"]] = 0.
    target[drop] = 0.
    gate[drop] = 1.  # surrogate loss for dropped rows only, inference always bypasses them
    w[drop] *= .25


def _train(cfg, df, x, residual, tr, *, seed, rounds, va=None, history=None, n_cold=0):
    """Only inner folds have a validation Dataset. Both losses use bounded predictions."""
    is_hist = history is not None
    bound = cfg.hist_bound_m if is_hist else cfg.cold_bound_m
    weights = _weights(df.loc[tr])
    xtr = x.loc[tr].copy()
    ytr = residual[tr]
    gate = history.gate[tr] if is_hist else np.ones(len(ytr))
    if is_hist:
        _dropout(df.loc[tr], xtr, ytr, gate, weights, seed, n_cold)

    def objective(raw, dataset):
        # Pseudo-Huber gradient and positive Gauss-Newton curvature through tanh.
        t = np.tanh(raw / bound)
        err = gate * bound * t - dataset.get_label()
        scale = np.hypot(1., err / 1.5)
        slope = gate * (1.-t*t)
        return weights * slope * err / scale, weights * (slope**2 / scale**3 + 1e-6)

    params = dict(objective=objective, metric="None", seed=int(seed), device_type="cpu",
                  force_col_wise=True, verbosity=-1, feature_fraction=.85,
                  **{k: getattr(cfg, k) for k in ("learning_rate", "max_depth", "num_leaves",
                     "min_data_in_leaf", "lambda_l1", "lambda_l2", "max_bin", "num_threads", "deterministic")})
    assert_lgb_cpu_params(params)
    train = lgb.Dataset(xtr, label=ytr)
    kwargs = {}
    if va is not None:
        wv = _weights(df.loc[va])
        gv = history.gate[va] if is_hist else 1.

        def metric(raw, dataset):
            err = np.abs(gv * _bound(raw, bound) - dataset.get_label())
            return "cell_mae", np.average(err, weights=wv), False

        kwargs = dict(valid_sets=[lgb.Dataset(x.loc[va], label=residual[va], reference=train)],
                      feval=metric, callbacks=[lgb.early_stopping(cfg.stopping_rounds, verbose=False)])
    booster = lgb.train(params, train, num_boost_round=rounds, **kwargs)
    _clean(booster.feature_name(), "hist" if is_hist else "cold")
    return booster


def _predict(booster, x):
    return booster.predict(x, raw_score=True, num_threads=2)


def _ensemble(boosters, x):
    return np.mean([_predict(b, x) for b in boosters.values()], axis=0)


def _one_se(cfg, df, folds, ok, residual, adjustment):
    """Use spatial folds as replication units, not correlated station/lead rows."""
    scores = []
    for fold in np.unique(folds[ok]):
        ix = ok & (folds == fold)
        w = _weights(df.loc[ix])
        scores.append([np.average(abs(residual[ix] - lam * adjustment[ix]), weights=w)
                       for lam in cfg.lambda_c_grid])
    mean = np.mean(scores, axis=0)
    best = mean.argmin()
    se = np.std(np.asarray(scores)[:, best], ddof=1) / np.sqrt(len(scores)) if len(scores) > 1 else 0.
    chosen = np.flatnonzero(mean <= mean[best] + se)[0]
    return cfg.lambda_c_grid[chosen], dict(grid_mae=mean.tolist(), best_se=float(se))


@dataclass
class _OOF:
    data: _ColdData
    cold: np.ndarray
    history: _History
    iters: list[int]
    shrink: float
    scores: dict


def _cross_fit(df, cfg, fit_mask, *, n_folds: int = 5):
    """Spatial cross-fit within a prefix. Later rows only receive predictions.

    Every station's physical residual series uses the same held-out model for
    all dates and leads. Neither EWMA nor the HistHead sees in-sample priors.
    """
    folds = make_dev_station_group_folds(df, n_folds=n_folds)
    y = values(df, cfg.obs_col)
    prior = np.full(len(df), np.nan)
    physical = np.full((len(df), 3), np.nan)
    raw = np.zeros(len(df))
    frames, iters = [], []
    for k in np.unique(folds):
        held = folds == k
        train = fit_mask & ~held
        if not (train & np.isfinite(y)).any():
            raise ValueError("Insufficient independent labelled WMO groups for cross-fitting")
        physics = _Physics(cfg).fit(df.loc[train])
        # Do not materialize other folds' post-cutoff rows during forward CV.
        idx = np.flatnonzero(train | held)
        part = df.iloc[idx].reset_index(drop=True)
        data = physics.transform(part)
        loss = y[idx] - data.prior
        tr = train[idx] & np.isfinite(loss)
        test = held[idx]
        va = test & fit_mask[idx] & np.isfinite(loss)
        booster = _train(cfg, part, data.x, loss, tr, seed=cfg.seeds[0] + int(k),
                         rounds=cfg.max_rounds, va=va if va.any() else None)
        if va.any():
            iters.append(booster.best_iteration or cfg.max_rounds)
        x = data.x.loc[test].copy()
        x.index = idx[test]
        frames.append(x)
        raw[held] = _predict(booster, x)
        prior[held] = data.prior[test]
        physical[held] = data.physical[test]
    if not iters:
        raise ValueError("No eligible spatial OOF rows")
    data = _ColdData(pd.concat(frames).sort_index(), prior, physical)
    ok = fit_mask & np.isfinite(y - prior)
    adj = _bound(raw, cfg.cold_bound_m)
    shrink, scores = _one_se(cfg, df, folds, ok, y-prior, adj)
    cold = prior + shrink * adj
    return _OOF(data, cold, _history(df, data, cold, cfg), iters, shrink, scores)


def _hist_fit(df, cfg, oof, tr, seed, rounds, va=None):
    h = oof.history
    residual = values(df, cfg.obs_col) - h.reference
    return _train(cfg, df, h.x, residual, tr, seed=seed, rounds=rounds, va=va,
                  history=h, n_cold=h.n_static_cols)


def _apply_history(cfg, h, cold, boosters, mask=None, *, lambda_h: float = 1.0):
    """AL-08. Never evaluate HistHead or its reference on inactive indices."""
    n_eff = h.n_eff
    active = np.isfinite(n_eff) & (n_eff > 0.0)
    if mask is not None:
        active &= mask
    y_hat = cold.copy()
    if active.any():
        if lambda_h == 0.0:
            y_hat[active] = h.reference[active]
        else:
            r = _ensemble(boosters, h.x.loc[active])
            y_hat[active] = h.reference[active] + lambda_h * h.gate[active] * _bound(r, cfg.hist_bound_m)
    assert_cold_start_identity(y_hat, cold, n_eff)
    return y_hat


def _history_cv(df, cfg, oof, ok):
    blocks = make_purged_temporal_blocks(df, label_end_col="obs_valid_end_utc", purge_days=14)
    blocks = [(name, tr, va) for name, tr, va in blocks if (tr & ok).any() and (va & ok).any()]
    if not blocks:
        folds = make_dev_station_group_folds(df, n_folds=5)
        blocks = [(f"WMO-{k}", folds != k, folds == k) for k in np.unique(folds)]
    iters, names = [], []
    ref_oof = np.full(len(df), np.nan)
    delta_oof = np.zeros(len(df))
    neff = np.zeros(len(df))
    block_id = np.full(len(df), -1, dtype=np.int32)
    for b_idx, (name, tr, va) in enumerate(blocks):
        if not (va & ok).any():
            continue
        # Rebuild label-dependent upstream fits before the purge cutoff. A
        # two-group synthetic panel cannot be subdivided again for inner CV.
        local = oof if df.loc[tr & ok, "station_id"].nunique() < 2 else _cross_fit(df, cfg, tr, n_folds=2)
        booster = _hist_fit(df, cfg, local, tr & ok, cfg.seeds[0], cfg.max_rounds, va & ok)
        iters.append(booster.best_iteration or cfg.max_rounds)
        names.append(name)
        h_loc = local.history
        ne_va = h_loc.n_eff[va]
        act_va = va & np.isfinite(h_loc.n_eff) & (h_loc.n_eff > 0.0)
        ref_oof[va] = local.cold[va]
        if act_va.any():
            ref_oof[act_va] = h_loc.reference[act_va]
            r_va = _predict(booster, h_loc.x.loc[act_va])
            delta_oof[act_va] = h_loc.gate[act_va] * _bound(r_va, cfg.hist_bound_m)
        neff[va] = ne_va
        block_id[va] = b_idx

    # Calibrate lambda_h across blocks via 1-SE rule (exact §2.2 freeze-fallback when HistHead adds no gain!)
    y = values(df, cfg.obs_col)
    if len(cfg.lambda_h_grid) == 1:
        lam_h = float(cfg.lambda_h_grid[0])
    else:
        warm_ok = ok & (block_id >= 0) & (neff > 0.0) & np.isfinite(ref_oof)
        if not warm_ok.any():
            lam_h = float(cfg.lambda_h_grid[0])
        else:
            b_scores = []
            for b_i in sorted(set(block_id[warm_ok].tolist())):
                bm = warm_ok & (block_id == b_i)
                w_b = _weights(df.loc[bm])
                b_scores.append([
                    float(np.average(np.abs(y[bm] - (ref_oof[bm] + lh * delta_oof[bm])), weights=w_b))
                    for lh in cfg.lambda_h_grid
                ])
            means = np.mean(b_scores, axis=0)
            best_i = int(np.argmin(means))
            se = float(np.std(np.asarray(b_scores)[:, best_i], ddof=1) / np.sqrt(len(b_scores))) if len(b_scores) > 1 else 0.0
            chosen_i = int(np.flatnonzero(means <= means[best_i] + se)[0])
            lam_h = float(cfg.lambda_h_grid[chosen_i])

    pred = np.where(np.isfinite(ref_oof), ref_oof + lam_h * delta_oof, np.nan)
    return iters, names, pred, neff, lam_h


def _groups(df, neff):
    season = (to_utc_ns(df.target_date_utc).dt.month.to_numpy() % 12) // 3
    return np.array(["cold_", "warm_"])[(neff > 0).astype(int)] + np.array(
        ["DJF", "MAM", "JJA", "SON"])[season]


class TP08ExtremaDualHeadModel:
    """One variable and rubric. Supply a chronological context panel for warm forecasts."""

    def __init__(self, config: TP08ExtremaConfig | None = None):
        self.config = config or TP08ExtremaConfig()
        self.fitted_ = False

    def fit(self, df_panel):
        enforce_pure_cpu(2)
        self.fitted_ = False
        cfg = self.config
        ix = np.flatnonzero(train_fit_mask(df_panel))
        df = df_panel.iloc[ix].reset_index(drop=True)
        assert_train_fit(df)
        y = values(df, cfg.obs_col)
        # A. Fold-local lapse, bridges, physical anchors, and cold residuals.
        oof = _cross_fit(df, cfg, np.ones(len(df), dtype=bool))
        self.lambda_c_ = oof.shrink
        self.cold_median_iter_ = _median(oof.iters, cfg)

        # B. Fixed-round full refit. No external validation data enter fit().
        self.physics = _Physics(cfg).fit(df)
        full = self.physics.transform(df)
        ok = np.isfinite(y - full.prior)
        self.cold_features_ = list(full.x)
        self.cold_boosters_ = {
            seed: _train(cfg, df, full.x, y-full.prior, ok, seed=seed, rounds=self.cold_median_iter_)
            for seed in cfg.seeds
        }
        del full

        # C. Round selection uses prefix-only upstream fits. Final history
        # targets and features both come from the full spatial cross-fit.
        hist_iters, blocks, pred, neff, self.lambda_h_ = _history_cv(df, cfg, oof, ok)
        self.hist_median_iter_ = _median(hist_iters, cfg)
        self.hist_features_ = list(oof.history.x)
        self.hist_boosters_ = {
            seed: _hist_fit(df, cfg, oof, ok, seed, self.hist_median_iter_) for seed in cfg.seeds
        }

        # D. Cold calibration on spatial OOF, warm on held-out HistHead rows.
        warm = (neff > 0) & np.isfinite(pred) & ok
        groups = _groups(df, np.zeros(len(df)))
        self.quantile_calibrator = OOFConformalQuantileCalibrator(non_negative=False).fit(
            np.r_[y[ok], y[warm]], np.r_[oof.cold[ok], pred[warm]],
            groups=np.r_[groups[ok], _groups(df, neff)[warm]])
        self.oof_ = pd.DataFrame(dict(y_prior_oof=oof.data.prior, y_cold=oof.cold,
                                      y_hat=pred, n_eff=neff), index=df_panel.index[ix])
        self.fit_summary_ = dict(
            train_rows=int(ok.sum()), train_unique_stations=df.loc[ok, "station_id"].nunique(),
            train_target_max_utc=str(to_utc_ns(df.target_date_utc).max()),
            train_valid_max_utc=str(to_utc_ns(df.obs_valid_end_utc).max()),
            val_core_rows=0, holdout_rows_in_fit=0, aws_rows_in_fit=0,
            cold_oof_iters=oof.iters, cold_median_iter=self.cold_median_iter_,
            lambda_c=self.lambda_c_, lambda_h=self.lambda_h_, **oof.scores, hist_blocks=blocks,
            hist_oof_iters=hist_iters, hist_median_iter=self.hist_median_iter_,
            warm_calibration_rows=int(warm.sum()))
        self.fitted_ = True
        return self

    @property
    def prior(self):
        return self.physics.prior

    def predict_components(self, df_panel, *, force_cold_start=False):
        if not self.fitted_:
            raise RuntimeError("Fit or load a daily extrema model first")
        cfg = self.config
        data = self.physics.transform(df_panel)
        if list(data.x) != self.cold_features_:
            raise ValueError("Cold feature mismatch")
        raw = _ensemble(self.cold_boosters_, data.x)
        cold = data.prior + self.lambda_c_ * _bound(raw, cfg.cold_bound_m)
        if force_cold_start:
            neff = gate = np.zeros(len(cold))
            pred = cold.copy()
            b0 = dyn = b = data.prior
            cal = data.physical
        else:
            h = _history(df_panel, data, cold, cfg)
            if list(h.x) != self.hist_features_:
                raise ValueError("History feature mismatch")
            pred = _apply_history(cfg, h, cold, self.hist_boosters_, lambda_h=float(getattr(self, "lambda_h_", 1.0)))
            neff, gate = h.n_eff, h.gate
            b0, dyn, b, cal = h.B0, h.Bdyn, h.B, h.calibrated
        q10, q50, q90 = self.quantile_calibrator.predict(pred, groups=_groups(df_panel, neff))
        return dict(y_hat=pred, y_cold=cold, n_eff=neff, gate=gate, y_prior_adapt=data.prior,
                    q10=q10, q50=q50, q90=q90, B0=b0, Bdyn=dyn, B=b, calibrated=cal,
                    n_models_avail=np.isfinite(data.physical).sum(axis=1))

    def predict(self, df_panel, *, force_cold_start=False):
        return self.predict_components(df_panel, force_cold_start=force_cold_start)["y_hat"]


    def _files(self):
        names = ["prior.json", "delta_6h_prior.json", "meta.json", "quantile_calibrator.json"]
        if self.config.lambda_gfs_align:
            names.append("gfs_align_prior.json")
        return names + [f"{head}_seed_{s}.txt" for head in ("cold", "hist") for s in self.config.seeds]

    def save(self, root_dir):
        if not self.fitted_:
            raise RuntimeError("Cannot save unfitted model")
        root = assert_safe_output_path(root_dir)
        self.prior.save(root / "prior.json")
        self.physics.bridge.save(root / "delta_6h_prior.json")
        if self.physics.align:
            self.physics.align.save(root / "gfs_align_prior.json")
        atomic_write_json(self.quantile_calibrator.to_dict(), root / "quantile_calibrator.json")
        for head, ensemble in (("cold", self.cold_boosters_), ("hist", self.hist_boosters_)):
            for seed, bst in ensemble.items():
                atomic_write_text(bst.model_to_string(), root / f"{head}_seed_{seed}.txt")
        atomic_write_json(dict(config=asdict(self.config), cold_features=self.cold_features_,
                               hist_features=self.hist_features_, fit_summary=self.fit_summary_),
                          root / "meta.json")
        files = self._files()
        manifest = dict(schema_version="tp08_extrema_v1", variable=self.config.variable,
                        rubric=self.config.rubric, files_sha256={f: sha256_file(root / f) for f in files})
        atomic_write_json(manifest, root / "manifest.json")
        write_dir_sha256sums(root, [*files, "manifest.json"])
        return root

    @classmethod
    def load(cls, root_dir, *, verify_sha256=True):
        enforce_pure_cpu(2)
        root = Path(root_dir)
        verified = verify_bundle_sha256sums(root_dir) if verify_sha256 else None

        def read(name):
            return json.loads((root / name).read_text(encoding="utf-8"))

        meta = read("meta.json")
        obj = cls(TP08ExtremaConfig(**meta["config"]))
        cfg = obj.config
        manifest = read("manifest.json")
        if (manifest["schema_version"], manifest["variable"], manifest["rubric"]) != (
                "tp08_extrema_v1", cfg.variable, cfg.rubric):
            raise ValueError("Incompatible bundle")
        if verify_sha256:
            if set(verified) != set(obj._files()) | {"manifest.json"} or manifest["files_sha256"] != {
                    name: verified[name] for name in obj._files()}:
                raise ValueError("Incomplete SHA256SUMS or inconsistent manifest")
        obj.physics = _Physics(cfg)
        obj.physics.prior = TP08ExtremaLapsePrior.load(root / "prior.json")
        obj.physics.bridge = Seasonal6hToContOffsetPrior.load(root / "delta_6h_prior.json")
        if cfg.lambda_gfs_align:
            obj.physics.align = PureNWPCrossModelOffsetPrior.load(root / "gfs_align_prior.json")
        obj.quantile_calibrator = OOFConformalQuantileCalibrator.from_dict(read("quantile_calibrator.json"))
        for head in ("cold", "hist"):
            cols = meta[f"{head}_features"]
            _clean(cols, head)
            ensemble = {}
            for seed in cfg.seeds:
                bst = lgb.Booster(model_file=str(root / f"{head}_seed_{seed}.txt"))
                _clean(bst.feature_name(), head)
                if bst.feature_name() != cols:
                    raise ValueError(f"{head} feature schema mismatch")
                ensemble[seed] = bst
            setattr(obj, f"{head}_boosters_", ensemble)
            setattr(obj, f"{head}_features_", cols)
        obj.fit_summary_ = meta["fit_summary"]
        obj.lambda_c_ = obj.fit_summary_["lambda_c"]
        obj.lambda_h_ = float(obj.fit_summary_.get("lambda_h", 1.0))
        obj.cold_median_iter_ = obj.fit_summary_["cold_median_iter"]
        obj.hist_median_iter_ = obj.fit_summary_["hist_median_iter"]
        obj.fitted_ = True
        return obj


def enforce_tmax_ge_tmin(tmax, tmin):
    """Orthogonal projection onto Tmax >= Tmin, leaving unpaired slots alone."""
    tx, tn = (np.array(a, dtype=float, copy=True) for a in (tmax, tmin))
    if tx.shape != tn.shape:
        raise ValueError("Extrema must refer to the same slots")
    bad = np.isfinite(tx) & np.isfinite(tn) & (tx < tn)
    report = dict(n_projected=int(bad.sum()), max_pre_deficit=float((tn[bad]-tx[bad]).max(initial=0.)))
    tx[bad] = tn[bad] = (tx[bad] + tn[bad]) / 2.
    return tx, tn, report


def _inverse_softplus(dtr):
    gap = np.maximum(.01, dtr)
    return gap + np.log(-np.expm1(-gap))


class JointMuDtrAdjuster:
    """Ridge correction of OOF midpoint and latent diurnal range (E07)."""

    @staticmethod
    def _design(tx, tn):
        mu = (tx + tn) / 2.
        d = _inverse_softplus(tx - tn)
        # Inverse softplus is non-positive below log(2). Floor only the
        # logarithmic regressor, retaining the signed latent value in the link.
        log_dtr = np.log(np.maximum(d, .1))
        return np.column_stack((np.ones(len(tx)), mu / 10., log_dtr)), mu, d

    def fit(self, df_oof, *, rubric="official"):
        assert_train_fit(df_oof)
        tx, tn = (values(df_oof, f"{v}_oof") for v in ("tmax", "tmin"))
        ox, on = (values(df_oof, TP08ExtremaConfig(v, rubric).obs_col) for v in ("tmax", "tmin"))
        ok = np.isfinite(tx + tn + ox + on) & (ox >= on)
        if not ok.any():
            raise ValueError("No paired finite train_fit OOF extrema")
        x, mu, d = self._design(tx[ok], tn[ok])
        target = np.column_stack(((ox[ok]+on[ok])/2. - mu, _inverse_softplus(ox[ok]-on[ok])-d))
        with threadpool_limits(limits=2, user_api="blas"):
            xtw = x.T * _weights(df_oof.loc[ok])
            self.coef_ = np.linalg.solve(xtw @ x + 20.*np.eye(3), xtw @ target)
        return self

    def predict(self, tmax, tmin):
        tx, tn = (np.array(a, dtype=float, copy=True) for a in (tmax, tmin))
        ok = np.isfinite(tx) & np.isfinite(tn)
        x, mu, d = self._design(tx[ok], tn[ok])
        dmu, dd = (x @ self.coef_).T
        half = .5 * np.logaddexp(0., d + dd)
        tx[ok], tn[ok] = mu + dmu + half, mu + dmu - half
        return tx, tn


def joint_components(tmax, tmin, *, cold_adjuster=None, warm_adjuster=None):
    """Pair aligned component dictionaries while keeping cold paths history-free."""
    tx, tn = dict(tmax), dict(tmin)
    reports = {}
    for key, adj in (("y_cold", cold_adjuster), ("y_hat", warm_adjuster)):
        a, b = tx[key], tn[key]
        x, y, reports[key] = enforce_tmax_ge_tmin(a, b)
        tx[key], tn[key] = adj.predict(a, b) if adj is not None else (x, y)
    # A mixed pair has one immutable cold value. Project the active side
    # onto the corresponding half-line instead of importing history into C.
    ax, an = (np.isfinite(p["n_eff"]) & (p["n_eff"] > 0) for p in (tx, tn))
    for p, active in ((tx, ax), (tn, an)):
        p["y_hat"][~active] = p["y_cold"][~active]
    x, y = tx["y_hat"], tn["y_hat"]
    bad = x < y
    x[bad & ax & ~an] = y[bad & ax & ~an]
    y[bad & an & ~ax] = x[bad & an & ~ax]
    for p in (tx, tn):
        if "q50" in p:
            delta = p["y_hat"] - p["q50"]
            p["q50"] = p["y_hat"].copy()
            p["q10"] = np.minimum(p["q50"], p["q10"] + delta)
            p["q90"] = np.maximum(p["q50"], p["q90"] + delta)
        assert_cold_start_identity(p["y_hat"], p["y_cold"], p["n_eff"])
    return tx, tn, reports

