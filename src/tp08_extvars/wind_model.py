"""Wind10m cold, causal history and independent strong-wind event heads."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from tp07.data.history import compute_ewma_history
from tp07.models.cold_head import compute_cell_weights
from tp07_eval.ext_vars.wind_model import extract_wind_model_matrices
from tp08_extvars.anti_leakage import (
    assert_cold_start_identity,
    assert_no_holdout_aws_or_test_in_dev,
    assert_tp08_features_clean,
)
from tp08_extvars.config import (
    CORE_27_YR_IDS, HOLDOUT_9_WMOS, RESEARCH_AWS_30_IDS, assert_lgb_cpu_params,
    atomic_write_json, atomic_write_text, enforce_pure_cpu, to_utc_ns, write_dir_sha256sums,
)
from tp08_extvars.cv_eval import make_dev_station_group_folds, make_purged_temporal_blocks
from tp08_extvars.data_loaders import (
    TRAIN_END_EXCLUSIVE, WIND_ATMOS_AUX_COLS, WIND_D6_COLS, WIND_MODEL_ORDER, WIND_PRIOR_WEIGHTS,
)
from tp08_extvars.pk_contract import OOFConformalQuantileCalibrator, verify_bundle_sha256sums
from tp08_extvars.wind_prior import (
    PriorMode, TP08WindPrior, TP08WindPriorConfig, Transform, column, transform_speed, weighted_mean,
)

SEEDS = (7001, 7002, 7003, 7004, 7005)
_AUX = (*WIND_ATMOS_AUX_COLS, "wind_x_log_pblh", "jet_x_svf", "wind_x_inv_damp")
_SCHEMA = "tp08_wind10m_v1"


@dataclass(frozen=True)
class TP08WindConfig:
    prior_mode: PriorMode = "piecewise_v4"
    history_policy: Literal["causal_lag0", "causal_lag14"] = "causal_lag0"
    gate_mode: Literal["G0_legacy", "G1_protected", "G2_direct_anchor"] = "G1_protected"
    gate_k: float = 2.0
    lambda_w_dyn: float = 0.5
    lambda_c_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    cold_bound_m: float = 1.0
    hist_bound_m: float = 2.0
    target_transform: Transform = "identity"
    loss_type: Literal["huber", "l1"] = "huber"
    use_vector_features: bool = True
    enable_strong_event_head: bool = True
    far_cap: float = 0.45
    max_depth: int = 4
    num_leaves: int = 11
    min_data_in_leaf: int = 120
    lambda_l2: float = 20.0
    lambda_l1: float = 1.0
    learning_rate: float = 0.05
    max_rounds: int = 150
    stopping_rounds: int = 25
    max_bin: int = 63
    num_threads: int = 2
    deterministic: bool = True
    seeds: tuple[int, ...] = SEEDS
    half_life_days: float = 21.0
    fast_half_life_days: float = 7.0
    max_window_days: int = 56
    obs_latency_h: int = 3
    huber_delta: float = 1.0

    @property
    def lag_days(self):
        return 14 if self.history_policy == "causal_lag14" else 0

    def __post_init__(self):
        if self.history_policy not in ("causal_lag0", "causal_lag14") or self.obs_latency_h < 0:
            raise ValueError("Invalid history policy")
        if self.gate_mode not in ("G0_legacy", "G1_protected", "G2_direct_anchor"):
            raise ValueError("Unknown gate")
        if self.loss_type not in ("huber", "l1") or self.target_transform not in ("identity", "log1p", "sqrt"):
            raise ValueError("Invalid wind loss or transform")
        if not (0 <= self.lambda_w_dyn <= 1 and 0 <= self.far_cap <= 1 and self.lambda_c_grid
                and all(0 <= v <= 1 for v in self.lambda_c_grid)
                and min(self.gate_k, self.cold_bound_m, self.hist_bound_m) > 0):
            raise ValueError("Invalid wind gate, bound or calibration grid")
        if (self.num_threads != 2 or not self.deterministic or not self.seeds
                or len(set(self.seeds)) != len(self.seeds) or not all(isinstance(s, int) for s in self.seeds)
                or min(self.stopping_rounds, self.max_rounds) < 1):
            raise ValueError("Require deterministic two-thread training with distinct seeds and positive rounds")


def wind_train_fit(df, obs_col="obs_wind_ms"):
    """Slice before reading labels. Reject any excluded station posing as a training station."""
    mask = df["split"].eq("train") & (to_utc_ns(df["forecast_valid_time"]) < TRAIN_END_EXCLUSIVE)
    train = df.loc[mask]
    assert_no_holdout_aws_or_test_in_dev(train, allow_val=False, context="wind train_fit")
    obs = column(train, obs_col)
    available = np.isfinite(extract_wind_model_matrices(train)[0]).any(axis=1)
    return train.loc[np.isfinite(obs) & (obs >= 0) & available].reset_index(drop=True)


def _vector_features(df, raw, speed):
    # Both components and a scalar forecast must survive the same model-subset mask.
    u, v = (np.column_stack([column(df, f"{axis}10_{m}") for m in WIND_MODEL_ORDER[:3]])
            for axis in ("u", "v"))
    keep = np.isfinite(raw[:, :3]) & np.isfinite(u) & np.isfinite(v)
    u, v = np.where(keep, u, np.nan), np.where(keep, v, np.nan)
    weights = WIND_PRIOR_WEIGHTS[:3]
    um, vm = weighted_mean(u, weights), weighted_mean(v, weights)
    mag = np.hypot(u, v)
    vec = np.hypot(um, vm)
    direction = np.where(vec >= 1e-6, vec, np.nan)
    unit = np.where(mag >= 1e-6, mag, np.nan)
    svf = column(df, "d6_svf")
    slope = column(df, "d6_slope_1km_deg")
    pbl = np.clip(column(df, "d7_gfs_pblh_m"), 0, 8000)
    inv = np.maximum(0, column(df, "d7_gfs_inv_strength_c"))
    return {
        "u10_wmean": um, "v10_wmean": vm, "vec_speed": vec,
        "vec_has_uv": keep.any(axis=1).astype(float),
        # Meteorological direction (clockwise from north, wind coming from).
        "sin_wind_dir": -um / direction, "cos_wind_dir": -vm / direction,
        "vec_dir_consistency": np.hypot(weighted_mean(u / unit, weights), weighted_mean(v / unit, weights)),
        "vec_cancel_ratio": vec / (weighted_mean(mag, weights) + 0.1),
        "scalar_minus_vec_speed": speed - vec,
        "u10_x_shelter": um * (1 - svf), "v10_x_shelter": vm * (1 - svf),
        "u10_x_slope": um * slope, "v10_x_slope": vm * slope,
        "wind_x_log_pblh": speed * np.log1p(pbl),
        "jet_x_svf": column(df, "d7_jet_speed_200hpa_ms") * svf,
        "wind_x_inv_damp": speed / (1 + inv),
    }


def build_wind_cold_features_tp08(
    df, raw_wind_mat=None, dz_mat=None, adj_wind_mat=None, y_prior_wind=None,
    scale_mat=None, offset_mat=None, *, use_vector_features=True,
):
    """Fixed allowlist, with no station keys, raw times, labels or history."""
    if raw_wind_mat is None:
        raw_wind_mat, dz_mat = extract_wind_model_matrices(df)
    raw = raw_wind_mat
    adj = raw if adj_wind_mat is None else adj_wind_mat
    valid = to_utc_ns(df["forecast_valid_time"])
    day = 2 * np.pi * valid.dt.day_of_year.to_numpy() / 365.25
    hour = np.pi * valid.dt.hour.to_numpy() / 12
    speed = weighted_mean(raw)
    prior = weighted_mean(adj) if y_prior_wind is None else y_prior_wind
    available = np.isfinite(raw)
    features = {
        "forecast_lead_hours": column(df, "forecast_lead_hours"),
        "sin_doy": np.sin(day), "cos_doy": np.cos(day),
        "sin_valid_hour": np.sin(hour), "cos_valid_hour": np.cos(hour),
        "y_raw_wmean": speed, "y_prior_wind": prior, "physical_shift": prior - speed,
        "n_models_avail": available.sum(axis=1),
        "mean_dz_wmean": weighted_mean(np.where(available, np.clip(dz_mat, -2000, 2000), np.nan)),
        "adj_spread": np.sqrt(weighted_mean((adj - prior[:, None])**2)),
        "raw_spread": np.sqrt(weighted_mean((raw - speed[:, None])**2)),
        "wind_x_svf": speed * column(df, "d6_svf"),
        "wind_x_cos_hour": speed * np.cos(hour),
    }
    for key, mat in (("local_slope", scale_mat), ("wind_intercept", offset_mat)):
        if mat is not None:
            features[key] = weighted_mean(np.where(available, mat, np.nan))
    for j, code in enumerate(WIND_MODEL_ORDER[:3]):
        features[f"adj_diff_{code.lower()}"] = adj[:, j] - prior
    for name in ("station_elev_m", "d6_dem30_minus_station_elev_m", *WIND_D6_COLS, *WIND_ATMOS_AUX_COLS):
        features[name] = column(df, name)
    if use_vector_features:
        features.update(_vector_features(df, raw, speed))
    assert_tp08_features_clean(features, head="cold")
    return pd.DataFrame(features, index=df.index, dtype=np.float32)


_NAT_NS = pd.NaT.value
_OBS_AVAIL_COLS = ("obs_wind_avail_utc", "obs_available_time", "obs_actual_available_time")
_FC_AVAIL_COLS = (
    "actual_available_time", "fc_available_time",
    "forecast_available_time", "forecast_actual_available_time",
)


def _max_ns_fail_closed(a_ns: np.ndarray, b_ns: np.ndarray) -> np.ndarray:
    """Elementwise int64 ns maximum; NaT on either operand propagates fail-closed NaT."""
    return np.where((a_ns == _NAT_NS) | (b_ns == _NAT_NS), _NAT_NS, np.maximum(a_ns, b_ns))


def _min_ns_fail_closed(a_ns: np.ndarray, b_ns: np.ndarray) -> np.ndarray:
    """Elementwise int64 ns minimum; NaT on either operand propagates fail-closed NaT."""
    return np.where((a_ns == _NAT_NS) | (b_ns == _NAT_NS), _NAT_NS, np.minimum(a_ns, b_ns))


def _history_inputs(df, cfg, obs_col):
    """Exact int64 ns per-row causal availability without cross-station coupling or cumulative barriers."""
    valid = to_utc_ns(df["forecast_valid_time"])
    init = to_utc_ns(df["forecast_init_time"])
    stations = df["station_id"].astype(str)
    locked = stations.isin(RESEARCH_AWS_30_IDS) | stations.str.extract(r"(\d{5})")[0].isin(HOLDOUT_9_WMOS)
    if "split" in df:
        locked |= df["split"].isin(["holdout_test", "research_aws"])

    valid_ns = valid.array.asi8
    latency_ns = int(cfg.obs_latency_h) * 3_600_000_000_000
    nominal_ns = np.where(
        (valid_ns != _NAT_NS) & (valid_ns <= np.iinfo(np.int64).max - latency_ns),
        valid_ns + latency_ns,
        _NAT_NS,
    )
    # Require >= valid + obs_latency_h AND every present obs/forecast availability column;
    # any explicit NaT in a present availability column fails closed for donors.
    avail_ns = nominal_ns.copy()
    for name in _OBS_AVAIL_COLS:
        if name in df:
            avail_ns = _max_ns_fail_closed(avail_ns, to_utc_ns(df[name]).array.asi8)
    for name in _FC_AVAIL_COLS:
        if name in df:
            avail_ns = _max_ns_fail_closed(avail_ns, to_utc_ns(df[name]).array.asi8)

    # Effective query reference before lag subtraction: min(init, cutoff_utc).
    init_ns = init.array.asi8
    if "cutoff_utc" in df:
        ref_init_ns = _min_ns_fail_closed(init_ns, to_utc_ns(df["cutoff_utc"]).array.asi8)
    else:
        ref_init_ns = init_ns

    obs = column(df, obs_col)
    work = pd.DataFrame({
        "station_id": stations.to_numpy(),
        "forecast_valid_time": valid.array,
        "forecast_init_time": pd.to_datetime(ref_init_ns, utc=True, unit="ns"),
        "obs_first_seen_utc": pd.to_datetime(avail_ns, utc=True, unit="ns"),
        "forecast_lead_hours": column(df, "forecast_lead_hours"),
        "obs": np.where(obs >= 0, obs, np.nan),
    })
    return work, locked.to_numpy(dtype=bool)


def compute_wind_ewma_features_tp08(df, adj_wind_mat, y_prior_wind, y_cold, *,
                                    config=None, obs_col="obs_wind_ms"):
    """Station-day deduplicated physical residuals. All blends use current availability."""
    cfg = config or TP08WindConfig()
    work, locked = _history_inputs(df, cfg, obs_col)
    adj = adj_wind_mat
    for j, code in enumerate(WIND_MODEL_ORDER):
        work[code] = adj[:, j]
    opts = dict(obs_col="obs", lag_days=cfg.lag_days, max_window_days=cfg.max_window_days,
                err_clip=15.0, alpha_k=3.0, dedup_policy="mean", separate_valid_hours=True,
                auto_lock_holdout_and_aws=True, locked_mask=locked)
    slow = compute_ewma_history(work, WIND_MODEL_ORDER, half_life_days=cfg.half_life_days, **opts)
    fast = compute_ewma_history(work, WIND_MODEL_ORDER, half_life_days=cfg.fast_half_life_days, **opts)
    bias, sd, count = slow["ewma_bias"], slow["ewma_stdev"], slow["n_eff"]
    avail = np.isfinite(adj)
    n_eff = np.nan_to_num(weighted_mean(np.where(avail, count, np.nan)))
    cal = np.maximum(0, adj - slow["alpha"] * np.nan_to_num(bias))
    b0 = weighted_mean(cal)
    variance = np.where(np.isfinite(sd), sd**2, 1.5**2) + 0.5**2
    dyn = weighted_mean(cal, np.asarray(WIND_PRIOR_WEIGHTS) / variance)
    blend = b0 + cfg.lambda_w_dyn * (dyn - b0)
    features = {
        "hist_n_eff": n_eff, "hist_gate": n_eff / (n_eff + cfg.gate_k),
        "cold_minus_B0": y_cold - b0, "cold_minus_Bdyn": y_cold - dyn,
        "cold_physical_adj": y_cold - y_prior_wind,
        "calibrated_spread": np.sqrt(weighted_mean((cal - b0[:, None])**2)),
        "fast_slow_bias_diff": weighted_mean(np.where(avail, fast["ewma_bias"] - bias, np.nan)),
        "B0": b0, "Bdyn": dyn, "B": blend,
    }
    for j, code in enumerate(WIND_MODEL_ORDER):
        for key, mat in (("bias", bias), ("stdev", sd), ("n_eff", count)):
            features[f"{key}_{code}" if key == "n_eff" else f"ewma_{key}_{code}"] = np.where(avail[:, j], mat[:, j], np.nan)
    assert_tp08_features_clean(features, head="hist")
    return pd.DataFrame(features, index=df.index, dtype=np.float32), n_eff, blend


def _bounded_change(base, score, bound, transform):
    # Transform residuals back *before* applying the physical m/s bound.
    if transform != "identity":
        z = np.maximum(0, transform_speed(base, transform) + score)
        restored = np.expm1(np.minimum(50, z)) if transform == "log1p" else z**2
        score = restored - base
    return bound * np.tanh(score / bound)


def _reference(cfg, cold, blend, n_eff):
    gate = n_eff / (n_eff + cfg.gate_k)
    if cfg.gate_mode == "G0_legacy":
        return cold, gate
    if cfg.gate_mode == "G2_direct_anchor":
        return np.where(gate > 0, blend, cold), gate
    return cold + gate * (blend - cold), gate


def _one_se(df, y, base, correction, folds, grid):
    """Use cell weights for MAE and independent spatial folds for its standard error."""
    core = df["station_id"].isin(CORE_27_YR_IDS).to_numpy()
    select = core if core.any() else np.ones(len(df), bool)
    w = compute_cell_weights(df)
    scores = {}
    for value in sorted(grid):
        error = np.abs(y - np.maximum(0, base + value * correction))
        means = []
        for f in np.unique(folds[select]):
            mask = select & (folds == f)
            means.append(np.average(error[mask], weights=w[mask]))
        se = np.std(means, ddof=1) / np.sqrt(len(means)) if len(means) > 1 else 0.0
        scores[value] = (np.average(error[select], weights=w[select]), se)
    best = min(scores, key=lambda x: scores[x][0])
    return min(k for k, (mae, _) in scores.items() if mae <= sum(scores[best]))


def select_tau_6(y, probability, far_cap):
    """Scan all distinct inclusive cutoffs, treating tied forecasts as a unit."""
    order = np.argsort(-probability, kind="stable")
    p = probability[order]
    hits = np.cumsum(y[order] >= 6)
    alerts = np.arange(1, len(y) + 1)
    false = alerts - hits
    eligible = np.r_[p[:-1] != p[1:], True] & (false / alerts <= far_cap)
    if not eligible.any():
        return 1.0  # Platt probabilities are clipped strictly below one (no alerts).
    csi = hits / (hits[-1] + false)
    return float(p[np.argmax(np.where(eligible, csi, -1))])


@dataclass
class EventCalibration:
    a_cal: float = 1.0
    b_cal: float = 0.0
    tau_6: float = 1.0

    def predict(self, score):
        return np.clip(expit(self.a_cal * score + self.b_cal), 1e-12, 1 - 1e-12)

    @classmethod
    def fit(cls, score, y, far_cap):
        event = (y >= 6).astype(float)
        if not len(y) or not np.isfinite(score).all():
            raise ValueError("Missing out-of-fold event scores")

        def objective(ab):
            logits = ab[0] * score + ab[1]
            residual = expit(logits) - event
            loss = np.sum(np.logaddexp(0, logits) - event * logits)
            grad = np.array([np.sum(residual * score), residual.sum()])
            return loss + 1e-5 * np.sum(ab**2), grad + 2e-5 * ab

        res = minimize(objective, [1.0, 0.0], jac=True, method="L-BFGS-B")
        if not np.isfinite(res.x).all():
            raise ArithmeticError("Non-finite Platt fit")
        cal = cls(*map(float, res.x))
        cal.tau_6 = select_tau_6(y, cal.predict(score), far_cap)
        return cal


def _groups(y_hat, n_eff):
    speed_bin = np.digitize(np.nan_to_num(y_hat, nan=0.0), [2.0, 4.0, 6.0])
    has_hist = np.isfinite(n_eff) & (n_eff > 0)
    names = np.array(["cold_0", "cold_1", "cold_2", "cold_3", "hist_0", "hist_1", "hist_2", "hist_3"])
    return names[speed_bin + 4 * has_hist]


def _median_rounds(iters, cfg, event=False):
    limit = min(cfg.max_rounds, 120) if event else cfg.max_rounds
    return min(limit, max(10, int(np.median(iters))))


def _train(cfg, seed, X, target, weights, *, event=False, gate=None, validation=None, rounds=None):
    """Only internal folds supply validation. A fixed-round refit never creates a valid_set."""
    params = dict(
        objective="binary" if event else cfg.loss_type, metric="binary_logloss" if event else "mae",
        max_depth=3 if event else cfg.max_depth, num_leaves=7 if event else cfg.num_leaves,
        min_data_in_leaf=cfg.min_data_in_leaf, lambda_l1=cfg.lambda_l1, lambda_l2=cfg.lambda_l2,
        max_bin=cfg.max_bin, learning_rate=cfg.learning_rate, alpha=float(cfg.huber_delta), seed=int(seed),
        feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, deterministic=cfg.deterministic,
        num_threads=cfg.num_threads, device_type="cpu", force_col_wise=True, verbosity=-1,
    )
    if gate is not None:
        # L1(g*f-r) == g*L1(f-r/g). Huber needs its breakpoint in the gated space.
        if cfg.loss_type == "l1":
            target, weights = target / gate, weights * gate
        else:
            d_hub = float(cfg.huber_delta)
            def gated_huber(preds, dataset):
                err = gate * preds - dataset.get_label()
                return weights * gate * np.clip(err, -d_hub, d_hub), weights * gate**2

            params["objective"] = gated_huber
    assert_lgb_cpu_params(params)
    train = lgb.Dataset(X, label=target, weight=weights)
    kwargs = {}
    if validation is not None:
        if rounds is not None:
            raise ValueError("Early stopping is forbidden on final refits")
        vx, vy, vw = validation
        kwargs["valid_sets"] = [lgb.Dataset(vx, label=vy, weight=vw, reference=train)]
        kwargs["callbacks"] = [lgb.early_stopping(cfg.stopping_rounds, verbose=False)]
        rounds = min(cfg.max_rounds, 120) if event else cfg.max_rounds
    if rounds is None:
        raise ValueError("Missing fixed round count")
    return lgb.train(params, train, num_boost_round=rounds, **kwargs)


def _mean_score(boosters, X):
    return np.mean([b.predict(X, raw_score=True, num_threads=2) for b in boosters.values()], axis=0)


@dataclass
class _Physical:
    x: pd.DataFrame
    base: np.ndarray
    adj: np.ndarray
    raw: np.ndarray
    dz: np.ndarray
    scale: np.ndarray
    offset: np.ndarray

    @classmethod
    def build(cls, df, prior, cfg, *, require_all_finite: bool = False):
        raw, dz = extract_wind_model_matrices(df)
        base, adj, scale, offset = prior.apply_prior_arrays(df, raw, dz)
        if require_all_finite and not np.isfinite(base).all():
            raise ValueError("Wind slots require at least one finite scalar forecast each")
        x = build_wind_cold_features_tp08(df, raw, dz, adj, base, scale, offset,
                                          use_vector_features=cfg.use_vector_features)
        return cls(x, base, adj, raw, dz, scale, offset)

    def augmented(self, df, cfg, seed, y):
        """Keep all originals and add single-model and missing-auxiliary copies."""
        rng = np.random.default_rng(seed)
        w = compute_cell_weights(df)
        frames, obs, base, weights = [self.x], [y], [self.base], [w]
        multi = np.isfinite(self.raw).sum(axis=1) > 1
        rows = np.flatnonzero(multi & (rng.random(len(df)) < 0.25))
        if len(rows):
            raw = self.raw[rows]
            keep = np.argmax(np.where(np.isfinite(raw), rng.random(raw.shape), -1), axis=1)
            mask = np.arange(raw.shape[1]) == keep[:, None]
            raw = np.where(mask, raw, np.nan)
            adj = np.where(mask, self.adj[rows], np.nan)
            sub = weighted_mean(adj)
            frames.append(build_wind_cold_features_tp08(
                df.iloc[rows], raw, self.dz[rows], adj, sub, self.scale[rows], self.offset[rows],
                use_vector_features=cfg.use_vector_features,
            ))
            obs.append(y[rows])
            base.append(sub)
            weights.append(0.30 * w[rows])
        rows = np.flatnonzero(rng.random(len(df)) < 0.20)
        aux = self.x.iloc[rows].copy()
        aux.loc[:, aux.columns.intersection(_AUX)] = np.float32(np.nan)
        frames.append(aux)
        obs.append(y[rows])
        base.append(self.base[rows])
        weights.append(0.25 * w[rows])
        return (pd.concat(frames, ignore_index=True), np.concatenate(obs),
                np.concatenate(base), np.concatenate(weights))


def _train_cold_pair(
    df, physical, y, cfg, seed, *, val=None, rounds=None, augment: bool = True, fit_event: bool = True
):
    if augment:
        x, obs, base, w = physical.augmented(df, cfg, seed, y)
    else:
        x, obs, base, w = physical.x, y, physical.base, compute_cell_weights(df)
    tr = cfg.target_transform
    vt = ve = None
    if val is not None:
        vx, vy, vp, vw = val
        vt = (vx, transform_speed(vy, tr) - transform_speed(vp, tr), vw)
        ve = (vx, (vy >= 6).astype(float), vw)
    cold = _train(cfg, seed, x, transform_speed(obs, tr) - transform_speed(base, tr), w,
                  validation=vt, rounds=None if rounds is None else rounds["cold"])
    event = None
    if fit_event and cfg.enable_strong_event_head:
        event = _train(cfg, seed, x, (obs >= 6).astype(float), w, event=True,
                       validation=ve, rounds=None if rounds is None else rounds["event_cold"])
    return cold, event


@dataclass
class _Cold:
    x: pd.DataFrame
    base: np.ndarray
    adj: np.ndarray
    pred: np.ndarray
    logit: np.ndarray
    pred_raw: np.ndarray | None = None


def _prior(cfg):
    return TP08WindPrior(TP08WindPriorConfig(prior_mode=cfg.prior_mode))


def _cold_oof(df, cfg, obs_col, *, n_folds: int = 5, augment: bool = True, fit_event: bool = True):
    """Return a fully cross-fitted feature stack, including the per-model physical priors."""
    y = column(df, obs_col)
    folds = make_dev_station_group_folds(df, n_folds=n_folds)
    base, score, logit = np.empty((3, len(df)))
    adj = np.empty((len(df), len(WIND_MODEL_ORDER)))
    xs = []
    iters = {"cold": [], "event_cold": []}
    for fold in np.unique(folds):
        mask = folds == fold
        fit, hold = df.iloc[~mask], df.iloc[mask]
        prior = _prior(cfg).fit(fit, obs_col=obs_col)
        train = _Physical.build(fit, prior, cfg, require_all_finite=True)
        valid = _Physical.build(hold, prior, cfg, require_all_finite=True)
        val = valid.x, y[mask], valid.base, compute_cell_weights(hold)
        cold, event = _train_cold_pair(
            fit, train, y[~mask], cfg, cfg.seeds[0] + int(fold), val=val, augment=augment, fit_event=fit_event
        )
        iters["cold"].append(cold.best_iteration)
        xs.append(valid.x)
        base[mask], adj[mask] = valid.base, valid.adj
        score[mask] = cold.predict(valid.x, num_threads=2)
        if event is not None:
            iters["event_cold"].append(event.best_iteration)
            logit[mask] = event.predict(valid.x, raw_score=True, num_threads=2)
        del train, valid
    change = _bounded_change(base, score, cfg.cold_bound_m, cfg.target_transform)
    lam = _one_se(df, y, base, change, folds, cfg.lambda_c_grid)
    pred_raw = base + lam * change
    pred = np.maximum(0.0, pred_raw) + 0.0
    if not (fit_event and cfg.enable_strong_event_head):
        logit = pred - 6.0
    return _Cold(pd.concat(xs).loc[df.index], base, adj, pred, logit, pred_raw), lam, iters


@dataclass
class _History:
    x: pd.DataFrame
    cold: _Cold
    n_eff: np.ndarray
    blend: np.ndarray

    @classmethod
    def build(cls, df, cold, cfg, obs_col):
        features, n, blend = compute_wind_ewma_features_tp08(
            df, cold.adj, cold.base, cold.pred, config=cfg, obs_col=obs_col
        )
        x = pd.concat([cold.x, features], axis=1)
        assert_tp08_features_clean(x.columns, head="hist")
        return cls(x, cold, n, blend)


def _hist_targets(hist, y, cfg):
    ref, gate = _reference(cfg, hist.cold.pred, hist.blend, hist.n_eff)
    return transform_speed(y, cfg.target_transform) - transform_speed(ref, cfg.target_transform), gate


def _train_hist_pair(df, hist, y, cfg, seed, *, val=None, rounds=None):
    target, gate = _hist_targets(hist, y, cfg)
    x = hist.x.copy()
    # Station-history dropout is a station/week draw, shared by every lead in every season.
    dates = to_utc_ns(df["forecast_valid_time"])
    week = (dates.dt.normalize() - pd.to_timedelta(dates.dt.day_of_week, unit="D"))
    groups = df.groupby(["station_id", week], sort=True).ngroup().to_numpy()
    drop = np.random.default_rng(seed + 1000).random(groups.max() + 1)[groups] < 0.40
    zero = drop | (gate <= 0)
    x.iloc[zero, hist.cold.x.shape[1]:] = np.float32(np.nan)
    x.loc[zero, ["hist_n_eff", "hist_gate"]] = np.float32(0)
    target[zero], gate[zero] = 0.0, 1.0  # regularize the learned correction toward zero
    w = compute_cell_weights(df)
    w[zero] *= 0.25
    vt = ve = None
    if val is not None:
        vh, vy, vw = val
        residual, g = _hist_targets(vh, vy, cfg)
        # Weighted MAE of the gated residual, with zero weight for bypass rows.
        active = g > 0
        if active.any():
            vt = (vh.x.iloc[active], residual[active] / g[active], vw[active] * g[active])
            ve = (vh.x.iloc[active], (vy[active] >= 6).astype(float), vw[active])
        else:
            vt = (vh.x, np.zeros(len(vy)), vw)
            ve = (vh.x, (vy >= 6).astype(float), vw)
    model = _train(cfg, seed, x, target, w, gate=gate, validation=vt,
                   rounds=None if rounds is None else rounds["hist"])
    event = None
    if cfg.enable_strong_event_head:
        event = _train(cfg, seed, x, (y >= 6).astype(float), w, event=True, validation=ve,
                       rounds=None if rounds is None else rounds["event_hist"])
    return model, event


def _combine(hist, cfg, boosters, event_boosters, calibration):
    """AL-08. Index active rows before reading any history values or invoking a tree."""
    y_cold = hist.cold.pred
    y_cold_raw = y_cold if hist.cold.pred_raw is None else hist.cold.pred_raw
    n_eff = hist.n_eff
    fin_cold = np.isfinite(y_cold)
    p_ge6_cold = np.where(fin_cold, calibration.predict(np.nan_to_num(hist.cold.logit, nan=-10.0)), np.nan)
    y_hat = y_cold.copy()
    y_hat_raw = y_cold_raw.copy()
    p_ge6 = p_ge6_cold.copy()
    logits = hist.cold.logit.copy()
    gate = np.zeros_like(y_cold)
    delta = np.zeros_like(y_cold)
    active = fin_cold & np.isfinite(n_eff) & (n_eff > 0.0) & np.isfinite(hist.blend)
    if active.any():
        x = hist.x.iloc[active]
        ref, g = _reference(cfg, y_cold[active], hist.blend[active], n_eff[active])
        gate[active] = g
        score = _mean_score(boosters, x)
        delta[active] = _bounded_change(ref, score, cfg.hist_bound_m, cfg.target_transform)
        y_hat_raw[active] = ref + g * delta[active]
        y_hat[active] = np.maximum(0.0, y_hat_raw[active]) + 0.0
        logits[active] = (_mean_score(event_boosters, x) if cfg.enable_strong_event_head
                          else y_hat[active] - 6.0)
        p_ge6[active] = calibration.predict(logits[active])
    assert np.all(y_hat[fin_cold] >= 0) and np.all(y_cold[fin_cold] >= 0)
    assert np.all((0 <= p_ge6[fin_cold]) & (p_ge6[fin_cold] <= 1))
    assert_cold_start_identity(y_hat, y_cold, n_eff, label="wind10m")
    assert_cold_start_identity(y_hat_raw, y_cold_raw, n_eff, label="wind10m raw")
    assert_cold_start_identity(p_ge6, p_ge6_cold, n_eff, label="wind10m event")
    return dict(y_hat=y_hat, y_raw_unclamped=y_hat_raw, y_cold=y_cold,
                y_cold_raw_unclamped=y_cold_raw, n_eff=n_eff, gate=gate, delta_hist=delta,
                p_ge6_cold=p_ge6_cold, p_ge6=p_ge6, event_logit=logits)


class TP08WindDualHeadModel:
    """No externally supplied validation set. Only train_fit participates in fitting."""

    def __init__(self, config: TP08WindConfig | None = None, *, seeds: Sequence[int] | None = None):
        cfg = config or TP08WindConfig()
        self.config = replace(cfg, seeds=tuple(seeds)) if seeds is not None else cfg
        self.seeds = self.config.seeds
        self.prior = _prior(self.config)
        self.cold_boosters_ = {}
        self.hist_boosters_ = {}
        self.event_cold_boosters_ = {}
        self.event_hist_boosters_ = {}
        self.event_calibrator = EventCalibration()
        self.quantile_calibrator = OOFConformalQuantileCalibrator(non_negative=True)
        self.fit_summary_ = {}
        self.fitted_ = False

    @property
    def tau_6(self):
        return self.event_calibrator.tau_6

    def _fit_cold(self, df, obs_col, *, n_folds: int = 5, augment: bool = True, fit_event: bool = True):
        cfg = self.config
        oof, self.lambda_c_, iters = _cold_oof(df, cfg, obs_col, n_folds=n_folds, augment=augment, fit_event=fit_event)
        self.cold_features_ = list(oof.x.columns)
        assert_tp08_features_clean(self.cold_features_, head="cold")
        rounds = {k: _median_rounds(v, cfg, k.startswith("event")) for k, v in iters.items() if v}
        self.fit_summary_.update(cold_oof_iters=iters, lambda_c=self.lambda_c_,
                                 **{f"{k}_median_iter": v for k, v in rounds.items()})
        self.prior.fit(df, obs_col=obs_col)
        physical = _Physical.build(df, self.prior, cfg, require_all_finite=True)
        y = column(df, obs_col)
        for seed in self.seeds:
            cold, event = _train_cold_pair(
                df, physical, y, cfg, seed, rounds=rounds, augment=augment, fit_event=fit_event
            )
            self.cold_boosters_[seed] = cold
            if event is not None:
                self.event_cold_boosters_[seed] = event
        return oof

    def _predict_cold(self, df):
        cfg = self.config
        physical = _Physical.build(df, self.prior, cfg)
        x = physical.x[self.cold_features_]
        change = _bounded_change(physical.base, _mean_score(self.cold_boosters_, x),
                                 cfg.cold_bound_m, cfg.target_transform)
        pred_raw = physical.base + self.lambda_c_ * change
        pred = np.maximum(0.0, pred_raw) + 0.0
        logits = (_mean_score(self.event_cold_boosters_, x) if (cfg.enable_strong_event_head and self.event_cold_boosters_)
                  else pred - 6.0)
        return _Cold(x, physical.base, physical.adj, pred, logits, pred_raw)

    def _hist_cv(self, df, obs_col):
        cfg = self.config
        specs = make_purged_temporal_blocks(df, label_end_col="forecast_valid_time", purge_days=14)
        temporal = bool(specs)
        if not temporal:
            folds = make_dev_station_group_folds(df, n_folds=5)
            specs = [(f"WMO-{k}", folds != k, folds == k) for k in np.unique(folds)]
        self.fit_summary_["hist_cv_blocks"] = [s[0] for s in specs]
        iters = {"hist": [], "event_hist": []}
        records = []
        for i, (bname, tr, va) in enumerate(specs):
            train = df.iloc[tr].reset_index(drop=True)
            valid = df.iloc[va].reset_index(drop=True)
            # Rebuild the stack *inside* the purge. Slicing a global OOF matrix here
            # would allow a later block's labels into the prior and the scaler.
            inner = TP08WindDualHeadModel(cfg, seeds=self.seeds[:1])
            oof = inner._fit_cold(train, obs_col, n_folds=2, augment=False, fit_event=False)
            ht = _History.build(train, oof, cfg, obs_col)
            if temporal:
                # The purge applies to fit labels. Legitimate, visible reports in
                # the gap still belong to the running station state.
                start = to_utc_ns(valid["forecast_init_time"]).min()
                days = cfg.max_window_days + cfg.lag_days + 1
                times = to_utc_ns(df["forecast_valid_time"])
                context = df.loc[times.between(start - pd.Timedelta(days=days), times[va].max())]
                state = _History.build(context, inner._predict_cold(context), cfg, obs_col)
                ix = context.index.get_indexer(df.index[va])
                assert np.all(ix >= 0)
                c = state.cold
                held = _Cold(c.x.iloc[ix], c.base[ix], c.adj[ix], c.pred[ix], c.logit[ix],
                             None if c.pred_raw is None else c.pred_raw[ix])
                hv = _History(state.x.iloc[ix], held, state.n_eff[ix], state.blend[ix])
                del state, context, c
            else:
                hv = _History.build(valid, inner._predict_cold(valid), cfg, obs_col)
            vy = column(valid, obs_col)
            hist, event = _train_hist_pair(
                train, ht, column(train, obs_col), cfg, cfg.seeds[0] + i,
                val=(hv, vy, compute_cell_weights(valid)),
            )
            iters["hist"].append(hist.best_iteration)
            if event is not None:
                iters["event_hist"].append(event.best_iteration)
            pred = _combine(hv, cfg, {0: hist}, {0: event}, EventCalibration())
            records.append(np.column_stack((vy, pred["y_hat"], hv.n_eff, pred["event_logit"])))
            del ht, hv, inner, oof
        return iters, np.concatenate(records).T

    def fit(self, df_panel, *, obs_col="obs_wind_ms"):
        enforce_pure_cpu(max_threads=2)
        self.fitted_ = False
        cfg = self.config
        df = wind_train_fit(df_panel, obs_col)
        self.fit_summary_ = dict(train_rows=len(df), train_unique_stations=df.station_id.nunique(),
                                 train_valid_max_utc=str(to_utc_ns(df.forecast_valid_time).max()),
                                 val_core_rows=0, holdout_rows_in_fit=0, aws_rows_in_fit=0)
        import time as _time
        _t0 = _time.perf_counter()
        with threadpool_limits(limits=2, user_api="blas"):
            oof = self._fit_cold(df, obs_col, n_folds=5, augment=True, fit_event=True)
            print(f"    [WindFit] cold+oof done in {_time.perf_counter()-_t0:.1f}s (cold_it={self.fit_summary_.get('cold_median_iter')}, lam_c={self.lambda_c_})", flush=True)
            iters, (truth, pred, n_eff, logits) = self._hist_cv(df, obs_col)
            print(f"    [WindFit] hist_cv done in {_time.perf_counter()-_t0:.1f}s (hist_iters={iters})", flush=True)
        rounds = {k: _median_rounds(v, cfg, k.startswith("event")) for k, v in iters.items() if v}
        self.fit_summary_.update(hist_oof_iters=iters, calibration_rows=len(truth),
                                 **{f"{k}_median_iter": v for k, v in rounds.items()})
        hist = _History.build(df, oof, cfg, obs_col)
        self.hist_features_ = list(hist.x.columns)
        y = column(df, obs_col)
        for seed in self.seeds:
            model, event = _train_hist_pair(df, hist, y, cfg, seed, rounds=rounds)
            self.hist_boosters_[seed] = model
            if event is not None:
                self.event_hist_boosters_[seed] = event
        self.event_calibrator = EventCalibration.fit(logits, truth, cfg.far_cap)
        self.fit_summary_["tau_6"] = self.tau_6
        self.quantile_calibrator.fit(truth, pred, groups=_groups(pred, n_eff))
        self.oof_cold_df_ = pd.DataFrame(
            dict(
                station_id=df["station_id"].to_numpy(),
                forecast_init_time=df["forecast_init_time"].to_numpy(),
                forecast_valid_time=df["forecast_valid_time"].to_numpy(),
                forecast_lead_hours=df["forecast_lead_hours"].to_numpy(),
                split=df["split"].to_numpy(),
                obs_wind_ms=y,
                y_prior_oof=oof.base,
                y_cold_oof=oof.pred,
                p_ge6_cold_oof=self.event_calibrator.predict(oof.logit),
            )
        )
        self._check_boosters()
        self.fitted_ = True
        return self

    def fit_cold_stage(self, df_panel, ckpt_dir: Path | str, *, obs_col: str = "obs_wind_ms") -> dict[str, Any]:
        """Stage 1 of two-stage 5-seed training: fit outer 5-fold WMO OOF + 5-seed ColdHead & EventCold, save checkpoint."""
        import pickle
        import time as _time

        enforce_pure_cpu(max_threads=2)
        _t0 = _time.perf_counter()
        cfg = self.config
        df = wind_train_fit(df_panel, obs_col)
        self.fit_summary_ = dict(
            train_rows=len(df),
            train_unique_stations=df.station_id.nunique(),
            train_valid_max_utc=str(to_utc_ns(df.forecast_valid_time).max()),
            val_core_rows=0,
            holdout_rows_in_fit=0,
            aws_rows_in_fit=0,
        )
        with threadpool_limits(limits=2, user_api="blas"):
            oof = self._fit_cold(df, obs_col, n_folds=5, augment=True, fit_event=True)
        print(
            f"    [WindStage1] 5-seed cold+oof done in {_time.perf_counter()-_t0:.1f}s "
            f"(cold_it={self.fit_summary_.get('cold_median_iter')}, lam_c={self.lambda_c_})",
            flush=True,
        )
        root = Path(ckpt_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.prior.save(root / "prior.json")
        for seed in self.seeds:
            atomic_write_text(self.cold_boosters_[seed].model_to_string(), root / f"cold_{seed}.txt")
            if cfg.enable_strong_event_head:
                atomic_write_text(self.event_cold_boosters_[seed].model_to_string(), root / f"event_cold_{seed}.txt")
        atomic_write_json(
            dict(config=asdict(cfg), cold_features=self.cold_features_, fit_summary=self.fit_summary_),
            root / "cold_stage_meta.json",
        )
        with (root / "oof_cold.pkl").open("wb") as fh:
            pickle.dump(oof, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return self.fit_summary_

    @classmethod
    def fit_hist_stage(
        cls,
        df_panel,
        ckpt_dir: Path | str,
        *,
        obs_col: str = "obs_wind_ms",
    ) -> "TP08WindDualHeadModel":
        """Stage 2 of two-stage 5-seed training: load cold checkpoint, run 3-block purged temporal _hist_cv, fit 5-seed HistHead & EventHist."""
        import pickle
        import time as _time

        enforce_pure_cpu(max_threads=2)
        _t0 = _time.perf_counter()
        root = Path(ckpt_dir)
        meta = json.loads((root / "cold_stage_meta.json").read_text(encoding="utf-8"))
        c_d = meta["config"]
        for k in ("seeds", "lambda_c_grid"):
            c_d[k] = tuple(c_d[k])
        obj = cls(TP08WindConfig(**c_d))
        cfg = obj.config
        obj.prior = TP08WindPrior.load(root / "prior.json")
        obj.cold_features_ = list(meta["cold_features"])
        obj.fit_summary_ = dict(meta["fit_summary"])
        obj.lambda_c_ = float(obj.fit_summary_["lambda_c"])
        for seed in obj.seeds:
            obj.cold_boosters_[seed] = lgb.Booster(model_file=str(root / f"cold_{seed}.txt"))
            if cfg.enable_strong_event_head:
                obj.event_cold_boosters_[seed] = lgb.Booster(model_file=str(root / f"event_cold_{seed}.txt"))
        with (root / "oof_cold.pkl").open("rb") as fh:
            oof = pickle.load(fh)

        df = wind_train_fit(df_panel, obs_col)
        with threadpool_limits(limits=2, user_api="blas"):
            iters, (truth, pred, n_eff, logits) = obj._hist_cv(df, obs_col)
        print(f"    [WindStage2] hist_cv done in {_time.perf_counter()-_t0:.1f}s (iters={iters})", flush=True)
        rounds = {k: _median_rounds(v, cfg, k.startswith("event")) for k, v in iters.items() if v}
        obj.fit_summary_.update(
            hist_oof_iters=iters,
            calibration_rows=len(truth),
            **{f"{k}_median_iter": v for k, v in rounds.items()},
        )
        hist = _History.build(df, oof, cfg, obs_col)
        obj.hist_features_ = list(hist.x.columns)
        y = column(df, obs_col)
        with threadpool_limits(limits=2, user_api="blas"):
            for seed in obj.seeds:
                model, event = _train_hist_pair(df, hist, y, cfg, seed, rounds=rounds)
                obj.hist_boosters_[seed] = model
                if event is not None:
                    obj.event_hist_boosters_[seed] = event
        obj.event_calibrator = EventCalibration.fit(logits, truth, cfg.far_cap)
        obj.fit_summary_["tau_6"] = obj.tau_6
        obj.quantile_calibrator.fit(truth, pred, groups=_groups(pred, n_eff))
        obj.oof_cold_df_ = pd.DataFrame(
            dict(
                station_id=df["station_id"].to_numpy(),
                forecast_init_time=df["forecast_init_time"].to_numpy(),
                forecast_valid_time=df["forecast_valid_time"].to_numpy(),
                forecast_lead_hours=df["forecast_lead_hours"].to_numpy(),
                split=df["split"].to_numpy(),
                obs_wind_ms=y,
                y_prior_oof=oof.base,
                y_cold_oof=oof.pred,
                p_ge6_cold_oof=obj.event_calibrator.predict(oof.logit),
            )
        )
        obj._check_boosters()
        obj.fitted_ = True
        print(f"    [WindStage2] 5-seed hist+event+cal done in {_time.perf_counter()-_t0:.1f}s (tau_6={obj.tau_6:.4f})", flush=True)
        return obj

    def predict_components(self, df_panel, *, obs_col="obs_wind_ms", force_cold_start=False):
        if not self.fitted_:
            raise RuntimeError("Wind model has not been fitted")
        enforce_pure_cpu(max_threads=2)
        with threadpool_limits(limits=2, user_api="blas"):
            cold = self._predict_cold(df_panel)
        if force_cold_start:
            hist = _History(cold.x, cold, np.zeros(len(df_panel)), cold.base)
        else:
            hist = _History.build(df_panel, cold, self.config, obs_col)
        result = _combine(hist, self.config, self.hist_boosters_, self.event_hist_boosters_,
                          self.event_calibrator)
        pred = result["y_hat"]
        lo, mid, hi = self.quantile_calibrator.predict(pred, groups=_groups(pred, hist.n_eff))
        fin_p = np.isfinite(pred)
        assert np.all((0 <= lo[fin_p]) & (lo[fin_p] <= mid[fin_p]) & (mid[fin_p] <= hi[fin_p]) & np.isfinite(hi[fin_p]))
        result.update(q10=lo, q50=mid, q90=hi, y_prior_wind=cold.base, adj_wind_mat=cold.adj,
                      B=hist.blend)
        return result

    def predict(self, df_panel, **kwargs):
        return self.predict_components(df_panel, **kwargs)["y_hat"]

    def _heads(self):
        heads = {"cold": self.cold_boosters_, "hist": self.hist_boosters_}
        if self.config.enable_strong_event_head:
            heads.update(event_cold=self.event_cold_boosters_, event_hist=self.event_hist_boosters_)
        return heads

    def _check_boosters(self):
        for name, models in self._heads().items():
            head = "cold" if name.endswith("cold") else "hist"
            cols = self.cold_features_ if head == "cold" else self.hist_features_
            assert_tp08_features_clean(cols, head=head)
            for seed in self.seeds:
                actual = models[seed].feature_name()
                assert_tp08_features_clean(actual, head=head)
                if actual != cols:
                    raise ValueError(f"{name} feature schema mismatch for seed {seed}")

    def save(self, root_dir: Path | str):
        if not self.fitted_:
            raise RuntimeError("Cannot save unfitted model")
        root = Path(root_dir)
        manifest = dict(schema_version=_SCHEMA, config=asdict(self.config), fit_summary=self.fit_summary_,
                        cold_features=self.cold_features_, hist_features=self.hist_features_)
        paths = [
            self.prior.save(root / "prior.json"),
            atomic_write_json(asdict(self.event_calibrator), root / "event_calibrator.json"),
            atomic_write_json(self.quantile_calibrator.to_dict(), root / "quantile_calibrator.json"),
        ]
        for name, models in self._heads().items():
            for seed in self.seeds:
                paths.append(atomic_write_text(models[seed].model_to_string(), root / f"{name}_{seed}.txt"))
        paths.append(atomic_write_json(manifest, root / "manifest.json"))
        write_dir_sha256sums(root, paths)
        return manifest

    @classmethod
    def load(cls, root_dir: Path | str, *, verify_sha256=True):
        enforce_pure_cpu(max_threads=2)
        root = Path(root_dir)
        verified = verify_bundle_sha256sums(root_dir) if verify_sha256 else None

        def read(name):
            if verified is not None and name not in verified:
                raise ValueError(f"Unverified wind bundle member: {name}")
            return json.loads((root / name).read_text(encoding="utf-8"))

        manifest = read("manifest.json")
        if manifest["schema_version"] != _SCHEMA:
            raise ValueError("Unsupported wind bundle")
        cfg = manifest["config"]
        for key in ("seeds", "lambda_c_grid"):
            cfg[key] = tuple(cfg[key])
        obj = cls(TP08WindConfig(**cfg))
        expected = {"prior.json", "event_calibrator.json", "quantile_calibrator.json", "manifest.json"}
        expected.update(f"{name}_{s}.txt" for name in obj._heads() for s in obj.seeds)
        if verified is not None and set(verified) != expected:
            raise ValueError("SHA256SUMS does not cover the exact wind bundle")
        obj.prior = TP08WindPrior.load(root / "prior.json")
        obj.event_calibrator = EventCalibration(**read("event_calibrator.json"))
        obj.quantile_calibrator = OOFConformalQuantileCalibrator.from_dict(read("quantile_calibrator.json"))
        obj.cold_features_ = manifest["cold_features"]
        obj.hist_features_ = manifest["hist_features"]
        obj.fit_summary_ = manifest["fit_summary"]
        obj.lambda_c_ = obj.fit_summary_["lambda_c"]
        for name, models in obj._heads().items():
            for seed in obj.seeds:
                models[seed] = lgb.Booster(model_file=str(root / f"{name}_{seed}.txt"))
        obj._check_boosters()
        obj.fitted_ = True
        return obj
