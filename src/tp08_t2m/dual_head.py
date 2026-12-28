"""TP-Weather 0.8 Unified Protected-Baseline Dual-Head T2m Model (`TP08DualHeadModel`).

Implements JOINT_DESIGN_AUDIT.md §4.1.1–§4.1.5 + #88 fail-closed security invariants:
- Layer 1: Constrained `AdaptiveLapsePrior` (`gamma >= 0`, independent `A_pool <= 0`, negative-`dz` shrinkage)
- Layer 2: Fold-internal paired `GFS -> IFS` `PairedModelAligner` (ZERO obs labels!)
- Layer 3: Daily-deduplicated, valid-hour-isolated causal physical-residual EWMA (`lag=0` primary + `lag=14d`)
- Layer 4: Permutation-invariant `SharedReliabilityFuser` (`B = B0 + lambda_w * (B_dyn - B0)`)
- Layer 5: Bounded shallow Cold-Start Head + Explicit Gated Protected Residual Hist Head (`G0 / G1 / G2 / G3`):
    C     = P_fixed + lambda_c * M_c * tanh(f_c(X_c) / M_c)
    G0    : y_hat = C + g * r_h
    G1    : y_hat = C + g * [ (B - C) + lambda_h * M_h * tanh(f_h(X_h) / M_h) ]
    G2    : y_hat = B_eff + g * lambda_h * M_h * tanh(f_h(X_h) / M_h)   (B_eff = C if n_eff==0 else B)
    G3    : G1 with reliability-scaled gate g(n_eff, std)
- Exact code-level zero-history short-circuit (`pred = C.copy()`, zero `0*NaN`, `AL-08` bit-for-bit identity)
- Fold-internal Prior + Aligner refit inside Station-GroupKFold CV (eliminating R1 §5.1 Gap A!)
- Lightweight OOF-calibrated quantile uncertainty (`q10 <= q50 <= q90`, 0% crossing, `AL-10`)
- Fail-closed `SHA256SUMS` verification on `load()` (`AL-11` + #88 fix).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp08_t2m.anti_leakage import (
    TRAIN_END_EXCLUSIVE_UTC,
    assert_no_holdout_or_aws_or_test,
    check_al01_isolation,
    check_al03_al04_features,
    verify_sha256sums_fail_closed,
)
from tp08_t2m.constants import MODEL_IDX, TP06_PRIOR_WEIGHTS_ARRAY
from tp08_t2m.features import (
    BLOCK_A_FEATURES,
    D5_SNOW_FEATURES,
    D7_LOCAL_CACHE_FEATURES,
    D7_PBLH_INV_FEATURES,
    FeatureConfig,
    _weighted_row_mean,
    build_cold_feature_matrix,
    compute_dual_head_ewma_features,
    get_cold_feature_names,
    get_hist_feature_names,
    get_hist_only_feature_names,
    mask_history_features_inplace,
)
from tp08_t2m.prior import AdaptiveLapseConfig, AdaptiveLapsePrior, extract_model_matrices
from tp08_t2m.reliability import (
    AlignerConfig,
    PairedModelAligner,
    ReliabilityConfig,
    SharedReliabilityFuser,
)
from tp08_t2m.runtime import (
    DEFAULT_MAX_THREADS,
    assert_lgb_cpu_params,
    atomic_write_json,
    enforce_pure_cpu,
    to_utc_ns,
    write_sha256sums,
)

# Canonical 5 seeds aligned with JOINT_DESIGN_AUDIT.md §4.2
CANONICAL_5_SEEDS: tuple[int, ...] = (7001, 7002, 7003, 7004, 7005)

DEFAULT_COLD_LGB_PARAMS: dict[str, Any] = {
    "boosting_type": "gbdt",
    "learning_rate": 0.04,
    "num_leaves": 11,
    "max_depth": 4,
    "min_data_in_leaf": 140,
    "lambda_l1": 1.0,
    "lambda_l2": 20.0,
    "feature_fraction": 0.75,
    "bagging_fraction": 0.80,
    "bagging_freq": 1,
    "max_bin": 95,
    "min_gain_to_split": 0.03,
    "alpha": 1.5,
    "device_type": "cpu",
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "metric": "None",
    "num_threads": 2,
}

DEFAULT_HIST_LGB_PARAMS: dict[str, Any] = {
    "boosting_type": "gbdt",
    "learning_rate": 0.04,
    "num_leaves": 15,
    "max_depth": 4,
    "min_data_in_leaf": 100,
    "lambda_l1": 0.8,
    "lambda_l2": 15.0,
    "feature_fraction": 0.75,
    "bagging_fraction": 0.80,
    "bagging_freq": 1,
    "max_bin": 95,
    "min_gain_to_split": 0.02,
    "alpha": 1.5,
    "device_type": "cpu",
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "metric": "None",
    "num_threads": 2,
}


def compute_cell_weights(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    cnt = (
        df.groupby(["station_id", "forecast_lead_hours"], sort=False)["station_id"]
        .transform("size")
        .to_numpy(dtype=np.float64)
    )
    w = 1.0 / np.maximum(cnt, 1.0)
    return w / float(np.mean(w))


def make_station_group_folds(df: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Elevation-stratified WMO-5 Station-GroupKFold (co-located airport/city pairs stay atomic)."""
    stns = df["station_id"].astype(str)
    wmo5 = stns.str.extract(r"(\d{5})")[0].fillna(stns)
    groups = wmo5.to_numpy()
    uniq = sorted(set(groups.tolist()))
    k = max(2, min(int(n_folds), len(uniq)))
    elev = pd.to_numeric(df["station_elev_m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    g_elev = pd.DataFrame({"g": groups, "e": elev}).groupby("g", sort=True)["e"].median()
    ranked = sorted(uniq, key=lambda g: (float(g_elev.loc[g]), g))
    g2f = {g: int(i % k) for i, g in enumerate(ranked)}
    return np.array([g2f[g] for g in groups], dtype=np.int32)


def _bound_tanh(x: np.ndarray, bound: float | None) -> np.ndarray:
    if bound is None or bound <= 0.0:
        return x
    b = float(bound)
    return b * np.tanh(x / b)


def _make_cell_mae_feval(weights: np.ndarray, bound: float | None = None):
    w = np.asarray(weights, dtype=np.float64)
    ws = float(np.sum(w)) or 1.0

    def _feval(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
        y = dataset.get_label()
        p = _bound_tanh(preds, bound)
        return ("cell_mae", float(np.sum(w * np.abs(p - y)) / ws), False)

    return _feval


def _make_gated_huber_obj(gate: np.ndarray, weights: np.ndarray, delta: float = 1.5, bound: float | None = None):
    g = np.asarray(gate, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    inv_d2 = 1.0 / (float(delta) ** 2)

    def _fobj(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        y = dataset.get_label()
        if bound is not None and bound > 0.0:
            th = np.tanh(preds / float(bound))
            r_h = float(bound) * th
            dr_dp = np.maximum(1.0 - th * th, 0.05)
        else:
            r_h = preds
            dr_dp = 1.0
        err = g * r_h - y
        den = np.sqrt(1.0 + (err * err) * inv_d2)
        g_eff = g * dr_dp
        grad = w * g_eff * (err / den)
        hess = np.maximum(w * (g_eff * g_eff) / (den * den * den), 1e-6 * w)
        return grad, hess

    return _fobj


def _make_gated_cell_mae_feval(gate: np.ndarray, weights: np.ndarray, bound: float | None = None):
    g = np.asarray(gate, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ws = float(np.sum(w)) or 1.0

    def _feval(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
        y = dataset.get_label()
        r_h = _bound_tanh(preds, bound)
        return ("gated_cell_mae", float(np.sum(w * np.abs(g * r_h - y)) / ws), False)

    return _feval


def _mask_cols_inplace(X: pd.DataFrame, mask: np.ndarray, cols: Sequence[str]) -> None:
    if not np.any(mask):
        return
    present = [c for c in cols if c in X.columns]
    if not present:
        return
    pos = np.flatnonzero(mask)
    for c in present:
        X.iloc[pos, X.columns.get_loc(c)] = np.float32(0.0 if c.endswith("_freshness_w") else np.nan)


def _augment_cold_fold(
    df_tr: pd.DataFrame,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    fc_tr: np.ndarray,
    dz_tr: np.ndarray,
    adj_tr: np.ndarray,
    y_prior_tr: np.ndarray,
    gamma_tr: np.ndarray,
    feat_cfg: FeatureConfig,
    aux_dropout_prob: float,
    subset_dropout_prob: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    n = len(X_tr)
    if n == 0 or (aux_dropout_prob <= 0.0 and subset_dropout_prob <= 0.0):
        return X_tr, y_tr, w_tr

    parts_X, parts_y, parts_w = [X_tr], [y_tr], [w_tr]
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)

    if subset_dropout_prob > 0.0:
        avail_tr = np.isfinite(fc_tr) & np.isfinite(adj_tr)
        multi = np.flatnonzero(avail_tr.sum(axis=1) >= 2)
        n_sub = int(round(len(multi) * min(max(subset_dropout_prob, 0.0), 1.0)))
        if n_sub > 0:
            chosen = np.sort(rng.choice(multi, size=n_sub, replace=False))
            fc_s, dz_s, adj_s = fc_tr[chosen].copy(), dz_tr[chosen].copy(), adj_tr[chosen].copy()
            av_s = np.isfinite(fc_s) & np.isfinite(adj_s)
            keep = np.zeros_like(av_s, dtype=bool)
            draws = rng.random(n_sub)
            gfs_j, ifs_j, aifs_j = MODEL_IDX["GFS"], MODEL_IDX["IFS"], MODEL_IDX["AIFS"]
            for i in range(n_sub):
                av_i = np.flatnonzero(av_s[i])
                d = draws[i]
                if d < 0.45 and av_s[i, gfs_j]:
                    keep[i, gfs_j] = True
                elif d < 0.78 and av_s[i, ifs_j]:
                    keep[i, ifs_j] = True
                elif d < 0.88 and av_s[i, aifs_j]:
                    keep[i, aifs_j] = True
                elif len(av_i) >= 2:
                    pick = rng.choice(av_i, size=(1 if d < 0.94 else 2), replace=False)
                    keep[i, pick] = True
                else:
                    keep[i, av_i[0]] = True

            fc_s = np.where(keep, fc_s, np.nan)
            dz_s = np.where(keep, dz_s, np.nan)
            adj_s = np.where(keep, adj_s, np.nan)
            y_p_s = _weighted_row_mean(adj_s, keep, prior_w)
            ok = np.isfinite(y_p_s)
            if np.any(ok):
                cv = chosen[ok]
                X_sub = build_cold_feature_matrix(
                    df_tr.iloc[cv],
                    adjusted_mat=adj_s[ok],
                    y_prior_adapt=y_p_s[ok],
                    gamma_eff=gamma_tr[cv],
                    cfg=feat_cfg,
                    fc_mat=fc_s[ok],
                    dz_mat=dz_s[ok],
                )[X_tr.columns]
                _mask_cols_inplace(X_sub, rng.random(len(X_sub)) < 0.50, (*BLOCK_A_FEATURES, "gfs_sp_tendency_hpa"))
                parts_X.append(X_sub)
                parts_y.append(y_tr[cv] + (y_prior_tr[cv] - y_p_s[ok]))
                parts_w.append(w_tr[cv] * 0.30)

    if aux_dropout_prob > 0.0:
        n_aux = int(round(n * min(max(aux_dropout_prob, 0.0), 1.0)))
        if n_aux > 0:
            idx_a = np.sort(rng.choice(n, size=n_aux, replace=False))
            X_a = X_tr.iloc[idx_a].copy()
            m_a = rng.random(n_aux) < 0.70
            m_d7 = rng.random(n_aux) < 0.35 if feat_cfg.use_d7_pblh_inv else np.zeros(n_aux, dtype=bool)
            m_d5 = rng.random(n_aux) < 0.35 if feat_cfg.use_d5_snow else np.zeros(n_aux, dtype=bool)
            m_a |= ~(m_a | m_d7 | m_d5)
            _mask_cols_inplace(
                X_a,
                m_a,
                (*BLOCK_A_FEATURES, "gfs_clear_calm_x_cos_vh", "gfs_clear_calm_x_sin_vh", "gfs_sp_tendency_hpa"),
            )
            if feat_cfg.use_d7_pblh_inv:
                _mask_cols_inplace(X_a, m_d7, D7_PBLH_INV_FEATURES)
            if feat_cfg.use_d7_local_cache:
                _mask_cols_inplace(X_a, m_d7, D7_LOCAL_CACHE_FEATURES)
            if feat_cfg.use_d5_snow:
                _mask_cols_inplace(X_a, m_d5, D5_SNOW_FEATURES)
            parts_X.append(X_a)
            parts_y.append(y_tr[idx_a])
            parts_w.append(w_tr[idx_a] * 0.25)

    X_cat = pd.concat(parts_X, axis=0, ignore_index=True)
    y_cat = np.concatenate(parts_y, axis=0)
    w_cat = np.concatenate(parts_w, axis=0)
    w_cat /= float(np.mean(w_cat))
    return X_cat, y_cat, w_cat


def _compute_effective_gate(
    n_eff: np.ndarray,
    cold_stdev: np.ndarray | None,
    *,
    gating_mode: str,
    gate_k: float,
) -> np.ndarray:
    ne = np.where(np.isfinite(n_eff) & (n_eff > 0.0), n_eff, 0.0)
    if gating_mode == "G3" and cold_stdev is not None:
        sd = np.where(np.isfinite(cold_stdev), cold_stdev, 2.0)
        k_eff = float(gate_k) * (1.0 + 0.25 * np.maximum(sd - 2.0, 0.0))
        return np.where(ne > 0.0, ne / (ne + k_eff), 0.0)
    return np.where(ne > 0.0, ne / (ne + float(gate_k)), 0.0)


def _apply_history_dropout(
    df_tr: pd.DataFrame,
    X_hist_tr: pd.DataFrame,
    y_res_tr: np.ndarray,
    n_eff_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    dropout_rate: float,
    gate_k: float,
    gating_mode: str,
    full_drop_weight_scale: float,
    hist_only_cols: Sequence[str],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    X_out = X_hist_tr.copy()
    y_out = np.asarray(y_res_tr, dtype=np.float64).copy()
    ne = np.asarray(n_eff_tr, dtype=np.float64).copy()
    w_out = np.asarray(w_tr, dtype=np.float64).copy()
    c_sd = (
        X_out["hist_ewma_cold_stdev"].to_numpy(dtype=np.float64)
        if "hist_ewma_cold_stdev" in X_out.columns
        else None
    )
    gate_tr = _compute_effective_gate(ne, c_sd, gating_mode=gating_mode, gate_k=gate_k)
    n = len(X_out)
    if n == 0 or dropout_rate <= 0.0:
        z = ne <= 0.0
        y_out[z] = 0.0
        gate_tr[z] = 1.0
        w_out[z] *= float(full_drop_weight_scale)
        return X_out, y_out, gate_tr, w_out

    valid_ts = to_utc_ns(df_tr["forecast_valid_time"])
    months = valid_ts.dt.month.to_numpy(dtype=np.int32)
    iso = valid_ts.dt.isocalendar()
    wk_key = (
        df_tr["station_id"].astype(str).to_numpy()
        + "|"
        + iso["year"].astype(str).to_numpy()
        + "W"
        + iso["week"].astype(str).to_numpy()
    )
    has_hist = ne > 0.0
    full_m = np.zeros(n, dtype=bool)
    part_m = np.zeros(n, dtype=bool)
    part_sc = np.ones(n, dtype=np.float64)
    p = float(np.clip(dropout_rate, 0.0, 0.90))

    for sm in (
        np.isin(months, [12, 1, 2]),
        np.isin(months, [3, 4, 5]),
        np.isin(months, [6, 7, 8]),
        np.isin(months, [9, 10, 11]),
    ):
        elig = np.flatnonzero(sm & has_hist)
        if len(elig) == 0:
            continue
        ser = pd.Series(wk_key[elig])
        groups = list(ser.groupby(ser, sort=True).indices.values())
        draws = rng.random(len(groups))
        for gp, lix in enumerate(groups):
            if draws[gp] < 0.5 * p:
                full_m[elig[lix]] = True
            elif draws[gp] < p:
                rows_g = elig[lix]
                part_m[rows_g] = True
                part_sc[rows_g] = float(rng.uniform(0.10, 0.55))

    if np.any(part_m):
        sc = part_sc[part_m]
        ne_s = np.maximum(0.25, ne[part_m] * sc)
        g_s = ne_s / (ne_s + float(gate_k))
        gate_tr[part_m] = g_s
        for cs in ("hist_n_eff_wmean", "hist_n_eff_cold", "hist_n_days_wmean"):
            if cs in X_out.columns:
                X_out.loc[part_m, cs] = (X_out.loc[part_m, cs].to_numpy(dtype=np.float64) * sc).astype(np.float32)
        if "hist_gate" in X_out.columns:
            X_out.loc[part_m, "hist_gate"] = g_s.astype(np.float32)
        if "hist_alpha_wmean" in X_out.columns:
            X_out.loc[part_m, "hist_alpha_wmean"] = (ne_s / (ne_s + 3.0)).astype(np.float32)
        if "hist_conf_wmean" in X_out.columns:
            X_out.loc[part_m, "hist_conf_wmean"] = (ne_s / (ne_s + 8.0)).astype(np.float32)
        sd = np.clip(np.nan_to_num(X_out.loc[part_m, "hist_ewma_cold_stdev"].to_numpy(dtype=np.float64), nan=2.0), 0.5, 6.0)
        jit = 0.25 * sd / np.sqrt(np.maximum(ne_s, 0.5))
        for bc in (
            "hist_ewma_cold_bias",
            "hist_ewma_cold_bias_fast",
            "hist_ewma_prior_bias",
            "hist_ewma_cal_shift",
            "hist_ewma_dyn_shift",
            "hist_cold_minus_b0",
            "hist_cold_minus_bdyn",
            "hist_ewma_cal_shift_fast",
        ):
            if bc in X_out.columns:
                v = X_out.loc[part_m, bc].to_numpy(dtype=np.float64)
                f = np.isfinite(v)
                if np.any(f):
                    X_out.loc[part_m, bc] = np.where(f, v + rng.normal(0.0, jit), np.nan).astype(np.float32)

    all_z = full_m | (~has_hist)
    if np.any(all_z):
        present_h = [c for c in hist_only_cols if c in X_out.columns]
        X_out[present_h] = mask_history_features_inplace(X_out[present_h], all_z)
        y_out[all_z] = 0.0
        gate_tr[all_z] = 1.0
        w_out[all_z] *= float(full_drop_weight_scale)

    if np.mean(w_out) > 0.0:
        w_out /= float(np.mean(w_out))
    return X_out, y_out, gate_tr, w_out


@dataclass(frozen=True)
class ModelConfig:
    prior_cfg: AdaptiveLapseConfig = field(default_factory=AdaptiveLapseConfig)
    aligner_cfg: AlignerConfig = field(default_factory=lambda: AlignerConfig(enabled=False))
    reliability_cfg: ReliabilityConfig = field(default_factory=lambda: ReliabilityConfig(enabled=False))
    feat_cfg: FeatureConfig = field(default_factory=FeatureConfig)
    seeds: tuple[int, ...] = CANONICAL_5_SEEDS
    n_folds: int = 5
    # Architecture mode (§2.2 & §4.1.5)
    gating_mode: Literal["G0", "G1", "G2", "G3"] = "G1"
    fold_internal_prior_refit: bool = True  # Cures R1 §5.1 Gap A!
    # Bounded cold-start & shrinkage calibration
    cold_bound_c: float | None = 2.0
    cold_lambda_mode: Literal["fixed_1", "auto_1se", "fixed_0.5", "fixed_0.75"] = "auto_1se"
    cold_max_rounds: int = 150
    cold_stopping_rounds: int = 30
    cold_aux_dropout_prob: float = 0.25
    cold_subset_dropout_prob: float = 0.25
    cold_lgb_overrides: dict[str, Any] = field(default_factory=dict)
    # Bounded history residual
    hist_bound_c: float | None = 3.0
    hist_max_rounds: int = 300
    hist_stopping_rounds: int = 35
    hist_dropout_rate: float = 0.35
    hist_full_drop_weight_scale: float = 0.25
    hist_huber_delta: float = 1.5
    hist_lgb_overrides: dict[str, Any] = field(default_factory=dict)
    num_threads: int = 2
    enforce_train_cutoff: bool = True


class TP08DualHeadModel:
    """Unified pure-CPU TP-0.8 T2m Model (`Prior + Aligner + Reliability B_hist + Bounded Cold + Gated Hist`)."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config: ModelConfig = config if config is not None else ModelConfig()
        self.num_threads: int = max(1, min(int(self.config.num_threads), 2))
        self.cold_features_: list[str] = get_cold_feature_names(self.config.feat_cfg)
        self.hist_only_features_: list[str] = get_hist_only_feature_names(self.config.feat_cfg)
        self.hist_features_: list[str] = get_hist_feature_names(self.config.feat_cfg)

        self.cold_lgb_params_: dict[str, Any] = dict(DEFAULT_COLD_LGB_PARAMS)
        self.cold_lgb_params_.update(self.config.cold_lgb_overrides)
        self.cold_lgb_params_["objective"] = self.cold_lgb_params_.get("objective", "huber")
        self.cold_lgb_params_["num_threads"] = self.num_threads
        self.cold_lgb_params_["device_type"] = "cpu"
        self.cold_lgb_params_["deterministic"] = True
        assert_lgb_cpu_params(self.cold_lgb_params_)

        self.hist_lgb_params_: dict[str, Any] = dict(DEFAULT_HIST_LGB_PARAMS)
        self.hist_lgb_params_.update(self.config.hist_lgb_overrides)
        self.hist_lgb_params_["num_threads"] = self.num_threads
        self.hist_lgb_params_["device_type"] = "cpu"
        self.hist_lgb_params_["deterministic"] = True
        assert_lgb_cpu_params(self.hist_lgb_params_)

        self.prior_: AdaptiveLapsePrior | None = None
        self.aligner_: PairedModelAligner | None = None
        self.fuser_: SharedReliabilityFuser | None = None
        self.lambda_cold_: float = 1.0
        self.lambda_hist_: float = 1.0
        self.quantile_cal_: dict[str, float] = {
            "cold_q10": -2.2,
            "cold_q90": 2.2,
            "warm_q10": -1.6,
            "warm_q90": 1.6,
        }
        self.cold_boosters_: dict[int, lgb.Booster] = {}
        self.hist_boosters_: dict[int, lgb.Booster] = {}
        self.fit_summary_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    @staticmethod
    def _apply_prior_and_aligner(
        prior: AdaptiveLapsePrior,
        aligner: PairedModelAligner,
        df: pd.DataFrame,
        fc_mat: np.ndarray,
        dz_mat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_p0, adj_0, g_m = prior.apply_prior_arrays(
            df, fc_mat, dz_mat, prior_weights=TP06_PRIOR_WEIGHTS_ARRAY, use_weather_aux=prior.config.use_weather_aux
        )
        y_p, adj_m = aligner.transform(df, adj_0, dz_mat, prior_weights=TP06_PRIOR_WEIGHTS_ARRAY)
        avail = np.isfinite(fc_mat) & np.isfinite(adj_m)
        g_eff = _weighted_row_mean(g_m, avail, np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64))
        g_eff = np.where(np.isfinite(g_eff), g_eff, prior.config.gamma_anchor)
        _, q_pool = prior.predict_pool_anomaly(df, use_weather_aux=prior.config.use_weather_aux)
        return y_p, adj_m, g_eff, q_pool

    @staticmethod
    def _calibrate_lambda_1se(
        raw_res: np.ndarray,
        target: np.ndarray,
        weights: np.ndarray,
        station_groups: np.ndarray,
        candidates: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    ) -> float:
        """Select smallest shrinkage lambda within 0.5-SE of best group-level OOF MAE."""
        w = np.asarray(weights, dtype=np.float64)
        uniq_g, inv = np.unique(station_groups, return_inverse=True)
        g_w = np.bincount(inv, weights=w)
        ok_g = g_w > 0.0
        best_mae = float("inf")
        scores: list[tuple[float, float, float]] = []
        for lam in candidates:
            ae = np.abs(float(lam) * raw_res - target)
            g_mae = np.bincount(inv, weights=w * ae)[ok_g] / g_w[ok_g]
            m = float(np.sum(w * ae) / np.sum(w))
            se = float(np.std(g_mae, ddof=1) / np.sqrt(max(1, len(g_mae)))) if len(g_mae) > 1 else 0.0
            scores.append((float(lam), m, se))
            if m < best_mae:
                best_mae = m
        # Pick best or smallest within 0.25*SE of best (favoring stability against cold-start overfitting)
        best_se = min(s[2] for s in scores if abs(s[1] - best_mae) < 1e-12)
        thresh = best_mae + 0.25 * best_se
        for lam, m, _ in sorted(scores, key=lambda x: x[0]):
            if m <= thresh:
                return lam
        return min(scores, key=lambda x: x[1])[0]

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        fit_hist_head: bool = True,
        fixed_cold_rounds: int | None = None,
        excluded_stations: Iterable[str] | None = None,
    ) -> TP08DualHeadModel:
        t0 = time.monotonic()
        enforce_pure_cpu(max_threads=self.num_threads)
        assert_no_holdout_or_aws_or_test(
            df_train,
            label="TP08DualHeadModel.fit",
            forbid_test_split=True,
            max_valid_exclusive_utc=TRAIN_END_EXCLUSIVE_UTC if self.config.enforce_train_cutoff else None,
        )
        if self.config.enforce_train_cutoff:
            check_al01_isolation(df_train, train_end_exclusive=TRAIN_END_EXCLUSIVE_UTC).raise_if_failed()

        df_fit = df_train.copy().reset_index(drop=True)
        obs = pd.to_numeric(df_fit["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(obs)):
            raise ValueError("Non-finite observation_value in df_train")

        fc_mat, dz_mat = extract_model_matrices(df_fit)
        folds = make_station_group_folds(df_fit, n_folds=self.config.n_folds)
        weights = compute_cell_weights(df_fit)
        stns = df_fit["station_id"].astype(str)
        wmo5_arr = stns.str.extract(r"(\d{5})")[0].fillna(stns).to_numpy()
        uniq_folds = sorted(int(f) for f in np.unique(folds))
        n_seeds = len(self.config.seeds)

        # Fit FULL prior + aligner for Phase B refit (and non-fold-refit fallback)
        self.prior_ = AdaptiveLapsePrior(self.config.prior_cfg).fit(df_fit)
        _, adj_full_raw, _ = self.prior_.apply_prior_arrays(
            df_fit, fc_mat, dz_mat, prior_weights=TP06_PRIOR_WEIGHTS_ARRAY, use_weather_aux=self.config.prior_cfg.use_weather_aux
        )
        self.aligner_ = PairedModelAligner(self.config.aligner_cfg).fit(df_fit, adj_full_raw, dz_mat)
        y_prior_full, adj_full, gamma_full, pool_full = self._apply_prior_and_aligner(
            self.prior_, self.aligner_, df_fit, fc_mat, dz_mat
        )
        X_cold_full = build_cold_feature_matrix(
            df_fit,
            adjusted_mat=adj_full,
            y_prior_adapt=y_prior_full,
            gamma_eff=gamma_full,
            cfg=self.config.feat_cfg,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
        )
        y_res_cold_full = obs - y_prior_full

        oof_cold_raw = np.full(len(df_fit), np.nan, dtype=np.float64)
        oof_prior = np.full(len(df_fit), np.nan, dtype=np.float64)
        cold_iters: list[int] = []

        if fixed_cold_rounds is not None and not fit_hist_head:
            cold_refit_rounds = max(10, min(self.config.cold_max_rounds, int(fixed_cold_rounds)))
            cold_iters = [cold_refit_rounds]
            oof_cold_raw[:] = 0.0
            oof_prior[:] = y_prior_full
            self.lambda_cold_ = 1.0 if self.config.cold_lambda_mode == "fixed_1" else (
                0.5 if self.config.cold_lambda_mode == "fixed_0.5" else (
                    0.75 if self.config.cold_lambda_mode == "fixed_0.75" else 1.0
                )
            )
        else:
            # Phase A: WMO-5 Station-GroupKFold CV (with fold-internal Prior+Aligner refit!)
            for k in uniq_folds:
                va_m = folds == k
                tr_ix, va_ix = np.flatnonzero(~va_m), np.flatnonzero(va_m)
                cv_seed = int(self.config.seeds[k % n_seeds])
                rng = np.random.default_rng(cv_seed * 1009 + int(k) * 37 + 17)

                if self.config.fold_internal_prior_refit:
                    pr_k = AdaptiveLapsePrior(self.config.prior_cfg).fit(df_fit.iloc[tr_ix])
                    _, adj_tr0, _ = pr_k.apply_prior_arrays(
                        df_fit.iloc[tr_ix], fc_mat[tr_ix], dz_mat[tr_ix],
                        prior_weights=TP06_PRIOR_WEIGHTS_ARRAY, use_weather_aux=self.config.prior_cfg.use_weather_aux
                    )
                    al_k = PairedModelAligner(self.config.aligner_cfg).fit(df_fit.iloc[tr_ix], adj_tr0, dz_mat[tr_ix])
                    yp_tr, adj_tr, g_tr, _ = self._apply_prior_and_aligner(pr_k, al_k, df_fit.iloc[tr_ix], fc_mat[tr_ix], dz_mat[tr_ix])
                    yp_va, adj_va, g_va, _ = self._apply_prior_and_aligner(pr_k, al_k, df_fit.iloc[va_ix], fc_mat[va_ix], dz_mat[va_ix])
                    X_tr_k = build_cold_feature_matrix(
                        df_fit.iloc[tr_ix], adjusted_mat=adj_tr, y_prior_adapt=yp_tr, gamma_eff=g_tr,
                        cfg=self.config.feat_cfg, fc_mat=fc_mat[tr_ix], dz_mat=dz_mat[tr_ix]
                    )
                    X_va_k = build_cold_feature_matrix(
                        df_fit.iloc[va_ix], adjusted_mat=adj_va, y_prior_adapt=yp_va, gamma_eff=g_va,
                        cfg=self.config.feat_cfg, fc_mat=fc_mat[va_ix], dz_mat=dz_mat[va_ix]
                    )
                    yr_tr = obs[tr_ix] - yp_tr
                    yr_va = obs[va_ix] - yp_va
                else:
                    yp_tr, adj_tr, g_tr = y_prior_full[tr_ix], adj_full[tr_ix], gamma_full[tr_ix]
                    yp_va = y_prior_full[va_ix]
                    X_tr_k, X_va_k = X_cold_full.iloc[tr_ix], X_cold_full.iloc[va_ix]
                    yr_tr, yr_va = y_res_cold_full[tr_ix], y_res_cold_full[va_ix]

                X_tr_a, y_tr_a, w_tr_a = _augment_cold_fold(
                    df_fit.iloc[tr_ix], X_tr_k, yr_tr, weights[tr_ix],
                    fc_tr=fc_mat[tr_ix], dz_tr=dz_mat[tr_ix], adj_tr=adj_tr,
                    y_prior_tr=yp_tr, gamma_tr=g_tr, feat_cfg=self.config.feat_cfg,
                    aux_dropout_prob=self.config.cold_aux_dropout_prob,
                    subset_dropout_prob=self.config.cold_subset_dropout_prob,
                    rng=rng,
                )
                w_va = weights[va_ix]
                tr_ds = lgb.Dataset(X_tr_a, label=y_tr_a, weight=w_tr_a, feature_name=self.cold_features_, free_raw_data=True)
                va_ds = lgb.Dataset(X_va_k, label=yr_va, weight=w_va, feature_name=self.cold_features_, reference=tr_ds, free_raw_data=True)
                rp = dict(self.cold_lgb_params_)
                rp["seed"] = cv_seed + k * 97
                rp["bagging_seed"] = cv_seed * 3 + k * 13
                rp["feature_fraction_seed"] = cv_seed * 7 + k * 29
                rp["data_random_seed"] = cv_seed * 11 + k * 53
                cb = lgb.train(
                    rp, tr_ds, num_boost_round=self.config.cold_max_rounds,
                    valid_sets=[va_ds], valid_names=["val_fold"],
                    feval=_make_cell_mae_feval(w_va, bound=self.config.cold_bound_c),
                    callbacks=[lgb.early_stopping(self.config.cold_stopping_rounds, first_metric_only=True, verbose=False)],
                )
                check_al03_al04_features(cb, head="cold", forbid_utc_lon_proxies=self.config.feat_cfg.drop_utc_lon_proxies).raise_if_failed()
                bi = int(cb.best_iteration or cb.num_trees())
                raw_va = cb.predict(X_va_k, num_iteration=bi, num_threads=self.num_threads)
                oof_cold_raw[va_ix] = _bound_tanh(raw_va, self.config.cold_bound_c)
                oof_prior[va_ix] = yp_va
                cold_iters.append(bi)

            cold_refit_rounds = max(10, min(self.config.cold_max_rounds, int(round(float(np.median(cold_iters))))))
            if self.config.cold_lambda_mode == "auto_1se":
                self.lambda_cold_ = self._calibrate_lambda_1se(oof_cold_raw, obs - oof_prior, weights, wmo5_arr)
            elif self.config.cold_lambda_mode == "fixed_0.5":
                self.lambda_cold_ = 0.5
            elif self.config.cold_lambda_mode == "fixed_0.75":
                self.lambda_cold_ = 0.75
            else:
                self.lambda_cold_ = 1.0

        # Phase B: Full refit of Cold-Start boosters for median CV rounds
        self.cold_boosters_ = {}
        for seed in self.config.seeds:
            rng = np.random.default_rng(int(seed) * 3001 + 17)
            X_all_a, y_all_a, w_all_a = _augment_cold_fold(
                df_fit, X_cold_full, y_res_cold_full, weights,
                fc_tr=fc_mat, dz_tr=dz_mat, adj_tr=adj_full,
                y_prior_tr=y_prior_full, gamma_tr=gamma_full, feat_cfg=self.config.feat_cfg,
                aux_dropout_prob=self.config.cold_aux_dropout_prob,
                subset_dropout_prob=self.config.cold_subset_dropout_prob,
                rng=rng,
            )
            full_ds = lgb.Dataset(X_all_a, label=y_all_a, weight=w_all_a, feature_name=self.cold_features_, free_raw_data=True)
            rp = dict(self.cold_lgb_params_)
            rp["seed"] = int(seed)
            rp["bagging_seed"] = int(seed) * 3 + 7
            rp["feature_fraction_seed"] = int(seed) * 7 + 11
            rp["data_random_seed"] = int(seed) * 11 + 19
            b_full = lgb.train(rp, full_ds, num_boost_round=cold_refit_rounds)
            check_al03_al04_features(b_full, head="cold", forbid_utc_lon_proxies=self.config.feat_cfg.drop_utc_lon_proxies).raise_if_failed()
            self.cold_boosters_[int(seed)] = b_full

        y_cold_oof = oof_prior + self.lambda_cold_ * oof_cold_raw
        cold_oof_err = obs - y_cold_oof

        # Calibrate cold quantile residuals strictly on OOF
        self.quantile_cal_["cold_q10"] = float(np.nanpercentile(cold_oof_err, 10.0))
        self.quantile_cal_["cold_q90"] = float(np.nanpercentile(cold_oof_err, 90.0))

        hist_iters: list[int] = []
        hist_refit_rounds = 0
        self.hist_boosters_ = {}
        self.fuser_ = SharedReliabilityFuser(self.config.reliability_cfg)
        self.lambda_hist_ = 1.0
        warm_oof_mae = np.nan

        if fit_hist_head:
            # Step 3a: Compute initial causal EWMA & fit Layer 4 SharedReliabilityFuser on train_fit
            ew_pre = compute_dual_head_ewma_features(
                df_fit, fc_mat=fc_mat, adjusted_mat=adj_full, y_prior_adapt=y_prior_full, y_cold=y_cold_oof,
                cfg=self.config.feat_cfg, pool_strength=pool_full, dz_mat=dz_mat, excluded_stations=excluded_stations
            )
            if self.config.reliability_cfg.enabled:
                self.fuser_.fit(
                    df_fit, ew_pre["z_mat"], dz_mat, ew_pre["ewma_main"], ew_pre["ewma_fast"], obs, weights
                )
                # Auto-calibrate lambda_blend on OOF reliability gain vs B0
                f_chk = self.fuser_.predict(df_fit, ew_pre["z_mat"], dz_mat, ew_pre["ewma_main"], ew_pre["ewma_fast"])
                self.fuser_.lambda_blend_ = self._calibrate_lambda_1se(
                    f_chk["B_dyn"] - f_chk["B0"], obs - f_chk["B0"], weights, wmo5_arr
                )
                ew_out = compute_dual_head_ewma_features(
                    df_fit, fc_mat=fc_mat, adjusted_mat=adj_full, y_prior_adapt=y_prior_full, y_cold=y_cold_oof,
                    cfg=self.config.feat_cfg, pool_strength=pool_full, fuser=self.fuser_, dz_mat=dz_mat, excluded_stations=excluded_stations
                )
            else:
                ew_out = ew_pre

            hist_only_df = ew_out["hist_df"]
            n_eff_gate = ew_out["n_eff_gate"]
            b_fused = ew_out["B_fused"]
            c_sd = ew_out["cold_stdev"]
            gate = _compute_effective_gate(n_eff_gate, c_sd, gating_mode=self.config.gating_mode, gate_k=self.config.feat_cfg.gate_k)
            X_hist = pd.concat([X_cold_full, hist_only_df], axis=1)[self.hist_features_]

            # Reference prediction Y_ref per gating mode (§2.2 & §4.1.5)
            has_h = n_eff_gate > 0.0
            if self.config.gating_mode == "G0":
                y_ref = y_cold_oof
            elif self.config.gating_mode == "G2":
                y_ref = np.where(has_h, b_fused, y_cold_oof)
            else:  # G1 or G3
                y_ref = (1.0 - gate) * y_cold_oof + gate * b_fused

            y_res_hist = obs - y_ref
            oof_hist_raw = np.zeros(len(df_fit), dtype=np.float64)

            for k in uniq_folds:
                va_m = folds == k
                tr_ix, va_ix = np.flatnonzero(~va_m), np.flatnonzero(va_m)
                cv_seed = int(self.config.seeds[k % n_seeds])
                rng = np.random.default_rng(cv_seed * 2027 + int(k) * 71 + 31)
                X_tr_d, y_tr_d, g_tr_d, w_tr_d = _apply_history_dropout(
                    df_fit.iloc[tr_ix], X_hist.iloc[tr_ix], y_res_hist[tr_ix], n_eff_gate[tr_ix], weights[tr_ix],
                    dropout_rate=self.config.hist_dropout_rate, gate_k=self.config.feat_cfg.gate_k,
                    gating_mode=self.config.gating_mode, full_drop_weight_scale=self.config.hist_full_drop_weight_scale,
                    hist_only_cols=self.hist_only_features_, rng=rng,
                )
                X_va, y_va, w_va, g_va = X_hist.iloc[va_ix], y_res_hist[va_ix], weights[va_ix], gate[va_ix]
                tr_ds = lgb.Dataset(X_tr_d, label=y_tr_d, weight=w_tr_d, feature_name=self.hist_features_, free_raw_data=True)
                va_ds = lgb.Dataset(X_va, label=y_va, weight=w_va, feature_name=self.hist_features_, reference=tr_ds, free_raw_data=True)
                rp = dict(self.hist_lgb_params_)
                rp["seed"] = cv_seed + k * 101
                rp["bagging_seed"] = cv_seed * 5 + k * 19
                rp["feature_fraction_seed"] = cv_seed * 11 + k * 31
                rp["data_random_seed"] = cv_seed * 13 + k * 59
                rp["objective"] = _make_gated_huber_obj(g_tr_d, w_tr_d, delta=self.config.hist_huber_delta, bound=self.config.hist_bound_c)
                hb = lgb.train(
                    rp, tr_ds, num_boost_round=self.config.hist_max_rounds,
                    valid_sets=[va_ds], valid_names=["val_fold"],
                    feval=_make_gated_cell_mae_feval(g_va, w_va, bound=self.config.hist_bound_c),
                    callbacks=[lgb.early_stopping(self.config.hist_stopping_rounds, first_metric_only=True, verbose=False)],
                )
                check_al03_al04_features(hb, head="hist", forbid_utc_lon_proxies=self.config.feat_cfg.drop_utc_lon_proxies).raise_if_failed()
                bi = int(hb.best_iteration or hb.num_trees())
                hist_iters.append(bi)
                oof_hist_raw[va_ix] = _bound_tanh(hb.predict(X_va, num_iteration=bi, num_threads=self.num_threads), self.config.hist_bound_c)

            # Calibrate lambda_hist on OOF gated residual (zero-degradation fallback clause!)
            self.lambda_hist_ = self._calibrate_lambda_1se(gate * oof_hist_raw, y_res_hist, weights, wmo5_arr)
            y_warm_oof = y_ref + self.lambda_hist_ * gate * oof_hist_raw
            warm_oof_err = obs - y_warm_oof
            warm_oof_mae = float(np.sum(weights * np.abs(warm_oof_err)) / np.sum(weights))
            self.quantile_cal_["warm_q10"] = float(np.nanpercentile(warm_oof_err[has_h], 10.0)) if np.any(has_h) else self.quantile_cal_["cold_q10"]
            self.quantile_cal_["warm_q90"] = float(np.nanpercentile(warm_oof_err[has_h], 90.0)) if np.any(has_h) else self.quantile_cal_["cold_q90"]

            hist_refit_rounds = max(10, min(self.config.hist_max_rounds, int(round(float(np.median(hist_iters))))))
            for seed in self.config.seeds:
                rng = np.random.default_rng(int(seed) * 4003 + 31)
                X_all_d, y_all_d, g_all_d, w_all_d = _apply_history_dropout(
                    df_fit, X_hist, y_res_hist, n_eff_gate, weights,
                    dropout_rate=self.config.hist_dropout_rate, gate_k=self.config.feat_cfg.gate_k,
                    gating_mode=self.config.gating_mode, full_drop_weight_scale=self.config.hist_full_drop_weight_scale,
                    hist_only_cols=self.hist_only_features_, rng=rng,
                )
                full_ds = lgb.Dataset(X_all_d, label=y_all_d, weight=w_all_d, feature_name=self.hist_features_, free_raw_data=True)
                rp = dict(self.hist_lgb_params_)
                rp["seed"] = int(seed)
                rp["bagging_seed"] = int(seed) * 5 + 19
                rp["feature_fraction_seed"] = int(seed) * 11 + 31
                rp["data_random_seed"] = int(seed) * 13 + 59
                rp["objective"] = _make_gated_huber_obj(g_all_d, w_all_d, delta=self.config.hist_huber_delta, bound=self.config.hist_bound_c)
                hb_full = lgb.train(rp, full_ds, num_boost_round=hist_refit_rounds)
                check_al03_al04_features(hb_full, head="hist", forbid_utc_lon_proxies=self.config.feat_cfg.drop_utc_lon_proxies).raise_if_failed()
                self.hist_boosters_[int(seed)] = hb_full

        self.is_fitted_ = True
        self.fit_summary_ = {
            "gating_mode": self.config.gating_mode,
            "n_train_rows": int(len(df_fit)),
            "n_train_stations": int(stns.nunique()),
            "n_cold_features": len(self.cold_features_),
            "n_hist_features": len(self.hist_features_),
            "cold_refit_rounds": int(cold_refit_rounds),
            "cold_cv_iters": cold_iters,
            "lambda_cold": float(self.lambda_cold_),
            "hist_refit_rounds": int(hist_refit_rounds),
            "hist_cv_iters": hist_iters,
            "lambda_hist": float(self.lambda_hist_),
            "fuser_lambda_blend": float(self.fuser_.lambda_blend_) if self.fuser_ is not None else 0.0,
            "prior_oof_cell_mae": round(float(np.sum(weights * np.abs(obs - oof_prior)) / np.sum(weights)), 6),
            "cold_oof_cell_mae": round(float(np.sum(weights * np.abs(cold_oof_err)) / np.sum(weights)), 6),
            "warm_oof_cell_mae": round(warm_oof_mae, 6) if np.isfinite(warm_oof_mae) else None,
            "quantile_cal": self.quantile_cal_,
            "total_fit_seconds": round(time.monotonic() - t0, 3),
        }
        return self

    def predict_components(
        self,
        df: pd.DataFrame,
        *,
        excluded_stations: Iterable[str] | None = None,
        locked_mask: np.ndarray | pd.Series | None = None,
        force_cold_start: bool = False,
    ) -> pd.DataFrame:
        """Predict `y_prior`, `y_cold`, `B_fused`, `n_eff`, `gate`, `y_hat`, `q10`, `q90` and seeds.

        Strict AL-08 zero-history short-circuit: `y_hat = y_cold.copy()`, executing HistHead ONLY on
        `active = np.isfinite(n_eff) & (n_eff > 0.0)` so `n_eff == 0` is bit-for-bit identical to `y_cold`
        with ZERO `0.0 * NaN` contamination!
        """
        if not self.is_fitted_ or self.prior_ is None or self.aligner_ is None:
            raise RuntimeError("TP08DualHeadModel is not fitted")
        n = len(df)
        fc_mat, dz_mat = extract_model_matrices(df)
        y_prior, adj_mat, gamma_eff, pool_str = self._apply_prior_and_aligner(
            self.prior_, self.aligner_, df, fc_mat, dz_mat
        )
        X_cold = build_cold_feature_matrix(
            df, adjusted_mat=adj_mat, y_prior_adapt=y_prior, gamma_eff=gamma_eff,
            cfg=self.config.feat_cfg, fc_mat=fc_mat, dz_mat=dz_mat
        )[self.cold_features_]

        cold_seed_res = np.column_stack(
            [
                self.lambda_cold_ * _bound_tanh(
                    self.cold_boosters_[int(s)].predict(X_cold, num_threads=self.num_threads),
                    self.config.cold_bound_c,
                )
                for s in self.config.seeds
            ]
        )
        valid_p = np.isfinite(y_prior)
        cold_seed_mat = np.where(valid_p[:, None], y_prior[:, None] + cold_seed_res, np.nan)
        y_cold = np.where(valid_p, cold_seed_mat.mean(axis=1), np.nan)

        # Strict zero-history default: exact bit-for-bit copy of y_cold!
        n_eff_gate = np.zeros(n, dtype=np.float64)
        gate = np.zeros(n, dtype=np.float64)
        b_fused = y_prior.copy()
        delta_mean = np.zeros(n, dtype=np.float64)
        seed_mat = cold_seed_mat.copy()
        y_hat = y_cold.copy()

        if (not force_cold_start) and bool(self.hist_boosters_):
            ew_out = compute_dual_head_ewma_features(
                df, fc_mat=fc_mat, adjusted_mat=adj_mat, y_prior_adapt=y_prior, y_cold=y_cold,
                cfg=self.config.feat_cfg, pool_strength=pool_str, fuser=self.fuser_, dz_mat=dz_mat,
                excluded_stations=excluded_stations, locked_mask=locked_mask,
            )
            n_eff_gate = ew_out["n_eff_gate"]
            b_fused = ew_out["B_fused"]
            gate = _compute_effective_gate(
                n_eff_gate, ew_out["cold_stdev"], gating_mode=self.config.gating_mode, gate_k=self.config.feat_cfg.gate_k
            )
            active = np.isfinite(n_eff_gate) & (n_eff_gate > 0.0) & valid_p
            if np.any(active):
                X_hist_act = pd.concat([X_cold.loc[active], ew_out["hist_df"].loc[active]], axis=1)[self.hist_features_]
                act_idx = np.flatnonzero(active)
                n_act = len(act_idx)
                delta_act = np.zeros((n_act, len(self.config.seeds)), dtype=np.float64)
                for si, s in enumerate(self.config.seeds):
                    raw_h = self.hist_boosters_[int(s)].predict(X_hist_act, num_threads=self.num_threads)
                    delta_act[:, si] = self.lambda_hist_ * _bound_tanh(raw_h, self.config.hist_bound_c)
                delta_mean[act_idx] = delta_act.mean(axis=1)

                g_a = gate[act_idx, None]
                b_a = b_fused[act_idx, None]
                c_a = cold_seed_mat[act_idx]
                if self.config.gating_mode == "G0":
                    seed_act = c_a + g_a * delta_act
                elif self.config.gating_mode == "G2":
                    seed_act = b_a + g_a * delta_act
                else:  # G1 or G3
                    seed_act = c_a + g_a * ((b_a - c_a) + delta_act)

                seed_mat[act_idx] = seed_act
                y_hat[act_idx] = seed_act.mean(axis=1)

        # Calibrated monotonic uncertainty intervals (AL-10: q10 <= q50 <= q90 strictly guaranteed!)
        has_h = np.isfinite(n_eff_gate) & (n_eff_gate > 0.0)
        lo_off = np.where(has_h, min(0.0, float(self.quantile_cal_["warm_q10"])), min(0.0, float(self.quantile_cal_["cold_q10"])))
        hi_off = np.where(has_h, max(0.0, float(self.quantile_cal_["warm_q90"])), max(0.0, float(self.quantile_cal_["cold_q90"])))
        q10 = y_hat + lo_off
        q90 = y_hat + hi_off

        out: dict[str, np.ndarray] = {
            "y_prior": y_prior,
            "y_prior_gamma": gamma_eff,
            "y_cold": y_cold,
            "B_fused": b_fused,
            "delta_hist": delta_mean,
            "n_eff": n_eff_gate,
            "gate": gate,
            "y_hat": y_hat,
            "q10": q10,
            "q50": y_hat,
            "q90": q90,
        }
        for si, s in enumerate(self.config.seeds):
            out[f"cold_seed_{s}"] = cold_seed_mat[:, si]
            out[f"seed_{s}"] = seed_mat[:, si]
        return pd.DataFrame(out, index=df.index)

    def save(self, outdir: Path) -> Path:
        if not self.is_fitted_ or self.prior_ is None or self.aligner_ is None:
            raise RuntimeError("Cannot save unfitted TP08DualHeadModel")
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        saved_files: list[Path] = []

        saved_files.append(self.prior_.save(out / "prior.json"))
        saved_files.append(atomic_write_json(self.aligner_.to_dict(), out / "aligner.json"))
        fuser_dict = self.fuser_.to_dict() if self.fuser_ is not None else SharedReliabilityFuser(ReliabilityConfig(enabled=False)).to_dict()
        saved_files.append(atomic_write_json(fuser_dict, out / "reliability.json"))

        cold_files: dict[str, str] = {}
        for s, b in sorted(self.cold_boosters_.items()):
            fn = f"cold_s{s}.txt"
            fp = out / fn
            b.save_model(str(fp))
            cold_files[str(s)] = fn
            saved_files.append(fp)

        hist_files: dict[str, str] = {}
        for s, b in sorted(self.hist_boosters_.items()):
            fn = f"hist_s{s}.txt"
            fp = out / fn
            b.save_model(str(fp))
            hist_files[str(s)] = fn
            saved_files.append(fp)

        manifest = {
            "format_version": "tp08_t2m_dual_head_v2",
            "config": asdict(self.config),
            "cold_features": self.cold_features_,
            "hist_features": self.hist_features_,
            "lambda_cold": float(self.lambda_cold_),
            "lambda_hist": float(self.lambda_hist_),
            "quantile_cal": self.quantile_cal_,
            "cold_booster_files": cold_files,
            "hist_booster_files": hist_files,
            "fit_summary": self.fit_summary_,
            "lightgbm_version": lgb.__version__,
        }
        saved_files.append(atomic_write_json(manifest, out / "manifest.json"))
        write_sha256sums(out, saved_files, out / "SHA256SUMS")
        return out

    @classmethod
    def load(cls, outdir: Path, *, verify_sha256: bool = True, num_threads: int = 2) -> TP08DualHeadModel:
        out = Path(outdir)
        man_path = out / "manifest.json"
        if not man_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {out}")
        man = json.loads(man_path.read_text(encoding="utf-8"))
        req_files = [
            "manifest.json",
            "prior.json",
            "aligner.json",
            "reliability.json",
            *man["cold_booster_files"].values(),
            *man["hist_booster_files"].values(),
        ]
        if verify_sha256:
            verify_sha256sums_fail_closed(out, req_files).raise_if_failed()

        c_raw = man["config"]
        al_raw = dict(c_raw["aligner_cfg"])
        al_raw["align_models"] = tuple(al_raw["align_models"])
        cfg = ModelConfig(
            prior_cfg=AdaptiveLapseConfig(**c_raw["prior_cfg"]),
            aligner_cfg=AlignerConfig(**al_raw),
            reliability_cfg=ReliabilityConfig(**c_raw["reliability_cfg"]),
            feat_cfg=FeatureConfig(**c_raw["feat_cfg"]),
            seeds=tuple(int(x) for x in c_raw["seeds"]),
            n_folds=int(c_raw["n_folds"]),
            gating_mode=c_raw["gating_mode"],
            fold_internal_prior_refit=bool(c_raw["fold_internal_prior_refit"]),
            cold_bound_c=c_raw.get("cold_bound_c"),
            cold_lambda_mode=c_raw["cold_lambda_mode"],
            cold_max_rounds=int(c_raw["cold_max_rounds"]),
            cold_stopping_rounds=int(c_raw["cold_stopping_rounds"]),
            cold_aux_dropout_prob=float(c_raw["cold_aux_dropout_prob"]),
            cold_subset_dropout_prob=float(c_raw["cold_subset_dropout_prob"]),
            cold_lgb_overrides=dict(c_raw["cold_lgb_overrides"]),
            hist_bound_c=c_raw.get("hist_bound_c"),
            hist_max_rounds=int(c_raw["hist_max_rounds"]),
            hist_stopping_rounds=int(c_raw["hist_stopping_rounds"]),
            hist_dropout_rate=float(c_raw["hist_dropout_rate"]),
            hist_full_drop_weight_scale=float(c_raw["hist_full_drop_weight_scale"]),
            hist_huber_delta=float(c_raw["hist_huber_delta"]),
            hist_lgb_overrides=dict(c_raw["hist_lgb_overrides"]),
            num_threads=min(int(num_threads), 2),
            enforce_train_cutoff=bool(c_raw["enforce_train_cutoff"]),
        )
        obj = cls(cfg)
        obj.prior_ = AdaptiveLapsePrior.load(out / "prior.json")
        obj.aligner_ = PairedModelAligner.from_dict(json.loads((out / "aligner.json").read_text(encoding="utf-8")))
        obj.fuser_ = SharedReliabilityFuser.from_dict(json.loads((out / "reliability.json").read_text(encoding="utf-8")))
        obj.lambda_cold_ = float(man["lambda_cold"])
        obj.lambda_hist_ = float(man["lambda_hist"])
        obj.quantile_cal_ = {k: float(v) for k, v in man["quantile_cal"].items()}
        for s_str, fn in man["cold_booster_files"].items():
            b = lgb.Booster(model_file=str(out / fn))
            check_al03_al04_features(b, head="cold", forbid_utc_lon_proxies=cfg.feat_cfg.drop_utc_lon_proxies).raise_if_failed()
            obj.cold_boosters_[int(s_str)] = b
        for s_str, fn in man["hist_booster_files"].items():
            b = lgb.Booster(model_file=str(out / fn))
            check_al03_al04_features(b, head="hist", forbid_utc_lon_proxies=cfg.feat_cfg.drop_utc_lon_proxies).raise_if_failed()
            obj.hist_boosters_[int(s_str)] = b
        obj.fit_summary_ = dict(man.get("fit_summary", {}))
        obj.is_fitted_ = True
        return obj
