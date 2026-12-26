"""History-Aware Residual LightGBM Ensemble (`f_hist`) for TP-Weather 0.7 (M3 Upgrade ②).

Built strictly ON TOP OF out-of-fold cold-start predictions `y_cold`:
    y_hat = y_cold + gate(n_eff) * delta_hist(X_hist)
with:
- Daily-deduplicated causal 21-30d EWMA history (curing TP06's 120d Dec/Mar seasonal lag)
- All-season 30-50% Station-History Dropout (both full-history masking & partial short-history
  attenuation uniformly across all 4 seasons)
- Mathematically exact cold-start identity `y_hat == y_cold` whenever `n_eff == 0` (`gate(0) == 0.0`)
- Deterministic elevation-stratified `Station-GroupKFold` early stopping + `>= 5` seeds (`num_threads=2`)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp07.common.checksums import sha256_file
from tp07.common.runtime import assert_lgb_cpu_params, to_utc_ns
from tp07.models.cold_head import (
    DEFAULT_SEEDS,
    compute_cell_weights,
    make_station_group_folds,
)
from tp07.models.features import (
    ALL_ABLATION_BLOCKS,
    HIST_ONLY_FEATURES,
    assert_no_forbidden_features,
    get_feature_columns,
    mask_history_features_inplace,
    normalize_blocks,
)

DEFAULT_HIST_LGB_PARAMS: dict[str, Any] = {
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 19,
    "max_depth": 5,
    "min_data_in_leaf": 85,
    "lambda_l1": 0.5,
    "lambda_l2": 8.0,
    "feature_fraction": 0.80,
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
}


# ---------------------------------------------------------------------------
# Gated Objective, Early-Stopping Metric & Exact Gate Helper
# ---------------------------------------------------------------------------
def compute_history_gate(n_eff: np.ndarray, gate_k: float = 2.0) -> np.ndarray:
    """Smooth bounded gate `g(n_eff) = n_eff / (n_eff + gate_k)` with exact `g(0) == 0.0`."""
    if gate_k <= 0.0 or not np.isfinite(gate_k):
        raise ValueError(f"gate_k must be finite and > 0, got {gate_k}")
    ne = np.asarray(n_eff, dtype=np.float64)
    pos = np.isfinite(ne) & (ne > 0.0)
    return np.where(pos, ne / (ne + float(gate_k)), 0.0)


def apply_gated_residual(
    y_cold: np.ndarray,
    delta_hist: np.ndarray,
    n_eff: np.ndarray,
    *,
    gate_k: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine `y_cold` and `delta_hist` enforcing bit-for-bit `y_hat == y_cold` when `n_eff == 0`."""
    yc = np.asarray(y_cold, dtype=np.float64)
    dh = np.asarray(delta_hist, dtype=np.float64)
    ne = np.asarray(n_eff, dtype=np.float64)
    has_hist = np.isfinite(ne) & (ne > 0.0)
    gate = np.where(has_hist, ne / (ne + float(gate_k)), 0.0)
    y_hat = np.where(has_hist, yc + gate * dh, yc)
    return y_hat, gate


def _make_gated_huber_objective(
    gate_eff: np.ndarray,
    weights: np.ndarray,
    delta: float = 1.5,
):
    """Exact end-to-end Pseudo-Huber objective on `gate_eff * delta_hist - r_cold`."""
    g = np.asarray(gate_eff, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    d = float(delta)
    inv_d2 = 1.0 / (d * d)

    def _fobj(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        y_true = dataset.get_label()
        err = g * preds - y_true
        denom = np.sqrt(1.0 + (err * err) * inv_d2)
        grad = w * g * (err / denom)
        hess = w * (g * g) / (denom * denom * denom)
        hess = np.maximum(hess, 1e-6 * w)
        return grad, hess

    return _fobj


def _make_gated_cell_mae_feval(gate_va: np.ndarray, weights_va: np.ndarray):
    """Exact cell-weighted MAE of `y_cold + gate_va * delta_hist` vs `obs` for early stopping."""
    g = np.asarray(gate_va, dtype=np.float64)
    w = np.asarray(weights_va, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        w = np.ones_like(w)
        w_sum = float(len(w))

    def _feval(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
        y_true = dataset.get_label()
        mae = float(np.sum(w * np.abs(g * preds - y_true)) / w_sum)
        return ("gated_cell_mae", mae, False)

    return _feval


# ---------------------------------------------------------------------------
# All-Season 30-50% Station-History Dropout (Training Fold Only)
# ---------------------------------------------------------------------------
def apply_all_season_history_dropout(
    df_tr: pd.DataFrame,
    X_hist_tr: pd.DataFrame,
    y_res_tr: np.ndarray,
    n_eff_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    dropout_rate: float = 0.40,
    gate_k: float = 2.0,
    full_drop_weight_scale: float = 0.25,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Apply all-season Station-History Dropout uniformly across all 4 seasons on `tr` fold.

    Blocks are grouped by `(station_id, iso_week)` and sampled with uniform probability
    `dropout_rate` (default `0.40`, in `[0.30, 0.50]`):
      - 50% of dropped blocks -> full history masking (`n_eff=0`, all `hist_*` cold-masked,
        target `0.0`, `gate_train=1.0`, anchor weight `full_drop_weight_scale * w_tr`) so
        `delta_hist` learns a smooth zero boundary when history is absent across ALL seasons.
      - 50% of dropped blocks -> partial short-history attenuation (`n_eff` scaled by
        `Uniform(0.10, 0.55)`, finite-sample EWMA bias jitter, random single-model history
        masking, true target `obs - y_cold_oof`, recomputed `gate_train`).
    """
    X_out = X_hist_tr.copy()
    y_out = np.asarray(y_res_tr, dtype=np.float64).copy()
    ne_arr = np.asarray(n_eff_tr, dtype=np.float64).copy()
    w_out = np.asarray(w_tr, dtype=np.float64).copy()
    gate_train = compute_history_gate(ne_arr, gate_k=gate_k)

    n = len(X_out)
    season_rates: dict[str, float] = {"DJF": 0.0, "MAM": 0.0, "JJA": 0.0, "SON": 0.0, "overall": 0.0}
    if n == 0 or dropout_rate <= 0.0:
        # Still handle any naturally zero-history training rows cleanly
        nat_zero = ne_arr <= 0.0
        if np.any(nat_zero):
            y_out[nat_zero] = 0.0
            gate_train[nat_zero] = 1.0
            w_out[nat_zero] *= float(full_drop_weight_scale)
        return X_out, y_out, gate_train, w_out, season_rates

    scol = "station_id" if "station_id" in df_tr.columns else "station"
    vcol = "forecast_valid_time" if "forecast_valid_time" in df_tr.columns else "valid"
    valid_ts = to_utc_ns(df_tr[vcol])
    months = valid_ts.dt.month.to_numpy(dtype=np.int32)
    iso = valid_ts.dt.isocalendar()
    wk_key = (
        df_tr[scol].astype(str).to_numpy()
        + "|"
        + iso["year"].astype(str).to_numpy()
        + "W"
        + iso["week"].astype(str).to_numpy()
    )

    # Sample uniformly across (station, iso_week) blocks within each season so all 4 seasons match rate
    has_hist = ne_arr > 0.0
    full_drop_mask = np.zeros(n, dtype=bool)
    partial_drop_mask = np.zeros(n, dtype=bool)
    partial_scale = np.ones(n, dtype=np.float64)

    season_map = {
        "DJF": np.isin(months, [12, 1, 2]),
        "MAM": np.isin(months, [3, 4, 5]),
        "JJA": np.isin(months, [6, 7, 8]),
        "SON": np.isin(months, [9, 10, 11]),
    }

    p = float(np.clip(dropout_rate, 0.0, 0.90))
    for s_name, s_mask in season_map.items():
        elig_idx = np.flatnonzero(s_mask & has_hist)
        if len(elig_idx) == 0:
            continue
        blk_series = pd.Series(wk_key[elig_idx])
        groups = list(blk_series.groupby(blk_series, sort=True).indices.values())
        n_grp = len(groups)
        draws = rng.random(n_grp)
        for g_pos, local_ix in enumerate(groups):
            d = draws[g_pos]
            if d < 0.5 * p:
                full_drop_mask[elig_idx[local_ix]] = True
            elif d < p:
                rows_g = elig_idx[local_ix]
                partial_drop_mask[rows_g] = True
                partial_scale[rows_g] = float(rng.uniform(0.10, 0.55))

        dropped_s = (full_drop_mask | partial_drop_mask) & s_mask & has_hist
        season_rates[s_name] = round(float(dropped_s.sum() / len(elig_idx)), 4)

    total_hist = int(has_hist.sum())
    if total_hist > 0:
        season_rates["overall"] = round(
            float(((full_drop_mask | partial_drop_mask) & has_hist).sum() / total_hist), 4
        )

    # 1. Apply partial / short-history attenuation
    if np.any(partial_drop_mask):
        pm = partial_drop_mask
        sc = partial_scale[pm]
        ne_scaled = np.maximum(0.25, ne_arr[pm] * sc)
        gate_scaled = compute_history_gate(ne_scaled, gate_k=gate_k)
        gate_train[pm] = gate_scaled

        if "hist_n_eff_wmean" in X_out.columns:
            X_out.loc[pm, "hist_n_eff_wmean"] = (
                X_out.loc[pm, "hist_n_eff_wmean"].to_numpy(dtype=np.float64) * sc
            ).astype(np.float32)
        if "hist_n_eff_cold" in X_out.columns:
            X_out.loc[pm, "hist_n_eff_cold"] = (
                X_out.loc[pm, "hist_n_eff_cold"].to_numpy(dtype=np.float64) * sc
            ).astype(np.float32)
        if "hist_n_days_wmean" in X_out.columns:
            X_out.loc[pm, "hist_n_days_wmean"] = (
                X_out.loc[pm, "hist_n_days_wmean"].to_numpy(dtype=np.float64) * sc
            ).astype(np.float32)
        if "hist_gate" in X_out.columns:
            X_out.loc[pm, "hist_gate"] = gate_scaled.astype(np.float32)
        if "hist_alpha_wmean" in X_out.columns:
            X_out.loc[pm, "hist_alpha_wmean"] = (ne_scaled / (ne_scaled + 3.0)).astype(np.float32)
        if "hist_conf_wmean" in X_out.columns:
            X_out.loc[pm, "hist_conf_wmean"] = (ne_scaled / (ne_scaled + 8.0)).astype(np.float32)

        # Finite-sample EWMA estimation jitter calibrated to station residual spread
        if "hist_ewma_cold_stdev" in X_out.columns:
            sd = np.nan_to_num(
                X_out.loc[pm, "hist_ewma_cold_stdev"].to_numpy(dtype=np.float64), nan=2.0
            )
            sd = np.clip(sd, 0.5, 6.0)
        else:
            sd = np.full(int(pm.sum()), 2.0, dtype=np.float64)
        jitter_scale = 0.25 * sd / np.sqrt(np.maximum(ne_scaled, 0.5))

        for bcol in (
            "hist_ewma_cold_bias",
            "hist_ewma_prior_bias",
            "hist_ewma_cal_shift",
            "hist_ewma_dyn_shift",
        ):
            if bcol in X_out.columns:
                vals = X_out.loc[pm, bcol].to_numpy(dtype=np.float64)
                fin = np.isfinite(vals)
                if np.any(fin):
                    noise = rng.normal(0.0, jitter_scale)
                    vals = np.where(fin, vals + noise, np.nan)
                    X_out.loc[pm, bcol] = vals.astype(np.float32)

        # Recompute derived shrunk/winter features consistently
        if "hist_ewma_cold_bias_shrunk" in X_out.columns and "hist_ewma_cold_bias" in X_out.columns:
            cb = X_out.loc[pm, "hist_ewma_cold_bias"].to_numpy(dtype=np.float64)
            al = ne_scaled / (ne_scaled + 3.0)
            X_out.loc[pm, "hist_ewma_cold_bias_shrunk"] = np.where(
                np.isfinite(cb), -al * cb, 0.0
            ).astype(np.float32)

        cos_doy = np.cos(
            2.0 * np.pi * (valid_ts.dt.day_of_year.to_numpy(dtype=np.float64)[pm] - 1.0) / 365.25
        )
        if "hist_ewma_cold_bias_x_winter" in X_out.columns and "hist_ewma_cold_bias" in X_out.columns:
            cb = X_out.loc[pm, "hist_ewma_cold_bias"].to_numpy(dtype=np.float64)
            X_out.loc[pm, "hist_ewma_cold_bias_x_winter"] = np.where(
                np.isfinite(cb), cb * cos_doy, np.nan
            ).astype(np.float32)
        if "hist_ewma_cal_shift_x_winter" in X_out.columns and "hist_ewma_cal_shift" in X_out.columns:
            cs = X_out.loc[pm, "hist_ewma_cal_shift"].to_numpy(dtype=np.float64)
            X_out.loc[pm, "hist_ewma_cal_shift_x_winter"] = np.where(
                np.isfinite(cs), cs * cos_doy, 0.0
            ).astype(np.float32)

        # Randomly mask individual model EWMA bias cols on 35% of partially dropped rows
        pm_idx = np.flatnonzero(pm)
        for mcol in ("hist_ewma_ifs_bias", "hist_ewma_aifs_bias", "hist_ewma_gfs_bias"):
            if mcol in X_out.columns:
                drop_m = rng.random(len(pm_idx)) < 0.35
                if np.any(drop_m):
                    X_out.iloc[pm_idx[drop_m], X_out.columns.get_loc(mcol)] = np.float32(np.nan)

    # 2. Apply full-history masking (including naturally zero-history training rows)
    all_zero_mask = full_drop_mask | (~has_hist)
    if np.any(all_zero_mask):
        hist_cols_present = [c for c in HIST_ONLY_FEATURES if c in X_out.columns]
        X_out[hist_cols_present] = mask_history_features_inplace(
            X_out[hist_cols_present], all_zero_mask
        )
        y_out[all_zero_mask] = 0.0
        gate_train[all_zero_mask] = 1.0
        w_out[all_zero_mask] *= float(full_drop_weight_scale)

    if np.mean(w_out) > 0.0:
        w_out /= float(np.mean(w_out))
    return X_out, y_out, gate_train, w_out, season_rates


# ---------------------------------------------------------------------------
# History-Aware Residual Head Ensemble (`f_hist`)
# ---------------------------------------------------------------------------
class HistoryResidualHead:
    """History-aware residual LightGBM ensemble built ON TOP OF OOF `y_cold`.

    Predicts `delta_hist(X_hist)` and combines via:
        y_hat = y_cold + gate(n_eff) * delta_hist
    with exact mathematical identity `y_hat == y_cold` whenever `n_eff == 0`.
    """

    def __init__(
        self,
        *,
        blocks: Iterable[str] | None = ALL_ABLATION_BLOCKS,
        disabled_subblocks: Iterable[str] | None = None,
        extra_subblocks: Iterable[str] | None = None,
        seeds: Sequence[int] = DEFAULT_SEEDS,
        n_folds: int = 5,
        ensemble_mode: Literal["full_refit", "fold_bagged"] = "full_refit",
        loss: Literal["gated_huber", "huber", "l1"] = "gated_huber",
        huber_delta: float = 1.5,
        gate_k: float = 2.0,
        history_dropout_rate: float = 0.40,
        full_drop_weight_scale: float = 0.25,
        max_rounds: int = 500,
        stopping_rounds: int = 40,
        num_threads: int = 2,
        lgb_params: Mapping[str, Any] | None = None,
        require_min_seeds: int = 5,
    ) -> None:
        self.blocks: tuple[str, ...] = normalize_blocks(blocks)
        self.disabled_subblocks: tuple[str, ...] = tuple(dict.fromkeys(str(s) for s in (disabled_subblocks or ())))
        self.extra_subblocks: tuple[str, ...] = tuple(dict.fromkeys(str(s) for s in (extra_subblocks or ())))
        self.seeds: tuple[int, ...] = tuple(int(s) for s in seeds)
        if len(self.seeds) < int(require_min_seeds):
            raise ValueError(
                f"HistoryResidualHead requires >= {require_min_seeds} seeds, got {len(self.seeds)}"
            )
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"Duplicate seeds passed to HistoryResidualHead: {self.seeds}")
        if int(n_folds) < 2:
            raise ValueError(f"n_folds must be >= 2, got {n_folds}")
        if ensemble_mode not in ("full_refit", "fold_bagged"):
            raise ValueError(
                f"Unsupported ensemble_mode={ensemble_mode!r}; expected 'full_refit' or 'fold_bagged'"
            )
        if loss not in ("gated_huber", "huber", "l1"):
            raise ValueError(
                f"Unsupported hist_head loss={loss!r}; expected 'gated_huber', 'huber', or 'l1'"
            )
        if gate_k <= 0.0 or not np.isfinite(gate_k):
            raise ValueError(f"gate_k must be finite and > 0, got {gate_k}")
        if not (0.0 <= history_dropout_rate <= 0.90):
            raise ValueError(f"history_dropout_rate must be in [0.0, 0.90], got {history_dropout_rate}")

        self.n_folds: int = int(n_folds)
        self.ensemble_mode: Literal["full_refit", "fold_bagged"] = ensemble_mode
        self.loss: Literal["gated_huber", "huber", "l1"] = loss
        self.huber_delta: float = float(huber_delta)
        self.gate_k: float = float(gate_k)
        self.history_dropout_rate: float = float(history_dropout_rate)
        self.full_drop_weight_scale: float = float(full_drop_weight_scale)
        self.max_rounds: int = int(max_rounds)
        self.stopping_rounds: int = int(stopping_rounds)
        self.num_threads: int = max(1, min(int(num_threads), 2))
        self.require_min_seeds: int = int(require_min_seeds)

        params = dict(DEFAULT_HIST_LGB_PARAMS)
        if lgb_params:
            params.update(dict(lgb_params))
        params["num_threads"] = self.num_threads
        params["device_type"] = "cpu"
        params["deterministic"] = True
        params["force_col_wise"] = True
        params["verbosity"] = -1
        params["metric"] = "None"
        if loss == "huber":
            params["objective"] = "huber"
            params["alpha"] = float(huber_delta)
        elif loss == "l1":
            params["objective"] = "regression_l1"
        else:
            params["objective"] = "gated_huber"
        assert_lgb_cpu_params(params)
        self.lgb_params: dict[str, Any] = params

        self.feature_names_: list[str] = get_feature_columns(
            head="hist",
            blocks=self.blocks,
            disabled_subblocks=self.disabled_subblocks,
            extra_subblocks=self.extra_subblocks,
        )
        self.boosters_: dict[int, list[lgb.Booster]] = {}
        self.oof_delta_: np.ndarray | None = None
        self.oof_delta_per_seed_: np.ndarray | None = None
        self.fold_ids_: np.ndarray | None = None
        self.fit_metadata_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    def fit(
        self,
        df_train: pd.DataFrame,
        X_hist: pd.DataFrame,
        y_cold_residual: np.ndarray,
        n_eff: np.ndarray,
        *,
        fold_ids: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> HistoryResidualHead:
        """Fit Station-GroupKFold CV + `>=5`-seed History LightGBM ensemble on `obs - y_cold_oof`."""
        t0 = time.monotonic()
        assert_no_forbidden_features(X_hist.columns, head="hist")
        if list(X_hist.columns) != self.feature_names_:
            X_hist = X_hist[self.feature_names_]

        y = np.asarray(y_cold_residual, dtype=np.float64)
        ne = np.asarray(n_eff, dtype=np.float64)
        if len(X_hist) != len(df_train) or len(y) != len(df_train) or len(ne) != len(df_train):
            raise ValueError("df_train, X_hist, y_cold_residual, and n_eff must have identical lengths")
        if not np.all(np.isfinite(y)):
            raise ValueError("y_cold_residual contains non-finite values!")

        folds = (
            np.asarray(fold_ids, dtype=np.int32)
            if fold_ids is not None
            else make_station_group_folds(df_train, n_folds=self.n_folds)
        )
        uniq_folds = sorted(int(f) for f in np.unique(folds))
        if len(uniq_folds) < 2:
            raise ValueError(f"Expected >= 2 folds in fold_ids, got {uniq_folds}")

        weights = (
            np.asarray(sample_weights, dtype=np.float64)
            if sample_weights is not None
            else compute_cell_weights(df_train)
        )
        true_gate = compute_history_gate(ne, gate_k=self.gate_k)

        n = len(df_train)
        n_seeds = len(self.seeds)
        boosters: dict[int, list[lgb.Booster]] = {}
        best_iters: list[int] = []
        season_rate_logs: list[dict[str, float]] = []

        def _build_run_params(seed_val: int, k_val: int, gate_vec: np.ndarray, w_vec: np.ndarray) -> dict[str, Any]:
            rp = dict(self.lgb_params)
            rp["seed"] = int(seed_val) + int(k_val) * 101
            rp["bagging_seed"] = int(seed_val) * 5 + int(k_val) * 19
            rp["feature_fraction_seed"] = int(seed_val) * 11 + int(k_val) * 31
            rp["data_random_seed"] = int(seed_val) * 13 + int(k_val) * 59
            assert_lgb_cpu_params(rp)
            if self.loss == "gated_huber":
                rp["objective"] = _make_gated_huber_objective(gate_vec, w_vec, delta=self.huber_delta)
            elif self.loss == "huber":
                rp["objective"] = "huber"
                rp["alpha"] = float(self.huber_delta)
            else:
                rp["objective"] = "regression_l1"
            return rp

        if self.ensemble_mode == "full_refit":
            oof_cv = np.full(n, np.nan, dtype=np.float64)
            for k in uniq_folds:
                va_mask = folds == k
                tr_mask = ~va_mask
                tr_idx = np.flatnonzero(tr_mask)
                va_idx = np.flatnonzero(va_mask)
                cv_seed = int(self.seeds[k % n_seeds])

                rng = np.random.default_rng(cv_seed * 2027 + int(k) * 71 + 31)
                X_tr_d, y_tr_d, gate_tr_d, w_tr_d, s_rates = apply_all_season_history_dropout(
                    df_train.iloc[tr_idx],
                    X_hist.iloc[tr_idx],
                    y[tr_idx],
                    ne[tr_idx],
                    weights[tr_idx],
                    dropout_rate=self.history_dropout_rate,
                    gate_k=self.gate_k,
                    full_drop_weight_scale=self.full_drop_weight_scale,
                    rng=rng,
                )
                season_rate_logs.append(s_rates)

                X_va = X_hist.iloc[va_idx]
                y_va = y[va_idx]
                w_va = weights[va_idx]
                g_va = true_gate[va_idx]

                tr_ds = lgb.Dataset(
                    X_tr_d,
                    label=y_tr_d,
                    weight=w_tr_d,
                    feature_name=list(self.feature_names_),
                    free_raw_data=True,
                )
                va_ds = lgb.Dataset(
                    X_va,
                    label=y_va,
                    weight=w_va,
                    feature_name=list(self.feature_names_),
                    reference=tr_ds,
                    free_raw_data=True,
                )
                run_params = _build_run_params(cv_seed, k, gate_tr_d, w_tr_d)
                cv_booster = lgb.train(
                    run_params,
                    tr_ds,
                    num_boost_round=self.max_rounds,
                    valid_sets=[va_ds],
                    valid_names=["val_fold"],
                    feval=_make_gated_cell_mae_feval(g_va, w_va),
                    callbacks=[
                        lgb.early_stopping(
                            stopping_rounds=self.stopping_rounds,
                            first_metric_only=True,
                            verbose=False,
                        )
                    ],
                )
                assert_no_forbidden_features(cv_booster.feature_name(), head="hist")
                b_iter = int(cv_booster.best_iteration or cv_booster.num_trees())
                oof_cv[va_idx] = cv_booster.predict(X_va, num_iteration=b_iter, num_threads=self.num_threads)
                best_iters.append(b_iter)

            refit_rounds = max(10, min(self.max_rounds, int(round(float(np.median(best_iters))))))
            for seed in self.seeds:
                rng = np.random.default_rng(int(seed) * 4003 + 31)
                X_all_d, y_all_d, gate_all_d, w_all_d, s_rates = apply_all_season_history_dropout(
                    df_train,
                    X_hist,
                    y,
                    ne,
                    weights,
                    dropout_rate=self.history_dropout_rate,
                    gate_k=self.gate_k,
                    full_drop_weight_scale=self.full_drop_weight_scale,
                    rng=rng,
                )
                season_rate_logs.append(s_rates)
                full_ds = lgb.Dataset(
                    X_all_d,
                    label=y_all_d,
                    weight=w_all_d,
                    feature_name=list(self.feature_names_),
                    free_raw_data=True,
                )
                run_params = _build_run_params(seed, 0, gate_all_d, w_all_d)
                b_full = lgb.train(run_params, full_ds, num_boost_round=refit_rounds)
                assert_no_forbidden_features(b_full.feature_name(), head="hist")
                boosters[seed] = [b_full]

            oof_delta_per_seed = np.repeat(oof_cv[:, None], n_seeds, axis=1)
        else:
            oof_delta_per_seed = np.full((n, n_seeds), np.nan, dtype=np.float64)
            for s_idx, seed in enumerate(self.seeds):
                seed_boosters: list[lgb.Booster] = []
                for k in uniq_folds:
                    va_mask = folds == k
                    tr_mask = ~va_mask
                    tr_idx = np.flatnonzero(tr_mask)
                    va_idx = np.flatnonzero(va_mask)

                    rng = np.random.default_rng(int(seed) * 2027 + int(k) * 71 + 31)
                    X_tr_d, y_tr_d, gate_tr_d, w_tr_d, s_rates = apply_all_season_history_dropout(
                        df_train.iloc[tr_idx],
                        X_hist.iloc[tr_idx],
                        y[tr_idx],
                        ne[tr_idx],
                        weights[tr_idx],
                        dropout_rate=self.history_dropout_rate,
                        gate_k=self.gate_k,
                        full_drop_weight_scale=self.full_drop_weight_scale,
                        rng=rng,
                    )
                    season_rate_logs.append(s_rates)

                    X_va = X_hist.iloc[va_idx]
                    y_va = y[va_idx]
                    w_va = weights[va_idx]
                    g_va = true_gate[va_idx]

                    tr_ds = lgb.Dataset(
                        X_tr_d,
                        label=y_tr_d,
                        weight=w_tr_d,
                        feature_name=list(self.feature_names_),
                        free_raw_data=True,
                    )
                    va_ds = lgb.Dataset(
                        X_va,
                        label=y_va,
                        weight=w_va,
                        feature_name=list(self.feature_names_),
                        reference=tr_ds,
                        free_raw_data=True,
                    )
                    run_params = _build_run_params(seed, k, gate_tr_d, w_tr_d)
                    booster = lgb.train(
                        run_params,
                        tr_ds,
                        num_boost_round=self.max_rounds,
                        valid_sets=[va_ds],
                        valid_names=["val_fold"],
                        feval=_make_gated_cell_mae_feval(g_va, w_va),
                        callbacks=[
                            lgb.early_stopping(
                                stopping_rounds=self.stopping_rounds,
                                first_metric_only=True,
                                verbose=False,
                            )
                        ],
                    )
                    assert_no_forbidden_features(booster.feature_name(), head="hist")
                    pred_va = booster.predict(
                        X_va,
                        num_iteration=booster.best_iteration,
                        num_threads=self.num_threads,
                    )
                    oof_delta_per_seed[va_idx, s_idx] = pred_va
                    best_iters.append(int(booster.best_iteration or booster.num_trees()))
                    seed_boosters.append(booster)

                boosters[seed] = seed_boosters

        if not np.all(np.isfinite(oof_delta_per_seed)):
            raise RuntimeError("OOF history residual predictions contain non-finite values!")

        self.boosters_ = boosters
        self.fold_ids_ = folds
        self.oof_delta_per_seed_ = oof_delta_per_seed
        self.oof_delta_ = oof_delta_per_seed.mean(axis=1)
        self.is_fitted_ = True

        cold_oof_mae = float(np.sum(weights * np.abs(y)) / np.sum(weights))
        seed_oof_maes = [
            float(np.sum(weights * np.abs(true_gate * oof_delta_per_seed[:, j] - y)) / np.sum(weights))
            for j in range(n_seeds)
        ]
        ens_oof_mae = float(
            np.sum(weights * np.abs(true_gate * self.oof_delta_ - y)) / np.sum(weights)
        )

        mean_season_rates = {
            sk: round(float(np.mean([log[sk] for log in season_rate_logs])), 4)
            for sk in ("DJF", "MAM", "JJA", "SON", "overall")
        }

        self.fit_metadata_ = {
            "n_rows": int(n),
            "n_features": int(len(self.feature_names_)),
            "n_seeds": int(n_seeds),
            "n_folds": int(len(uniq_folds)),
            "ensemble_mode": self.ensemble_mode,
            "seeds": list(self.seeds),
            "loss": self.loss,
            "huber_delta": self.huber_delta,
            "gate_k": self.gate_k,
            "history_dropout_rate": self.history_dropout_rate,
            "dropout_rates_by_season": mean_season_rates,
            "blocks": list(self.blocks),
            "disabled_subblocks": list(self.disabled_subblocks),
            "extra_subblocks": list(self.extra_subblocks),
            "cold_cell_mae_oof": round(cold_oof_mae, 6),
            "hist_cell_mae_oof": round(ens_oof_mae, 6),
            "hist_seed_oof_maes": [round(m, 6) for m in seed_oof_maes],
            "hist_seed_oof_range": round(float(max(seed_oof_maes) - min(seed_oof_maes)), 6),
            "mean_best_iteration": round(float(np.mean(best_iters)), 2),
            "median_best_iteration": int(round(float(np.median(best_iters)))),
            "min_best_iteration": int(min(best_iters)),
            "max_best_iteration": int(max(best_iters)),
            "fit_seconds": round(time.monotonic() - t0, 3),
        }
        return self

    def predict_delta_per_seed(self, X_hist: pd.DataFrame) -> np.ndarray:
        """Predict raw ungated `delta_hist` per seed, returning `(N, n_seeds)` array."""
        if not self.is_fitted_:
            raise RuntimeError("HistoryResidualHead is not fitted yet")
        assert_no_forbidden_features(X_hist.columns, head="hist")
        X_in = X_hist[self.feature_names_]
        n = len(X_in)
        out = np.empty((n, len(self.seeds)), dtype=np.float64)
        for s_idx, seed in enumerate(self.seeds):
            fold_preds = [
                b.predict(
                    X_in,
                    num_iteration=b.best_iteration if b.best_iteration > 0 else None,
                    num_threads=self.num_threads,
                )
                for b in self.boosters_[seed]
            ]
            out[:, s_idx] = np.mean(fold_preds, axis=0)
        return out

    def predict_delta(self, X_hist: pd.DataFrame) -> np.ndarray:
        """Predict ensemble-mean raw `delta_hist` of shape `(N,)`."""
        return self.predict_delta_per_seed(X_hist).mean(axis=1)

    def predict(
        self,
        X_hist: pd.DataFrame,
        y_cold: np.ndarray,
        n_eff: np.ndarray,
    ) -> np.ndarray:
        """Predict `y_hat = y_cold + gate(n_eff) * delta_hist` with exact `n_eff==0 => y_cold`."""
        ne = np.asarray(n_eff, dtype=np.float64)
        yc = np.asarray(y_cold, dtype=np.float64)
        has_hist = np.isfinite(ne) & (ne > 0.0)
        if not np.any(has_hist):
            return yc.copy()
        delta = self.predict_delta(X_hist)
        y_hat, _ = apply_gated_residual(yc, delta, ne, gate_k=self.gate_k)
        return y_hat

    def save(self, outdir: Path) -> dict[str, Any]:
        """Save all boosters and metadata to `outdir`, returning relative file SHA-256 map."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot save unfitted HistoryResidualHead")
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)

        booster_files: dict[str, list[dict[str, Any]]] = {}
        file_hashes: dict[str, str] = {}
        for seed in self.seeds:
            entries: list[dict[str, Any]] = []
            for f_idx, booster in enumerate(self.boosters_[seed]):
                fname = f"hist_s{seed}_f{f_idx}.txt"
                fpath = out / fname
                best_iter = int(booster.best_iteration) if booster.best_iteration > 0 else int(booster.num_trees())
                booster.save_model(str(fpath), num_iteration=best_iter)
                digest = sha256_file(fpath)
                file_hashes[fname] = digest
                entries.append(
                    {
                        "file": fname,
                        "fold": int(f_idx),
                        "num_trees": int(best_iter),
                        "sha256": digest,
                    }
                )
            booster_files[str(seed)] = entries

        # Ensure lgb_params stored in JSON contains only JSON-serializable values
        clean_params = {
            k: (v if not callable(v) else self.loss) for k, v in self.lgb_params.items()
        }
        meta = {
            "head": "hist",
            "blocks": list(self.blocks),
            "disabled_subblocks": list(self.disabled_subblocks),
            "extra_subblocks": list(self.extra_subblocks),
            "seeds": list(self.seeds),
            "n_folds": self.n_folds,
            "ensemble_mode": self.ensemble_mode,
            "loss": self.loss,
            "huber_delta": self.huber_delta,
            "gate_k": self.gate_k,
            "history_dropout_rate": self.history_dropout_rate,
            "full_drop_weight_scale": self.full_drop_weight_scale,
            "max_rounds": self.max_rounds,
            "stopping_rounds": self.stopping_rounds,
            "num_threads": self.num_threads,
            "require_min_seeds": self.require_min_seeds,
            "lgb_params": clean_params,
            "feature_names": list(self.feature_names_),
            "booster_files": booster_files,
            "fit_metadata": self.fit_metadata_,
            "lightgbm_version": lgb.__version__,
        }
        meta_path = out / "meta.json"
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        file_hashes["meta.json"] = sha256_file(meta_path)
        return file_hashes

    @classmethod
    def load(
        cls,
        outdir: Path,
        *,
        verify_sha256: bool = True,
        num_threads: int | None = None,
    ) -> HistoryResidualHead:
        """Reload `HistoryResidualHead` from `outdir`, verifying SHA-256 and global bans."""
        out = Path(outdir)
        meta_path = out / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing HistoryResidualHead meta.json at {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        feature_names = assert_no_forbidden_features(meta["feature_names"], head="hist")
        obj = cls(
            blocks=meta["blocks"],
            disabled_subblocks=meta.get("disabled_subblocks", ()),
            extra_subblocks=meta.get("extra_subblocks", ()),
            seeds=meta["seeds"],
            n_folds=meta["n_folds"],
            ensemble_mode=meta.get("ensemble_mode", "full_refit"),
            loss=meta["loss"],
            huber_delta=meta["huber_delta"],
            gate_k=meta["gate_k"],
            history_dropout_rate=meta["history_dropout_rate"],
            full_drop_weight_scale=meta.get("full_drop_weight_scale", 0.25),
            max_rounds=meta["max_rounds"],
            stopping_rounds=meta["stopping_rounds"],
            num_threads=num_threads if num_threads is not None else meta.get("num_threads", 2),
            lgb_params=meta.get("lgb_params"),
            require_min_seeds=meta.get("require_min_seeds", 5),
        )
        obj.feature_names_ = feature_names
        obj.fit_metadata_ = meta.get("fit_metadata", {})

        boosters: dict[int, list[lgb.Booster]] = {}
        for seed in obj.seeds:
            entries = meta["booster_files"][str(seed)]
            seed_list: list[lgb.Booster] = []
            for ent in entries:
                fpath = out / ent["file"]
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing HistoryResidualHead booster file: {fpath}")
                if verify_sha256:
                    actual = sha256_file(fpath)
                    if actual != ent["sha256"]:
                        raise ValueError(
                            f"SHA-256 mismatch for {fpath}: actual={actual} != expected={ent['sha256']}"
                        )
                b = lgb.Booster(model_file=str(fpath))
                b_feats = assert_no_forbidden_features(b.feature_name(), head="hist")
                if b_feats != feature_names:
                    raise ValueError(f"Loaded booster feature mismatch in {fpath}")
                seed_list.append(b)
            boosters[seed] = seed_list

        obj.boosters_ = boosters
        obj.is_fitted_ = True
        return obj


__all__ = [
    "DEFAULT_HIST_LGB_PARAMS",
    "HistoryResidualHead",
    "apply_all_season_history_dropout",
    "apply_gated_residual",
    "compute_history_gate",
]
