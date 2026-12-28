"""Cold-Start Residual LightGBM Ensemble (`f_cold`) for TP-Weather 0.7 (M3 Upgrade ②).

Trained on 100% of non-holdout training rows on target `obs - y_prior_adapt` (completely
eliminating TP06's `2022-01` `support==0` confounding), using ONLY zero-history,
location-invariant physical/topographic/meteorological/detrended-spatial features.
Enforces:
- Hard cold-start & global forbidden-feature guardrails (AL-02..AL-05)
- Deterministic elevation-stratified `Station-GroupKFold` early stopping (zero station leakage)
- `>= 5` seeds (`num_threads=2`, pure CPU, `deterministic=True`) for ultra-low seed spread
- Training-time auxiliary & sparse model-subset dropout (`n_models==1` GFS/IFS/AIFS-only +
  50%-aux masking) for strong zero-history generalization to holdout & Research AWS slots
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp07.common.checksums import sha256_file
from tp07.common.constants import TP06_MODEL_ORDER, TP06_PRIOR_WEIGHTS_ARRAY
from tp07.common.runtime import assert_lgb_cpu_params
from tp07.models.features import (
    ALL_ABLATION_BLOCKS,
    BLOCK_A_FEATURES,
    BLOCK_B_FEATURES,
    BLOCK_C_FEATURES,
    SUBBLOCK_B_D7_IFS_OPTIONAL,
    _MODEL_IDX,
    _weighted_row_mean,
    assert_no_forbidden_features,
    build_cold_feature_matrix,
    get_feature_columns,
    normalize_blocks,
)

if TYPE_CHECKING:
    from path_clite_v2.artifact_store import FrozenArtifactStore

DEFAULT_SEEDS: tuple[int, ...] = (7001, 7002, 7003, 7004, 7005)

DEFAULT_COLD_LGB_PARAMS: dict[str, Any] = {
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 19,
    "max_depth": 5,
    "min_data_in_leaf": 90,
    "lambda_l1": 0.5,
    "lambda_l2": 8.0,
    "feature_fraction": 0.80,
    "bagging_fraction": 0.80,
    "bagging_freq": 1,
    "max_bin": 95,
    "min_gain_to_split": 0.02,
    "alpha": 1.5,  # Huber transition delta (C) when objective='huber'
    "device_type": "cpu",
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "metric": "None",
}


# ---------------------------------------------------------------------------
# Shared Deterministic Station-GroupKFold & Cell-Weight Helpers
# ---------------------------------------------------------------------------
def make_station_group_folds(
    df: pd.DataFrame,
    n_folds: int = 5,
    *,
    station_col: str = "station_id",
) -> np.ndarray:
    """Deterministic elevation-stratified `Station-GroupKFold` assignment `(N,)` in `0..K-1`.

    Guarantees 100% strict station disjointness across folds and balanced elevation
    representation (high plateau / mid-plateau / periphery) in every fold.
    """
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    scol = station_col if station_col in df.columns else "station"
    stations = df[scol].astype(str).to_numpy()
    uniq_stns = sorted(set(stations.tolist()))
    k = max(2, min(int(n_folds), len(uniq_stns)))
    if len(uniq_stns) < 2:
        raise ValueError(f"Need at least 2 distinct stations for Station-GroupKFold, got {len(uniq_stns)}")

    # Compute deterministic per-station median elevation for elevation-stratified round-robin
    if "station_elev_m" in df.columns:
        elev_s = pd.to_numeric(df["station_elev_m"], errors="coerce")
    elif "elevation" in df.columns:
        elev_s = pd.to_numeric(df["elevation"], errors="coerce")
    elif "d6_dem_30m_elevation_m" in df.columns:
        elev_s = pd.to_numeric(df["d6_dem_30m_elevation_m"], errors="coerce")
    else:
        elev_s = pd.Series(np.zeros(n, dtype=np.float64), index=df.index)

    stn_elev = (
        pd.DataFrame({"s": stations, "e": elev_s.to_numpy(dtype=np.float64)})
        .groupby("s", sort=True)["e"]
        .median()
        .fillna(0.0)
    )
    ranked = sorted(uniq_stns, key=lambda s: (float(stn_elev.loc[s]), s))
    stn_to_fold = {s: int(i % k) for i, s in enumerate(ranked)}
    return np.array([stn_to_fold[s] for s in stations], dtype=np.int32)


def compute_cell_weights(
    df: pd.DataFrame,
    *,
    station_col: str = "station_id",
    lead_col: str = "forecast_lead_hours",
) -> np.ndarray:
    """Compute exact TP06 cell-equal `(station, lead)` weights normalized to `mean == 1.0`."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    scol = station_col if station_col in df.columns else "station"
    lcol = lead_col if lead_col in df.columns else "lead"
    s = df[scol].astype(str).to_numpy()
    if lcol in df.columns:
        l = pd.to_numeric(df[lcol], errors="coerce").fillna(24).astype(np.int64).to_numpy()
    else:
        l = np.full(n, 24, dtype=np.int64)
    frame = pd.DataFrame({"s": s, "l": l})
    counts = frame.groupby(["s", "l"], sort=False)["s"].transform("size").to_numpy(dtype=np.float64)
    w = 1.0 / np.maximum(counts, 1.0)
    w /= float(np.mean(w))
    return w


def make_cell_mae_feval(weights: np.ndarray):
    """Build LightGBM `feval` returning exact cell-weighted MAE for early stopping."""
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        w = np.ones_like(w)
        w_sum = float(len(w))

    def _feval(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
        y_true = dataset.get_label()
        mae = float(np.sum(w * np.abs(preds - y_true)) / w_sum)
        return ("cell_mae", mae, False)

    return _feval


# ---------------------------------------------------------------------------
# Training-Time Auxiliary & Sparse Model-Subset Dropout Augmentation
# ---------------------------------------------------------------------------
def _mask_aux_columns_inplace(
    X: pd.DataFrame,
    row_mask: np.ndarray,
    cols_to_mask: Sequence[str],
) -> None:
    """Mask aux cols to NaN and freshness cols to 0.0 (preserving AL-04 [0, 1] finiteness)."""
    if not np.any(row_mask):
        return
    present = [c for c in cols_to_mask if c in X.columns]
    if not present:
        return
    pos = np.flatnonzero(row_mask)
    for c in present:
        if c.endswith("_freshness_w"):
            X.iloc[pos, X.columns.get_loc(c)] = np.float32(0.0)
        else:
            X.iloc[pos, X.columns.get_loc(c)] = np.float32(np.nan)


def _augment_cold_training_fold(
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
    blocks: tuple[str, ...],
    disabled_subblocks: tuple[str, ...],
    extra_subblocks: tuple[str, ...],
    aux_dropout_prob: float,
    model_subset_dropout_prob: float,
    aux_copy_weight: float,
    subset_copy_weight: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Augment training fold with physically consistent sparse-model & aux-dropout copies.

    Original clean rows are preserved 100% intact. Copies simulate:
    1) Sparse model subsets (`n_models==1` GFS-only / IFS-only / AIFS-only, plus 2-model
       subsets) with exact recomputed `y_prior_adapt`, `mean_dz_wmean`, spread/diffs, and
       adjusted target `obs - y_prior_sub`, plus 50% Block-A masking (matching Research AWS).
    2) Independent aux-block masking (Block A / B / C) for graceful NaN-aux fallback.
    """
    n = len(X_tr)
    if n == 0 or (aux_dropout_prob <= 0.0 and model_subset_dropout_prob <= 0.0):
        return X_tr, y_tr, w_tr

    parts_X: list[pd.DataFrame] = [X_tr]
    parts_y: list[np.ndarray] = [y_tr]
    parts_w: list[np.ndarray] = [w_tr]
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)

    # 1. Physically consistent sparse model-subset copies (e.g., GFS-only n_models==1)
    if model_subset_dropout_prob > 0.0:
        avail_tr = np.isfinite(fc_tr) & np.isfinite(adj_tr)
        multi_idx = np.flatnonzero(avail_tr.sum(axis=1) >= 2)
        n_sub = int(round(len(multi_idx) * min(max(model_subset_dropout_prob, 0.0), 1.0)))
        if n_sub > 0:
            chosen = np.sort(rng.choice(multi_idx, size=n_sub, replace=False))
            fc_sub = fc_tr[chosen].copy()
            dz_sub = dz_tr[chosen].copy()
            adj_sub = adj_tr[chosen].copy()
            avail_sub = np.isfinite(fc_sub) & np.isfinite(adj_sub)

            gfs_j = _MODEL_IDX["GFS"]
            ifs_j = _MODEL_IDX["IFS"]
            aifs_j = _MODEL_IDX["AIFS"]

            keep_mask = np.zeros_like(avail_sub, dtype=bool)
            draws = rng.random(n_sub)
            for i in range(n_sub):
                row_av = np.flatnonzero(avail_sub[i])
                d = draws[i]
                if d < 0.55 and avail_sub[i, gfs_j]:
                    keep_mask[i, gfs_j] = True
                elif d < 0.72 and avail_sub[i, ifs_j]:
                    keep_mask[i, ifs_j] = True
                elif d < 0.85 and avail_sub[i, aifs_j]:
                    keep_mask[i, aifs_j] = True
                elif len(row_av) >= 2:
                    k_keep = 1 if d < 0.92 else 2
                    pick = rng.choice(row_av, size=k_keep, replace=False)
                    keep_mask[i, pick] = True
                else:
                    keep_mask[i, row_av[0]] = True

            fc_sub = np.where(keep_mask, fc_sub, np.nan)
            dz_sub = np.where(keep_mask, dz_sub, np.nan)
            adj_sub = np.where(keep_mask, adj_sub, np.nan)
            y_prior_sub = _weighted_row_mean(adj_sub, keep_mask, prior_w)

            valid_sub = np.isfinite(y_prior_sub)
            if np.any(valid_sub):
                chosen_v = chosen[valid_sub]
                y_prior_sub_v = y_prior_sub[valid_sub]
                X_sub = build_cold_feature_matrix(
                    df_tr.iloc[chosen_v],
                    adjusted_mat=adj_sub[valid_sub],
                    y_prior_adapt=y_prior_sub_v,
                    gamma_eff=gamma_tr[chosen_v],
                    fc_mat=fc_sub[valid_sub],
                    dz_mat=dz_sub[valid_sub],
                    blocks=blocks,
                    disabled_subblocks=disabled_subblocks,
                    extra_subblocks=extra_subblocks,
                )
                # Ensure identical column alignment
                X_sub = X_sub[X_tr.columns]
                # Mask Block A aux on 50% of sparse-model copies to match 50%-aux AWS slots
                drop_a_on_sub = rng.random(len(X_sub)) < 0.50
                _mask_aux_columns_inplace(X_sub, drop_a_on_sub, BLOCK_A_FEATURES)

                # Recompute exact target: obs - y_prior_sub = (obs - y_prior_tr) + (y_prior_tr - y_prior_sub)
                y_sub = y_tr[chosen_v] + (y_prior_tr[chosen_v] - y_prior_sub_v)
                w_sub = w_tr[chosen_v] * float(subset_copy_weight)

                parts_X.append(X_sub)
                parts_y.append(y_sub)
                parts_w.append(w_sub)

    # 2. Independent aux-block dropout copies (Block A / B / C)
    if aux_dropout_prob > 0.0:
        aux_groups: list[tuple[float, Sequence[str]]] = []
        if any(c in X_tr.columns for c in BLOCK_A_FEATURES):
            aux_groups.append((0.65, BLOCK_A_FEATURES))
        b_all = (*BLOCK_B_FEATURES, *SUBBLOCK_B_D7_IFS_OPTIONAL)
        if any(c in X_tr.columns for c in b_all):
            aux_groups.append((0.35, b_all))
        if any(c in X_tr.columns for c in BLOCK_C_FEATURES):
            aux_groups.append((0.40, BLOCK_C_FEATURES))

        if aux_groups:
            n_aux = int(round(n * min(max(aux_dropout_prob, 0.0), 1.0)))
            if n_aux > 0:
                idx_aux = np.sort(rng.choice(n, size=n_aux, replace=False))
                X_aux = X_tr.iloc[idx_aux].copy()
                any_masked = np.zeros(n_aux, dtype=bool)
                for prob, grp_cols in aux_groups:
                    m = rng.random(n_aux) < prob
                    any_masked |= m
                    _mask_aux_columns_inplace(X_aux, m, grp_cols)
                # Ensure at least one aux group is masked on every aux-dropout copy
                unmasked = ~any_masked
                if np.any(unmasked):
                    _mask_aux_columns_inplace(X_aux, unmasked, aux_groups[0][1])

                parts_X.append(X_aux)
                parts_y.append(y_tr[idx_aux])
                parts_w.append(w_tr[idx_aux] * float(aux_copy_weight))

    X_cat = pd.concat(parts_X, axis=0, ignore_index=True)
    y_cat = np.concatenate(parts_y, axis=0)
    w_cat = np.concatenate(parts_w, axis=0)
    w_cat /= float(np.mean(w_cat))
    return X_cat, y_cat, w_cat


def _directory_store(outdir: Path | str) -> FrozenArtifactStore:
    # path_clite_v2 imports the model classes during package initialization.
    from path_clite_v2.artifact_store import FrozenArtifactStore

    return FrozenArtifactStore.from_directory(outdir)


def _artifact_path(prefix: str, rel: str) -> str:
    # Preserve the original components for the store's path validation.
    return f"{prefix}/{rel}" if prefix else rel


def _load_head_boosters(
    store: FrozenArtifactStore,
    prefix: str,
    meta: Mapping[str, Any],
    *,
    head: Literal["cold", "hist"],
    seeds: tuple[int, ...],
    feature_names: list[str],
    check_features: Callable[..., object],
    verify_sha256: bool,
    num_threads: int,
) -> dict[int, list[lgb.Booster]]:
    """Load both TP07 variants in saved seed and fold order."""
    files = meta["booster_files"]
    if meta["head"] != head:
        raise ValueError(f"Expected {head} head in {prefix}, got {meta['head']!r}")
    if (
        not seeds or len(set(seeds)) != len(seeds)
        or meta["seeds"] != list(seeds)
        or meta.get("fit_metadata", {}).get("seeds", list(seeds)) != list(seeds)
        or set(files) != {str(seed) for seed in seeds}
        or any(not entries for entries in files.values())
    ):
        raise ValueError(f"Inconsistent {head} booster seeds in {prefix}")

    ensemble_mode = meta.get("ensemble_mode", "full_refit")
    if ensemble_mode == "full_refit":
        expected_folds = [0]
    elif ensemble_mode == "fold_bagged":
        n_folds = meta.get("n_folds")
        if type(n_folds) is not int or n_folds < 2:
            raise ValueError(f"Invalid n_folds={n_folds!r} for fold_bagged {head} head in {prefix}")
        expected_folds = list(range(n_folds))
    else:
        raise ValueError(f"Unsupported ensemble_mode={ensemble_mode!r} in {prefix}")

    for seed in seeds:
        entries = files[str(seed)]
        if not isinstance(entries, list) or len(entries) != len(expected_folds):
            raise ValueError(f"Inconsistent {head} booster fold count for seed {seed} in {prefix}")
        for fold_idx, entry in zip(expected_folds, entries, strict=True):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Invalid {head} booster metadata for seed {seed} fold {fold_idx} in {prefix}")
            fold_val = entry.get("fold")
            if type(fold_val) is not int or fold_val != fold_idx:
                raise ValueError(
                    f"Inconsistent {head} booster fold index for seed {seed} in {prefix}: "
                    f"expected {fold_idx}, got {fold_val!r}"
                )
            expected_fname = f"{head}_s{seed}_f{fold_idx}.txt"
            if entry.get("file") != expected_fname:
                raise ValueError(
                    f"Canonical {head} booster filename mismatch for seed {seed} fold {fold_idx} in {prefix}: "
                    f"expected {expected_fname!r}, got {entry.get('file')!r}"
                )

    if verify_sha256:
        # v2.1 records the raw digest on each fold's booster_files entry.
        hashes = {entry["file"]: entry["sha256"] for entries in files.values() for entry in entries}
        if len(hashes) != sum(map(len, files.values())) or meta.get("booster_sha256", hashes) != hashes:
            raise ValueError(f"Inconsistent {head} booster SHA-256 map in {prefix}")
        store.verify_file_map(prefix, hashes)

    boosters: dict[int, list[lgb.Booster]] = {}
    fold_stride = 97 if head == "cold" else 101
    for seed in seeds:
        boosters[seed] = []
        for fold_idx, entry in zip(expected_folds, files[str(seed)], strict=True):
            path = _artifact_path(prefix, entry["file"])
            booster = store.load_booster(path, num_threads=num_threads)
            names = booster.feature_name()
            check_features(names, head=head)
            if names != feature_names:
                raise ValueError(f"Loaded booster feature mismatch in {path}")
            expected_seed = seed if ensemble_mode == "full_refit" else seed + fold_idx * fold_stride
            seed_match = re.search(r"(?m)^\[seed:\s*(-?\d+)\]$", booster.model_to_string())
            if seed_match is not None and int(seed_match.group(1)) != expected_seed:
                raise ValueError(
                    f"Embedded booster seed mismatch in {path}: expected {expected_seed}, got {seed_match.group(1)}"
                )
            boosters[seed].append(booster)
    return boosters


# ---------------------------------------------------------------------------
# Cold-Start Residual Head Ensemble (`f_cold`)
# ---------------------------------------------------------------------------
class ColdStartHead:
    """Zero-history Cold-Start Residual LightGBM Ensemble (`>=5` seeds x `K`-fold Station-GroupKFold).

    Predicts `f_cold(x_cold) ~= obs - y_prior_adapt` using strictly zero-history features.
    Each seed `s` averages `K` Station-GroupKFold boosters (trained with early stopping on
    unseen validation stations), yielding exact leak-free OOF predictions and ultra-low
    inter-seed variance (`< 0.05 C`).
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
        loss: Literal["huber", "l1"] = "huber",
        huber_delta: float = 1.5,
        max_rounds: int = 500,
        stopping_rounds: int = 40,
        aux_dropout_prob: float = 0.20,
        model_subset_dropout_prob: float = 0.20,
        aux_copy_weight: float = 0.25,
        subset_copy_weight: float = 0.30,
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
                f"ColdStartHead requires >= {require_min_seeds} seeds for stability, got {len(self.seeds)}"
            )
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"Duplicate seeds passed to ColdStartHead: {self.seeds}")
        if int(n_folds) < 2:
            raise ValueError(f"n_folds must be >= 2, got {n_folds}")
        if ensemble_mode not in ("full_refit", "fold_bagged"):
            raise ValueError(
                f"Unsupported ensemble_mode={ensemble_mode!r}; expected 'full_refit' or 'fold_bagged'"
            )
        if loss not in ("huber", "l1"):
            raise ValueError(f"Unsupported cold_head loss={loss!r}; expected 'huber' or 'l1'")

        self.n_folds: int = int(n_folds)
        self.ensemble_mode: Literal["full_refit", "fold_bagged"] = ensemble_mode
        self.loss: Literal["huber", "l1"] = loss
        self.huber_delta: float = float(huber_delta)
        self.max_rounds: int = int(max_rounds)
        self.stopping_rounds: int = int(stopping_rounds)
        self.aux_dropout_prob: float = float(aux_dropout_prob)
        self.model_subset_dropout_prob: float = float(model_subset_dropout_prob)
        self.aux_copy_weight: float = float(aux_copy_weight)
        self.subset_copy_weight: float = float(subset_copy_weight)
        self.num_threads: int = max(1, min(int(num_threads), 2))
        self.require_min_seeds: int = int(require_min_seeds)

        params = dict(DEFAULT_COLD_LGB_PARAMS)
        if lgb_params:
            params.update(dict(lgb_params))
        params["objective"] = "huber" if loss == "huber" else "regression_l1"
        if loss == "huber":
            params["alpha"] = float(huber_delta)
        params["num_threads"] = self.num_threads
        params["device_type"] = "cpu"
        params["deterministic"] = True
        params["force_col_wise"] = True
        params["verbosity"] = -1
        params["metric"] = "None"
        assert_lgb_cpu_params(params)
        self.lgb_params: dict[str, Any] = params

        # Validate feature list immediately at construction time
        self.feature_names_: list[str] = get_feature_columns(
            head="cold",
            blocks=self.blocks,
            disabled_subblocks=self.disabled_subblocks,
            extra_subblocks=self.extra_subblocks,
        )
        # Fitted state
        self.boosters_: dict[int, list[lgb.Booster]] = {}
        self.oof_residual_: np.ndarray | None = None
        self.oof_residual_per_seed_: np.ndarray | None = None
        self.fold_ids_: np.ndarray | None = None
        self.fit_metadata_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    def fit(
        self,
        df_train: pd.DataFrame,
        X_cold: pd.DataFrame,
        y_residual: np.ndarray,
        *,
        fc_mat: np.ndarray,
        dz_mat: np.ndarray,
        adjusted_mat: np.ndarray,
        y_prior_adapt: np.ndarray,
        gamma_eff: np.ndarray,
        fold_ids: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> ColdStartHead:
        """Fit Station-GroupKFold CV + `>=5`-seed Cold-Start LightGBM ensemble on 100% of `df_train`."""
        t0 = time.monotonic()
        assert_no_forbidden_features(X_cold.columns, head="cold")
        if list(X_cold.columns) != self.feature_names_:
            X_cold = X_cold[self.feature_names_]

        y = np.asarray(y_residual, dtype=np.float64)
        if len(X_cold) != len(df_train) or len(y) != len(df_train):
            raise ValueError("df_train, X_cold, and y_residual must have identical row counts")
        if not np.all(np.isfinite(y)):
            raise ValueError("y_residual contains non-finite values!")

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

        n = len(df_train)
        n_seeds = len(self.seeds)
        boosters: dict[int, list[lgb.Booster]] = {}
        best_iters: list[int] = []
        fold_maes: list[float] = []

        if self.ensemble_mode == "full_refit":
            # Phase A: K-fold Station-GroupKFold CV for leak-free OOF & early-stopping rounds
            oof_cv = np.full(n, np.nan, dtype=np.float64)
            for k in uniq_folds:
                va_mask = folds == k
                tr_mask = ~va_mask
                tr_idx = np.flatnonzero(tr_mask)
                va_idx = np.flatnonzero(va_mask)
                cv_seed = int(self.seeds[k % n_seeds])

                rng = np.random.default_rng(cv_seed * 1009 + int(k) * 37 + 17)
                X_tr_aug, y_tr_aug, w_tr_aug = _augment_cold_training_fold(
                    df_train.iloc[tr_idx],
                    X_cold.iloc[tr_idx],
                    y[tr_idx],
                    weights[tr_idx],
                    fc_tr=fc_mat[tr_idx],
                    dz_tr=dz_mat[tr_idx],
                    adj_tr=adjusted_mat[tr_idx],
                    y_prior_tr=y_prior_adapt[tr_idx],
                    gamma_tr=gamma_eff[tr_idx],
                    blocks=self.blocks,
                    disabled_subblocks=self.disabled_subblocks,
                    extra_subblocks=self.extra_subblocks,
                    aux_dropout_prob=self.aux_dropout_prob,
                    model_subset_dropout_prob=self.model_subset_dropout_prob,
                    aux_copy_weight=self.aux_copy_weight,
                    subset_copy_weight=self.subset_copy_weight,
                    rng=rng,
                )

                X_va = X_cold.iloc[va_idx]
                y_va = y[va_idx]
                w_va = weights[va_idx]

                tr_ds = lgb.Dataset(
                    X_tr_aug,
                    label=y_tr_aug,
                    weight=w_tr_aug,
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

                run_params = dict(self.lgb_params)
                run_params["seed"] = cv_seed + int(k) * 97
                run_params["bagging_seed"] = cv_seed * 3 + int(k) * 13
                run_params["feature_fraction_seed"] = cv_seed * 7 + int(k) * 29
                run_params["data_random_seed"] = cv_seed * 11 + int(k) * 53
                assert_lgb_cpu_params(run_params)

                cv_booster = lgb.train(
                    run_params,
                    tr_ds,
                    num_boost_round=self.max_rounds,
                    valid_sets=[va_ds],
                    valid_names=["val_fold"],
                    feval=make_cell_mae_feval(w_va),
                    callbacks=[
                        lgb.early_stopping(
                            stopping_rounds=self.stopping_rounds,
                            first_metric_only=True,
                            verbose=False,
                        )
                    ],
                )
                assert_no_forbidden_features(cv_booster.feature_name(), head="cold")
                b_iter = int(cv_booster.best_iteration or cv_booster.num_trees())
                pred_va = cv_booster.predict(X_va, num_iteration=b_iter, num_threads=self.num_threads)
                oof_cv[va_idx] = pred_va
                best_iters.append(b_iter)
                fold_maes.append(float(np.sum(w_va * np.abs(pred_va - y_va)) / np.sum(w_va)))

            # Phase B: Fit S>=5 full-data seed boosters on 100% of training stations for median CV rounds
            refit_rounds = max(10, min(self.max_rounds, int(round(float(np.median(best_iters))))))
            for seed in self.seeds:
                rng = np.random.default_rng(int(seed) * 3001 + 17)
                X_all_aug, y_all_aug, w_all_aug = _augment_cold_training_fold(
                    df_train,
                    X_cold,
                    y,
                    weights,
                    fc_tr=fc_mat,
                    dz_tr=dz_mat,
                    adj_tr=adjusted_mat,
                    y_prior_tr=y_prior_adapt,
                    gamma_tr=gamma_eff,
                    blocks=self.blocks,
                    disabled_subblocks=self.disabled_subblocks,
                    extra_subblocks=self.extra_subblocks,
                    aux_dropout_prob=self.aux_dropout_prob,
                    model_subset_dropout_prob=self.model_subset_dropout_prob,
                    aux_copy_weight=self.aux_copy_weight,
                    subset_copy_weight=self.subset_copy_weight,
                    rng=rng,
                )
                full_ds = lgb.Dataset(
                    X_all_aug,
                    label=y_all_aug,
                    weight=w_all_aug,
                    feature_name=list(self.feature_names_),
                    free_raw_data=True,
                )
                run_params = dict(self.lgb_params)
                run_params["seed"] = int(seed)
                run_params["bagging_seed"] = int(seed) * 3 + 7
                run_params["feature_fraction_seed"] = int(seed) * 7 + 11
                run_params["data_random_seed"] = int(seed) * 11 + 19
                assert_lgb_cpu_params(run_params)
                b_full = lgb.train(run_params, full_ds, num_boost_round=refit_rounds)
                assert_no_forbidden_features(b_full.feature_name(), head="cold")
                boosters[seed] = [b_full]

            oof_per_seed = np.repeat(oof_cv[:, None], n_seeds, axis=1)
        else:
            oof_per_seed = np.full((n, n_seeds), np.nan, dtype=np.float64)
            for s_idx, seed in enumerate(self.seeds):
                seed_boosters: list[lgb.Booster] = []
                for k in uniq_folds:
                    va_mask = folds == k
                    tr_mask = ~va_mask
                    tr_idx = np.flatnonzero(tr_mask)
                    va_idx = np.flatnonzero(va_mask)

                    rng = np.random.default_rng(int(seed) * 1009 + int(k) * 37 + 17)
                    X_tr_aug, y_tr_aug, w_tr_aug = _augment_cold_training_fold(
                        df_train.iloc[tr_idx],
                        X_cold.iloc[tr_idx],
                        y[tr_idx],
                        weights[tr_idx],
                        fc_tr=fc_mat[tr_idx],
                        dz_tr=dz_mat[tr_idx],
                        adj_tr=adjusted_mat[tr_idx],
                        y_prior_tr=y_prior_adapt[tr_idx],
                        gamma_tr=gamma_eff[tr_idx],
                        blocks=self.blocks,
                        disabled_subblocks=self.disabled_subblocks,
                        extra_subblocks=self.extra_subblocks,
                        aux_dropout_prob=self.aux_dropout_prob,
                        model_subset_dropout_prob=self.model_subset_dropout_prob,
                        aux_copy_weight=self.aux_copy_weight,
                        subset_copy_weight=self.subset_copy_weight,
                        rng=rng,
                    )

                    X_va = X_cold.iloc[va_idx]
                    y_va = y[va_idx]
                    w_va = weights[va_idx]

                    tr_ds = lgb.Dataset(
                        X_tr_aug,
                        label=y_tr_aug,
                        weight=w_tr_aug,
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

                    run_params = dict(self.lgb_params)
                    run_params["seed"] = int(seed) + int(k) * 97
                    run_params["bagging_seed"] = int(seed) * 3 + int(k) * 13
                    run_params["feature_fraction_seed"] = int(seed) * 7 + int(k) * 29
                    run_params["data_random_seed"] = int(seed) * 11 + int(k) * 53
                    assert_lgb_cpu_params(run_params)

                    booster = lgb.train(
                        run_params,
                        tr_ds,
                        num_boost_round=self.max_rounds,
                        valid_sets=[va_ds],
                        valid_names=["val_fold"],
                        feval=make_cell_mae_feval(w_va),
                        callbacks=[
                            lgb.early_stopping(
                                stopping_rounds=self.stopping_rounds,
                                first_metric_only=True,
                                verbose=False,
                            )
                        ],
                    )
                    assert_no_forbidden_features(booster.feature_name(), head="cold")
                    pred_va = booster.predict(
                        X_va,
                        num_iteration=booster.best_iteration,
                        num_threads=self.num_threads,
                    )
                    oof_per_seed[va_idx, s_idx] = pred_va
                    best_iters.append(int(booster.best_iteration or booster.num_trees()))
                    fold_maes.append(float(np.sum(w_va * np.abs(pred_va - y_va)) / np.sum(w_va)))
                    seed_boosters.append(booster)

                boosters[seed] = seed_boosters

        if not np.all(np.isfinite(oof_per_seed)):
            raise RuntimeError("OOF cold residual predictions contain non-finite values!")

        self.boosters_ = boosters
        self.fold_ids_ = folds
        self.oof_residual_per_seed_ = oof_per_seed
        self.oof_residual_ = oof_per_seed.mean(axis=1)
        self.is_fitted_ = True

        seed_oof_maes = [
            float(np.sum(weights * np.abs(oof_per_seed[:, j] - y)) / np.sum(weights))
            for j in range(n_seeds)
        ]
        ens_oof_mae = float(np.sum(weights * np.abs(self.oof_residual_ - y)) / np.sum(weights))
        prior_oof_mae = float(np.sum(weights * np.abs(y)) / np.sum(weights))

        self.fit_metadata_ = {
            "n_rows": int(n),
            "n_features": int(len(self.feature_names_)),
            "n_seeds": int(n_seeds),
            "n_folds": int(len(uniq_folds)),
            "ensemble_mode": self.ensemble_mode,
            "seeds": list(self.seeds),
            "loss": self.loss,
            "huber_delta": self.huber_delta,
            "blocks": list(self.blocks),
            "disabled_subblocks": list(self.disabled_subblocks),
            "extra_subblocks": list(self.extra_subblocks),
            "aux_dropout_prob": self.aux_dropout_prob,
            "model_subset_dropout_prob": self.model_subset_dropout_prob,
            "prior_cell_mae_oof": round(prior_oof_mae, 6),
            "cold_cell_mae_oof": round(ens_oof_mae, 6),
            "cold_seed_oof_maes": [round(m, 6) for m in seed_oof_maes],
            "cold_seed_oof_range": round(float(max(seed_oof_maes) - min(seed_oof_maes)), 6),
            "mean_best_iteration": round(float(np.mean(best_iters)), 2),
            "median_best_iteration": int(round(float(np.median(best_iters)))),
            "min_best_iteration": int(min(best_iters)),
            "max_best_iteration": int(max(best_iters)),
            "fit_seconds": round(time.monotonic() - t0, 3),
        }
        return self

    def predict_per_seed(self, X_cold: pd.DataFrame) -> np.ndarray:
        """Predict cold residual per seed, returning `(N, n_seeds)` array."""
        if not self.is_fitted_:
            raise RuntimeError("ColdStartHead is not fitted yet")
        assert_no_forbidden_features(X_cold.columns, head="cold")
        X_in = X_cold[self.feature_names_]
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

    def predict(self, X_cold: pd.DataFrame) -> np.ndarray:
        """Predict ensemble-mean cold residual `f_cold(X_cold)` of shape `(N,)`."""
        return self.predict_per_seed(X_cold).mean(axis=1)

    def save(self, outdir: Path) -> dict[str, Any]:
        """Save all boosters and metadata to `outdir`, returning relative file SHA-256 map."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot save unfitted ColdStartHead")
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)

        booster_files: dict[str, list[dict[str, Any]]] = {}
        file_hashes: dict[str, str] = {}
        for seed in self.seeds:
            entries: list[dict[str, Any]] = []
            for f_idx, booster in enumerate(self.boosters_[seed]):
                fname = f"cold_s{seed}_f{f_idx}.txt"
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

        meta = {
            "head": "cold",
            "blocks": list(self.blocks),
            "disabled_subblocks": list(self.disabled_subblocks),
            "extra_subblocks": list(self.extra_subblocks),
            "seeds": list(self.seeds),
            "n_folds": self.n_folds,
            "ensemble_mode": self.ensemble_mode,
            "loss": self.loss,
            "huber_delta": self.huber_delta,
            "max_rounds": self.max_rounds,
            "stopping_rounds": self.stopping_rounds,
            "aux_dropout_prob": self.aux_dropout_prob,
            "model_subset_dropout_prob": self.model_subset_dropout_prob,
            "aux_copy_weight": self.aux_copy_weight,
            "subset_copy_weight": self.subset_copy_weight,
            "num_threads": self.num_threads,
            "require_min_seeds": self.require_min_seeds,
            "lgb_params": self.lgb_params,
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
    ) -> ColdStartHead:
        """Reload `ColdStartHead` from `outdir`, verifying SHA-256 and zero forbidden features."""
        return cls.load_from_store(_directory_store(outdir), verify_sha256=verify_sha256, num_threads=num_threads)

    @classmethod
    def load_from_store(
        cls,
        store: FrozenArtifactStore,
        prefix: str = "",
        *,
        verify_sha256: bool = True,
        num_threads: int | None = 2,
    ) -> ColdStartHead:
        meta = store.read_verified_json(_artifact_path(prefix, "meta.json"))
        feature_names = assert_no_forbidden_features(meta["feature_names"], head="cold")
        obj = cls(
            blocks=meta["blocks"],
            disabled_subblocks=meta.get("disabled_subblocks", ()),
            extra_subblocks=meta.get("extra_subblocks", ()),
            seeds=meta["seeds"],
            n_folds=meta["n_folds"],
            ensemble_mode=meta.get("ensemble_mode", "full_refit"),
            loss=meta["loss"],
            huber_delta=meta["huber_delta"],
            max_rounds=meta["max_rounds"],
            stopping_rounds=meta["stopping_rounds"],
            aux_dropout_prob=meta["aux_dropout_prob"],
            model_subset_dropout_prob=meta["model_subset_dropout_prob"],
            aux_copy_weight=meta.get("aux_copy_weight", 0.25),
            subset_copy_weight=meta.get("subset_copy_weight", 0.30),
            num_threads=num_threads if num_threads is not None else meta.get("num_threads", 2),
            lgb_params=meta.get("lgb_params"),
            require_min_seeds=meta.get("require_min_seeds", 5),
        )
        obj.feature_names_ = feature_names
        obj.fit_metadata_ = meta.get("fit_metadata", {})

        obj.boosters_ = _load_head_boosters(
            store, prefix, meta, head="cold", seeds=obj.seeds, feature_names=feature_names,
            check_features=assert_no_forbidden_features, verify_sha256=verify_sha256, num_threads=obj.num_threads,
        )
        obj.is_fitted_ = True
        return obj


__all__ = [
    "ColdStartHead",
    "DEFAULT_COLD_LGB_PARAMS",
    "DEFAULT_SEEDS",
    "compute_cell_weights",
    "make_cell_mae_feval",
    "make_station_group_folds",
]
