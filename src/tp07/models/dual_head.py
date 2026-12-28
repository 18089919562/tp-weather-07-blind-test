"""Unified TP-0.7 Dual-Head Residual Decoupling Model (`TP07DualHeadModel`).

Combines:
1. Terrain x Microclimate x Season Adaptive Lapse-Rate Prior (Upgrade ①, pluggable
   `AdaptiveLapsePrior` from `tp07.models.adaptive_lapse` or static `0.005 C/m` comparator)
2. Zero-history Cold-Start Residual LightGBM Ensemble (`ColdStartHead`, `>= 5` seeds,
   `Station-GroupKFold` early stopping, sparse-model/aux dropout, hard AL-02..AL-05 bans)
3. History-Aware Residual LightGBM Ensemble (`HistoryResidualHead`, `>= 5` seeds,
   daily-deduplicated 21-30d causal EWMA, 30-50% all-season Station-History Dropout,
   mathematically exact fallback `y_hat == y_cold` whenever `n_eff == 0`)

Provides `fit`, `predict`, `predict_per_seed`, `predict_components`, `save`, `load`,
SHA-256 artifact manifest (`manifest.json` + `SHA256SUMS`), and reload determinism
certification (`max_abs_diff == 0.0`) directly for `@tp07-m4-ablate` and `@tp07-m4-gate1`.
"""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp07.common.checksums import sha256_bytes, sha256_file
from tp07.common.constants import (
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    GAMMA_MAX,
    GAMMA_MIN,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    RESEARCH_AWS_30_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
    TRAIN_VALID_MAX_UTC,
)
from tp07.eval.anti_leakage import (
    AntiLeakageError,
    check_al01_holdout_and_aws_isolation,
)
from tp07.models.adaptive_lapse import DEFAULT_MODEL_FILENAME, AdaptiveLapsePrior
from tp07.models.cold_head import (
    DEFAULT_SEEDS,
    ColdStartHead,
    _artifact_path,
    _directory_store,
    compute_cell_weights,
    make_station_group_folds,
)
from tp07.models.features import (
    ALL_ABLATION_BLOCKS,
    BLOCK_A,
    _weighted_row_mean,
    assert_no_forbidden_features,
    build_cold_feature_matrix,
    compute_dual_head_ewma_features,
    extract_model_matrices,
    normalize_blocks,
)
from tp07.models.hist_head import HistoryResidualHead, compute_history_gate

if TYPE_CHECKING:
    from path_clite_v2.artifact_store import FrozenArtifactStore


# ---------------------------------------------------------------------------
# Pluggable Prior Adapter (Static 0.005 C/m Fallback + AdaptiveLapsePrior Bridge)
# ---------------------------------------------------------------------------
class StaticLapsePrior:
    """Constant lapse-rate physical prior (`gamma = 0.005 C/m`) matching TP06 sign contract."""

    def __init__(self, gamma: float = FIXED_LAPSE_GAMMA, dz_clip: float = DZ_CLIP_M) -> None:
        self.gamma: float = float(np.clip(gamma, GAMMA_MIN, GAMMA_MAX))
        self.dz_clip: float = float(dz_clip)
        self.is_fitted_: bool = True

    def fit(self, df_train: pd.DataFrame) -> StaticLapsePrior:
        self.is_fitted_ = True
        return self

    def predict_gamma(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.gamma, dtype=np.float64)

    def apply_prior(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        fc_mat, dz_mat = extract_model_matrices(df)
        gamma_vec = self.predict_gamma(df)
        dz_clipped = np.clip(np.nan_to_num(dz_mat, nan=0.0), -self.dz_clip, self.dz_clip)
        adjusted = fc_mat + gamma_vec[:, None] * dz_clipped
        avail = np.isfinite(fc_mat)
        prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
        y_prior = _weighted_row_mean(adjusted, avail, prior_w)
        return {
            "y_prior_adapt": y_prior,
            "adjusted_mat": adjusted,
            "gamma_eff": gamma_vec,
        }

    def save(self, path: Path) -> Path:
        p = Path(path)
        if p.suffix != ".json":
            p.mkdir(parents=True, exist_ok=True)
            p = p / "static_prior.json"
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"prior_type": "static", "gamma": self.gamma, "dz_clip": self.dz_clip}
        p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path) -> StaticLapsePrior:
        p = Path(path)
        if p.is_dir():
            p = p / "static_prior.json"
        payload = json.loads(p.read_text(encoding="utf-8"))
        return cls(gamma=float(payload["gamma"]), dz_clip=float(payload.get("dz_clip", DZ_CLIP_M)))


def _instantiate_adaptive_prior(
    prior_kwargs: Mapping[str, Any] | None = None,
    *,
    use_weather_aux: bool = True,
) -> Any:
    """Dynamically instantiate `AdaptiveLapsePrior` from `tp07.models.adaptive_lapse`."""
    try:
        mod = importlib.import_module("tp07.models.adaptive_lapse")
    except ImportError as exc:
        raise ImportError(
            "prior_mode='adaptive' requires tp07.models.adaptive_lapse.AdaptiveLapsePrior. "
            "Pass prior_mode='static' or a custom prior_model if running before adaptive_lapse lands."
        ) from exc
    cls = getattr(mod, "AdaptiveLapsePrior", None)
    if cls is None:
        raise AttributeError("tp07.models.adaptive_lapse does not export AdaptiveLapsePrior")
    kw = dict(prior_kwargs) if prior_kwargs else {}
    if "config" not in kw and "use_weather_aux" not in kw:
        kw["use_weather_aux"] = bool(use_weather_aux)
    return cls(**kw)


def _evaluate_prior_on_wide(
    prior: Any,
    df: pd.DataFrame,
    fc_mat: np.ndarray,
    dz_mat: np.ndarray,
    *,
    use_weather_aux: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(y_prior_adapt, adjusted_mat, gamma_eff)` via any compatible prior object.

    Enforces canonical sign convention:
        `adjusted_m = fc_m + gamma * clip(dz_m, -DZ_CLIP_M, DZ_CLIP_M)`
        `gamma in [GAMMA_MIN, GAMMA_MAX]`
    Supports:
    - `StaticLapsePrior`
    - `AdaptiveLapsePrior` via fast NumPy `apply_prior_arrays()` or `apply_prior()`
    """
    n, m = fc_mat.shape
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    avail = np.isfinite(fc_mat)

    if isinstance(prior, StaticLapsePrior):
        res = prior.apply_prior(df)
        return res["y_prior_adapt"], res["adjusted_mat"], res["gamma_eff"]

    if hasattr(prior, "apply_prior_arrays") and callable(prior.apply_prior_arrays):
        y_p, adj_m, gamma_m = prior.apply_prior_arrays(
            df,
            fc_mat,
            dz_mat,
            prior_weights=prior_w,
            use_weather_aux=bool(use_weather_aux),
        )
        gamma_m = np.clip(np.asarray(gamma_m, dtype=np.float64), GAMMA_MIN, GAMMA_MAX)
        g_eff = _weighted_row_mean(gamma_m, avail, prior_w)
        g_eff = np.where(np.isfinite(g_eff), g_eff, FIXED_LAPSE_GAMMA)
        return (
            np.asarray(y_p, dtype=np.float64),
            np.asarray(adj_m, dtype=np.float64),
            g_eff,
        )

    # Generic fallback for custom duck-typed priors
    gamma_mat: np.ndarray | None = None
    gamma_eff: np.ndarray | None = None
    adjusted_mat: np.ndarray | None = None
    y_prior_adapt: np.ndarray | None = None

    if hasattr(prior, "apply_prior") and callable(prior.apply_prior):
        applied = prior.apply_prior(df)
        if isinstance(applied, Mapping):
            if "adjusted_mat" in applied:
                adjusted_mat = np.asarray(applied["adjusted_mat"], dtype=np.float64)
            if "y_prior_adapt" in applied:
                y_prior_adapt = np.asarray(applied["y_prior_adapt"], dtype=np.float64)
            elif "y_prior" in applied:
                y_prior_adapt = np.asarray(applied["y_prior"], dtype=np.float64)
            if "gamma_eff" in applied:
                gamma_eff = np.asarray(applied["gamma_eff"], dtype=np.float64)
            elif "gamma" in applied:
                g = np.asarray(applied["gamma"], dtype=np.float64)
                if g.ndim == 2 and g.shape == (n, m):
                    gamma_mat = g
                elif g.ndim == 1 and g.shape == (n,):
                    gamma_eff = g
        elif isinstance(applied, pd.DataFrame):
            adj_cols = [f"adj_{code}" for code in TP06_MODEL_ORDER]
            if all(c in applied.columns for c in adj_cols):
                adjusted_mat = applied[adj_cols].to_numpy(dtype=np.float64)
            for ycol in ("y_prior_adapt", "prior_adapt", "y_prior", "adapt_lapse"):
                if ycol in applied.columns:
                    y_prior_adapt = pd.to_numeric(applied[ycol], errors="coerce").to_numpy(dtype=np.float64)
                    break
            for gcol in ("gamma_eff", "gamma", "y_prior_gamma", "gamma_wmean"):
                if gcol in applied.columns:
                    gamma_eff = pd.to_numeric(applied[gcol], errors="coerce").to_numpy(dtype=np.float64)
                    break
        elif isinstance(applied, (np.ndarray, pd.Series)):
            arr = np.asarray(applied, dtype=np.float64)
            if arr.ndim == 1 and len(arr) == n:
                y_prior_adapt = arr
            elif arr.ndim == 2 and arr.shape == (n, m):
                adjusted_mat = arr

    if gamma_mat is None and gamma_eff is None and hasattr(prior, "predict_gamma"):
        g_raw = np.asarray(prior.predict_gamma(df), dtype=np.float64)
        if g_raw.ndim == 2 and g_raw.shape == (n, m):
            gamma_mat = np.clip(g_raw, GAMMA_MIN, GAMMA_MAX)
        elif g_raw.ndim == 1 and len(g_raw) == n:
            gamma_eff = np.clip(g_raw, GAMMA_MIN, GAMMA_MAX)
        elif g_raw.ndim == 0:
            gamma_eff = np.full(n, float(np.clip(g_raw, GAMMA_MIN, GAMMA_MAX)), dtype=np.float64)

    dz_clipped = np.clip(np.nan_to_num(dz_mat, nan=0.0), -DZ_CLIP_M, DZ_CLIP_M)

    if gamma_mat is not None:
        gamma_mat = np.clip(gamma_mat, GAMMA_MIN, GAMMA_MAX)
        if adjusted_mat is None:
            adjusted_mat = fc_mat + gamma_mat * dz_clipped
        if gamma_eff is None:
            gamma_eff = _weighted_row_mean(gamma_mat, avail, prior_w)
            gamma_eff = np.where(np.isfinite(gamma_eff), gamma_eff, FIXED_LAPSE_GAMMA)
    elif gamma_eff is not None:
        gamma_eff = np.clip(np.where(np.isfinite(gamma_eff), gamma_eff, FIXED_LAPSE_GAMMA), GAMMA_MIN, GAMMA_MAX)
        if adjusted_mat is None:
            adjusted_mat = fc_mat + gamma_eff[:, None] * dz_clipped
    else:
        # Derive effective gamma fallback if apply_prior returned only y_prior_adapt
        gamma_eff = np.full(n, FIXED_LAPSE_GAMMA, dtype=np.float64)
        if adjusted_mat is None:
            adjusted_mat = fc_mat + gamma_eff[:, None] * dz_clipped

    if y_prior_adapt is None:
        y_prior_adapt = _weighted_row_mean(adjusted_mat, avail, prior_w)

    return y_prior_adapt, adjusted_mat, gamma_eff


def _save_prior_artifact(prior: Any, prior_dir: Path, prior_mode: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Save prior artifact into `prior_dir` and return `(prior_meta, rel_file_hashes)`."""
    prior_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(prior, StaticLapsePrior):
        p = prior.save(prior_dir / "static_prior.json")
        rel = p.name
        return (
            {
                "prior_mode": "static",
                "class_module": prior.__class__.__module__,
                "class_name": prior.__class__.__name__,
                "artifact_relpath": rel,
            },
            {rel: sha256_file(p)},
        )

    # Save AdaptiveLapsePrior (supports directory or json file target)
    target = prior_dir / "adaptive_lapse.json"
    try:
        saved = prior.save(target)
    except (IsADirectoryError, ValueError, TypeError):
        saved = prior.save(prior_dir)

    saved_files = sorted(p for p in prior_dir.rglob("*") if p.is_file())
    if not saved_files:
        raise RuntimeError(f"Prior.save() wrote zero files into {prior_dir}")

    rel_hashes = {p.relative_to(prior_dir).as_posix(): sha256_file(p) for p in saved_files}
    if isinstance(saved, (str, Path)) and Path(saved).is_file():
        art_rel = Path(saved).relative_to(prior_dir).as_posix()
    elif target.is_file():
        art_rel = target.name
    elif len(saved_files) == 1:
        art_rel = saved_files[0].relative_to(prior_dir).as_posix()
    else:
        art_rel = "."

    return (
        {
            "prior_mode": prior_mode,
            "class_module": prior.__class__.__module__,
            "class_name": prior.__class__.__name__,
            "artifact_relpath": art_rel,
        },
        rel_hashes,
    )


def _load_prior_artifact(
    store: FrozenArtifactStore, prefix: str, prior_meta: Mapping[str, Any]
) -> StaticLapsePrior | AdaptiveLapsePrior:
    """Restore a TP07 prior without importing classes named by the manifest."""
    art_rel = str(prior_meta.get("artifact_relpath", "."))
    static = prior_meta.get("prior_mode") == "static" or prior_meta.get("class_name") == "StaticLapsePrior"
    if art_rel == ".":
        art_rel = "static_prior.json" if static else DEFAULT_MODEL_FILENAME
    path = _artifact_path(prefix, art_rel)
    payload = store.read_verified_json(path)
    if static:
        return StaticLapsePrior(gamma=float(payload["gamma"]), dz_clip=float(payload.get("dz_clip", DZ_CLIP_M)))
    prior = AdaptiveLapsePrior.from_dict(payload)
    prior.artifact_sha256_ = store.read_verified_sha256(path)
    return prior


def _load_model_manifest(
    store: FrozenArtifactStore, prefix: str, *, verify_sha256: bool
) -> dict[str, Any]:
    """Verify the saved model and optional SHA256SUMS in logical filename space."""
    manifest = store.read_verified_json(_artifact_path(prefix, "manifest.json"))
    if verify_sha256:
        if store.exists(_artifact_path(prefix, "SHA256SUMS")):
            # Round 1's frozen_manifest.json was added after the model was saved.
            store.verify_sha256sums_dir(prefix, strict_no_extra_files=False)
        if store.compute_manifest_file_sha256(prefix) != manifest["bundle_sha256"]:
            raise ValueError(f"Bundle SHA-256 digest verification failed for {prefix!r}")
    return manifest


def _check_head_manifest(
    manifest: Mapping[str, Any], head: str, seeds: tuple[int, ...], feature_names: list[str]
) -> None:
    if list(seeds) != manifest["config"]["seeds"]:
        raise ValueError(f"{head} seed order differs from manifest")
    if feature_names != manifest[f"{head}_features"]:
        raise ValueError(f"{head} feature order differs from manifest")


# ---------------------------------------------------------------------------
# Strict Holdout / AWS Isolation Pre-Check
# ---------------------------------------------------------------------------
def _assert_zero_holdout_or_aws(df: pd.DataFrame, *, label: str = "df_train") -> None:
    """Unconditionally block any Holdout-9 or Research AWS row from entering training."""
    if df.empty:
        raise ValueError(f"{label} is empty")
    scol = "station_id" if "station_id" in df.columns else "station"
    s = df[scol].astype(str)
    h9 = s[s.isin(HOLDOUT_9_IDS)].unique().tolist()
    if h9:
        raise AntiLeakageError(f"{label} contains forbidden HOLDOUT_9_IDS: {h9}")
    wmo5 = s.str.extract(r"(\d{5})")[0]
    h9_wmo = sorted(set(wmo5.dropna()) & set(HOLDOUT_9_WMOS))
    if h9_wmo:
        raise AntiLeakageError(f"{label} contains forbidden HOLDOUT_9_WMOS: {h9_wmo}")
    aws = s[s.isin(RESEARCH_AWS_30_IDS) | s.str.startswith("RES_")].unique().tolist()
    if aws:
        raise AntiLeakageError(f"{label} contains forbidden Research AWS stations: {aws[:5]}")
    if "split" in df.columns:
        bad = df["split"].astype(str).isin(["holdout_test", "research_aws"])
        if bool(bad.any()):
            raise AntiLeakageError(
                f"{label} contains forbidden split values: {df.loc[bad, 'split'].unique().tolist()}"
            )


# ---------------------------------------------------------------------------
# Unified Dual-Head Residual Model (`TP07DualHeadModel`)
# ---------------------------------------------------------------------------
class TP07DualHeadModel:
    """Unified TP-Weather 0.7 Dual-Head Residual Decoupling Model.

    Prediction formula:
        y_prior_adapt = Prior(df)
        y_cold        = y_prior_adapt + f_cold(X_cold)
        y_hat         = y_cold + gate(n_eff) * delta_hist(X_hist)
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
        prior_mode: Literal["adaptive", "static"] = "adaptive",
        prior_use_weather_aux: Literal["auto", "always", "never"] = "auto",
        prior_model: Any | None = None,
        prior_kwargs: Mapping[str, Any] | None = None,
        ewma_half_life_days: float = 21.0,
        ewma_fast_half_life_days: float = 10.0,
        ewma_lag_days: int = 14,
        ewma_max_window_days: int | None = None,
        gate_k: float = 2.0,
        history_dropout_rate: float = 0.40,
        full_drop_weight_scale: float = 0.25,
        cold_loss: Literal["huber", "l1"] = "huber",
        hist_loss: Literal["gated_huber", "huber", "l1"] = "gated_huber",
        huber_delta: float = 1.5,
        cold_aux_dropout_prob: float = 0.20,
        cold_model_subset_dropout_prob: float = 0.20,
        cold_max_rounds: int = 650,
        hist_max_rounds: int = 500,
        stopping_rounds: int = 40,
        cold_params: Mapping[str, Any] | None = None,
        hist_params: Mapping[str, Any] | None = None,
        num_threads: int = 2,
        enforce_train_cutoff: bool = True,
        require_min_seeds: int = 5,
    ) -> None:
        self.blocks: tuple[str, ...] = normalize_blocks(blocks)
        self.disabled_subblocks: tuple[str, ...] = tuple(dict.fromkeys(str(s) for s in (disabled_subblocks or ())))
        self.extra_subblocks: tuple[str, ...] = tuple(dict.fromkeys(str(s) for s in (extra_subblocks or ())))
        self.seeds: tuple[int, ...] = tuple(int(s) for s in seeds)
        self.n_folds: int = int(n_folds)
        self.ensemble_mode: Literal["full_refit", "fold_bagged"] = ensemble_mode
        if prior_mode not in ("adaptive", "static"):
            raise ValueError(f"prior_mode must be 'adaptive' or 'static', got {prior_mode!r}")
        if prior_use_weather_aux not in ("auto", "always", "never"):
            raise ValueError(
                f"prior_use_weather_aux must be 'auto', 'always', or 'never', got {prior_use_weather_aux!r}"
            )
        self.prior_mode: Literal["adaptive", "static"] = prior_mode
        self.prior_use_weather_aux: Literal["auto", "always", "never"] = prior_use_weather_aux
        self._custom_prior_model: Any | None = prior_model
        self.prior_kwargs: dict[str, Any] = dict(prior_kwargs) if prior_kwargs else {}

        self.ewma_half_life_days: float = float(ewma_half_life_days)
        self.ewma_fast_half_life_days: float = float(ewma_fast_half_life_days)
        self.ewma_lag_days: int = int(ewma_lag_days)
        self.ewma_max_window_days: int | None = (
            int(ewma_max_window_days) if ewma_max_window_days is not None else None
        )
        self.gate_k: float = float(gate_k)
        self.history_dropout_rate: float = float(history_dropout_rate)
        self.full_drop_weight_scale: float = float(full_drop_weight_scale)
        self.cold_loss: Literal["huber", "l1"] = cold_loss
        self.hist_loss: Literal["gated_huber", "huber", "l1"] = hist_loss
        self.huber_delta: float = float(huber_delta)
        self.cold_aux_dropout_prob: float = float(cold_aux_dropout_prob)
        self.cold_model_subset_dropout_prob: float = float(cold_model_subset_dropout_prob)
        self.cold_max_rounds: int = int(cold_max_rounds)
        self.hist_max_rounds: int = int(hist_max_rounds)
        self.stopping_rounds: int = int(stopping_rounds)
        self.cold_params: dict[str, Any] = dict(cold_params) if cold_params else {}
        self.hist_params: dict[str, Any] = dict(hist_params) if hist_params else {}
        self.num_threads: int = max(1, min(int(num_threads), 2))
        self.enforce_train_cutoff: bool = bool(enforce_train_cutoff)
        self.require_min_seeds: int = int(require_min_seeds)

        # Construct heads immediately so invalid seeds/features fail fast
        self.cold_head_: ColdStartHead = ColdStartHead(
            blocks=self.blocks,
            disabled_subblocks=self.disabled_subblocks,
            extra_subblocks=self.extra_subblocks,
            seeds=self.seeds,
            n_folds=self.n_folds,
            ensemble_mode=self.ensemble_mode,
            loss=self.cold_loss,
            huber_delta=self.huber_delta,
            max_rounds=self.cold_max_rounds,
            stopping_rounds=self.stopping_rounds,
            aux_dropout_prob=self.cold_aux_dropout_prob,
            model_subset_dropout_prob=self.cold_model_subset_dropout_prob,
            num_threads=self.num_threads,
            lgb_params=self.cold_params,
            require_min_seeds=self.require_min_seeds,
        )
        self.hist_head_: HistoryResidualHead = HistoryResidualHead(
            blocks=self.blocks,
            disabled_subblocks=self.disabled_subblocks,
            extra_subblocks=self.extra_subblocks,
            seeds=self.seeds,
            n_folds=self.n_folds,
            ensemble_mode=self.ensemble_mode,
            loss=self.hist_loss,
            huber_delta=self.huber_delta,
            gate_k=self.gate_k,
            history_dropout_rate=self.history_dropout_rate,
            full_drop_weight_scale=self.full_drop_weight_scale,
            max_rounds=self.hist_max_rounds,
            stopping_rounds=self.stopping_rounds,
            num_threads=self.num_threads,
            lgb_params=self.hist_params,
            require_min_seeds=self.require_min_seeds,
        )
        self.prior_model_: Any | None = None
        self.oof_predictions_: pd.DataFrame | None = None
        self.fit_summary_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    @property
    def cold_features(self) -> list[str]:
        return list(self.cold_head_.feature_names_)

    @property
    def hist_features(self) -> list[str]:
        return list(self.hist_head_.feature_names_)

    def _resolve_prior_weather_aux(self) -> bool:
        if self.prior_use_weather_aux == "always":
            return True
        if self.prior_use_weather_aux == "never":
            return False
        return BLOCK_A in self.blocks

    def _build_fresh_prior(self) -> Any:
        if self._custom_prior_model is not None:
            return self._custom_prior_model
        if self.prior_mode == "static":
            return StaticLapsePrior()
        return _instantiate_adaptive_prior(
            self.prior_kwargs,
            use_weather_aux=self._resolve_prior_weather_aux(),
        )

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        fit_mask: np.ndarray | pd.Series | None = None,
        excluded_stations: Iterable[str] | None = None,
        locked_mask: np.ndarray | pd.Series | None = None,
    ) -> TP07DualHeadModel:
        """Fit Prior + Cold-Start Head + History Head strictly on non-holdout training rows.

        If `fit_mask` is supplied, rows outside `fit_mask` are immediately discarded before
        any observation values are read, guaranteeing zero holdout/AWS or future contamination.
        """
        t0 = time.monotonic()
        if fit_mask is not None:
            m = np.asarray(fit_mask, dtype=bool)
            if m.shape != (len(df_train),):
                raise ValueError(f"fit_mask shape {m.shape} != ({len(df_train)},)")
            df_fit = df_train.loc[m].copy()
            lk = np.asarray(locked_mask, dtype=bool)[m] if locked_mask is not None else None
        else:
            df_fit = df_train.copy()
            lk = np.asarray(locked_mask, dtype=bool) if locked_mask is not None else None

        # Strict AL-01 isolation enforcement
        _assert_zero_holdout_or_aws(df_fit, label="df_fit")
        if self.enforce_train_cutoff:
            al01 = check_al01_holdout_and_aws_isolation(
                df_fit,
                max_train_valid_utc=TRAIN_VALID_MAX_UTC,
            )
            al01.raise_if_failed()

        obs_col = "observation_value" if "observation_value" in df_fit.columns else "obs"
        obs = pd.to_numeric(df_fit[obs_col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(obs)):
            raise ValueError(f"Non-finite values in training target column {obs_col!r}")

        # 1. Fit physical lapse-rate prior strictly on df_fit
        use_wx = self._resolve_prior_weather_aux()
        prior = self._build_fresh_prior()
        if hasattr(prior, "fit") and callable(prior.fit):
            prior.fit(df_fit)
        self.prior_model_ = prior

        fc_mat, dz_mat = extract_model_matrices(df_fit)
        y_prior_adapt, adjusted_mat, gamma_eff = _evaluate_prior_on_wide(
            prior, df_fit, fc_mat, dz_mat, use_weather_aux=use_wx
        )
        if not np.all(np.isfinite(y_prior_adapt)):
            n_bad = int((~np.isfinite(y_prior_adapt)).sum())
            raise ValueError(f"y_prior_adapt has {n_bad} non-finite values on df_fit")

        # 2. Build zero-history Cold-Start feature matrix & fit ColdStartHead on 100% of df_fit
        X_cold = build_cold_feature_matrix(
            df_fit,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            gamma_eff=gamma_eff,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
            blocks=self.blocks,
            disabled_subblocks=self.disabled_subblocks,
            extra_subblocks=self.extra_subblocks,
        )
        fold_ids = make_station_group_folds(df_fit, n_folds=self.n_folds)
        cell_weights = compute_cell_weights(df_fit)

        y_res_cold = obs - y_prior_adapt
        self.cold_head_.fit(
            df_fit,
            X_cold,
            y_res_cold,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            gamma_eff=gamma_eff,
            fold_ids=fold_ids,
            sample_weights=cell_weights,
        )
        assert self.cold_head_.oof_residual_ is not None
        assert self.cold_head_.oof_residual_per_seed_ is not None

        y_cold_oof = y_prior_adapt + self.cold_head_.oof_residual_
        y_cold_oof_per_seed = y_prior_adapt[:, None] + self.cold_head_.oof_residual_per_seed_

        # 3. Compute daily-deduplicated causal 21-30d EWMA history ON TOP OF OOF y_cold
        hist_only_df, n_eff_gate, gate = compute_dual_head_ewma_features(
            df_fit,
            fc_mat=fc_mat,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            y_cold=y_cold_oof,
            half_life_days=self.ewma_half_life_days,
            fast_half_life_days=self.ewma_fast_half_life_days,
            lag_days=self.ewma_lag_days,
            max_window_days=self.ewma_max_window_days,
            gate_k=self.gate_k,
            excluded_stations=excluded_stations,
            locked_mask=lk,
            auto_lock_holdout_and_aws=True,
        )
        X_hist = pd.concat([X_cold, hist_only_df], axis=1)
        assert_no_forbidden_features(X_hist.columns, head="hist")

        # 4. Fit HistoryResidualHead with same Station-GroupKFold split & all-season history dropout
        y_res_hist = obs - y_cold_oof
        self.hist_head_.fit(
            df_fit,
            X_hist,
            y_res_hist,
            n_eff_gate,
            fold_ids=fold_ids,
            sample_weights=cell_weights,
        )
        assert self.hist_head_.oof_delta_ is not None
        assert self.hist_head_.oof_delta_per_seed_ is not None

        has_hist = np.isfinite(n_eff_gate) & (n_eff_gate > 0.0)
        y_hat_oof_per_seed = np.where(
            has_hist[:, None],
            y_cold_oof_per_seed + gate[:, None] * self.hist_head_.oof_delta_per_seed_,
            y_cold_oof_per_seed,
        )
        y_hat_oof = np.where(has_hist, y_hat_oof_per_seed.mean(axis=1), y_cold_oof)

        oof_cols: dict[str, Any] = {
            "fold_id": fold_ids,
            "y_prior_adapt": y_prior_adapt,
            "y_prior_gamma": gamma_eff,
            "y_cold_oof": y_cold_oof,
            "delta_hist_oof": self.hist_head_.oof_delta_,
            "n_eff": n_eff_gate,
            "gate": gate,
            "y_hat_oof": y_hat_oof,
        }
        for s_idx, seed in enumerate(self.seeds):
            oof_cols[f"cold_oof_seed_{seed}"] = y_cold_oof_per_seed[:, s_idx]
            oof_cols[f"oof_seed_{seed}"] = y_hat_oof_per_seed[:, s_idx]
        self.oof_predictions_ = pd.DataFrame(oof_cols, index=df_fit.index)

        self.is_fitted_ = True
        self.fit_summary_ = {
            "n_train_rows": int(len(df_fit)),
            "n_train_stations": int(
                df_fit["station_id" if "station_id" in df_fit.columns else "station"].astype(str).nunique()
            ),
            "blocks": list(self.blocks),
            "disabled_subblocks": list(self.disabled_subblocks),
            "extra_subblocks": list(self.extra_subblocks),
            "seeds": list(self.seeds),
            "n_folds": self.n_folds,
            "prior_mode": self.prior_mode,
            "ewma_half_life_days": self.ewma_half_life_days,
            "ewma_fast_half_life_days": self.ewma_fast_half_life_days,
            "ewma_lag_days": self.ewma_lag_days,
            "ewma_max_window_days": self.ewma_max_window_days,
            "gate_k": self.gate_k,
            "history_dropout_rate": self.history_dropout_rate,
            "cold_head": self.cold_head_.fit_metadata_,
            "hist_head": self.hist_head_.fit_metadata_,
            "total_fit_seconds": round(time.monotonic() - t0, 3),
        }
        return self

    def predict_components(
        self,
        df: pd.DataFrame,
        *,
        history_df: pd.DataFrame | None = None,
        excluded_stations: Iterable[str] | None = None,
        locked_mask: np.ndarray | pd.Series | None = None,
        force_cold_start: bool = False,
    ) -> pd.DataFrame:
        """Predict full decomposition (`y_prior_adapt`, `y_cold`, `delta_hist`, `n_eff`, `gate`, `y_hat`, per-seed).

        Guarantees mathematically exact bit-for-bit identity `y_hat == y_cold` (and
        `seed_{s} == cold_seed_{s}`) whenever `n_eff == 0` (including holdout-9, Research AWS,
        excluded stations, or `force_cold_start=True`).
        """
        if not self.is_fitted_ or self.prior_model_ is None:
            raise RuntimeError("TP07DualHeadModel is not fitted yet")

        n_q = len(df)
        if n_q == 0:
            base_cols = [
                "y_prior_adapt",
                "y_prior_gamma",
                "y_cold",
                "delta_hist",
                "n_eff",
                "gate",
                "y_hat",
                *[f"cold_seed_{s}" for s in self.seeds],
                *[f"seed_{s}" for s in self.seeds],
            ]
            return pd.DataFrame(columns=base_cols, index=df.index)

        # If caller provides separate history_df, combine strictly for causal EWMA computation
        if history_df is not None and len(history_df) > 0 and not force_cold_start:
            q_copy = df.copy()
            q_copy["_tp07_is_query"] = True
            q_copy["_tp07_qpos"] = np.arange(n_q, dtype=np.int64)
            h_copy = history_df.copy()
            h_copy["_tp07_is_query"] = False
            h_copy["_tp07_qpos"] = -1

            comb = pd.concat([h_copy, q_copy], axis=0, ignore_index=True)
            comb_lk: np.ndarray | None = None
            if locked_mask is not None:
                q_lk = np.asarray(locked_mask, dtype=bool)
                if q_lk.shape != (n_q,):
                    raise ValueError(f"locked_mask shape {q_lk.shape} != ({n_q},)")
                comb_lk = np.concatenate([np.zeros(len(h_copy), dtype=bool), q_lk], axis=0)

            res_comb = self.predict_components(
                comb,
                history_df=None,
                excluded_stations=excluded_stations,
                locked_mask=comb_lk,
                force_cold_start=False,
            )
            q_rows = comb["_tp07_is_query"].to_numpy(dtype=bool)
            out = res_comb.loc[q_rows].copy()
            out.index = df.index
            return out

        fc_mat, dz_mat = extract_model_matrices(df)
        y_prior_adapt, adjusted_mat, gamma_eff = _evaluate_prior_on_wide(
            self.prior_model_,
            df,
            fc_mat,
            dz_mat,
            use_weather_aux=self._resolve_prior_weather_aux(),
        )
        X_cold = build_cold_feature_matrix(
            df,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            gamma_eff=gamma_eff,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
            blocks=self.blocks,
            disabled_subblocks=self.disabled_subblocks,
            extra_subblocks=self.extra_subblocks,
        )

        cold_res_per_seed = self.cold_head_.predict_per_seed(X_cold)
        valid_prior = np.isfinite(y_prior_adapt)
        cold_seed_mat = np.where(
            valid_prior[:, None],
            y_prior_adapt[:, None] + cold_res_per_seed,
            np.nan,
        )
        y_cold = np.where(valid_prior, cold_seed_mat.mean(axis=1), np.nan)

        if force_cold_start:
            n_eff_gate = np.zeros(n_q, dtype=np.float64)
            gate = np.zeros(n_q, dtype=np.float64)
            delta_per_seed = np.zeros((n_q, len(self.seeds)), dtype=np.float64)
            delta_mean = np.zeros(n_q, dtype=np.float64)
            seed_mat = cold_seed_mat.copy()
            y_hat = y_cold.copy()
        else:
            hist_only_df, n_eff_gate, gate = compute_dual_head_ewma_features(
                df,
                fc_mat=fc_mat,
                adjusted_mat=adjusted_mat,
                y_prior_adapt=y_prior_adapt,
                y_cold=y_cold,
                half_life_days=self.ewma_half_life_days,
                fast_half_life_days=self.ewma_fast_half_life_days,
                lag_days=self.ewma_lag_days,
                max_window_days=self.ewma_max_window_days,
                gate_k=self.gate_k,
                excluded_stations=excluded_stations,
                locked_mask=locked_mask,
                auto_lock_holdout_and_aws=True,
            )
            has_hist = np.isfinite(n_eff_gate) & (n_eff_gate > 0.0) & valid_prior
            if np.any(has_hist):
                X_hist = pd.concat([X_cold, hist_only_df], axis=1)
                delta_per_seed = np.zeros((n_q, len(self.seeds)), dtype=np.float64)
                delta_per_seed[has_hist] = self.hist_head_.predict_delta_per_seed(X_hist.loc[has_hist])
                delta_mean = delta_per_seed.mean(axis=1)
                seed_mat = np.where(
                    has_hist[:, None],
                    cold_seed_mat + gate[:, None] * delta_per_seed,
                    cold_seed_mat,
                )
                y_hat = np.where(has_hist, seed_mat.mean(axis=1), y_cold)
            else:
                delta_mean = np.zeros(n_q, dtype=np.float64)
                seed_mat = cold_seed_mat.copy()
                y_hat = y_cold.copy()

        out_cols: dict[str, np.ndarray] = {
            "y_prior_adapt": y_prior_adapt,
            "y_prior_gamma": gamma_eff,
            "y_cold": y_cold,
            "delta_hist": delta_mean,
            "n_eff": n_eff_gate,
            "gate": gate,
            "y_hat": y_hat,
        }
        for s_idx, seed in enumerate(self.seeds):
            out_cols[f"cold_seed_{seed}"] = cold_seed_mat[:, s_idx]
            out_cols[f"seed_{seed}"] = seed_mat[:, s_idx]

        return pd.DataFrame(out_cols, index=df.index)

    def predict(
        self,
        df: pd.DataFrame,
        *,
        history_df: pd.DataFrame | None = None,
        excluded_stations: Iterable[str] | None = None,
        locked_mask: np.ndarray | pd.Series | None = None,
        force_cold_start: bool = False,
        return_components: bool = False,
    ) -> np.ndarray | pd.DataFrame:
        """Predict final temperatures `y_hat` (`np.ndarray`) or full components DataFrame."""
        comp = self.predict_components(
            df,
            history_df=history_df,
            excluded_stations=excluded_stations,
            locked_mask=locked_mask,
            force_cold_start=force_cold_start,
        )
        if return_components:
            return comp
        return comp["y_hat"].to_numpy(dtype=np.float64)

    def predict_per_seed(
        self,
        df: pd.DataFrame,
        *,
        history_df: pd.DataFrame | None = None,
        excluded_stations: Iterable[str] | None = None,
        locked_mask: np.ndarray | pd.Series | None = None,
        force_cold_start: bool = False,
    ) -> pd.DataFrame:
        """Predict per-seed final temperatures as DataFrame with columns `seed_{s}`."""
        comp = self.predict_components(
            df,
            history_df=history_df,
            excluded_stations=excluded_stations,
            locked_mask=locked_mask,
            force_cold_start=force_cold_start,
        )
        seed_cols = [f"seed_{s}" for s in self.seeds]
        return comp[seed_cols].copy()

    def save(self, outdir: Path | str) -> dict[str, Any]:
        """Save complete dual-head model bundle + `manifest.json` + `SHA256SUMS`."""
        if not self.is_fitted_ or self.prior_model_ is None:
            raise RuntimeError("Cannot save unfitted TP07DualHeadModel")
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)

        prior_meta, prior_hashes = _save_prior_artifact(
            self.prior_model_, out / "prior", self.prior_mode
        )
        cold_hashes = self.cold_head_.save(out / "cold_head")
        hist_hashes = self.hist_head_.save(out / "hist_head")

        file_sha256: dict[str, str] = {}
        for rel, h in sorted(prior_hashes.items()):
            file_sha256[f"prior/{rel}"] = h
        for rel, h in sorted(cold_hashes.items()):
            file_sha256[f"cold_head/{rel}"] = h
        for rel, h in sorted(hist_hashes.items()):
            file_sha256[f"hist_head/{rel}"] = h

        # Compute canonical deterministic bundle digest over all constituent file hashes
        digest_lines = "\n".join(f"{h}  {rel}" for rel, h in sorted(file_sha256.items())) + "\n"
        bundle_sha256 = sha256_bytes(digest_lines.encode("utf-8"))

        manifest: dict[str, Any] = {
            "schema_version": "tp07_dual_head_v1",
            "model_class": "TP07DualHeadModel",
            "bundle_sha256": bundle_sha256,
            "lightgbm_version": lgb.__version__,
            "config": {
                "blocks": list(self.blocks),
                "disabled_subblocks": list(self.disabled_subblocks),
                "extra_subblocks": list(self.extra_subblocks),
                "seeds": list(self.seeds),
                "n_folds": self.n_folds,
                "ensemble_mode": self.ensemble_mode,
                "prior_mode": self.prior_mode,
                "prior_use_weather_aux": self.prior_use_weather_aux,
                "prior_kwargs": self.prior_kwargs,
                "ewma_half_life_days": self.ewma_half_life_days,
                "ewma_fast_half_life_days": self.ewma_fast_half_life_days,
                "ewma_lag_days": self.ewma_lag_days,
                "ewma_max_window_days": self.ewma_max_window_days,
                "gate_k": self.gate_k,
                "history_dropout_rate": self.history_dropout_rate,
                "full_drop_weight_scale": self.full_drop_weight_scale,
                "cold_loss": self.cold_loss,
                "hist_loss": self.hist_loss,
                "huber_delta": self.huber_delta,
                "cold_aux_dropout_prob": self.cold_aux_dropout_prob,
                "cold_model_subset_dropout_prob": self.cold_model_subset_dropout_prob,
                "cold_max_rounds": self.cold_max_rounds,
                "hist_max_rounds": self.hist_max_rounds,
                "stopping_rounds": self.stopping_rounds,
                "cold_params": self.cold_params,
                "hist_params": self.hist_params,
                "num_threads": self.num_threads,
                "enforce_train_cutoff": self.enforce_train_cutoff,
                "require_min_seeds": self.require_min_seeds,
            },
            "prior_meta": prior_meta,
            "cold_features": self.cold_features,
            "hist_features": self.hist_features,
            "fit_summary": self.fit_summary_,
            "file_sha256": file_sha256,
        }

        manifest_path = out / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        all_sums = dict(file_sha256)
        all_sums["manifest.json"] = sha256_file(manifest_path)
        sums_text = "\n".join(f"{h}  {rel}" for rel, h in sorted(all_sums.items())) + "\n"
        (out / "SHA256SUMS").write_text(sums_text, encoding="utf-8")
        return manifest

    @classmethod
    def load(
        cls,
        outdir: Path | str,
        *,
        verify_sha256: bool = True,
        num_threads: int | None = None,
    ) -> TP07DualHeadModel:
        """Load and SHA-256-verify a saved `TP07DualHeadModel` bundle."""
        return cls.load_from_store(_directory_store(outdir), verify_sha256=verify_sha256, num_threads=num_threads)

    @classmethod
    def load_from_store(
        cls,
        store: FrozenArtifactStore,
        prefix: str = "",
        *,
        verify_sha256: bool = True,
        num_threads: int | None = 2,
    ) -> TP07DualHeadModel:
        manifest = _load_model_manifest(store, prefix, verify_sha256=verify_sha256)
        cfg = manifest["config"]
        eff_threads = num_threads if num_threads is not None else cfg.get("num_threads", 2)
        obj = cls(
            blocks=cfg["blocks"],
            disabled_subblocks=cfg.get("disabled_subblocks", ()),
            extra_subblocks=cfg.get("extra_subblocks", ()),
            seeds=cfg["seeds"],
            n_folds=cfg["n_folds"],
            ensemble_mode=cfg.get("ensemble_mode", "full_refit"),
            prior_mode=cfg["prior_mode"],
            prior_use_weather_aux=cfg.get("prior_use_weather_aux", "auto"),
            prior_kwargs=cfg.get("prior_kwargs"),
            ewma_half_life_days=cfg["ewma_half_life_days"],
            ewma_fast_half_life_days=cfg.get("ewma_fast_half_life_days", 10.0),
            ewma_lag_days=cfg["ewma_lag_days"],
            ewma_max_window_days=cfg.get("ewma_max_window_days"),
            gate_k=cfg["gate_k"],
            history_dropout_rate=cfg["history_dropout_rate"],
            full_drop_weight_scale=cfg.get("full_drop_weight_scale", 0.25),
            cold_loss=cfg["cold_loss"],
            hist_loss=cfg["hist_loss"],
            huber_delta=cfg["huber_delta"],
            cold_aux_dropout_prob=cfg["cold_aux_dropout_prob"],
            cold_model_subset_dropout_prob=cfg["cold_model_subset_dropout_prob"],
            cold_max_rounds=cfg["cold_max_rounds"],
            hist_max_rounds=cfg["hist_max_rounds"],
            stopping_rounds=cfg["stopping_rounds"],
            cold_params=cfg.get("cold_params"),
            hist_params=cfg.get("hist_params"),
            num_threads=eff_threads,
            enforce_train_cutoff=cfg.get("enforce_train_cutoff", True),
            require_min_seeds=cfg.get("require_min_seeds", 5),
        )
        obj.prior_model_ = _load_prior_artifact(store, _artifact_path(prefix, "prior"), manifest["prior_meta"])
        obj.cold_head_ = ColdStartHead.load_from_store(
            store, _artifact_path(prefix, "cold_head"), verify_sha256=verify_sha256, num_threads=eff_threads
        )
        obj.hist_head_ = HistoryResidualHead.load_from_store(
            store, _artifact_path(prefix, "hist_head"), verify_sha256=verify_sha256, num_threads=eff_threads
        )
        _check_head_manifest(manifest, "cold", obj.cold_head_.seeds, obj.cold_features)
        _check_head_manifest(manifest, "hist", obj.hist_head_.seeds, obj.hist_features)
        assert_no_forbidden_features(obj.cold_features, head="cold")
        assert_no_forbidden_features(obj.hist_features, head="hist")
        obj.fit_summary_ = manifest.get("fit_summary", {})
        obj.is_fitted_ = True
        return obj

    def verify_reload_determinism(
        self,
        outdir: Path | str,
        df_sample: pd.DataFrame,
        *,
        verify_sha256: bool = True,
        force_cold_start: bool = False,
    ) -> dict[str, Any]:
        """Verify bit-for-bit reload determinism (`max_abs_diff == 0.0`) after save/load."""
        reloaded = TP07DualHeadModel.load(outdir, verify_sha256=verify_sha256, num_threads=self.num_threads)
        c1 = self.predict_components(df_sample, force_cold_start=force_cold_start)
        c2 = reloaded.predict_components(df_sample, force_cold_start=force_cold_start)

        y1 = c1["y_hat"].to_numpy(dtype=np.float64)
        y2 = c2["y_hat"].to_numpy(dtype=np.float64)
        fin = np.isfinite(y1) & np.isfinite(y2)
        if not np.array_equal(np.isfinite(y1), np.isfinite(y2)):
            raise AssertionError("Reloaded model NaN mask diverged from in-memory model!")
        max_abs_diff = float(np.max(np.abs(y1[fin] - y2[fin]))) if np.any(fin) else 0.0

        seed_cols = [f"seed_{s}" for s in self.seeds]
        s1 = c1[seed_cols].to_numpy(dtype=np.float64)
        s2 = c2[seed_cols].to_numpy(dtype=np.float64)
        s_fin = np.isfinite(s1) & np.isfinite(s2)
        max_seed_abs_diff = float(np.max(np.abs(s1[s_fin] - s2[s_fin]))) if np.any(s_fin) else 0.0

        manifest = json.loads((Path(outdir) / "manifest.json").read_text(encoding="utf-8"))
        exact = (max_abs_diff == 0.0) and (max_seed_abs_diff == 0.0)
        if not exact:
            raise AssertionError(
                f"Reload determinism failed: max_abs_diff={max_abs_diff:.3e}, "
                f"max_seed_abs_diff={max_seed_abs_diff:.3e} (expected exact 0.0)"
            )
        return {
            "exact_match": True,
            "max_abs_diff": max_abs_diff,
            "max_seed_abs_diff": max_seed_abs_diff,
            "n_rows_checked": int(len(df_sample)),
            "bundle_sha256": manifest["bundle_sha256"],
        }


# ---------------------------------------------------------------------------
# M3 Backbone Training & Strict Internal-Only Validation Runner
# ---------------------------------------------------------------------------
def train_and_validate_m3_backbone(
    outdir: Path | str,
    *,
    blocks: Iterable[str] | None = ALL_ABLATION_BLOCKS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_folds: int = 5,
    ewma_half_life_days: float = 21.0,
    gate_k: float = 2.0,
    history_dropout_rate: float = 0.40,
    cold_loss: Literal["huber", "l1"] = "huber",
    hist_loss: Literal["gated_huber", "huber", "l1"] = "gated_huber",
    num_threads: int = 2,
    bootstrap_draws: int = 2000,
) -> dict[str, Any]:
    """Train M3 Dual-Head Backbone strictly on `train` and validate ONLY on internal CV / LTO / `val_core`.

    Enforces ZERO holdout-9, ZERO test, and ZERO Research AWS reads. Saves:
      - `<outdir>/model/` (full SHA-256-verified `TP07DualHeadModel` bundle)
      - `<outdir>/m3_backbone_cv_report.json` (internal CV, LTO DJF, `val_core`, Dec/Mar lag,
        synthetic GFS-only stress test, reload determinism, and AL-02 live canaries)
      - `<outdir>/SHA256SUMS`
    """
    from tp07.common.checksums import write_sha256sums
    from tp07.common.constants import (
        CORE_26_SHORT_IDS,
        CORE_27_YR_IDS,
        TIBET_14_IDS,
    )
    from tp07.common.runtime import enforce_pure_cpu
    from tp07.data.history import compute_tp06_equal_weight_history, compute_tp06_fixed_cal
    from tp07.data.loader import load_operational_wide
    from tp07.eval.anti_leakage import (
        check_al03_cold_start_features,
        check_al04_global_age_and_timestamp_ban,
        run_al02_future_perturbation_canary,
        run_al02_holdout_perturbation_canary,
    )
    from tp07.eval.cohorts import leave_tibet_out_masks, operational_cohort_masks
    from tp07.eval.scoring import score_paired_comparison, score_single_model

    t_start = time.monotonic()
    enforce_pure_cpu(max_threads=num_threads)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / "model"

    # Load STRICTLY train + val ONLY (ZERO test, ZERO holdout_test, ZERO AWS!)
    df_tv = load_operational_wide(splits=("train", "val"))
    _assert_zero_holdout_or_aws(df_tv, label="df_train_val")
    masks = operational_cohort_masks(df_tv)
    tr_mask = masks["train_fit"]
    va_core = masks["val_core"]

    # Reference comparators on train+val: static 0.005 & TP06 120d equal-weight fixed_cal
    fc_cols = [f"fc_{m}" for m in TP06_MODEL_ORDER]
    dz_cols = [f"dz_{m}" for m in TP06_MODEL_ORDER]
    fc_mat_all = df_tv[fc_cols].to_numpy(dtype=np.float64)
    dz_mat_all = df_tv[dz_cols].to_numpy(dtype=np.float64)
    static_prior = StaticLapsePrior().apply_prior(df_tv)
    df_tv["static_005"] = static_prior["y_prior_adapt"]

    h120 = compute_tp06_equal_weight_history(
        df_tv, fc_cols, window_days=120, lag_days=14, zero_fill_empty=True
    )
    fixed_cal_120, _ = compute_tp06_fixed_cal(fc_mat_all, dz_mat_all, h120["bias"], h120["alpha"])
    df_tv["fixed_cal_120d"] = fixed_cal_120

    # 1. Fit main M3 Dual-Head backbone on 100% of train_fit (27,664 rows)
    model = TP07DualHeadModel(
        blocks=blocks,
        seeds=seeds,
        n_folds=n_folds,
        ensemble_mode="full_refit",
        prior_mode="adaptive",
        prior_use_weather_aux="auto",
        ewma_half_life_days=ewma_half_life_days,
        gate_k=gate_k,
        history_dropout_rate=history_dropout_rate,
        cold_loss=cold_loss,
        hist_loss=hist_loss,
        num_threads=num_threads,
    )
    model.fit(df_tv, fit_mask=tr_mask)
    manifest = model.save(model_dir)

    # 2. Evaluate Station-GroupKFold OOF on train_fit
    tr_eval = df_tv.loc[tr_mask].copy()
    assert model.oof_predictions_ is not None
    for col in ("y_prior_adapt", "y_cold_oof", "y_hat_oof", "n_eff", "gate"):
        tr_eval[col] = model.oof_predictions_[col].to_numpy()
    tr_djf = tr_eval["forecast_valid_time"].dt.month.isin([12, 1, 2]).to_numpy()

    def _summarize_cohort(sub_df: pd.DataFrame, pred_col: str, comp_col: str | None = None) -> dict[str, Any]:
        s = score_single_model(sub_df, pred_col)
        res: dict[str, Any] = {
            "n": s["n"],
            "stations": s["stations"],
            "cells": s["cells"],
            "mae": round(s["mae"], 5),
            "bias": round(s["bias"], 5),
            "rmse": round(s["rmse"], 5),
            "mean_abs_station_bias": round(s["mean_abs_station_bias"], 5),
            "max_abs_station_bias": round(s["max_abs_station_bias"], 5),
            "mae_row": round(s["mae_row"], 5),
        }
        if comp_col is not None and comp_col in sub_df.columns:
            p = score_paired_comparison(sub_df, comp_col, pred_col, draws=bootstrap_draws)
            res[f"vs_{comp_col}"] = {
                "gain": round(p["gain"], 5),
                "gain_pct": round(p["gain_pct"], 3),
                "ci_lo": round(p["ci_lo"], 5),
                "ci_hi": round(p["ci_hi"], 5),
                "improved": p["improved"],
                "worse": p["worse"],
                "stations": p["stations"],
            }
        return res

    gkf_metrics = {
        "train_oof_all": {
            "static_005": _summarize_cohort(tr_eval, "static_005"),
            "y_prior_adapt": _summarize_cohort(tr_eval, "y_prior_adapt", "static_005"),
            "y_cold_oof": _summarize_cohort(tr_eval, "y_cold_oof", "y_prior_adapt"),
            "y_hat_oof": _summarize_cohort(tr_eval, "y_hat_oof", "fixed_cal_120d"),
            "fixed_cal_120d": _summarize_cohort(tr_eval, "fixed_cal_120d"),
        },
        "train_oof_djf": {
            "static_005": _summarize_cohort(tr_eval.loc[tr_djf], "static_005"),
            "y_prior_adapt": _summarize_cohort(tr_eval.loc[tr_djf], "y_prior_adapt", "static_005"),
            "y_cold_oof": _summarize_cohort(tr_eval.loc[tr_djf], "y_cold_oof", "y_prior_adapt"),
            "y_hat_oof": _summarize_cohort(tr_eval.loc[tr_djf], "y_hat_oof", "fixed_cal_120d"),
            "fixed_cal_120d": _summarize_cohort(tr_eval.loc[tr_djf], "fixed_cal_120d"),
        },
    }

    # 3. Evaluate val_core (All / 27-yr / 26-short / DJF / Dec-Mar lag / Cold-Start Identity)
    comp_tv = model.predict_components(df_tv)
    va_df = df_tv.loc[va_core].copy()
    seed_cols = [f"seed_{s}" for s in model.seeds]
    cold_seed_cols = [f"cold_seed_{s}" for s in model.seeds]
    for col in ("y_prior_adapt", "y_cold", "y_hat", "n_eff", "gate", *seed_cols, *cold_seed_cols):
        va_df[col] = comp_tv.loc[va_core, col].to_numpy()

    va_months = va_df["forecast_valid_time"].dt.month
    va_djf = va_months.isin([12, 1, 2]).to_numpy()
    va_27 = va_df["station_id"].isin(CORE_27_YR_IDS).to_numpy()
    va_26 = va_df["station_id"].isin(CORE_26_SHORT_IDS).to_numpy()

    def _seed_spread(sub_df: pd.DataFrame, cols: Sequence[str]) -> dict[str, Any]:
        maes = [round(score_single_model(sub_df, c)["mae"], 5) for c in cols]
        return {"per_seed_mae": maes, "range": round(float(max(maes) - min(maes)), 5)}

    val_core_metrics: dict[str, Any] = {}
    for cname, sub_df in (
        ("val_core_all", va_df),
        ("val_core_27yr", va_df.loc[va_27]),
        ("val_core_26short", va_df.loc[va_26]),
        ("val_core_djf", va_df.loc[va_djf]),
    ):
        val_core_metrics[cname] = {
            "static_005": _summarize_cohort(sub_df, "static_005"),
            "fixed_cal_120d": _summarize_cohort(sub_df, "fixed_cal_120d"),
            "y_prior_adapt": _summarize_cohort(sub_df, "y_prior_adapt", "static_005"),
            "y_cold": _summarize_cohort(sub_df, "y_cold", "y_prior_adapt"),
            "y_hat": _summarize_cohort(sub_df, "y_hat", "fixed_cal_120d"),
            "y_hat_vs_y_cold": _summarize_cohort(sub_df, "y_hat", "y_cold")["vs_y_cold"],
            "cold_seed_spread": _seed_spread(sub_df, cold_seed_cols),
            "hist_seed_spread": _seed_spread(sub_df, seed_cols),
        }

    # Explicit Dec / Mar seasonal-lag check vs TP06 120d fixed_cal
    seasonal_lag_check: dict[str, Any] = {}
    for mo_label, mo_num in (("december", 12), ("january", 1), ("february", 2), ("march", 3)):
        sub_m = va_df.loc[va_months == mo_num]
        if not sub_m.empty:
            s120 = score_single_model(sub_m, "fixed_cal_120d")
            syh = score_single_model(sub_m, "y_hat")
            syc = score_single_model(sub_m, "y_cold")
            seasonal_lag_check[mo_label] = {
                "n": s120["n"],
                "fixed_cal_120d_mae": round(s120["mae"], 5),
                "fixed_cal_120d_bias": round(s120["bias"], 5),
                "y_cold_mae": round(syc["mae"], 5),
                "y_cold_bias": round(syc["bias"], 5),
                "y_hat_mae": round(syh["mae"], 5),
                "y_hat_bias": round(syh["bias"], 5),
            }

    # 4. Synthetic Sparse Single-Model GFS-Only + 100% NaN-Aux Cold-Start Stress Test on val_core
    va_gfs = df_tv.loc[va_core].copy()
    has_gfs = va_gfs["fc_GFS"].notna().to_numpy()
    va_gfs = va_gfs.loc[has_gfs].copy()
    for code in TP06_MODEL_ORDER:
        if code != "GFS":
            va_gfs[f"fc_{code}"] = np.nan
            va_gfs[f"dz_{code}"] = np.nan
    for aux_c in ("fc_rh_pct", "fc_cloud_pct", "fc_wind_ms"):
        if aux_c in va_gfs.columns:
            va_gfs[aux_c] = np.nan
    comp_gfs = model.predict_components(va_gfs, force_cold_start=True)
    va_gfs["gfs_raw"] = va_gfs["fc_GFS"].to_numpy(dtype=np.float64)
    va_gfs["gfs_fix5"] = va_gfs["fc_GFS"].to_numpy(dtype=np.float64) + FIXED_LAPSE_GAMMA * np.clip(
        np.nan_to_num(va_gfs["dz_GFS"].to_numpy(dtype=np.float64), nan=0.0), -DZ_CLIP_M, DZ_CLIP_M
    )
    va_gfs["y_prior_adapt"] = comp_gfs["y_prior_adapt"].to_numpy()
    va_gfs["y_cold"] = comp_gfs["y_cold"].to_numpy()
    va_gfs_djf = va_gfs["forecast_valid_time"].dt.month.isin([12, 1, 2]).to_numpy()
    sparse_gfs_stress = {
        "val_core_gfs_only_noaux_all": {
            "gfs_raw": _summarize_cohort(va_gfs, "gfs_raw"),
            "gfs_fix5": _summarize_cohort(va_gfs, "gfs_fix5"),
            "y_prior_adapt": _summarize_cohort(va_gfs, "y_prior_adapt", "gfs_fix5"),
            "y_cold": _summarize_cohort(va_gfs, "y_cold", "gfs_fix5"),
        },
        "val_core_gfs_only_noaux_djf": {
            "gfs_raw": _summarize_cohort(va_gfs.loc[va_gfs_djf], "gfs_raw"),
            "gfs_fix5": _summarize_cohort(va_gfs.loc[va_gfs_djf], "gfs_fix5"),
            "y_prior_adapt": _summarize_cohort(va_gfs.loc[va_gfs_djf], "y_prior_adapt", "gfs_fix5"),
            "y_cold": _summarize_cohort(va_gfs.loc[va_gfs_djf], "y_cold", "gfs_fix5"),
        },
    }

    # 5. Leave-Tibet-Out (LTO) Cold-Start DJF Validation (strictly excluding all 14 Tibet stations!)
    tr_non_tibet, _ = leave_tibet_out_masks(df_tv)
    lto_fit_mask = tr_mask & tr_non_tibet
    lto_model = TP07DualHeadModel(
        blocks=blocks,
        seeds=seeds,
        n_folds=n_folds,
        ensemble_mode="full_refit",
        prior_mode="adaptive",
        prior_use_weather_aux="auto",
        ewma_half_life_days=ewma_half_life_days,
        gate_k=gate_k,
        history_dropout_rate=history_dropout_rate,
        cold_loss=cold_loss,
        hist_loss=hist_loss,
        num_threads=num_threads,
    )
    lto_model.fit(df_tv, fit_mask=lto_fit_mask, excluded_stations=TIBET_14_IDS)
    lto_comp = lto_model.predict_components(df_tv, excluded_stations=TIBET_14_IDS)
    lto_val_mask = masks["lto_val_tibet_djf"]
    lto_tr_djf_mask = (
        tr_mask
        & df_tv["station_id"].isin(TIBET_14_IDS).to_numpy()
        & df_tv["forecast_valid_time"].dt.month.isin([12, 1, 2]).to_numpy()
    )

    # Verify exact n_eff == 0 => y_hat == y_cold on ALL LTO Tibet rows
    lto_tibet_rows = df_tv["station_id"].isin(TIBET_14_IDS).to_numpy()
    lto_identity_diff = float(
        np.max(
            np.abs(
                lto_comp.loc[lto_tibet_rows, "y_hat"].to_numpy()
                - lto_comp.loc[lto_tibet_rows, "y_cold"].to_numpy()
            )
        )
    )
    assert lto_identity_diff == 0.0, f"LTO cold-start identity broken: {lto_identity_diff}"

    lto_metrics: dict[str, Any] = {
        "n_train_non_tibet_rows": int(lto_fit_mask.sum()),
        "lto_exact_identity_max_diff": lto_identity_diff,
    }
    for lname, lmask in (("lto_train_tibet_djf", lto_tr_djf_mask), ("lto_val_tibet_djf", lto_val_mask)):
        sub_l = df_tv.loc[lmask].copy()
        for col in ("y_prior_adapt", "y_cold", "y_hat", *[f"seed_{s}" for s in lto_model.seeds]):
            sub_l[col] = lto_comp.loc[lmask, col].to_numpy()
        entry: dict[str, Any] = {
            "static_005": _summarize_cohort(sub_l, "static_005"),
            "y_prior_adapt": _summarize_cohort(sub_l, "y_prior_adapt", "static_005"),
            "y_cold": _summarize_cohort(sub_l, "y_cold", "y_prior_adapt"),
            "y_cold_vs_static_005": _summarize_cohort(sub_l, "y_cold", "static_005")["vs_static_005"],
            "seed_spread": _seed_spread(sub_l, [f"seed_{s}" for s in lto_model.seeds]),
        }
        if "fc_AIFS" in sub_l.columns and bool(sub_l["fc_AIFS"].notna().any()):
            sub_aifs = sub_l.loc[sub_l["fc_AIFS"].notna()].copy()
            entry["raw_AIFS_intersection"] = {
                "n": int(len(sub_aifs)),
                "raw_AIFS": _summarize_cohort(sub_aifs, "fc_AIFS"),
                "y_cold_vs_raw_AIFS": _summarize_cohort(sub_aifs, "y_cold", "fc_AIFS")["vs_fc_AIFS"],
            }
        lto_metrics[lname] = entry

    # 6. Reload Determinism & Live AL-02 Perturbation Canaries (ZERO real holdout/AWS reads!)
    sample_idx = df_tv.loc[va_core].iloc[: min(600, int(va_core.sum()))].index
    sample_stns = df_tv.loc[sample_idx, "station_id"].unique()[:5]
    canary_base = df_tv.loc[df_tv["station_id"].isin(sample_stns)].copy().reset_index(drop=True)
    repro = model.verify_reload_determinism(model_dir, canary_base, verify_sha256=True)

    # Synthetic holdout clone appended to canary_base to exercise AL-02 holdout +9999C canary cleanly
    synth_holdout = canary_base.loc[canary_base["station_id"] == sample_stns[0]].copy()
    synth_holdout["station_id"] = HOLDOUT_9_IDS[0]
    synth_holdout["split"] = "holdout_test"
    canary_with_synth_holdout = pd.concat([canary_base, synth_holdout], ignore_index=True)

    comp_canary = model.predict_components(canary_with_synth_holdout)
    sh_mask = canary_with_synth_holdout["split"].eq("holdout_test").to_numpy()
    cold_id_diff = float(
        np.max(
            np.abs(
                comp_canary.loc[sh_mask, "y_hat"].to_numpy()
                - comp_canary.loc[sh_mask, "y_cold"].to_numpy()
            )
        )
    )
    assert cold_id_diff == 0.0
    assert bool(np.all(comp_canary.loc[sh_mask, "n_eff"].to_numpy() == 0.0))

    h_canary = run_al02_holdout_perturbation_canary(
        canary_with_synth_holdout,
        lambda d: model.predict(d),
    )
    h_canary.raise_if_failed()

    f_canary = run_al02_future_perturbation_canary(
        canary_base,
        lambda d: model.predict(d),
        t_cut="2024-11-01T00:00:00Z",
    )
    f_canary.raise_if_failed()

    al03_cold = check_al03_cold_start_features(model.cold_features)
    al03_cold.raise_if_failed()
    al04_hist = check_al04_global_age_and_timestamp_ban(model.hist_features)
    al04_hist.raise_if_failed()

    report: dict[str, Any] = {
        "schema_version": "tp07_m3_backbone_cv_v1",
        "governance": {
            "evaluation_splits_used": ["train", "val"],
            "zero_locked_eval_peeking": True,
            "al03_cold_features_passed": al03_cold.passed,
            "al04_global_ban_passed": al04_hist.passed,
        },
        "model_manifest": {
            "bundle_sha256": manifest["bundle_sha256"],
            "blocks": list(model.blocks),
            "seeds": list(model.seeds),
            "n_folds": model.n_folds,
            "ensemble_mode": model.ensemble_mode,
            "ewma_half_life_days": model.ewma_half_life_days,
            "gate_k": model.gate_k,
            "history_dropout_rate": model.history_dropout_rate,
            "cold_loss": model.cold_loss,
            "hist_loss": model.hist_loss,
            "n_cold_features": len(model.cold_features),
            "n_hist_features": len(model.hist_features),
        },
        "fit_summary": model.fit_summary_,
        "station_group_kfold_oof": gkf_metrics,
        "val_core_metrics": val_core_metrics,
        "seasonal_lag_check_val_core": seasonal_lag_check,
        "sparse_gfs_only_stress_val_core": sparse_gfs_stress,
        "leave_tibet_out_djf": lto_metrics,
        "reload_determinism": repro,
        "al02_canaries": {
            "cold_start_exact_identity_max_diff": cold_id_diff,
            "holdout_canary_passed": h_canary.passed,
            "holdout_canary_max_abs_diff": h_canary.metrics["max_abs_diff_by_col"]["output"],
            "future_canary_passed": f_canary.passed,
            "future_canary_max_abs_diff": f_canary.metrics["max_abs_diff_by_col"]["output"],
        },
        "total_wall_seconds": round(time.monotonic() - t_start, 2),
    }

    report_path = out / "m3_backbone_cv_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    all_files = sorted(
        p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
    )
    write_sha256sums(out, all_files, out / "SHA256SUMS")
    return report


__all__ = [
    "StaticLapsePrior",
    "TP07DualHeadModel",
    "train_and_validate_m3_backbone",
]
