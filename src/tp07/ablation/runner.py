"""Controlled 4-block v1.1 feature ablation and locked TP-0.7 Round 1 model freeze.

Strictly operates ONLY on internal splits (`train` via Station-GroupKFold & Leave-Tibet-Out,
and `val` / `val_core` / `val_winter` / `val_summer` / `val_core_26short`). Never reads,
loads, or evaluates holdout-9, test, or research AWS labels.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from tp07.common.checksums import parse_sha256sums, sha256_file, write_sha256sums
from tp07.common.constants import (
    ARTIFACTS_ROOT,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    BOOTSTRAP_WEEK_FREQ,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    DEFAULT_DATA_ROOT,
    GATE1_INIT_CYCLES,
    GATE1_LEADS,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    RESEARCH_AWS_30_IDS,
    TIBET_14_IDS,
    TRAIN_VALID_MAX_UTC,
)
from tp07.common.runtime import assert_lgb_cpu_params, enforce_pure_cpu, to_utc_ns
from tp07.data.loader import load_operational_wide
from tp07.eval.anti_leakage import (
    AntiLeakageError,
    check_al01_holdout_and_aws_isolation,
    check_al03_cold_start_features,
    check_al04_global_age_and_timestamp_ban,
    check_al05_zero_era5_and_research,
)
from tp07.eval.cohorts import operational_cohort_masks
from tp07.eval.scoring import score_single_model, weekly_dirichlet_bootstrap

# ---------------------------------------------------------------------------
# Canonical Ablation Constants & Governance Configuration
# ---------------------------------------------------------------------------
ABLATION_BLOCKS: tuple[str, ...] = ("A", "B", "C", "D")

BLOCK_METADATA: dict[str, dict[str, Any]] = {
    "A": {
        "registry_key": "block_a_gfs_aux",
        "name": "Block A: 100% GFS Surface Aux",
        "description": "100% GFS surface auxiliary features (fc_rh_pct, fc_cloud_pct, fc_wind_ms + interactions).",
        "subblocks": ("a_gfs_aux",),
    },
    "B": {
        "registry_key": "block_b_d7_atmos_circ_igra",
        "name": "Block B: D7 GFS + 19 Circ + IGRA (excl. sparse d7_ifs_*)",
        "description": (
            "100% D7 GFS pressure-level/PBLH/inversion + 19 operational circulation indices + IGRA soundings; "
            "sparse d7_ifs_* strictly excluded from default Block B and audited separately."
        ),
        "subblocks": ("b_d7_gfs", "b_d7_circ", "b_d7_igra"),
        "optional_diagnostic_subblocks": ("b_d7_ifs",),
    },
    "C": {
        "registry_key": "block_c_d5_uniform_freshness",
        "name": "Block C: Uniform D5 + Bounded *_freshness_w (zero *_age)",
        "description": (
            "Uniform D5 snow/albedo/LST/NDVI/Himawari with bounded [0,1] *_freshness_w weights; "
            "zero raw *_age columns and zero d5_lst_night_minus_t2m_c on cold-start head."
        ),
        "subblocks": ("c_ims", "c_modis_snow", "c_modis_lst", "c_modis_veg", "c_himawari"),
    },
    "D": {
        "registry_key": "block_d_d6_micro_d8_detrended",
        "name": "Block D: D6 Microclimate + Grid Offset + D8 Detrended (zero raw spatial D8)",
        "description": (
            "44 static D6 microclimate features + d6_grid_offset_km + d6_dem30_minus_model_elev_m + "
            "4 detrended D8 spatial features; zero raw spatial D8 columns."
        ),
        "subblocks": ("d_d6_micro", "d_grid_offset", "d_d8_detrended"),
    },
}

# Mapping from short ablation sub-block tags to M3 `tp07.models.features.SUBBLOCK_REGISTRY` keys
_SUBBLOCK_TO_M3_KEYS: dict[str, tuple[str, ...]] = {
    "gfs_aux": ("a_gfs_aux",),
    "a_gfs_aux": ("a_gfs_aux",),
    "d7_gfs": ("b_d7_gfs",),
    "b_d7_gfs": ("b_d7_gfs",),
    "d7_circ": ("b_d7_circ",),
    "b_d7_circ": ("b_d7_circ",),
    "d7_igra": ("b_d7_igra",),
    "b_d7_igra": ("b_d7_igra",),
    "d7_ifs": ("b_d7_ifs",),
    "b_d7_ifs": ("b_d7_ifs",),
    "d5_snow": ("c_ims", "c_modis_snow"),
    "c_ims": ("c_ims",),
    "c_modis_snow": ("c_modis_snow",),
    "d5_lst": ("c_modis_lst",),
    "c_modis_lst": ("c_modis_lst",),
    "d5_veg": ("c_modis_veg",),
    "c_modis_veg": ("c_modis_veg",),
    "d5_himawari": ("c_himawari",),
    "c_himawari": ("c_himawari",),
    "d6_micro": ("d_d6_micro", "d_grid_offset"),
    "d_d6_micro": ("d_d6_micro",),
    "d_grid_offset": ("d_grid_offset",),
    "d8_detrended": ("d_d8_detrended",),
    "d_d8_detrended": ("d_d8_detrended",),
}

DEFAULT_ABLATION_SEEDS: tuple[int, ...] = (7001, 7002, 7003, 7004, 7005)
DEFAULT_CV_SPLITS: int = 5
DEFAULT_NUM_THREADS: int = 2
RETENTION_MIN_GAIN_C: float = 0.03

ABLATION_ARTIFACTS_DIR: Path = ARTIFACTS_ROOT / "ablation"
FROZEN_MODEL_DIR: Path = ARTIFACTS_ROOT / "models" / "tp07_round1_frozen"

# Strictly internal cohorts (NEVER holdout, test, or external AWS)
COLD_START_PRIMARY_COHORTS: tuple[str, ...] = (
    "cv_cold_all",
    "cv_cold_djf",
    "lto_val_tibet_all",
    "lto_val_tibet_djf",
    "val_core_cold",
    "val_winter_cold",
)
VAL_PRIMARY_COHORTS: tuple[str, ...] = (
    "val_core",
    "val_winter",
)
PRIMARY_GAIN_COHORTS: tuple[str, ...] = COLD_START_PRIMARY_COHORTS + VAL_PRIMARY_COHORTS

COLD_START_GUARDRAIL_COHORTS: tuple[str, ...] = (
    "cv_cold_all",
    "cv_cold_djf",
    "cv_cold_summer",
    "lto_val_tibet_all",
    "lto_val_tibet_djf",
    "val_core_cold",
    "val_winter_cold",
)
SUMMER_GUARDRAIL_COHORTS: tuple[str, ...] = (
    "val_summer",
    "val_summer_cold",
    "val_core_26short",
    "val_core_26short_summer",
)
REGRESSION_GUARDRAIL_COHORTS: tuple[str, ...] = (
    COLD_START_GUARDRAIL_COHORTS + SUMMER_GUARDRAIL_COHORTS
)

INTERNAL_COHORTS: tuple[str, ...] = (
    "cv_cold_all",
    "cv_cold_djf",
    "cv_cold_summer",
    "lto_val_tibet_all",
    "lto_val_tibet_djf",
    "val_core",
    "val_winter",
    "val_summer",
    "val_core_27yr",
    "val_core_26short",
    "val_core_26short_summer",
    "val_core_cold",
    "val_winter_cold",
    "val_summer_cold",
)

ALLOWED_INTERNAL_SPLITS: frozenset[str] = frozenset({"train", "val"})


# ---------------------------------------------------------------------------
# Dataclasses & Backend Protocol
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VariantSpec:
    """Specification of a single controlled ablation or sub-block diagnostic variant."""

    name: str
    enabled_blocks: tuple[str, ...]
    extra_subblocks: tuple[str, ...] = ()
    excluded_subblocks: tuple[str, ...] = ()
    is_diagnostic: bool = False
    is_core_factorial: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        bad = [b for b in self.enabled_blocks if b not in ABLATION_BLOCKS]
        if bad:
            raise ValueError(f"Unknown ablation blocks in {self.name}: {bad}")
        canonical = tuple(sorted(set(self.enabled_blocks), key=ABLATION_BLOCKS.index))
        object.__setattr__(self, "enabled_blocks", canonical)
        object.__setattr__(self, "extra_subblocks", tuple(sorted(set(self.extra_subblocks))))
        object.__setattr__(self, "excluded_subblocks", tuple(sorted(set(self.excluded_subblocks))))

    @property
    def registry_keys(self) -> tuple[str, ...]:
        return tuple(BLOCK_METADATA[b]["registry_key"] for b in self.enabled_blocks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "enabled_blocks": list(self.enabled_blocks),
            "registry_keys": list(self.registry_keys),
            "extra_subblocks": list(self.extra_subblocks),
            "excluded_subblocks": list(self.excluded_subblocks),
            "is_diagnostic": self.is_diagnostic,
            "is_core_factorial": self.is_core_factorial,
            "description": self.description,
        }


@dataclass(frozen=True)
class AblationConfig:
    """Identical experimental controls enforced across every variant."""

    seeds: tuple[int, ...] = DEFAULT_ABLATION_SEEDS
    n_cv_splits: int = DEFAULT_CV_SPLITS
    num_threads: int = DEFAULT_NUM_THREADS
    bootstrap_draws: int = BOOTSTRAP_DRAWS
    bootstrap_seed: int = BOOTSTRAP_SEED
    bootstrap_week_freq: str = BOOTSTRAP_WEEK_FREQ
    retention_min_gain_c: float = RETENTION_MIN_GAIN_C
    include_subblock_diagnostics: bool = True
    strict_operational_cohorts: bool = True
    hyperparams: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.seeds) < 5:
            raise ValueError(f"Controlled ablation requires >= 5 seeds, got {len(self.seeds)}: {self.seeds}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"Duplicate seeds in AblationConfig: {self.seeds}")
        if self.n_cv_splits < 2:
            raise ValueError(f"n_cv_splits must be >= 2, got {self.n_cv_splits}")
        if self.num_threads < 1 or self.num_threads > 4:
            raise ValueError(f"num_threads must be in [1, 4], got {self.num_threads}")
        if self.retention_min_gain_c <= 0.0:
            raise ValueError(f"retention_min_gain_c must be > 0, got {self.retention_min_gain_c}")
        if self.hyperparams:
            assert_lgb_cpu_params(self.hyperparams)

    def hyperparams_fingerprint(self) -> str:
        canonical = json.dumps(
            {
                "seeds": list(self.seeds),
                "n_cv_splits": self.n_cv_splits,
                "num_threads": self.num_threads,
                "hyperparams": self.hyperparams,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class VariantEvalResult:
    """In-memory evaluation outputs for a single controlled variant."""

    spec: VariantSpec
    seeds: tuple[int, ...]
    cv_fold_assignment_sha256: str
    hyperparams_sha256: str
    cold_features: list[str]
    hist_features: list[str]
    cv_cold_pred: np.ndarray
    cv_cold_per_seed: np.ndarray
    lto_cold_pred: np.ndarray
    lto_cold_per_seed: np.ndarray
    val_y_hat: np.ndarray
    val_y_hat_per_seed: np.ndarray
    val_y_cold: np.ndarray
    val_y_cold_per_seed: np.ndarray
    metrics: dict[str, dict[str, Any]]
    elapsed_seconds: float
    anti_leakage: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BlockDecision:
    """Quantitative retention decision for one v1.1 feature block."""

    block: str
    registry_key: str
    description: str
    retained: bool
    decision: str
    has_significant_gain: bool
    has_cold_start_regression: bool
    has_summer_regression: bool
    passing_primary_cohorts_add: tuple[str, ...]
    passing_primary_cohorts_loo: tuple[str, ...]
    cold_start_regressions: tuple[str, ...]
    summer_regressions: tuple[str, ...]
    best_primary_add: dict[str, Any]
    best_primary_loo: dict[str, Any]
    add_by_cohort: dict[str, dict[str, Any]]
    loo_by_cohort: dict[str, dict[str, Any]]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AblationBackend(Protocol):
    """Pluggable modeling backend enabling both real TP07DualHeadModel and unit-test mocks."""

    def get_feature_lists(
        self,
        df: pd.DataFrame,
        spec: VariantSpec,
    ) -> tuple[list[str], list[str]]:
        ...

    def fit_predict_cold_cv(
        self,
        df_train_fit: pd.DataFrame,
        fold_ids: np.ndarray,
        spec: VariantSpec,
        *,
        seeds: Sequence[int],
        hyperparams: Mapping[str, Any],
        num_threads: int,
    ) -> dict[str, np.ndarray]:
        """Return {'pred': (N,), 'per_seed': (S, N)} out-of-fold cold-start predictions."""
        ...

    def fit_predict_lto_cold(
        self,
        df_lto_train: pd.DataFrame,
        df_lto_eval: pd.DataFrame,
        spec: VariantSpec,
        *,
        seeds: Sequence[int],
        hyperparams: Mapping[str, Any],
        num_threads: int,
    ) -> dict[str, np.ndarray]:
        """Return {'pred': (N_eval,), 'per_seed': (S, N_eval)} Leave-Tibet-Out cold-start predictions."""
        ...

    def fit_dual_head(
        self,
        df_internal: pd.DataFrame,
        train_mask: np.ndarray,
        fold_ids_train: np.ndarray,
        spec: VariantSpec,
        *,
        seeds: Sequence[int],
        hyperparams: Mapping[str, Any],
        num_threads: int,
    ) -> Any:
        """Fit full dual-head model strictly on train_mask (never touching val labels)."""
        ...

    def predict_dual_head(
        self,
        model: Any,
        df_internal: pd.DataFrame,
        eval_mask: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return {'y_hat', 'y_hat_per_seed', 'y_cold', 'y_cold_per_seed'} for eval_mask rows."""
        ...

    def save_model(self, model: Any, out_dir: Path) -> Path:
        ...

    def load_model(self, model_dir: Path) -> Any:
        ...

    def extract_model_features_and_boosters(self, model: Any) -> dict[str, Any]:
        """Return {'cold_features': [...], 'hist_features': [...], 'cold_boosters': [...], 'hist_boosters': [...]}."""
        ...


# ---------------------------------------------------------------------------
# Atomic File I/O Helpers
# ---------------------------------------------------------------------------
def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _atomic_write_json(payload: Mapping[str, Any], dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_sanitize(payload), indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_csv(df: pd.DataFrame, dest: Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            df.to_csv(fh, index=False)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Strict Anti-Leakage Input Loading & Guards (ZERO Holdout / Test / AWS)
# ---------------------------------------------------------------------------
def assert_internal_only_dataframe(
    df: pd.DataFrame,
    *,
    station_col: str = "station_id",
    split_col: str = "split",
    valid_col: str = "forecast_valid_time",
    init_col: str = "forecast_init_time",
) -> None:
    """Hard-assert that `df` contains ONLY internal `train`/`val` non-holdout non-AWS rows."""
    if df.empty:
        raise AntiLeakageError("Internal ablation DataFrame is empty")

    stations = df[station_col].astype(str)
    h9_exact = sorted(set(stations) & set(HOLDOUT_9_IDS))
    if h9_exact:
        raise AntiLeakageError(f"Ablation data contains locked holdout-9 stations: {h9_exact}")

    wmo5 = stations.str.extract(r"(\d{5})")[0].dropna()
    h9_wmo = sorted(set(wmo5) & set(HOLDOUT_9_WMOS))
    if h9_wmo:
        raise AntiLeakageError(f"Ablation data contains locked holdout-9 WMO codes: {h9_wmo}")

    aws_found = sorted(
        s for s in stations.unique() if s in RESEARCH_AWS_30_IDS or s.startswith("RES_")
    )
    if aws_found:
        raise AntiLeakageError(f"Ablation data contains external AWS stations: {aws_found[:5]}")

    if "is_holdout_9" in df.columns and bool(df["is_holdout_9"].fillna(False).astype(bool).any()):
        raise AntiLeakageError("Ablation data contains rows with is_holdout_9=True")
    if "is_research_aws" in df.columns and bool(df["is_research_aws"].fillna(False).astype(bool).any()):
        raise AntiLeakageError("Ablation data contains rows with is_research_aws=True")

    if split_col not in df.columns:
        raise AntiLeakageError(f"Missing required {split_col!r} column in internal ablation DataFrame")

    splits = set(df[split_col].astype(str).unique())
    bad_splits = sorted(splits - ALLOWED_INTERNAL_SPLITS)
    if bad_splits:
        raise AntiLeakageError(
            f"Ablation data contains forbidden non-internal splits: {bad_splits} "
            f"(only {sorted(ALLOWED_INTERNAL_SPLITS)} allowed)"
        )

    train_df = df.loc[df[split_col].astype(str) == "train"]
    val_df = df.loc[df[split_col].astype(str) == "val"]
    # Full raw `train` split in v1.1 runs through 2024-06-30 (288h >= 168h purge before val_init 2024-07-12);
    # verify full train->val purge gap AND strict train_fit <= TRAIN_VALID_MAX_UTC.
    al01_full = check_al01_holdout_and_aws_isolation(
        train_df,
        val_df=val_df if not val_df.empty else None,
        station_col=station_col,
        valid_col=valid_col,
        init_col=init_col,
        max_train_valid_utc="2024-06-30T23:59:59Z",
    )
    al01_full.raise_if_failed()
    if not train_df.empty and valid_col in train_df.columns:
        tr_fit_sub = train_df.loc[to_utc_ns(train_df[valid_col]) <= pd.Timestamp(TRAIN_VALID_MAX_UTC)]
        if not tr_fit_sub.empty:
            al01_fit = check_al01_holdout_and_aws_isolation(
                tr_fit_sub,
                val_df=val_df if not val_df.empty else None,
                station_col=station_col,
                valid_col=valid_col,
                init_col=init_col,
                max_train_valid_utc=TRAIN_VALID_MAX_UTC,
            )
            al01_fit.raise_if_failed()


def load_internal_ablation_data(
    data_root: Path = DEFAULT_DATA_ROOT,
) -> pd.DataFrame:
    """Load strictly `train` + `val` Gate-1 operational wide panel with all 4 v1.1 blocks.

    Never reads holdout, test, or external AWS files or labels.
    """
    df = load_operational_wide(
        data_root,
        init_cycles=GATE1_INIT_CYCLES,
        leads=GATE1_LEADS,
        splits=("train", "val"),
        include_d5=True,
        include_d7=True,
        include_d6=True,
        include_d8_detrended=True,
        include_tp06_d8_legacy=False,
        keep_avail_timestamps=False,
    )
    assert_internal_only_dataframe(df)
    check_al05_zero_era5_and_research(df).raise_if_failed()
    return df


# ---------------------------------------------------------------------------
# Controlled Matrix & Deterministic Station-GroupKFold / LTO Splits
# ---------------------------------------------------------------------------
def build_ablation_matrix(
    *,
    include_subblock_diagnostics: bool = True,
) -> list[VariantSpec]:
    """Build exact 10-variant controlled factorial + transparent sub-block diagnostics."""
    variants: list[VariantSpec] = [
        VariantSpec(
            name="Base",
            enabled_blocks=(),
            is_diagnostic=False,
            is_core_factorial=True,
            description="Base dual-head backbone without v1.1 feature blocks A/B/C/D.",
        ),
        VariantSpec(
            name="Base+A",
            enabled_blocks=("A",),
            is_diagnostic=False,
            is_core_factorial=True,
            description="One-at-a-time: Base + Block A (100% GFS aux).",
        ),
        VariantSpec(
            name="Base+B",
            enabled_blocks=("B",),
            is_diagnostic=False,
            is_core_factorial=True,
            description="One-at-a-time: Base + Block B (D7 GFS + 19 circ + IGRA; sparse d7_ifs_* excluded).",
        ),
        VariantSpec(
            name="Base+C",
            enabled_blocks=("C",),
            is_diagnostic=False,
            is_core_factorial=True,
            description="One-at-a-time: Base + Block C (Uniform D5 + bounded *_freshness_w; zero *_age).",
        ),
        VariantSpec(
            name="Base+D",
            enabled_blocks=("D",),
            is_diagnostic=False,
            is_core_factorial=True,
            description="One-at-a-time: Base + Block D (44 D6 micro + grid_offset + d8_detrended; zero raw spatial D8).",
        ),
        VariantSpec(
            name="Full",
            enabled_blocks=("A", "B", "C", "D"),
            is_diagnostic=False,
            is_core_factorial=True,
            description="Full v1.1 4-block model: Base + A + B + C + D (sparse d7_ifs_* excluded).",
        ),
        VariantSpec(
            name="Full-A",
            enabled_blocks=("B", "C", "D"),
            is_diagnostic=False,
            is_core_factorial=True,
            description="Leave-one-out: Full without Block A.",
        ),
        VariantSpec(
            name="Full-B",
            enabled_blocks=("A", "C", "D"),
            is_diagnostic=False,
            is_core_factorial=True,
            description="Leave-one-out: Full without Block B.",
        ),
        VariantSpec(
            name="Full-C",
            enabled_blocks=("A", "B", "D"),
            is_diagnostic=False,
            is_core_factorial=True,
            description="Leave-one-out: Full without Block C.",
        ),
        VariantSpec(
            name="Full-D",
            enabled_blocks=("A", "B", "C"),
            is_diagnostic=False,
            is_core_factorial=True,
            description="Leave-one-out: Full without Block D.",
        ),
    ]

    if include_subblock_diagnostics:
        variants.extend(
            [
                VariantSpec(
                    name="Diag_B_plus_ifs",
                    enabled_blocks=("B",),
                    extra_subblocks=("d7_ifs",),
                    is_diagnostic=True,
                    is_core_factorial=False,
                    description="Sub-block diagnostic: Base+B with sparse d7_ifs_* added (auditing d7_ifs_* noise).",
                ),
                VariantSpec(
                    name="Diag_B_gfs_circ_only",
                    enabled_blocks=("B",),
                    excluded_subblocks=("d7_igra",),
                    is_diagnostic=True,
                    is_core_factorial=False,
                    description="Sub-block diagnostic: Block B with D7 GFS + 19 circ only (without IGRA).",
                ),
                VariantSpec(
                    name="Diag_B_gfs_only",
                    enabled_blocks=("B",),
                    excluded_subblocks=("d7_circ", "d7_igra"),
                    is_diagnostic=True,
                    is_core_factorial=False,
                    description="Sub-block diagnostic: Block B with D7 GFS only (PBLH/inversion/lapse/stability).",
                ),
                VariantSpec(
                    name="Diag_C_snow_only",
                    enabled_blocks=("C",),
                    excluded_subblocks=("d5_lst", "d5_veg", "d5_himawari"),
                    is_diagnostic=True,
                    is_core_factorial=False,
                    description="Sub-block diagnostic: Block C snow/albedo only (isolating high-null summer LST).",
                ),
                VariantSpec(
                    name="Diag_D_d6_only",
                    enabled_blocks=("D",),
                    excluded_subblocks=("d8_detrended",),
                    is_diagnostic=True,
                    is_core_factorial=False,
                    description="Sub-block diagnostic: Block D D6 microclimate + grid_offset only.",
                ),
                VariantSpec(
                    name="Diag_D_d8_det_only",
                    enabled_blocks=("D",),
                    excluded_subblocks=("d6_micro",),
                    is_diagnostic=True,
                    is_core_factorial=False,
                    description="Sub-block diagnostic: Block D d8_detrended spatial features only.",
                ),
            ]
        )
    return variants


def make_deterministic_station_group_kfold(
    stations: Sequence[str] | np.ndarray,
    n_splits: int = DEFAULT_CV_SPLITS,
    *,
    elevations: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, int], str]:
    """Assign each unique station deterministically to a fold in `[0, n_splits)`.

    When `elevations` is provided, uses exact elevation-stratified round-robin matching
    `tp07.models.cold_head.make_station_group_folds` so folds are bit-for-bit identical to
    `TP07DualHeadModel`. Otherwise uses deterministic row-count load balancing.
    """
    stn_arr = np.asarray(stations, dtype=str)
    uniq, counts = np.unique(stn_arr, return_counts=True)
    if len(uniq) < n_splits:
        raise ValueError(f"Need at least n_splits={n_splits} unique stations, got {len(uniq)}")

    station_to_fold: dict[str, int] = {}
    if elevations is not None:
        elev_arr = np.asarray(elevations, dtype=np.float64)
        stn_elev = (
            pd.DataFrame({"s": stn_arr, "e": elev_arr})
            .groupby("s", sort=True)["e"]
            .median()
            .fillna(0.0)
        )
        ranked = sorted(uniq.tolist(), key=lambda s: (float(stn_elev.loc[s]), str(s)))
        for idx, sid in enumerate(ranked):
            station_to_fold[str(sid)] = int(idx % int(n_splits))
    else:
        order = sorted(range(len(uniq)), key=lambda i: (-int(counts[i]), str(uniq[i])))
        fold_loads = [0] * int(n_splits)
        for idx in order:
            best_fold = min(range(int(n_splits)), key=lambda f: (fold_loads[f], f))
            sid = str(uniq[idx])
            station_to_fold[sid] = best_fold
            fold_loads[best_fold] += int(counts[idx])

    fold_ids = np.array([station_to_fold[s] for s in stn_arr], dtype=np.int32)
    canonical = json.dumps(
        {k: station_to_fold[k] for k in sorted(station_to_fold)},
        sort_keys=True,
        separators=(",", ":"),
    )
    fold_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return fold_ids, station_to_fold, fold_sha


def build_internal_splits(
    df: pd.DataFrame,
    *,
    n_cv_splits: int = DEFAULT_CV_SPLITS,
    strict_operational_cohorts: bool = True,
    tibet_station_ids: Sequence[str] = TIBET_14_IDS,
    core_station_ids: Sequence[str] = CORE_53_IDS,
    core_27yr_ids: Sequence[str] = CORE_27_YR_IDS,
    core_26short_ids: Sequence[str] = CORE_26_SHORT_IDS,
) -> dict[str, Any]:
    """Construct all deterministic internal CV, Leave-Tibet-Out, and `val_core` masks."""
    assert_internal_only_dataframe(df)

    stations = df["station_id"].astype(str).to_numpy()
    splits = df["split"].astype(str).to_numpy()
    valid_ts = to_utc_ns(df["forecast_valid_time"])
    valid_months = valid_ts.dt.month.to_numpy(dtype=np.int32)
    is_djf = np.isin(valid_months, [12, 1, 2])
    is_jja = np.isin(valid_months, [6, 7, 8])

    if strict_operational_cohorts:
        op_masks = operational_cohort_masks(df)
        train_fit_mask = op_masks["train_fit"]
        val_core_mask = op_masks["val_core"]
    else:
        train_fit_mask = (splits == "train") & (
            valid_ts <= pd.Timestamp(TRAIN_VALID_MAX_UTC)
        ).to_numpy(dtype=bool)
        if not np.any(train_fit_mask):
            train_fit_mask = splits == "train"
        val_all_mask = splits == "val"
        has_core = np.any(val_all_mask & np.isin(stations, core_station_ids))
        val_core_mask = (val_all_mask & np.isin(stations, core_station_ids)) if has_core else val_all_mask

    if not np.any(train_fit_mask):
        raise ValueError("train_fit_mask selected 0 rows")
    if not np.any(val_core_mask):
        raise ValueError("val_core_mask selected 0 rows")

    # 1. Deterministic elevation-stratified Station-GroupKFold on train_fit
    train_stations = stations[train_fit_mask]
    train_elevs: np.ndarray | None = None
    for ecol in ("station_elev_m", "elevation", "d6_dem_30m_elevation_m"):
        if ecol in df.columns:
            train_elevs = pd.to_numeric(df.loc[train_fit_mask, ecol], errors="coerce").to_numpy(dtype=np.float64)
            break
    train_fold_ids, station_to_fold, fold_sha = make_deterministic_station_group_kfold(
        train_stations,
        n_splits=n_cv_splits,
        elevations=train_elevs,
    )

    # 2. Leave-Tibet-Out strictly inside train_fit -> val_core Tibet stations
    is_tibet = np.isin(stations, tibet_station_ids)
    lto_train_mask = train_fit_mask & (~is_tibet)
    lto_val_tibet_all_mask = val_core_mask & is_tibet
    lto_val_tibet_djf_mask = lto_val_tibet_all_mask & is_djf

    # 3. Sub-masks within train_fit (for CV scoring)
    cv_djf_sub = is_djf[train_fit_mask]
    cv_summer_sub = is_jja[train_fit_mask]

    # 4. Sub-masks within val_core (for val scoring)
    val_stations = stations[val_core_mask]
    val_djf_sub = is_djf[val_core_mask]
    val_summer_sub = is_jja[val_core_mask]
    val_27yr_sub = np.isin(val_stations, core_27yr_ids)
    val_26short_sub = np.isin(val_stations, core_26short_ids)
    if not strict_operational_cohorts and not np.any(val_27yr_sub) and not np.any(val_26short_sub):
        uniq_vs = sorted(set(val_stations.tolist()))
        half = max(1, len(uniq_vs) // 2)
        val_27yr_sub = np.isin(val_stations, uniq_vs[:half])
        val_26short_sub = np.isin(val_stations, uniq_vs[half:])
    val_26short_summer_sub = val_26short_sub & val_summer_sub

    # Sub-mask within lto_val_tibet_all for DJF
    lto_djf_sub = is_djf[lto_val_tibet_all_mask]

    return {
        "train_fit_mask": train_fit_mask,
        "val_core_mask": val_core_mask,
        "train_fold_ids": train_fold_ids,
        "station_to_fold": station_to_fold,
        "cv_fold_assignment_sha256": fold_sha,
        "lto_train_mask": lto_train_mask,
        "lto_val_tibet_all_mask": lto_val_tibet_all_mask,
        "lto_val_tibet_djf_mask": lto_val_tibet_djf_mask,
        "cv_submasks": {
            "cv_cold_all": np.ones(int(train_fit_mask.sum()), dtype=bool),
            "cv_cold_djf": cv_djf_sub,
            "cv_cold_summer": cv_summer_sub,
        },
        "lto_submasks": {
            "lto_val_tibet_all": np.ones(int(lto_val_tibet_all_mask.sum()), dtype=bool),
            "lto_val_tibet_djf": lto_djf_sub,
        },
        "val_submasks": {
            "val_core": np.ones(int(val_core_mask.sum()), dtype=bool),
            "val_winter": val_djf_sub,
            "val_summer": val_summer_sub,
            "val_core_27yr": val_27yr_sub,
            "val_core_26short": val_26short_sub,
            "val_core_26short_summer": val_26short_summer_sub,
        },
    }


# ---------------------------------------------------------------------------
# Scoring Helpers for Internal Cohorts
# ---------------------------------------------------------------------------
def _score_prediction_on_subset(
    df_sub: pd.DataFrame,
    pred: np.ndarray,
    per_seed: np.ndarray,
) -> dict[str, Any]:
    """Compute exact TP06 cell-weighted metrics + per-seed MAE spread on a subset."""
    if len(df_sub) == 0:
        return {
            "n": 0,
            "stations": 0,
            "cells": 0,
            "weeks": 0,
            "mae": np.nan,
            "mae_row": np.nan,
            "bias": np.nan,
            "rmse": np.nan,
            "mean_abs_station_bias": np.nan,
            "max_abs_station_bias": np.nan,
            "per_seed_mae": [],
            "seed_mae_range": np.nan,
        }
    work = df_sub[
        ["station_id", "forecast_lead_hours", "forecast_init_time", "forecast_valid_time", "observation_value"]
    ].copy()
    work["_pred"] = np.asarray(pred, dtype=np.float64)
    scored = score_single_model(work, "_pred")

    per_seed_maes: list[float] = []
    ps_arr = np.asarray(per_seed, dtype=np.float64)
    for s_idx in range(ps_arr.shape[0]):
        work["_seed_pred"] = ps_arr[s_idx]
        s_res = score_single_model(work, "_seed_pred")
        per_seed_maes.append(float(s_res["mae"]))

    seed_range = float(max(per_seed_maes) - min(per_seed_maes)) if per_seed_maes else 0.0
    return {
        "n": int(scored["n"]),
        "stations": int(scored["stations"]),
        "cells": int(scored["cells"]),
        "weeks": int(scored["weeks"]),
        "mae": float(scored["mae"]),
        "mae_row": float(scored["mae_row"]),
        "bias": float(scored["bias"]),
        "rmse": float(scored["rmse"]),
        "mean_abs_station_bias": float(scored["mean_abs_station_bias"]),
        "max_abs_station_bias": float(scored["max_abs_station_bias"]),
        "per_seed_mae": per_seed_maes,
        "seed_mae_range": seed_range,
    }


def _evaluate_block_c_summer_diagnostics(
    df_val_core: pd.DataFrame,
    val_submasks: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Quantify non-null coverage of D5 snow/LST/freshness across val_core, val_summer, and 26-short."""
    d5_probe_cols = [
        c
        for c in (
            "d5_ims_snow_binary",
            "d5_mod10_snow_cover_frac",
            "d5_modis_surface_albedo",
            "d5_lst_night_c",
            "d5_lst_day_c",
            "d5_modis_ndvi",
            "d5_himawari_cloud_pct",
            "d5_lst_night_freshness_w",
            "d5_mod10_freshness_w",
        )
        if c in df_val_core.columns
    ]
    out: dict[str, Any] = {}
    for cohort_name in (
        "val_core",
        "val_winter",
        "val_summer",
        "val_core_27yr",
        "val_core_26short",
        "val_core_26short_summer",
    ):
        sub = df_val_core.loc[val_submasks[cohort_name]]
        n = len(sub)
        cov: dict[str, float] = {}
        for col in d5_probe_cols:
            cov[col] = round(float(sub[col].notna().mean()), 4) if n > 0 else 0.0
        out[cohort_name] = {"n": int(n), "coverage_rate": cov}
    return out


# ---------------------------------------------------------------------------
# Variant Execution under Identical Controls
# ---------------------------------------------------------------------------
def evaluate_variant(
    df_internal: pd.DataFrame,
    splits: Mapping[str, Any],
    spec: VariantSpec,
    backend: AblationBackend,
    config: AblationConfig,
) -> VariantEvalResult:
    """Train and evaluate one controlled variant across CV, LTO, and val_core."""
    t0 = time.monotonic()
    assert_internal_only_dataframe(df_internal)

    # 1. Verify feature governance BEFORE any fitting
    cold_features, hist_features = backend.get_feature_lists(df_internal, spec)
    al03 = check_al03_cold_start_features(cold_features)
    al03.raise_if_failed()
    al04_cold = check_al04_global_age_and_timestamp_ban(cold_features, df=df_internal)
    al04_cold.raise_if_failed()
    al04_hist = check_al04_global_age_and_timestamp_ban(hist_features, df=df_internal)
    al04_hist.raise_if_failed()

    train_fit_mask: np.ndarray = splits["train_fit_mask"]
    val_core_mask: np.ndarray = splits["val_core_mask"]
    train_fold_ids: np.ndarray = splits["train_fold_ids"]
    lto_train_mask: np.ndarray = splits["lto_train_mask"]
    lto_val_tibet_all_mask: np.ndarray = splits["lto_val_tibet_all_mask"]

    df_train_fit = df_internal.loc[train_fit_mask].reset_index(drop=True)
    df_val_core = df_internal.loc[val_core_mask].reset_index(drop=True)

    # 2. Combined Dual-Head fit + exact Station-GroupKFold OOF CV (when supported) OR separate CV + Dual-Head
    if hasattr(backend, "fit_dual_head_and_eval_cv_val") and callable(
        getattr(backend, "fit_dual_head_and_eval_cv_val")
    ):
        joint = getattr(backend, "fit_dual_head_and_eval_cv_val")(
            df_internal,
            train_fit_mask,
            val_core_mask,
            train_fold_ids,
            spec,
            seeds=config.seeds,
            hyperparams=config.hyperparams,
            num_threads=config.num_threads,
        )
        cv_pred = np.asarray(joint["cv_pred"], dtype=np.float64)
        cv_per_seed = np.asarray(joint["cv_per_seed"], dtype=np.float64)
        val_y_hat = np.asarray(joint["y_hat"], dtype=np.float64)
        val_y_hat_per_seed = np.asarray(joint["y_hat_per_seed"], dtype=np.float64)
        val_y_cold = np.asarray(joint["y_cold"], dtype=np.float64)
        val_y_cold_per_seed = np.asarray(joint["y_cold_per_seed"], dtype=np.float64)
    else:
        cv_out = backend.fit_predict_cold_cv(
            df_train_fit,
            train_fold_ids,
            spec,
            seeds=config.seeds,
            hyperparams=config.hyperparams,
            num_threads=config.num_threads,
        )
        cv_pred = np.asarray(cv_out["pred"], dtype=np.float64)
        cv_per_seed = np.asarray(cv_out["per_seed"], dtype=np.float64)

        model = backend.fit_dual_head(
            df_internal,
            train_fit_mask,
            train_fold_ids,
            spec,
            seeds=config.seeds,
            hyperparams=config.hyperparams,
            num_threads=config.num_threads,
        )
        val_out = backend.predict_dual_head(model, df_internal, val_core_mask)
        val_y_hat = np.asarray(val_out["y_hat"], dtype=np.float64)
        val_y_hat_per_seed = np.asarray(val_out["y_hat_per_seed"], dtype=np.float64)
        val_y_cold = np.asarray(val_out["y_cold"], dtype=np.float64)
        val_y_cold_per_seed = np.asarray(val_out["y_cold_per_seed"], dtype=np.float64)

    if cv_pred.shape != (len(df_train_fit),):
        raise ValueError(f"{spec.name}: cv pred shape {cv_pred.shape} != ({len(df_train_fit)},)")
    if cv_per_seed.shape != (len(config.seeds), len(df_train_fit)):
        raise ValueError(
            f"{spec.name}: cv per_seed shape {cv_per_seed.shape} != ({len(config.seeds)}, {len(df_train_fit)})"
        )

    # 3. Internal Leave-Tibet-Out Cold-Start (non-Tibet train_fit -> val_core Tibet stations)
    df_lto_train = df_internal.loc[lto_train_mask].reset_index(drop=True)
    df_lto_eval = df_internal.loc[lto_val_tibet_all_mask].reset_index(drop=True)
    if len(df_lto_eval) > 0 and len(df_lto_train) > 0:
        lto_out = backend.fit_predict_lto_cold(
            df_lto_train,
            df_lto_eval,
            spec,
            seeds=config.seeds,
            hyperparams=config.hyperparams,
            num_threads=config.num_threads,
        )
        lto_pred = np.asarray(lto_out["pred"], dtype=np.float64)
        lto_per_seed = np.asarray(lto_out["per_seed"], dtype=np.float64)
    else:
        lto_pred = np.empty(0, dtype=np.float64)
        lto_per_seed = np.empty((len(config.seeds), 0), dtype=np.float64)

    # 4. Compute metrics across every internal cohort
    metrics: dict[str, dict[str, Any]] = {}
    for cname, mask in splits["cv_submasks"].items():
        metrics[cname] = _score_prediction_on_subset(
            df_train_fit.loc[mask], cv_pred[mask], cv_per_seed[:, mask]
        )

    for cname, mask in splits["lto_submasks"].items():
        if len(df_lto_eval) > 0:
            metrics[cname] = _score_prediction_on_subset(
                df_lto_eval.loc[mask], lto_pred[mask], lto_per_seed[:, mask]
            )
        else:
            metrics[cname] = _score_prediction_on_subset(
                df_lto_eval, np.empty(0), np.empty((len(config.seeds), 0))
            )

    for cname, mask in splits["val_submasks"].items():
        metrics[cname] = _score_prediction_on_subset(
            df_val_core.loc[mask], val_y_hat[mask], val_y_hat_per_seed[:, mask]
        )

    # Pure cold-start predictions on temporal val_core / val_winter / val_summer
    for base_c, cold_c in (
        ("val_core", "val_core_cold"),
        ("val_winter", "val_winter_cold"),
        ("val_summer", "val_summer_cold"),
    ):
        mask = splits["val_submasks"][base_c]
        metrics[cold_c] = _score_prediction_on_subset(
            df_val_core.loc[mask], val_y_cold[mask], val_y_cold_per_seed[:, mask]
        )

    return VariantEvalResult(
        spec=spec,
        seeds=tuple(config.seeds),
        cv_fold_assignment_sha256=str(splits["cv_fold_assignment_sha256"]),
        hyperparams_sha256=config.hyperparams_fingerprint(),
        cold_features=list(cold_features),
        hist_features=list(hist_features),
        cv_cold_pred=cv_pred,
        cv_cold_per_seed=cv_per_seed,
        lto_cold_pred=lto_pred,
        lto_cold_per_seed=lto_per_seed,
        val_y_hat=val_y_hat,
        val_y_hat_per_seed=val_y_hat_per_seed,
        val_y_cold=val_y_cold,
        val_y_cold_per_seed=val_y_cold_per_seed,
        metrics=metrics,
        elapsed_seconds=round(time.monotonic() - t0, 3),
        anti_leakage={
            "al03_cold_passed": al03.passed,
            "al04_cold_passed": al04_cold.passed,
            "al04_hist_passed": al04_hist.passed,
        },
    )


# ---------------------------------------------------------------------------
# Parallel Worker Helper (Pure CPU, num_threads=2 per worker, spawn-safe)
# ---------------------------------------------------------------------------
_WORKER_STATE: dict[str, Any] = {}


def _init_parallel_worker(
    data_root_str: str,
    n_cv_splits: int,
    strict_operational_cohorts: bool,
    num_threads: int,
    model_kwargs: dict[str, Any],
) -> None:
    enforce_pure_cpu(max_threads=num_threads)
    df_internal = load_internal_ablation_data(Path(data_root_str))
    splits = build_internal_splits(
        df_internal,
        n_cv_splits=n_cv_splits,
        strict_operational_cohorts=strict_operational_cohorts,
    )
    _WORKER_STATE["df_internal"] = df_internal
    _WORKER_STATE["splits"] = splits
    _WORKER_STATE["backend"] = TP07DualHeadBackend(model_kwargs=model_kwargs)


def _run_parallel_variant(spec: VariantSpec, config: AblationConfig) -> VariantEvalResult:
    res = evaluate_variant(
        _WORKER_STATE["df_internal"],
        _WORKER_STATE["splits"],
        spec,
        _WORKER_STATE["backend"],
        config,
    )
    m = res.metrics
    print(
        f"[ablation] {spec.name:22s} ({res.elapsed_seconds:6.1f}s) | "
        f"cv_cold={m['cv_cold_all']['mae']:.4f} djf={m['cv_cold_djf']['mae']:.4f} | "
        f"lto_djf={m['lto_val_tibet_djf']['mae']:.4f} | "
        f"val={m['val_core']['mae']:.4f} win={m['val_winter']['mae']:.4f} sum={m['val_summer']['mae']:.4f} | "
        f"val_cold={m['val_core_cold']['mae']:.4f} win_cold={m['val_winter_cold']['mae']:.4f}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Exact Paired Weekly Dirichlet Bootstrap Comparisons
# ---------------------------------------------------------------------------
def _extract_cohort_frame_and_preds(
    df_internal: pd.DataFrame,
    splits: Mapping[str, Any],
    base_res: VariantEvalResult,
    cand_res: VariantEvalResult,
    cohort: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Slice exact DataFrame rows and paired `(base_pred, cand_pred)` for an internal cohort."""
    if cohort in splits["cv_submasks"]:
        df_parent = df_internal.loc[splits["train_fit_mask"]].reset_index(drop=True)
        mask = splits["cv_submasks"][cohort]
        return df_parent.loc[mask], base_res.cv_cold_pred[mask], cand_res.cv_cold_pred[mask]

    if cohort in splits["lto_submasks"]:
        df_parent = df_internal.loc[splits["lto_val_tibet_all_mask"]].reset_index(drop=True)
        mask = splits["lto_submasks"][cohort]
        return df_parent.loc[mask], base_res.lto_cold_pred[mask], cand_res.lto_cold_pred[mask]

    df_val = df_internal.loc[splits["val_core_mask"]].reset_index(drop=True)
    if cohort in splits["val_submasks"]:
        mask = splits["val_submasks"][cohort]
        return df_val.loc[mask], base_res.val_y_hat[mask], cand_res.val_y_hat[mask]

    cold_map = {
        "val_core_cold": "val_core",
        "val_winter_cold": "val_winter",
        "val_summer_cold": "val_summer",
    }
    if cohort in cold_map:
        mask = splits["val_submasks"][cold_map[cohort]]
        return df_val.loc[mask], base_res.val_y_cold[mask], cand_res.val_y_cold[mask]

    raise KeyError(f"Unknown internal ablation cohort: {cohort!r}")


def compare_variants_bootstrap(
    df_internal: pd.DataFrame,
    splits: Mapping[str, Any],
    base_res: VariantEvalResult,
    cand_res: VariantEvalResult,
    *,
    cohorts: Sequence[str] = INTERNAL_COHORTS,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    week_freq: str = BOOTSTRAP_WEEK_FREQ,
) -> dict[str, dict[str, Any]]:
    """Compute exact ISO-week Exp(1) Dirichlet bootstrap paired gains (`MAE_base - MAE_cand`)."""
    if base_res.seeds != cand_res.seeds:
        raise ValueError(
            f"Seed mismatch between {base_res.spec.name} and {cand_res.spec.name}: "
            f"{base_res.seeds} != {cand_res.seeds}"
        )
    if base_res.cv_fold_assignment_sha256 != cand_res.cv_fold_assignment_sha256:
        raise ValueError(
            f"CV fold mismatch between {base_res.spec.name} and {cand_res.spec.name}"
        )
    if base_res.hyperparams_sha256 != cand_res.hyperparams_sha256:
        raise ValueError(
            f"Hyperparameter mismatch between {base_res.spec.name} and {cand_res.spec.name}"
        )

    out: dict[str, dict[str, Any]] = {}
    for cname in cohorts:
        sub_df, base_p, cand_p = _extract_cohort_frame_and_preds(
            df_internal, splits, base_res, cand_res, cname
        )
        if len(sub_df) == 0:
            out[cname] = {
                "n": 0,
                "stations": 0,
                "cells": 0,
                "weeks": 0,
                "draws": 0,
                "mae_base": np.nan,
                "mae_cand": np.nan,
                "gain": np.nan,
                "gain_pct": np.nan,
                "ci_lo": np.nan,
                "ci_hi": np.nan,
                "improved": 0,
                "worse": 0,
                "tied": 0,
            }
            continue

        work = sub_df[
            ["station_id", "forecast_lead_hours", "forecast_init_time", "forecast_valid_time", "observation_value"]
        ].copy()
        work["_base"] = base_p
        work["_cand"] = cand_p
        boot = weekly_dirichlet_bootstrap(
            work,
            "_base",
            ["_cand"],
            draws=draws,
            seed=seed,
            week_freq=week_freq,
            weighting="cell",
        )["_cand"]
        n_cells = int(work[["station_id", "forecast_lead_hours"]].drop_duplicates().shape[0])
        out[cname] = {
            "n": int(len(work)),
            "stations": int(boot["stations"]),
            "cells": n_cells,
            "weeks": int(boot["weeks"]),
            "draws": int(boot["draws"]),
            "mae_base": float(boot["mae_base"]),
            "mae_cand": float(boot["mae_cand"]),
            "gain": float(boot["gain"]),
            "gain_pct": float(boot["gain_pct"]),
            "ci_lo": float(boot["ci_lo"]),
            "ci_hi": float(boot["ci_hi"]),
            "improved": int(boot["improved"]),
            "worse": int(boot["worse"]),
            "tied": int(boot["tied"]),
        }
    return out


def compute_ablation_bootstrap_table(
    df_internal: pd.DataFrame,
    splits: Mapping[str, Any],
    results: Mapping[str, VariantEvalResult],
    *,
    config: AblationConfig,
) -> tuple[dict[str, dict[str, dict[str, Any]]], pd.DataFrame]:
    """Compute all controlled one-at-a-time, leave-one-out, and diagnostic bootstrap tables."""
    comparisons_spec: list[tuple[str, str, str, str, str, bool]] = []
    for b in ABLATION_BLOCKS:
        if "Base" in results and f"Base+{b}" in results:
            comparisons_spec.append((f"add_{b}", "one_at_a_time", "Base", f"Base+{b}", b, False))
        if f"Full-{b}" in results and "Full" in results:
            comparisons_spec.append((f"loo_{b}", "leave_one_out", f"Full-{b}", "Full", b, False))

    if "Base" in results and "Full" in results:
        comparisons_spec.append(("full_vs_base", "full_vs_base", "Base", "Full", "ALL", False))

    diag_pairs = [
        ("diag_B_plus_ifs_vs_Base+B", "subblock_diagnostic", "Base+B", "Diag_B_plus_ifs", "B_ifs"),
        ("diag_B_plus_ifs_vs_Base", "subblock_diagnostic", "Base", "Diag_B_plus_ifs", "B_ifs"),
        ("diag_B_gfs_circ_only_vs_Base", "subblock_diagnostic", "Base", "Diag_B_gfs_circ_only", "B_gfs_circ"),
        ("diag_B_gfs_only_vs_Base", "subblock_diagnostic", "Base", "Diag_B_gfs_only", "B_gfs"),
        ("diag_C_snow_only_vs_Base", "subblock_diagnostic", "Base", "Diag_C_snow_only", "C_snow"),
        ("diag_D_d6_only_vs_Base", "subblock_diagnostic", "Base", "Diag_D_d6_only", "D_d6"),
        ("diag_D_d8_det_only_vs_Base", "subblock_diagnostic", "Base", "Diag_D_d8_det_only", "D_d8_det"),
    ]
    for key, ctype, base_n, cand_n, blk in diag_pairs:
        if base_n in results and cand_n in results:
            comparisons_spec.append((key, ctype, base_n, cand_n, blk, True))

    pairwise: dict[str, dict[str, dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []

    for key, ctype, base_n, cand_n, blk, is_diag in comparisons_spec:
        comp = compare_variants_bootstrap(
            df_internal,
            splits,
            results[base_n],
            results[cand_n],
            cohorts=INTERNAL_COHORTS,
            draws=config.bootstrap_draws,
            seed=config.bootstrap_seed,
            week_freq=config.bootstrap_week_freq,
        )
        pairwise[key] = comp
        cand_metrics = results[cand_n].metrics
        for cname, stats in comp.items():
            gain = stats["gain"]
            ci_lo = stats["ci_lo"]
            ci_hi = stats["ci_hi"]
            passes_gain = bool(
                np.isfinite(gain)
                and np.isfinite(ci_lo)
                and ci_lo > 0.0
                and gain >= config.retention_min_gain_c
            )
            sig_reg = bool(np.isfinite(ci_hi) and ci_hi < 0.0)
            rows.append(
                {
                    "comparison_key": key,
                    "comparison_type": ctype,
                    "baseline": base_n,
                    "variant": cand_n,
                    "block": blk,
                    "is_diagnostic": is_diag,
                    "cohort": cname,
                    "n": stats["n"],
                    "stations": stats["stations"],
                    "cells": stats["cells"],
                    "weeks": stats["weeks"],
                    "draws": stats["draws"],
                    "mae_base": stats["mae_base"],
                    "mae_variant": stats["mae_cand"],
                    "delta_mae": gain,
                    "delta_mae_pct": stats["gain_pct"],
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "improved_stations": stats["improved"],
                    "worse_stations": stats["worse"],
                    "tied_stations": stats["tied"],
                    "seed_mae_range_variant": cand_metrics.get(cname, {}).get("seed_mae_range", np.nan),
                    "passes_gain_rule": passes_gain,
                    "significant_regression": sig_reg,
                }
            )

    table_df = pd.DataFrame(rows)
    return pairwise, table_df


# ---------------------------------------------------------------------------
# Quantitative Block Retention Rule
# ---------------------------------------------------------------------------
def _is_finite_gt(val: Any, thresh: float) -> bool:
    return val is not None and np.isfinite(val) and float(val) > thresh


def _is_finite_ge(val: Any, thresh: float) -> bool:
    return val is not None and np.isfinite(val) and float(val) >= thresh


def _is_finite_lt(val: Any, thresh: float) -> bool:
    return val is not None and np.isfinite(val) and float(val) < thresh


def _best_primary_entry(
    comp_by_cohort: Mapping[str, Mapping[str, Any]],
    primary_cohorts: Sequence[str],
) -> dict[str, Any]:
    best_cohort = ""
    best_gain = -np.inf
    best_stats: dict[str, Any] = {}
    for c in primary_cohorts:
        st = comp_by_cohort.get(c)
        if not st or int(st.get("n", 0)) == 0:
            continue
        g = st.get("gain", np.nan)
        if g is not None and np.isfinite(g) and float(g) > best_gain:
            best_gain = float(g)
            best_cohort = c
            best_stats = dict(st)
    if not best_cohort:
        return {"cohort": None, "gain": None, "ci_lo": None, "ci_hi": None}
    return {
        "cohort": best_cohort,
        "gain": float(best_stats["gain"]),
        "ci_lo": float(best_stats["ci_lo"]) if np.isfinite(best_stats["ci_lo"]) else None,
        "ci_hi": float(best_stats["ci_hi"]) if np.isfinite(best_stats["ci_hi"]) else None,
        "mae_base": float(best_stats["mae_base"]),
        "mae_cand": float(best_stats["mae_cand"]),
    }


def decide_block_retention(
    pairwise: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    min_gain_c: float = RETENTION_MIN_GAIN_C,
    primary_cohorts: Sequence[str] = PRIMARY_GAIN_COHORTS,
    cold_start_guardrails: Sequence[str] = COLD_START_GUARDRAIL_COHORTS,
    summer_guardrails: Sequence[str] = SUMMER_GUARDRAIL_COHORTS,
) -> dict[str, Any]:
    """Enforce exact quantitative block retention decision strictly on internal CV / val_core.

    Retention Rule per block `k in {A, B, C, D}`:
      RETAIN iff:
        1. `95% CI_lo > 0` AND `ΔMAE >= min_gain_c (0.03 °C)` on at least one primary cohort
           (cold-start internal CV / Leave-Tibet-Out OR `val_core` / `val_winter`), in
           one-at-a-time (`Base -> Base+k`) or leave-one-out (`Full-k -> Full`); AND
        2. ZERO statistically significant regression (`95% CI_hi < 0`) on ANY cold-start
           guardrail cohort or ANY summer / 26-short guardrail cohort (checked across both
           one-at-a-time `add` and leave-one-out `loo`) AND zero statistically significant
           LOO regression on primary cohorts.
    """
    per_block: dict[str, BlockDecision] = {}
    retained_blocks: list[str] = []
    dropped_blocks: list[str] = []

    for b in ABLATION_BLOCKS:
        add_key = f"add_{b}"
        loo_key = f"loo_{b}"
        if add_key not in pairwise or loo_key not in pairwise:
            raise KeyError(f"Missing required pairwise comparisons {add_key!r} or {loo_key!r}")

        add_map = {c: dict(v) for c, v in pairwise[add_key].items()}
        loo_map = {c: dict(v) for c, v in pairwise[loo_key].items()}

        passing_add: list[str] = []
        passing_loo: list[str] = []
        for c in primary_cohorts:
            st_a = add_map.get(c, {})
            if (
                int(st_a.get("n", 0)) > 0
                and _is_finite_gt(st_a.get("ci_lo"), 0.0)
                and _is_finite_ge(st_a.get("gain"), min_gain_c)
            ):
                passing_add.append(c)
            st_l = loo_map.get(c, {})
            if (
                int(st_l.get("n", 0)) > 0
                and _is_finite_gt(st_l.get("ci_lo"), 0.0)
                and _is_finite_ge(st_l.get("gain"), min_gain_c)
            ):
                passing_loo.append(c)

        has_significant_gain = (len(passing_add) > 0) or (len(passing_loo) > 0)

        cold_regs: list[str] = []
        for mode, cmap in (("add", add_map), ("loo", loo_map)):
            for c in cold_start_guardrails:
                st = cmap.get(c, {})
                if int(st.get("n", 0)) > 0 and _is_finite_lt(st.get("ci_hi"), 0.0):
                    cold_regs.append(f"{mode}:{c}(gain={st['gain']:.4f},ci_hi={st['ci_hi']:.4f})")
            if mode == "loo":
                for c in VAL_PRIMARY_COHORTS:
                    st = cmap.get(c, {})
                    if int(st.get("n", 0)) > 0 and _is_finite_lt(st.get("ci_hi"), 0.0):
                        cold_regs.append(f"loo:{c}(gain={st['gain']:.4f},ci_hi={st['ci_hi']:.4f})")

        summer_regs: list[str] = []
        for mode, cmap in (("add", add_map), ("loo", loo_map)):
            for c in summer_guardrails:
                st = cmap.get(c, {})
                if int(st.get("n", 0)) > 0 and _is_finite_lt(st.get("ci_hi"), 0.0):
                    summer_regs.append(f"{mode}:{c}(gain={st['gain']:.4f},ci_hi={st['ci_hi']:.4f})")

        has_cold_reg = len(cold_regs) > 0
        has_summer_reg = len(summer_regs) > 0
        retain = bool(has_significant_gain and (not has_cold_reg) and (not has_summer_reg))

        best_add = _best_primary_entry(add_map, primary_cohorts)
        best_loo = _best_primary_entry(loo_map, primary_cohorts)

        if retain:
            retained_blocks.append(b)
            rationale = (
                f"RETAIN Block {b}: passed gain >= {min_gain_c:.2f} C & CI_lo > 0 on "
                f"add={passing_add} / loo={passing_loo} with zero cold-start or summer regression."
            )
        else:
            dropped_blocks.append(b)
            reasons: list[str] = []
            if not has_significant_gain:
                reasons.append(
                    f"no primary cohort met ΔMAE >= {min_gain_c:.2f} C with 95% CI_lo > 0 "
                    f"(best add={best_add.get('cohort')}:{best_add.get('gain')}, "
                    f"best loo={best_loo.get('cohort')}:{best_loo.get('gain')})"
                )
            if has_cold_reg:
                reasons.append(f"cold-start/primary regression detected: {cold_regs}")
            if has_summer_reg:
                reasons.append(f"summer/26-short regression detected: {summer_regs}")
            rationale = f"DROP Block {b}: " + "; ".join(reasons) + "."

        per_block[b] = BlockDecision(
            block=b,
            registry_key=BLOCK_METADATA[b]["registry_key"],
            description=BLOCK_METADATA[b]["description"],
            retained=retain,
            decision="RETAIN" if retain else "DROP",
            has_significant_gain=has_significant_gain,
            has_cold_start_regression=has_cold_reg,
            has_summer_regression=has_summer_reg,
            passing_primary_cohorts_add=tuple(passing_add),
            passing_primary_cohorts_loo=tuple(passing_loo),
            cold_start_regressions=tuple(cold_regs),
            summer_regressions=tuple(summer_regs),
            best_primary_add=best_add,
            best_primary_loo=best_loo,
            add_by_cohort=add_map,
            loo_by_cohort=loo_map,
            rationale=rationale,
        )

    if not retained_blocks:
        selected_name = "Base"
    elif len(retained_blocks) == len(ABLATION_BLOCKS):
        selected_name = "Full"
    elif len(retained_blocks) == 1:
        selected_name = f"Base+{retained_blocks[0]}"
    elif len(retained_blocks) == len(ABLATION_BLOCKS) - 1:
        missing_b = [b for b in ABLATION_BLOCKS if b not in retained_blocks][0]
        selected_name = f"Full-{missing_b}"
    else:
        selected_name = "Selected(" + "+".join(retained_blocks) + ")"

    return {
        "schema_version": "tp07_m4_block_retention_decision_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "selection_scope": "internal_cv_and_val_core_only",
        "holdout_and_aws_excluded": True,
        "rule": {
            "min_delta_mae_c": float(min_gain_c),
            "require_ci_lo_gt_zero": True,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_week_freq": BOOTSTRAP_WEEK_FREQ,
            "primary_gain_cohorts": list(primary_cohorts),
            "cold_start_guardrail_cohorts": list(cold_start_guardrails),
            "summer_guardrail_cohorts": list(summer_guardrails),
            "significant_regression_criterion": "ci_hi < 0.0",
        },
        "retained_blocks": retained_blocks,
        "dropped_blocks": dropped_blocks,
        "retained_block_registry_keys": [BLOCK_METADATA[b]["registry_key"] for b in retained_blocks],
        "selected_variant_name": selected_name,
        "selected_extra_subblocks": [],
        "selected_excluded_subblocks": [],
        "per_block": {b: per_block[b].to_dict() for b in ABLATION_BLOCKS},
    }


# ---------------------------------------------------------------------------
# Full Controlled Ablation Orchestrator (with Zero-Pickle Variant Checkpointing)
# ---------------------------------------------------------------------------
def _variant_cache_stem(spec: VariantSpec) -> str:
    safe = spec.name.replace("+", "_plus_").replace("-", "_minus_").replace("(", "_").replace(")", "")
    return safe


def _save_variant_cache(res: VariantEvalResult, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = _variant_cache_stem(res.spec)
    npz_path = cache_dir / f"{stem}.npz"
    meta_path = cache_dir / f"{stem}.json"
    np.savez(
        npz_path,
        cv_cold_pred=res.cv_cold_pred,
        cv_cold_per_seed=res.cv_cold_per_seed,
        lto_cold_pred=res.lto_cold_pred,
        lto_cold_per_seed=res.lto_cold_per_seed,
        val_y_hat=res.val_y_hat,
        val_y_hat_per_seed=res.val_y_hat_per_seed,
        val_y_cold=res.val_y_cold,
        val_y_cold_per_seed=res.val_y_cold_per_seed,
    )
    meta = {
        "spec": res.spec.to_dict(),
        "seeds": list(res.seeds),
        "cv_fold_assignment_sha256": res.cv_fold_assignment_sha256,
        "hyperparams_sha256": res.hyperparams_sha256,
        "cold_features": res.cold_features,
        "hist_features": res.hist_features,
        "metrics": res.metrics,
        "elapsed_seconds": res.elapsed_seconds,
        "anti_leakage": res.anti_leakage,
    }
    _atomic_write_json(meta, meta_path)


def _load_variant_cache(
    spec: VariantSpec,
    cache_dir: Path,
    *,
    expected_seeds: tuple[int, ...],
    expected_fold_sha: str,
    expected_hp_sha: str,
) -> VariantEvalResult | None:
    stem = _variant_cache_stem(spec)
    npz_path = cache_dir / f"{stem}.npz"
    meta_path = cache_dir / f"{stem}.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if tuple(int(s) for s in meta.get("seeds", [])) != expected_seeds:
        return None
    if meta.get("cv_fold_assignment_sha256") != expected_fold_sha:
        return None
    if meta.get("hyperparams_sha256") != expected_hp_sha:
        return None
    if tuple(meta.get("spec", {}).get("enabled_blocks", [])) != spec.enabled_blocks:
        return None
    if tuple(meta.get("spec", {}).get("extra_subblocks", [])) != spec.extra_subblocks:
        return None
    if tuple(meta.get("spec", {}).get("excluded_subblocks", [])) != spec.excluded_subblocks:
        return None
    with np.load(npz_path) as data:
        return VariantEvalResult(
            spec=spec,
            seeds=expected_seeds,
            cv_fold_assignment_sha256=expected_fold_sha,
            hyperparams_sha256=expected_hp_sha,
            cold_features=list(meta["cold_features"]),
            hist_features=list(meta["hist_features"]),
            cv_cold_pred=np.array(data["cv_cold_pred"], dtype=np.float64),
            cv_cold_per_seed=np.array(data["cv_cold_per_seed"], dtype=np.float64),
            lto_cold_pred=np.array(data["lto_cold_pred"], dtype=np.float64),
            lto_cold_per_seed=np.array(data["lto_cold_per_seed"], dtype=np.float64),
            val_y_hat=np.array(data["val_y_hat"], dtype=np.float64),
            val_y_hat_per_seed=np.array(data["val_y_hat_per_seed"], dtype=np.float64),
            val_y_cold=np.array(data["val_y_cold"], dtype=np.float64),
            val_y_cold_per_seed=np.array(data["val_y_cold_per_seed"], dtype=np.float64),
            metrics=meta["metrics"],
            elapsed_seconds=float(meta["elapsed_seconds"]),
            anti_leakage=dict(meta.get("anti_leakage", {})),
        )


def run_controlled_ablation(
    df_internal: pd.DataFrame,
    backend: AblationBackend,
    *,
    config: AblationConfig | None = None,
    output_dir: Path | None = ABLATION_ARTIFACTS_DIR,
    max_workers: int = 1,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full 10-variant controlled ablation + diagnostics and persist all JSON/CSV artifacts."""
    t0 = time.monotonic()
    cfg = config if config is not None else AblationConfig()
    cpu_info = enforce_pure_cpu(max_threads=cfg.num_threads)

    assert_internal_only_dataframe(df_internal)
    check_al05_zero_era5_and_research(df_internal).raise_if_failed()

    splits = build_internal_splits(
        df_internal,
        n_cv_splits=cfg.n_cv_splits,
        strict_operational_cohorts=cfg.strict_operational_cohorts,
    )
    variants = build_ablation_matrix(
        include_subblock_diagnostics=cfg.include_subblock_diagnostics
    )

    fold_sha = str(splits["cv_fold_assignment_sha256"])
    hp_sha = cfg.hyperparams_fingerprint()
    results: dict[str, VariantEvalResult] = {}
    pending: list[VariantSpec] = []

    for spec in variants:
        cached = (
            _load_variant_cache(
                spec,
                Path(cache_dir),
                expected_seeds=tuple(cfg.seeds),
                expected_fold_sha=fold_sha,
                expected_hp_sha=hp_sha,
            )
            if cache_dir is not None
            else None
        )
        if cached is not None:
            results[spec.name] = cached
            if isinstance(backend, TP07DualHeadBackend):
                m = cached.metrics
                print(
                    f"[ablation] {spec.name:22s} (CACHED) | "
                    f"cv_cold={m['cv_cold_all']['mae']:.4f} djf={m['cv_cold_djf']['mae']:.4f} | "
                    f"lto_djf={m['lto_val_tibet_djf']['mae']:.4f} | "
                    f"val={m['val_core']['mae']:.4f} win={m['val_winter']['mae']:.4f} sum={m['val_summer']['mae']:.4f}",
                    flush=True,
                )
        else:
            pending.append(spec)

    if pending:
        if max_workers > 1 and isinstance(backend, TP07DualHeadBackend):
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=int(max_workers),
                mp_context=ctx,
                initializer=_init_parallel_worker,
                initargs=(
                    str(data_root),
                    cfg.n_cv_splits,
                    cfg.strict_operational_cohorts,
                    cfg.num_threads,
                    dict(backend.model_kwargs),
                ),
            ) as ex:
                fut_to_spec = {ex.submit(_run_parallel_variant, spec, cfg): spec for spec in pending}
                for fut in concurrent.futures.as_completed(fut_to_spec):
                    spec = fut_to_spec[fut]
                    res = fut.result()
                    results[spec.name] = res
                    if cache_dir is not None:
                        _save_variant_cache(res, Path(cache_dir))
        else:
            for spec in pending:
                res = evaluate_variant(df_internal, splits, spec, backend, cfg)
                results[spec.name] = res
                if cache_dir is not None:
                    _save_variant_cache(res, Path(cache_dir))
                if isinstance(backend, TP07DualHeadBackend):
                    m = res.metrics
                    print(
                        f"[ablation] {spec.name:22s} ({res.elapsed_seconds:6.1f}s) | "
                        f"cv_cold={m['cv_cold_all']['mae']:.4f} djf={m['cv_cold_djf']['mae']:.4f} | "
                        f"lto_djf={m['lto_val_tibet_djf']['mae']:.4f} | "
                        f"val={m['val_core']['mae']:.4f} win={m['val_winter']['mae']:.4f} sum={m['val_summer']['mae']:.4f}",
                        flush=True,
                    )

    # Restore canonical ordering
    results = {spec.name: results[spec.name] for spec in variants}

    pairwise, table_df = compute_ablation_bootstrap_table(
        df_internal, splits, results, config=cfg
    )
    decision = decide_block_retention(pairwise, min_gain_c=cfg.retention_min_gain_c)

    # Evaluate Selected variant directly if it wasn't one of the 10 factorial variants (e.g. 2 of 4 blocks)
    sel_name = str(decision["selected_variant_name"])
    sel_blocks = tuple(decision["retained_blocks"])
    if sel_name not in results:
        sel_spec = VariantSpec(
            name=sel_name,
            enabled_blocks=sel_blocks,
            is_diagnostic=False,
            is_core_factorial=False,
            description=f"Winning retained-block combination: {sel_name}.",
        )
        results[sel_name] = evaluate_variant(df_internal, splits, sel_spec, backend, cfg)

    # Add Selected vs Base and Selected vs Full comparisons
    extra_rows: list[dict[str, Any]] = []
    for key, base_n in (("selected_vs_base", "Base"), ("selected_vs_full", "Full")):
        if base_n in results and sel_name in results:
            comp = compare_variants_bootstrap(
                df_internal,
                splits,
                results[base_n],
                results[sel_name],
                cohorts=INTERNAL_COHORTS,
                draws=cfg.bootstrap_draws,
                seed=cfg.bootstrap_seed,
                week_freq=cfg.bootstrap_week_freq,
            )
            pairwise[key] = comp
            cand_m = results[sel_name].metrics
            for cname, st in comp.items():
                gain = st["gain"]
                ci_lo = st["ci_lo"]
                ci_hi = st["ci_hi"]
                extra_rows.append(
                    {
                        "comparison_key": key,
                        "comparison_type": key,
                        "baseline": base_n,
                        "variant": sel_name,
                        "block": "+".join(sel_blocks) if sel_blocks else "BASE",
                        "is_diagnostic": False,
                        "cohort": cname,
                        "n": st["n"],
                        "stations": st["stations"],
                        "cells": st["cells"],
                        "weeks": st["weeks"],
                        "draws": st["draws"],
                        "mae_base": st["mae_base"],
                        "mae_variant": st["mae_cand"],
                        "delta_mae": gain,
                        "delta_mae_pct": st["gain_pct"],
                        "ci_lo": ci_lo,
                        "ci_hi": ci_hi,
                        "improved_stations": st["improved"],
                        "worse_stations": st["worse"],
                        "tied_stations": st["tied"],
                        "seed_mae_range_variant": cand_m.get(cname, {}).get("seed_mae_range", np.nan),
                        "passes_gain_rule": bool(
                            np.isfinite(gain)
                            and np.isfinite(ci_lo)
                            and ci_lo > 0.0
                            and gain >= cfg.retention_min_gain_c
                        ),
                        "significant_regression": bool(np.isfinite(ci_hi) and ci_hi < 0.0),
                    }
                )
    if extra_rows:
        table_df = pd.concat([table_df, pd.DataFrame(extra_rows)], ignore_index=True)

    # Sub-block transparency diagnostics (d7_ifs_* audit + Block C summer/26-short coverage & MAE)
    df_val_core = df_internal.loc[splits["val_core_mask"]].reset_index(drop=True)
    subblock_sensitivity: dict[str, Any] = {
        "block_b_d7_ifs_audit": {
            "d7_ifs_excluded_from_default_block_b": True,
            "diag_vs_clean_block_b": pairwise.get("diag_B_plus_ifs_vs_Base+B", {}),
            "diag_vs_base": pairwise.get("diag_B_plus_ifs_vs_Base", {}),
            "diag_gfs_circ_only_vs_base": pairwise.get("diag_B_gfs_circ_only_vs_Base", {}),
            "diag_gfs_only_vs_base": pairwise.get("diag_B_gfs_only_vs_Base", {}),
        },
        "block_c_summer_and_26short_audit": {
            "coverage_by_cohort": _evaluate_block_c_summer_diagnostics(
                df_val_core, splits["val_submasks"]
            ),
            "add_C_summer_26short": {
                c: pairwise["add_C"].get(c, {})
                for c in ("val_summer", "val_summer_cold", "val_core_26short", "val_core_26short_summer")
            },
            "loo_C_summer_26short": {
                c: pairwise["loo_C"].get(c, {})
                for c in ("val_summer", "val_summer_cold", "val_core_26short", "val_core_26short_summer")
            },
            "diag_snow_only_vs_base": pairwise.get("diag_C_snow_only_vs_Base", {}),
        },
        "block_d_micro_vs_d8_detrended_audit": {
            "diag_d6_only_vs_base": pairwise.get("diag_D_d6_only_vs_Base", {}),
            "diag_d8_det_only_vs_base": pairwise.get("diag_D_d8_det_only_vs_Base", {}),
        },
    }
    decision["subblock_sensitivity"] = subblock_sensitivity

    summary: dict[str, Any] = {
        "schema_version": "tp07_m4_ablation_summary_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pure_cpu_env": cpu_info,
        "selection_scope": "internal_cv_and_val_core_only",
        "holdout_and_aws_excluded": True,
        "control_contract": {
            "seeds": list(cfg.seeds),
            "n_seeds": len(cfg.seeds),
            "cv_folds": cfg.n_cv_splits,
            "cv_fold_assignment_sha256": splits["cv_fold_assignment_sha256"],
            "hyperparams_sha256": cfg.hyperparams_fingerprint(),
            "hyperparams": dict(cfg.hyperparams),
            "num_threads": cfg.num_threads,
            "bootstrap_draws": cfg.bootstrap_draws,
            "bootstrap_seed": cfg.bootstrap_seed,
            "bootstrap_week_freq": cfg.bootstrap_week_freq,
            "retention_min_gain_c": cfg.retention_min_gain_c,
            "cohorts_evaluated": list(INTERNAL_COHORTS),
            "train_fit_rows": int(splits["train_fit_mask"].sum()),
            "train_fit_stations": int(df_internal.loc[splits["train_fit_mask"], "station_id"].nunique()),
            "val_core_rows": int(splits["val_core_mask"].sum()),
            "val_core_stations": int(df_internal.loc[splits["val_core_mask"], "station_id"].nunique()),
            "lto_train_rows": int(splits["lto_train_mask"].sum()),
            "lto_val_tibet_all_rows": int(splits["lto_val_tibet_all_mask"].sum()),
            "lto_val_tibet_djf_rows": int(splits["lto_val_tibet_djf_mask"].sum()),
        },
        "variants": {
            vname: {
                **res.spec.to_dict(),
                "seeds": list(res.seeds),
                "cv_fold_assignment_sha256": res.cv_fold_assignment_sha256,
                "hyperparams_sha256": res.hyperparams_sha256,
                "n_cold_features": len(res.cold_features),
                "n_hist_features": len(res.hist_features),
                "cold_features": res.cold_features,
                "hist_features": res.hist_features,
                "anti_leakage": res.anti_leakage,
                "metrics": res.metrics,
                "elapsed_seconds": res.elapsed_seconds,
            }
            for vname, res in results.items()
        },
        "pairwise_comparisons": pairwise,
        "subblock_diagnostics": subblock_sensitivity,
        "selected_blocks": decision["retained_blocks"],
        "dropped_blocks": decision["dropped_blocks"],
        "selected_variant_name": decision["selected_variant_name"],
        "decisions_summary": {
            b: {
                "decision": decision["per_block"][b]["decision"],
                "retained": decision["per_block"][b]["retained"],
                "rationale": decision["per_block"][b]["rationale"],
            }
            for b in ABLATION_BLOCKS
        },
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }

    # Governance self-audit via AL-01 ensuring ZERO forbidden cohort references in JSON artifacts
    train_df = df_internal.loc[splits["train_fit_mask"]]
    val_df = df_internal.loc[df_internal["split"].astype(str) == "val"]
    gov_audit_summary = check_al01_holdout_and_aws_isolation(
        train_df, val_df=val_df, governance_log=summary
    )
    gov_audit_summary.raise_if_failed()
    gov_audit_decision = check_al01_holdout_and_aws_isolation(
        train_df, val_df=val_df, governance_log=decision
    )
    gov_audit_decision.raise_if_failed()
    summary["al01_governance_audit"] = gov_audit_summary.to_dict()

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(summary, out / "ablation_summary.json")
        _atomic_write_csv(table_df, out / "ablation_table.csv")
        _atomic_write_json(decision, out / "block_retention_decision.json")

    return {
        "summary": summary,
        "decision": decision,
        "table": table_df,
        "results": results,
        "splits": splits,
    }


# ---------------------------------------------------------------------------
# Winning Model Freeze, Reload Determinism & SHA-256 Lock
# ---------------------------------------------------------------------------
def freeze_selected_model(
    df_internal: pd.DataFrame,
    backend: AblationBackend,
    selected_blocks: Sequence[str],
    *,
    config: AblationConfig | None = None,
    frozen_dir: Path = FROZEN_MODEL_DIR,
    extra_subblocks: Sequence[str] = (),
    excluded_subblocks: Sequence[str] = (),
    ablation_summary_path: Path | None = None,
    decision_path: Path | None = None,
) -> dict[str, Any]:
    """Train, verify reload parity (`max_abs_diff == 0.0`), anti-leakage audit, and SHA-256-freeze TP-0.7 Round 1."""
    t0 = time.monotonic()
    cfg = config if config is not None else AblationConfig()
    cpu_info = enforce_pure_cpu(max_threads=cfg.num_threads)

    assert_internal_only_dataframe(df_internal)
    al05_df = check_al05_zero_era5_and_research(df_internal)
    al05_df.raise_if_failed()

    splits = build_internal_splits(
        df_internal,
        n_cv_splits=cfg.n_cv_splits,
        strict_operational_cohorts=cfg.strict_operational_cohorts,
    )
    sel_tuple = tuple(sorted(set(selected_blocks), key=ABLATION_BLOCKS.index))
    if not sel_tuple:
        sel_name = "Base"
    elif len(sel_tuple) == len(ABLATION_BLOCKS):
        sel_name = "Full"
    elif len(sel_tuple) == 1:
        sel_name = f"Base+{sel_tuple[0]}"
    elif len(sel_tuple) == len(ABLATION_BLOCKS) - 1:
        missing_b = [b for b in ABLATION_BLOCKS if b not in sel_tuple][0]
        sel_name = f"Full-{missing_b}"
    else:
        sel_name = "Selected(" + "+".join(sel_tuple) + ")"

    spec = VariantSpec(
        name=sel_name,
        enabled_blocks=sel_tuple,
        extra_subblocks=tuple(extra_subblocks),
        excluded_subblocks=tuple(excluded_subblocks),
        is_diagnostic=False,
        is_core_factorial=False,
        description=f"Frozen TP-0.7 Round 1 model with blocks {list(sel_tuple)}.",
    )

    # 1. Fit winning model strictly on train_fit (ZERO val labels, ZERO holdout/test/AWS)
    train_fit_mask: np.ndarray = splits["train_fit_mask"]
    val_core_mask: np.ndarray = splits["val_core_mask"]
    train_fold_ids: np.ndarray = splits["train_fold_ids"]

    model = backend.fit_dual_head(
        df_internal,
        train_fit_mask,
        train_fold_ids,
        spec,
        seeds=cfg.seeds,
        hyperparams=cfg.hyperparams,
        num_threads=cfg.num_threads,
    )

    # 2. Extract and audit ALL features & Boosters against AL-03 / AL-04
    inspected = backend.extract_model_features_and_boosters(model)
    cold_features = list(inspected["cold_features"])
    hist_features = list(inspected["hist_features"])

    al03_feat = check_al03_cold_start_features(cold_features)
    al03_feat.raise_if_failed()
    for booster in inspected.get("cold_boosters", []):
        check_al03_cold_start_features(booster).raise_if_failed()

    al04_all = check_al04_global_age_and_timestamp_ban(
        list(dict.fromkeys([*cold_features, *hist_features])), df=df_internal
    )
    al04_all.raise_if_failed()
    for booster in inspected.get("hist_boosters", []):
        check_al04_global_age_and_timestamp_ban(booster).raise_if_failed()

    # 3. Predict in-memory on val_core BEFORE save
    pred_mem = backend.predict_dual_head(model, df_internal, val_core_mask)

    # 4. Clean destination and save model bundle
    dest_dir = Path(frozen_dir)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if dest_dir.exists():
        for child in list(dest_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        dest_dir.mkdir(parents=True, exist_ok=True)

    backend.save_model(model, dest_dir)

    # 5. Hash EVERY saved model file and write canonical GNU coreutils SHA256SUMS
    model_files = sorted(
        p
        for p in dest_dir.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS", "frozen_manifest.json")
    )
    if not model_files:
        raise RuntimeError(f"backend.save_model produced 0 files in {dest_dir}")

    sums_path = write_sha256sums(dest_dir, model_files, dest_dir / "SHA256SUMS")
    sums_digest = sha256_file(sums_path)

    # 6. Reload into a brand-new instance (verifying SHA-256!) and enforce exact 0.0 reload parity
    reloaded = backend.load_model(dest_dir)
    pred_disk = backend.predict_dual_head(reloaded, df_internal, val_core_mask)

    def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
        if aa.shape != bb.shape:
            raise RuntimeError(f"Reload shape mismatch: {aa.shape} != {bb.shape}")
        if not np.array_equal(np.isnan(aa), np.isnan(bb)):
            raise RuntimeError("Reload NaN mask mismatch")
        fin = np.isfinite(aa)
        return float(np.max(np.abs(aa[fin] - bb[fin]))) if np.any(fin) else 0.0

    y_hat_diff = _max_abs_diff(pred_mem["y_hat"], pred_disk["y_hat"])
    y_cold_diff = _max_abs_diff(pred_mem["y_cold"], pred_disk["y_cold"])
    y_hat_seed_diff = _max_abs_diff(pred_mem["y_hat_per_seed"], pred_disk["y_hat_per_seed"])
    y_cold_seed_diff = _max_abs_diff(pred_mem["y_cold_per_seed"], pred_disk["y_cold_per_seed"])
    per_seed_diff = max(y_hat_seed_diff, y_cold_seed_diff)

    if max(y_hat_diff, y_cold_diff, per_seed_diff) != 0.0:
        raise RuntimeError(
            f"Frozen model reload parity FAILED (must be exact 0.0): "
            f"y_hat={y_hat_diff:.3e}, y_cold={y_cold_diff:.3e}, per_seed={per_seed_diff:.3e}"
        )

    # 7. Compute internal validation metrics (strictly val_core — zero holdout/test/AWS)
    df_val_core = df_internal.loc[val_core_mask].reset_index(drop=True)
    val_metrics: dict[str, Any] = {}
    for cname, mask in splits["val_submasks"].items():
        val_metrics[cname] = _score_prediction_on_subset(
            df_val_core.loc[mask],
            pred_disk["y_hat"][mask],
            pred_disk["y_hat_per_seed"][:, mask],
        )
    for base_c, cold_c in (
        ("val_core", "val_core_cold"),
        ("val_winter", "val_winter_cold"),
        ("val_summer", "val_summer_cold"),
    ):
        mask = splits["val_submasks"][base_c]
        val_metrics[cold_c] = _score_prediction_on_subset(
            df_val_core.loc[mask],
            pred_disk["y_cold"][mask],
            pred_disk["y_cold_per_seed"][:, mask],
        )

    files_map: dict[str, dict[str, Any]] = {}
    for fp in model_files:
        rel = fp.relative_to(dest_dir).as_posix()
        files_map[rel] = {
            "size_bytes": int(fp.stat().st_size),
            "sha256": sha256_file(fp),
        }

    dual_head_bundle_sha256: str | None = None
    inner_manifest_path = dest_dir / "manifest.json"
    if inner_manifest_path.is_file():
        inner_m = json.loads(inner_manifest_path.read_text(encoding="utf-8"))
        if "bundle_sha256" in inner_m:
            dual_head_bundle_sha256 = str(inner_m["bundle_sha256"])

    train_sub = df_internal.loc[train_fit_mask]
    train_df = train_sub
    val_df = df_internal.loc[df_internal["split"].astype(str) == "val"]

    ablation_refs: dict[str, Any] = {}
    if ablation_summary_path is not None and Path(ablation_summary_path).is_file():
        ablation_refs["ablation_summary_path"] = str(Path(ablation_summary_path))
        ablation_refs["ablation_summary_sha256"] = sha256_file(Path(ablation_summary_path))
    if decision_path is not None and Path(decision_path).is_file():
        ablation_refs["block_retention_decision_path"] = str(Path(decision_path))
        ablation_refs["block_retention_decision_sha256"] = sha256_file(Path(decision_path))

    manifest: dict[str, Any] = {
        "schema_version": "tp07_round1_frozen_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": "tp07_round1",
        "model_dir": str(dest_dir.resolve()),
        "pure_cpu_env": cpu_info,
        "selection_scope": "internal_cv_and_val_core_only",
        "holdout_and_aws_excluded": True,
        "selected_blocks": list(sel_tuple),
        "dropped_blocks": [b for b in ABLATION_BLOCKS if b not in sel_tuple],
        "selected_block_registry_keys": [BLOCK_METADATA[b]["registry_key"] for b in sel_tuple],
        "selected_variant_name": sel_name,
        "extra_subblocks": list(spec.extra_subblocks),
        "excluded_subblocks": list(spec.excluded_subblocks),
        "seeds": list(cfg.seeds),
        "n_seeds": len(cfg.seeds),
        "cv_folds": cfg.n_cv_splits,
        "cv_fold_assignment_sha256": splits["cv_fold_assignment_sha256"],
        "hyperparams_sha256": cfg.hyperparams_fingerprint(),
        "hyperparams": dict(cfg.hyperparams),
        "cold_features": cold_features,
        "hist_features": hist_features,
        "n_cold_features": len(cold_features),
        "n_hist_features": len(hist_features),
        "train_rows": int(len(train_sub)),
        "train_stations": int(train_sub["station_id"].nunique()),
        "train_valid_max_utc": str(to_utc_ns(train_sub["forecast_valid_time"]).max()),
        "reload_parity": {
            "checked_cohort": "val_core",
            "n_rows_checked": int(len(df_val_core)),
            "y_hat_max_abs_diff": y_hat_diff,
            "y_cold_max_abs_diff": y_cold_diff,
            "per_seed_max_abs_diff": per_seed_diff,
            "exact_zero_parity": True,
        },
        "internal_val_metrics": val_metrics,
        "ablation_provenance": ablation_refs,
        "sha256sums_path": "SHA256SUMS",
        "sha256sums_digest": sums_digest,
        "dual_head_bundle_sha256": dual_head_bundle_sha256,
        "bundle_sha256": dual_head_bundle_sha256 if dual_head_bundle_sha256 is not None else sums_digest,
        "model_artifact_sha256": sums_digest,
        "file_count": len(files_map),
        "total_bytes": int(sum(v["size_bytes"] for v in files_map.values())),
        "files": files_map,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }

    al01_gov = check_al01_holdout_and_aws_isolation(
        train_df, val_df=val_df, governance_log=manifest
    )
    al01_gov.raise_if_failed()

    manifest["anti_leakage_checks"] = {
        "AL-01": al01_gov.to_dict(),
        "AL-03": al03_feat.to_dict(),
        "AL-04": al04_all.to_dict(),
        "AL-05": al05_df.to_dict(),
    }

    _atomic_write_json(manifest, dest_dir / "frozen_manifest.json")
    return manifest


def verify_frozen_model_manifest(frozen_dir: Path = FROZEN_MODEL_DIR) -> dict[str, Any]:
    """Cryptographically verify `frozen_manifest.json` and `SHA256SUMS` inside a frozen model dir."""
    root = Path(frozen_dir)
    manifest_path = root / "frozen_manifest.json"
    sums_path = root / "SHA256SUMS"

    violations: list[str] = []
    if not manifest_path.is_file():
        return {"passed": False, "violations": [f"Missing {manifest_path}"], "checked_files": 0}
    if not sums_path.is_file():
        return {"passed": False, "violations": [f"Missing {sums_path}"], "checked_files": 0}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sums_sha = sha256_file(sums_path)
    expected_sums_sha = str(manifest.get("sha256sums_digest", "")).lower()
    if actual_sums_sha != expected_sums_sha:
        violations.append(
            f"SHA256SUMS digest mismatch: actual={actual_sums_sha} != manifest={expected_sums_sha}"
        )

    parsed = parse_sha256sums(sums_path)
    sums_map = {rel: digest for digest, rel in parsed}
    manifest_files = manifest.get("files", {})

    if set(sums_map.keys()) != set(manifest_files.keys()):
        violations.append(
            f"File list mismatch between SHA256SUMS and frozen_manifest.json: "
            f"only_in_sums={sorted(set(sums_map) - set(manifest_files))}, "
            f"only_in_manifest={sorted(set(manifest_files) - set(sums_map))}"
        )

    on_disk = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS", "frozen_manifest.json")
    }
    extra_on_disk = sorted(on_disk - set(manifest_files.keys()))
    if extra_on_disk:
        violations.append(f"Untracked files in frozen model directory: {extra_on_disk}")

    checked = 0
    for rel, meta in sorted(manifest_files.items()):
        fp = root / rel
        if not fp.is_file():
            violations.append(f"Missing frozen file: {rel}")
            continue
        checked += 1
        actual_size = int(fp.stat().st_size)
        exp_size = int(meta["size_bytes"])
        if actual_size != exp_size:
            violations.append(f"Size mismatch on {rel}: {actual_size} != {exp_size}")
        actual_sha = sha256_file(fp)
        exp_sha = str(meta["sha256"]).lower()
        if actual_sha != exp_sha:
            violations.append(f"SHA-256 mismatch on {rel}: {actual_sha} != {exp_sha}")
        if sums_map.get(rel) != actual_sha:
            violations.append(f"SHA256SUMS mismatch on {rel}")

    if not manifest.get("reload_parity", {}).get("exact_zero_parity", False):
        violations.append("Manifest does not certify exact_zero_parity == True")
    if int(manifest.get("n_seeds", 0)) < 5:
        violations.append(f"Manifest n_seeds={manifest.get('n_seeds')} < 5")

    return {
        "passed": len(violations) == 0,
        "checked_files": checked,
        "sha256sums_digest": actual_sums_sha,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Default Production Backend Adapter (aligned 1:1 with tp07.models)
# ---------------------------------------------------------------------------
def _map_subblocks_to_m3(subblocks: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for sb in subblocks:
        key = str(sb).strip()
        if key not in _SUBBLOCK_TO_M3_KEYS:
            raise ValueError(f"Unknown ablation subblock {sb!r}; valid={sorted(_SUBBLOCK_TO_M3_KEYS)}")
        out.extend(_SUBBLOCK_TO_M3_KEYS[key])
    return tuple(dict.fromkeys(out))


class TP07DualHeadBackend:
    """Production adapter connecting the controlled ablation runner to `TP07DualHeadModel`."""

    def __init__(self, *, model_kwargs: Mapping[str, Any] | None = None) -> None:
        self.model_kwargs = dict(model_kwargs) if model_kwargs is not None else {}

    @staticmethod
    def _import_models() -> tuple[Any, Any, Any]:
        from tp07.models import cold_head, dual_head, features

        return dual_head, cold_head, features

    def _resolve_m3_block_kwargs(self, spec: VariantSpec) -> dict[str, Any]:
        return {
            "blocks": tuple(spec.enabled_blocks),
            "disabled_subblocks": _map_subblocks_to_m3(spec.excluded_subblocks),
            "extra_subblocks": _map_subblocks_to_m3(spec.extra_subblocks),
        }

    def _build_model_kwargs(
        self,
        spec: VariantSpec,
        *,
        seeds: Sequence[int],
        hyperparams: Mapping[str, Any],
        num_threads: int,
        n_folds: int = DEFAULT_CV_SPLITS,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "seeds": tuple(int(s) for s in seeds),
            "n_folds": int(n_folds),
            "ensemble_mode": "full_refit",
            "prior_mode": "adaptive",
            "prior_use_weather_aux": "auto",
            "ewma_half_life_days": 21.0,
            "gate_k": 2.0,
            "history_dropout_rate": 0.40,
            "cold_loss": "huber",
            "hist_loss": "gated_huber",
            "cold_aux_dropout_prob": 0.20,
            "cold_model_subset_dropout_prob": 0.20,
            "num_threads": int(num_threads),
        }
        kw.update(self.model_kwargs)
        kw.update(self._resolve_m3_block_kwargs(spec))
        if hyperparams:
            hp = dict(hyperparams)
            if "cold_params" in hp or "hist_params" in hp:
                kw.update(hp)
            else:
                kw["cold_params"] = hp
                kw["hist_params"] = hp
        return kw

    def get_feature_lists(
        self,
        df: pd.DataFrame,
        spec: VariantSpec,
    ) -> tuple[list[str], list[str]]:
        _, _, features_mod = self._import_models()
        bkw = self._resolve_m3_block_kwargs(spec)
        cold_cols = features_mod.get_feature_columns("cold", **bkw)
        hist_cols = features_mod.get_feature_columns("hist", **bkw)
        return list(cold_cols), list(hist_cols)

    def fit_dual_head_and_eval_cv_val(
        self,
        df_internal: pd.DataFrame,
        train_mask: np.ndarray,
        val_mask: np.ndarray,
        fold_ids_train: np.ndarray,
        spec: VariantSpec,
        *,
        seeds: Sequence[int],
        hyperparams: Mapping[str, Any],
        num_threads: int,
    ) -> dict[str, np.ndarray]:
        """Single unified `TP07DualHeadModel.fit` producing BOTH exact GKF OOF CV and val_core preds."""
        dual_head_mod, _, _ = self._import_models()
        n_folds = int(len(np.unique(fold_ids_train)))
        kw = self._build_model_kwargs(
            spec,
            seeds=seeds,
            hyperparams=hyperparams,
            num_threads=num_threads,
            n_folds=n_folds,
        )
        model = dual_head_mod.TP07DualHeadModel(**kw)
        model.fit(df_internal, fit_mask=train_mask)

        # Verify bit-for-bit fold identity against controlled split contract
        assert model.oof_predictions_ is not None
        actual_folds = model.oof_predictions_["fold_id"].to_numpy(dtype=np.int32)
        if not np.array_equal(actual_folds, np.asarray(fold_ids_train, dtype=np.int32)):
            raise AssertionError(f"{spec.name}: TP07DualHeadModel fold_ids diverged from controlled CV contract!")

        # Audit every fitted Booster directly
        inspected = self.extract_model_features_and_boosters(model)
        for b in inspected["cold_boosters"]:
            check_al03_cold_start_features(b).raise_if_failed()
        for b in inspected["hist_boosters"]:
            check_al04_global_age_and_timestamp_ban(b).raise_if_failed()

        cv_pred = model.oof_predictions_["y_cold_oof"].to_numpy(dtype=np.float64)
        cv_per_seed = np.vstack(
            [model.oof_predictions_[f"cold_oof_seed_{s}"].to_numpy(dtype=np.float64) for s in model.seeds]
        )

        val_preds = self.predict_dual_head(model, df_internal, val_mask)
        return {
            "cv_pred": cv_pred,
            "cv_per_seed": cv_per_seed,
            **val_preds,
        }

    def fit_predict_cold_cv(
        self,
        df_train_fit: pd.DataFrame,
        fold_ids: np.ndarray,
        spec: VariantSpec,
        *,
        seeds: Sequence[int],
        hyperparams: Mapping[str, Any],
        num_threads: int,
    ) -> dict[str, np.ndarray]:
        dual_head_mod, cold_head_mod, features_mod = self._import_models()
        bkw = self._resolve_m3_block_kwargs(spec)
        use_wx = "A" in spec.enabled_blocks
        prior = dual_head_mod._instantiate_adaptive_prior(use_weather_aux=use_wx)
        prior.fit(df_train_fit)
        fc_mat, dz_mat = features_mod.extract_model_matrices(df_train_fit)
        y_prior, adj_mat, gamma_eff = dual_head_mod._evaluate_prior_on_wide(
            prior, df_train_fit, fc_mat, dz_mat, use_weather_aux=use_wx
        )
        X_cold = features_mod.build_cold_feature_matrix(
            df_train_fit,
            adjusted_mat=adj_mat,
            y_prior_adapt=y_prior,
            gamma_eff=gamma_eff,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
            **bkw,
        )
        obs = pd.to_numeric(df_train_fit["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
        w = cold_head_mod.compute_cell_weights(df_train_fit)
        cold = cold_head_mod.ColdStartHead(
            seeds=tuple(int(s) for s in seeds),
            n_folds=int(len(np.unique(fold_ids))),
            ensemble_mode="full_refit",
            loss=self.model_kwargs.get("cold_loss", "huber"),
            num_threads=int(num_threads),
            lgb_params=dict(hyperparams) if hyperparams else None,
            **bkw,
        )
        cold.fit(
            df_train_fit,
            X_cold,
            obs - y_prior,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
            adjusted_mat=adj_mat,
            y_prior_adapt=y_prior,
            gamma_eff=gamma_eff,
            fold_ids=fold_ids,
            sample_weights=w,
        )
        assert cold.oof_residual_ is not None and cold.oof_residual_per_seed_ is not None
        pred = y_prior + cold.oof_residual_
        per_seed = (y_prior[:, None] + cold.oof_residual_per_seed_).T
        return {"pred": pred, "per_seed": per_seed}

    def fit_predict_lto_cold(
        self,
        df_lto_train: pd.DataFrame,
        df_lto_eval: pd.DataFrame,
        spec: VariantSpec,
        *,
        seeds: Sequence[int],
        hyperparams: Mapping[str, Any],
        num_threads: int,
    ) -> dict[str, np.ndarray]:
        """Fit AdaptiveLapsePrior + ColdStartHead strictly on non-Tibet train_fit and predict Tibet val."""
        dual_head_mod, cold_head_mod, features_mod = self._import_models()
        bkw = self._resolve_m3_block_kwargs(spec)
        use_wx = "A" in spec.enabled_blocks

        # Fit fresh AdaptiveLapsePrior strictly on non-Tibet stations
        prior = dual_head_mod._instantiate_adaptive_prior(use_weather_aux=use_wx)
        prior.fit(df_lto_train)

        fc_tr, dz_tr = features_mod.extract_model_matrices(df_lto_train)
        y_prior_tr, adj_tr, gamma_tr = dual_head_mod._evaluate_prior_on_wide(
            prior, df_lto_train, fc_tr, dz_tr, use_weather_aux=use_wx
        )
        X_tr = features_mod.build_cold_feature_matrix(
            df_lto_train,
            adjusted_mat=adj_tr,
            y_prior_adapt=y_prior_tr,
            gamma_eff=gamma_tr,
            fc_mat=fc_tr,
            dz_mat=dz_tr,
            **bkw,
        )
        obs_tr = pd.to_numeric(df_lto_train["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
        folds_tr = cold_head_mod.make_station_group_folds(df_lto_train, n_folds=DEFAULT_CV_SPLITS)
        w_tr = cold_head_mod.compute_cell_weights(df_lto_train)

        cold = cold_head_mod.ColdStartHead(
            seeds=tuple(int(s) for s in seeds),
            n_folds=DEFAULT_CV_SPLITS,
            ensemble_mode="full_refit",
            loss=self.model_kwargs.get("cold_loss", "huber"),
            aux_dropout_prob=self.model_kwargs.get("cold_aux_dropout_prob", 0.20),
            model_subset_dropout_prob=self.model_kwargs.get("cold_model_subset_dropout_prob", 0.20),
            num_threads=int(num_threads),
            lgb_params=dict(hyperparams) if hyperparams else None,
            **bkw,
        )
        cold.fit(
            df_lto_train,
            X_tr,
            obs_tr - y_prior_tr,
            fc_mat=fc_tr,
            dz_mat=dz_tr,
            adjusted_mat=adj_tr,
            y_prior_adapt=y_prior_tr,
            gamma_eff=gamma_tr,
            fold_ids=folds_tr,
            sample_weights=w_tr,
        )

        # Predict strictly cold-start on unseen Tibet stations in val_core
        fc_ev, dz_ev = features_mod.extract_model_matrices(df_lto_eval)
        y_prior_ev, adj_ev, gamma_ev = dual_head_mod._evaluate_prior_on_wide(
            prior, df_lto_eval, fc_ev, dz_ev, use_weather_aux=use_wx
        )
        X_ev = features_mod.build_cold_feature_matrix(
            df_lto_eval,
            adjusted_mat=adj_ev,
            y_prior_adapt=y_prior_ev,
            gamma_eff=gamma_ev,
            fc_mat=fc_ev,
            dz_mat=dz_ev,
            **bkw,
        )
        res_ps = cold.predict_per_seed(X_ev)  # shape (N_eval, S)
        pred_ps = (y_prior_ev[:, None] + res_ps).T  # shape (S, N_eval)
        return {"pred": pred_ps.mean(axis=0), "per_seed": pred_ps}

    def fit_dual_head(
        self,
        df_internal: pd.DataFrame,
        train_mask: np.ndarray,
        fold_ids_train: np.ndarray,
        spec: VariantSpec,
        *,
        seeds: Sequence[int],
        hyperparams: Mapping[str, Any],
        num_threads: int,
    ) -> Any:
        dual_head_mod, _, _ = self._import_models()
        n_folds = int(len(np.unique(fold_ids_train)))
        kw = self._build_model_kwargs(
            spec,
            seeds=seeds,
            hyperparams=hyperparams,
            num_threads=num_threads,
            n_folds=n_folds,
        )
        model = dual_head_mod.TP07DualHeadModel(**kw)
        model.fit(df_internal, fit_mask=train_mask)
        return model

    def predict_dual_head(
        self,
        model: Any,
        df_internal: pd.DataFrame,
        eval_mask: np.ndarray,
    ) -> dict[str, np.ndarray]:
        comp = model.predict_components(df_internal)
        sub = comp.loc[eval_mask]
        y_hat = sub["y_hat"].to_numpy(dtype=np.float64)
        y_cold = sub["y_cold"].to_numpy(dtype=np.float64)
        y_hat_ps = np.vstack([sub[f"seed_{s}"].to_numpy(dtype=np.float64) for s in model.seeds])
        y_cold_ps = np.vstack([sub[f"cold_seed_{s}"].to_numpy(dtype=np.float64) for s in model.seeds])
        return {
            "y_hat": y_hat,
            "y_hat_per_seed": y_hat_ps,
            "y_cold": y_cold,
            "y_cold_per_seed": y_cold_ps,
        }

    def save_model(self, model: Any, out_dir: Path) -> Path:
        model.save(out_dir)
        return Path(out_dir)

    def load_model(self, model_dir: Path) -> Any:
        dual_head_mod, _, _ = self._import_models()
        return dual_head_mod.TP07DualHeadModel.load(model_dir, verify_sha256=True)

    def extract_model_features_and_boosters(self, model: Any) -> dict[str, Any]:
        cold_boosters = [
            b
            for blist in getattr(model.cold_head_, "boosters_", {}).values()
            for b in blist
        ]
        hist_boosters = [
            b
            for blist in getattr(model.hist_head_, "boosters_", {}).values()
            for b in blist
        ]
        return {
            "cold_features": list(model.cold_features),
            "hist_features": list(model.hist_features),
            "cold_boosters": cold_boosters,
            "hist_boosters": hist_boosters,
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Execute full controlled 4-block ablation on internal train+val and freeze winning model."""
    import argparse

    parser = argparse.ArgumentParser(description="TP-0.7 Controlled 4-Block v1.1 Ablation & Freeze")
    parser.add_argument("--parallel", action="store_true", help="Use 2 parallel workers (num_threads=2 each)")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional scratch dir for resumable variant cache")
    parser.add_argument(
        "--populate-only",
        type=str,
        default=None,
        help="Comma-separated variant names to compute and store into --cache-dir without finalizing",
    )
    parser.add_argument("--skip-freeze", action="store_true", help="Run ablation & decision only (skip model freeze)")
    args = parser.parse_args()

    max_workers = 2 if args.parallel else 1
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    enforce_pure_cpu(max_threads=DEFAULT_NUM_THREADS)
    print(
        f"[ablation] Loading strictly internal train+val v1.1 wide panel "
        f"(max_workers={max_workers}, cache_dir={cache_dir})...",
        flush=True,
    )
    df_internal = load_internal_ablation_data()
    backend = TP07DualHeadBackend()
    cfg = AblationConfig()

    if args.populate_only:
        if cache_dir is None:
            raise ValueError("--populate-only requires --cache-dir")
        wanted = [v.strip() for v in args.populate_only.split(",") if v.strip()]
        all_specs = {s.name: s for s in build_ablation_matrix(include_subblock_diagnostics=True)}
        missing_names = [n for n in wanted if n not in all_specs]
        if missing_names:
            raise ValueError(f"Unknown variant names: {missing_names}")
        splits = build_internal_splits(
            df_internal,
            n_cv_splits=cfg.n_cv_splits,
            strict_operational_cohorts=cfg.strict_operational_cohorts,
        )
        fold_sha = str(splits["cv_fold_assignment_sha256"])
        hp_sha = cfg.hyperparams_fingerprint()
        pending: list[VariantSpec] = []
        for n in wanted:
            spec = all_specs[n]
            if (
                _load_variant_cache(
                    spec,
                    cache_dir,
                    expected_seeds=tuple(cfg.seeds),
                    expected_fold_sha=fold_sha,
                    expected_hp_sha=hp_sha,
                )
                is not None
            ):
                print(f"[ablation] {spec.name:22s} (already cached)", flush=True)
            else:
                pending.append(spec)
        if pending:
            if max_workers > 1:
                ctx = multiprocessing.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=ctx,
                    initializer=_init_parallel_worker,
                    initargs=(
                        str(DEFAULT_DATA_ROOT),
                        cfg.n_cv_splits,
                        cfg.strict_operational_cohorts,
                        cfg.num_threads,
                        dict(backend.model_kwargs),
                    ),
                ) as ex:
                    fut_to_spec = {ex.submit(_run_parallel_variant, s, cfg): s for s in pending}
                    for fut in concurrent.futures.as_completed(fut_to_spec):
                        _save_variant_cache(fut.result(), cache_dir)
            else:
                for spec in pending:
                    res = evaluate_variant(df_internal, splits, spec, backend, cfg)
                    _save_variant_cache(res, cache_dir)
        print(f"[ablation] Batch complete ({len(wanted)} variants verified in {cache_dir}).", flush=True)
        return

    run_res = run_controlled_ablation(
        df_internal,
        backend,
        config=cfg,
        output_dir=ABLATION_ARTIFACTS_DIR,
        max_workers=max_workers,
        cache_dir=cache_dir,
    )
    decision = run_res["decision"]
    print(
        f"[ablation] Retention decision: retained={decision['retained_blocks']}, "
        f"dropped={decision['dropped_blocks']}, selected={decision['selected_variant_name']}",
        flush=True,
    )
    if args.skip_freeze:
        return

    print(f"[ablation] Freezing winning model into {FROZEN_MODEL_DIR}...", flush=True)
    manifest = freeze_selected_model(
        df_internal,
        backend,
        decision["retained_blocks"],
        config=cfg,
        frozen_dir=FROZEN_MODEL_DIR,
        extra_subblocks=decision.get("selected_extra_subblocks", ()),
        excluded_subblocks=decision.get("selected_excluded_subblocks", ()),
        ablation_summary_path=ABLATION_ARTIFACTS_DIR / "ablation_summary.json",
        decision_path=ABLATION_ARTIFACTS_DIR / "block_retention_decision.json",
    )
    verify = verify_frozen_model_manifest(FROZEN_MODEL_DIR)
    if not verify["passed"]:
        raise RuntimeError(f"Frozen model verification failed: {verify['violations']}")

    print(
        json.dumps(
            {
                "selected_blocks": decision["retained_blocks"],
                "dropped_blocks": decision["dropped_blocks"],
                "selected_variant_name": decision["selected_variant_name"],
                "frozen_model_dir": str(FROZEN_MODEL_DIR),
                "model_artifact_sha256": manifest["model_artifact_sha256"],
                "dual_head_bundle_sha256": manifest["dual_head_bundle_sha256"],
                "reload_parity": manifest["reload_parity"],
                "verify_passed": verify["passed"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

