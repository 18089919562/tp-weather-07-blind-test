"""Shared paths, constants, pure-CPU runtime enforcement, and atomic I/O helpers for `tp07_eval`.

STRICT READ-ONLY ISOLATION:
- Never re-exports `tp07.common.constants.ARTIFACTS_ROOT` (which points to legacy `/home/antigravity/tp_weather_07/artifacts`).
- All outputs are enforced by `assert_safe_output_path` to stay under `/home/antigravity/tp_weather_07_eval/artifacts/`
  (or `docs/` when explicitly permitted, or system temp directories during tests).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tp07.common.checksums import write_sha256sums
from tp07.common.constants import (
    BASELINE_TP06_DIR,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    BOOTSTRAP_WEEK_FREQ,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    D4_D8_REPO_ROOT,
    DEFAULT_D1_D3_ROOT,
    DEFAULT_DATA_ROOT,
    DEFAULT_STAGING_ROOT,
    DEFAULT_TP06_ROOT,
    DEFAULT_V11_ROOT,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    GAMMA_MAX,
    GAMMA_MIN,
    GATE1_INIT_CYCLES,
    GATE1_LEADS,
    GATE1_MIN_MODELS,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    MASTER_STATIONS_CSV_PATH,
    MODEL_NAME_TO_SHORT,
    OPERATIONAL_STRICT_V11_PATH,
    RESEARCH_AWS_30_IDS,
    RESEARCH_AWS_GE4500_18_IDS,
    RESEARCH_AWS_GE5000_9_IDS,
    RESEARCH_AWS_PAIRS_V11_PATH,
    RESEARCH_AWS_STATIONS_V11_PATH,
    SHORT_TO_MODEL_NAME,
    TEST_VALID_MIN_UTC,
    TIBET_14_IDS,
    TIBET_SUMMER_6_IDS,
    TIBET_TRAIN_ONLY_4_IDS,
    TIBET_WINTER_4_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS,
    TP06_PRIOR_WEIGHTS_ARRAY,
    TRAIN_VALID_MAX_UTC,
    VAL_INIT_MIN_UTC,
    VAL_VALID_MIN_UTC,
    WIN_RATE_TOL,
    WINTER_2526_END_UTC,
    WINTER_2526_START_UTC,
)
from tp07.common.runtime import (
    assert_cpu_only_env,
    assert_lgb_cpu_params,
    enforce_pure_cpu as _tp07_enforce_pure_cpu,
    to_days_float,
    to_utc_ns,
)

# ---------------------------------------------------------------------------
# Read-Only Canonical Legacy Paths (NEVER write here!)
# ---------------------------------------------------------------------------
WORKSPACE_PARENT: Path = Path("/home/antigravity")
LEGACY_TP07_ROOT: Path = Path("/home/antigravity/tp_weather_07")
LEGACY_TP07_SRC_DIR: Path = LEGACY_TP07_ROOT / "src"
LEGACY_TP07_VENV_BIN: Path = LEGACY_TP07_ROOT / ".venv" / "bin"
LEGACY_TP07_VENV_SITE_PACKAGES: Path = LEGACY_TP07_ROOT / ".venv" / "lib" / "python3.12" / "site-packages"
LEGACY_TP07_ARTIFACTS_ROOT: Path = LEGACY_TP07_ROOT / "artifacts"
FROZEN_MODEL_DIR: Path = LEGACY_TP07_ARTIFACTS_ROOT / "models" / "tp07_round1_frozen"
FROZEN_PRIOR_PATH: Path = FROZEN_MODEL_DIR / "prior" / "adaptive_lapse.json"
LEGACY_GATE1_DIR: Path = LEGACY_TP07_ARTIFACTS_ROOT / "gate1"
LEGACY_LOCKED_PREDICTIONS_PATH: Path = LEGACY_GATE1_DIR / "locked_predictions.parquet"
LEGACY_LOCKED_LTO_PATH: Path = LEGACY_GATE1_DIR / "locked_lto_predictions.parquet"
LEGACY_LOCKED_AWS_PAIRS_PATH: Path = LEGACY_GATE1_DIR / "locked_aws_pairs_predictions.parquet"
LEGACY_LOCKED_AWS_SLOTS_PATH: Path = LEGACY_GATE1_DIR / "locked_aws_slots_predictions.parquet"
LEGACY_PATH_CLITE_DIR: Path = LEGACY_TP07_ARTIFACTS_ROOT / "path_clite"

# ---------------------------------------------------------------------------
# Isolated New Evaluation Workspace Output Roots
# ---------------------------------------------------------------------------
EVAL_ROOT: Path = Path("/home/antigravity/tp_weather_07_eval")
EVAL_SRC_ROOT: Path = EVAL_ROOT / "src"
EVAL_ARTIFACTS_ROOT: Path = EVAL_ROOT / "artifacts"
FAIR_BASELINE_DIR: Path = EVAL_ARTIFACTS_ROOT / "fair_baseline"
EXT_T2M_DIR: Path = EVAL_ARTIFACTS_ROOT / "ext_t2m"
EXT_DATA_CACHE_DIR: Path = EVAL_ARTIFACTS_ROOT / "ext_data_cache"
EXT_VARS_DIR: Path = EVAL_ARTIFACTS_ROOT / "ext_vars"
OFFICIAL_PP_DIR: Path = EVAL_ARTIFACTS_ROOT / "official_pp"
PATH_CLITE_V2_DIR: Path = EVAL_ARTIFACTS_ROOT / "path_clite_v2"
EVAL_DOCS_DIR: Path = EVAL_ROOT / "docs"

# Strictly protected paths that NO eval writer may ever touch
FORBIDDEN_WRITE_ROOTS: tuple[Path, ...] = (
    LEGACY_TP07_ROOT.resolve(),
    D4_D8_REPO_ROOT.resolve(),
)
FORBIDDEN_WRITE_FILES: tuple[Path, ...] = (
    (WORKSPACE_PARENT / "PROJECT.md").resolve(),
    (WORKSPACE_PARENT / "TEST_INFRA.md").resolve(),
    (WORKSPACE_PARENT / "TEST_READY.md").resolve(),
    (EVAL_ROOT / "PROJECT.md").resolve(),
    (EVAL_ROOT / "TEST_INFRA.md").resolve(),
    (EVAL_ROOT / "TEST_READY.md").resolve(),
)

# ---------------------------------------------------------------------------
# Evaluation Protocol Constants
# ---------------------------------------------------------------------------
DEFAULT_MAX_THREADS: int = 2
ADAPT_LAPSE_DJF_GAMMA: float = 0.0022
ADAPT_LAPSE_OTHER_GAMMA: float = 0.0050
DEFAULT_FUTURE_CANARY_CUT_UTC: str = "2025-11-30T00:00:00Z"

BIG3_MODELS: tuple[str, ...] = ("AIFS", "IFS", "GFS")
SPARSE_SECONDARY_MODELS: tuple[str, ...] = ("AENS", "AI_GFS", "G_ENS", "GRAPHCAST", "FCN")

AWS_STRATA_ORDER: tuple[str, ...] = (
    "aws_all",
    "aws_all_ge4500",
    "aws_all_ge5000",
    "aws_all_djf",
    "aws_all_djf_ge4500",
    "aws_all_djf_ge5000",
    "aws_all_djf_ridge",
    "aws_all_djf_valley",
    "aws_g1",
    "aws_g1_ge4500",
    "aws_g1_ge5000",
    "aws_g1_djf",
    "aws_g1_djf_ge4500",
    "aws_g1_djf_ge5000",
    "aws_g1_djf_ridge",
    "aws_g1_djf_valley",
)


# ---------------------------------------------------------------------------
# Runtime & Write-Boundary Guards
# ---------------------------------------------------------------------------
def enforce_pure_cpu(
    max_threads: int | None = DEFAULT_MAX_THREADS,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Enforce deterministic pure-CPU runtime and zero bytecode writes into read-only paths."""
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    info = dict(_tp07_enforce_pure_cpu(max_threads=max_threads, strict=strict))
    info["dont_write_bytecode"] = True
    return info


def assert_safe_output_path(
    path: Path | str,
    *,
    allow_tmp: bool = True,
    allow_docs: bool = False,
) -> Path:
    """Resolve `path` and raise `PermissionError` if it targets any forbidden or external location."""
    resolved = Path(path).resolve()

    for forbidden_root in FORBIDDEN_WRITE_ROOTS:
        if resolved == forbidden_root or resolved.is_relative_to(forbidden_root):
            raise PermissionError(
                f"Write blocked: {resolved} lies inside read-only red-line directory {forbidden_root}"
            )
    for forbidden_file in FORBIDDEN_WRITE_FILES:
        if resolved == forbidden_file:
            raise PermissionError(f"Write blocked: {resolved} is a protected read-only document")

    allowed_roots: list[Path] = [EVAL_ARTIFACTS_ROOT.resolve()]
    if allow_docs:
        allowed_roots.append(EVAL_DOCS_DIR.resolve())
    if allow_tmp:
        allowed_roots.append(Path(tempfile.gettempdir()).resolve())

    if not any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots):
        raise PermissionError(
            f"Write blocked: {resolved} is outside permitted output roots {[str(r) for r in allowed_roots]}"
        )
    return resolved


# ---------------------------------------------------------------------------
# Strict RFC 8259 JSON Sanitization & Atomic File Writers
# ---------------------------------------------------------------------------
def json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas/Path/datetime objects to strict finite RFC 8259 JSON values."""
    if obj is None or obj is pd.NaT or obj is pd.NA or isinstance(obj, (type(pd.NaT), type(pd.NA))):
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.datetime64):
        if np.isnat(obj):
            return None
        obj = pd.Timestamp(obj)
    if isinstance(obj, pd.Timestamp):
        if pd.isna(obj):
            return None
        ts = obj.tz_convert("UTC") if obj.tzinfo is not None else obj.tz_localize("UTC")
        return ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(obj, dt.datetime):
        dt_utc = (
            obj.astimezone(dt.timezone.utc)
            if obj.tzinfo is not None and obj.utcoffset() is not None
            else obj.replace(tzinfo=dt.timezone.utc)
        )
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(obj, dt.date):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [json_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_sanitize(v) for v in obj]
    return obj


def atomic_write_text(
    text: str,
    dest: Path | str,
    *,
    allow_tmp: bool = True,
    allow_docs: bool = False,
) -> Path:
    """Atomically write UTF-8 text via sibling temporary file + `os.replace`."""
    safe_dest = assert_safe_output_path(dest, allow_tmp=allow_tmp, allow_docs=allow_docs)
    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=safe_dest.parent,
            prefix=f".{safe_dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, safe_dest)
        tmp_path = None
        return safe_dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(
    payload: Mapping[str, Any],
    dest: Path | str,
    *,
    allow_tmp: bool = True,
    allow_docs: bool = False,
) -> Path:
    """Atomically write strict RFC 8259 JSON (`allow_nan=False`, NaN/Inf mapped to `null`)."""
    clean = json_sanitize(payload)
    text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return atomic_write_text(text, dest, allow_tmp=allow_tmp, allow_docs=allow_docs)


def atomic_write_csv(
    df: pd.DataFrame,
    dest: Path | str,
    *,
    float_format: str = "%.6f",
    allow_tmp: bool = True,
    allow_docs: bool = False,
) -> Path:
    """Atomically write a CSV file with deterministic float formatting."""
    safe_dest = assert_safe_output_path(dest, allow_tmp=allow_tmp, allow_docs=allow_docs)
    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=safe_dest.parent,
            prefix=f".{safe_dest.name}.",
            suffix=".tmp",
            delete=False,
            newline="",
        ) as fh:
            tmp_path = Path(fh.name)
            df.to_csv(fh, index=False, float_format=float_format)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, safe_dest)
        tmp_path = None
        return safe_dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_parquet(
    df: pd.DataFrame,
    dest: Path | str,
    *,
    compression: str = "snappy",
    allow_tmp: bool = True,
) -> Path:
    """Atomically write Parquet with strict Arrow `timestamp[ns, tz=UTC]` and `string` (zero `large_string`)."""
    safe_dest = assert_safe_output_path(dest, allow_tmp=allow_tmp, allow_docs=False)
    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    for col in work.columns:
        if isinstance(work[col].dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(work[col]):
            work[col] = to_utc_ns(work[col])

    table = pa.Table.from_pandas(work, preserve_index=False)
    new_fields: list[pa.Field] = []
    cast_needed = False
    for field in table.schema:
        if pa.types.is_large_string(field.type):
            new_fields.append(pa.field(field.name, pa.string(), nullable=field.nullable))
            cast_needed = True
        elif pa.types.is_timestamp(field.type):
            target_t = pa.timestamp("ns", tz="UTC")
            new_fields.append(pa.field(field.name, target_t, nullable=field.nullable))
            if field.type != target_t:
                cast_needed = True
        else:
            new_fields.append(field)
    if cast_needed:
        table = table.cast(pa.schema(new_fields))

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=safe_dest.parent,
            prefix=f".{safe_dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        pq.write_table(table, tmp_path, compression=compression)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, safe_dest)
        tmp_path = None
        return safe_dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def write_dir_sha256sums(
    root_dir: Path | str,
    files: Sequence[Path | str],
    out_path: Path | str | None = None,
    *,
    allow_tmp: bool = True,
    allow_docs: bool = False,
) -> Path:
    """Write standard GNU-format `SHA256SUMS` atomically after validating safe output boundaries."""
    root = Path(root_dir).resolve()
    dest = Path(out_path) if out_path is not None else root / "SHA256SUMS"
    safe_dest = assert_safe_output_path(dest, allow_tmp=allow_tmp, allow_docs=allow_docs)
    file_paths = [Path(f) if Path(f).is_absolute() else root / f for f in files]
    out = write_sha256sums(root, file_paths, safe_dest)
    os.chmod(out, 0o644)
    return out


__all__ = [
    "ADAPT_LAPSE_DJF_GAMMA",
    "ADAPT_LAPSE_OTHER_GAMMA",
    "AWS_STRATA_ORDER",
    "BASELINE_TP06_DIR",
    "BIG3_MODELS",
    "BOOTSTRAP_DRAWS",
    "BOOTSTRAP_SEED",
    "BOOTSTRAP_WEEK_FREQ",
    "CORE_26_SHORT_IDS",
    "CORE_27_YR_IDS",
    "CORE_53_IDS",
    "D4_D8_REPO_ROOT",
    "DEFAULT_D1_D3_ROOT",
    "DEFAULT_DATA_ROOT",
    "DEFAULT_FUTURE_CANARY_CUT_UTC",
    "DEFAULT_MAX_THREADS",
    "DEFAULT_STAGING_ROOT",
    "DEFAULT_TP06_ROOT",
    "DEFAULT_V11_ROOT",
    "DZ_CLIP_M",
    "EVAL_ARTIFACTS_ROOT",
    "EVAL_DOCS_DIR",
    "EVAL_ROOT",
    "EVAL_SRC_ROOT",
    "EXT_DATA_CACHE_DIR",
    "EXT_T2M_DIR",
    "EXT_VARS_DIR",
    "FAIR_BASELINE_DIR",
    "FIXED_LAPSE_GAMMA",
    "FORBIDDEN_WRITE_FILES",
    "FORBIDDEN_WRITE_ROOTS",
    "FROZEN_MODEL_DIR",
    "FROZEN_PRIOR_PATH",
    "GAMMA_MAX",
    "GAMMA_MIN",
    "GATE1_INIT_CYCLES",
    "GATE1_LEADS",
    "GATE1_MIN_MODELS",
    "HOLDOUT_9_IDS",
    "HOLDOUT_9_WMOS",
    "LEGACY_GATE1_DIR",
    "LEGACY_LOCKED_AWS_PAIRS_PATH",
    "LEGACY_LOCKED_AWS_SLOTS_PATH",
    "LEGACY_LOCKED_LTO_PATH",
    "LEGACY_LOCKED_PREDICTIONS_PATH",
    "LEGACY_PATH_CLITE_DIR",
    "LEGACY_TP07_ARTIFACTS_ROOT",
    "LEGACY_TP07_ROOT",
    "LEGACY_TP07_SRC_DIR",
    "LEGACY_TP07_VENV_BIN",
    "LEGACY_TP07_VENV_SITE_PACKAGES",
    "MASTER_STATIONS_CSV_PATH",
    "MODEL_NAME_TO_SHORT",
    "OFFICIAL_PP_DIR",
    "OPERATIONAL_STRICT_V11_PATH",
    "PATH_CLITE_V2_DIR",
    "RESEARCH_AWS_30_IDS",
    "RESEARCH_AWS_GE4500_18_IDS",
    "RESEARCH_AWS_GE5000_9_IDS",
    "RESEARCH_AWS_PAIRS_V11_PATH",
    "RESEARCH_AWS_STATIONS_V11_PATH",
    "SHORT_TO_MODEL_NAME",
    "SPARSE_SECONDARY_MODELS",
    "TEST_VALID_MIN_UTC",
    "TIBET_14_IDS",
    "TIBET_SUMMER_6_IDS",
    "TIBET_TRAIN_ONLY_4_IDS",
    "TIBET_WINTER_4_IDS",
    "TP06_MODEL_ORDER",
    "TP06_PRIOR_WEIGHTS",
    "TP06_PRIOR_WEIGHTS_ARRAY",
    "TRAIN_VALID_MAX_UTC",
    "VAL_INIT_MIN_UTC",
    "VAL_VALID_MIN_UTC",
    "WIN_RATE_TOL",
    "WINTER_2526_END_UTC",
    "WINTER_2526_START_UTC",
    "WORKSPACE_PARENT",
    "assert_cpu_only_env",
    "assert_lgb_cpu_params",
    "assert_safe_output_path",
    "atomic_write_csv",
    "atomic_write_json",
    "atomic_write_parquet",
    "atomic_write_text",
    "enforce_pure_cpu",
    "json_sanitize",
    "to_days_float",
    "to_utc_ns",
    "write_dir_sha256sums",
]
