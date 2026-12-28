"""Isolated paths, pure-CPU enforcement, read-only red-line guards, and atomic writers for `tp08_extvars`.

STRICT WRITE BOUNDARY:
- All writers in this module permit writes ONLY inside `/home/antigravity/tp_weather_08/ext_vars/`
  (or system temp directories during pytest).
- Strictly forbids writes to `/home/antigravity/tp_weather_d4_d8`, `/home/antigravity/tp_weather_07`,
  `/home/antigravity/tp_weather_07_eval`, and sibling TP-0.8 directories (`/home/antigravity/tp_weather_08/t2m`, etc.).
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

from tp07.common.checksums import sha256_bytes, sha256_file, write_sha256sums
from tp07.common.constants import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    BOOTSTRAP_WEEK_FREQ,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    D4_D8_REPO_ROOT,
    DEFAULT_STAGING_ROOT,
    DEFAULT_V11_ROOT,
    DZ_CLIP_M,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    OPERATIONAL_STRICT_V11_PATH,
    RESEARCH_AWS_30_IDS,
    RESEARCH_AWS_PAIRS_V11_PATH,
    RESEARCH_AWS_STATIONS_V11_PATH,
    TIBET_14_IDS,
    TIBET_WINTER_4_IDS,
    TP06_PRIOR_WEIGHTS,
    TRAIN_VALID_MAX_UTC,
    VAL_INIT_MIN_UTC,
    VAL_VALID_MIN_UTC,
    WIN_RATE_TOL,
    WINTER_2526_END_UTC,
    WINTER_2526_START_UTC,
)
from tp07.common.runtime import assert_lgb_cpu_params, enforce_pure_cpu as _tp07_enforce_pure_cpu, to_utc_ns
from tp07_eval.common.config import (
    DEFAULT_FUTURE_CANARY_CUT_UTC,
    EXT_DATA_CACHE_DIR,
    EXT_VARS_DIR as M3_EXT_VARS_DIR,
    EVAL_ROOT as LEGACY_EVAL_ROOT,
    LEGACY_TP07_ROOT,
)

# ---------------------------------------------------------------------------
# Permitted Output Root & Strictly Read-Only Red Lines
# ---------------------------------------------------------------------------
TP08_ROOT: Path = Path("/home/antigravity/tp_weather_08")
TP08_EXTVARS_ROOT: Path = TP08_ROOT / "ext_vars"
TP08_ARTIFACTS_DIR: Path = TP08_EXTVARS_ROOT / "artifacts"
TP08_DIAGNOSTICS_DIR: Path = TP08_ARTIFACTS_DIR / "diagnostics"
TP08_ABLATIONS_DIR: Path = TP08_ARTIFACTS_DIR / "ablations"
TP08_FROZEN_DIR: Path = TP08_ARTIFACTS_DIR / "tp08_extvars_frozen"
TP08_MODELS_DIR: Path = TP08_ARTIFACTS_DIR / "models"
TP08_FINAL_EVAL_DIR: Path = TP08_ARTIFACTS_DIR / "final_eval"

FORBIDDEN_WRITE_ROOTS: tuple[Path, ...] = (
    D4_D8_REPO_ROOT.resolve(),
    LEGACY_TP07_ROOT.resolve(),
    LEGACY_EVAL_ROOT.resolve(),
    (TP08_ROOT / "t2m").resolve(),
    Path("/home/antigravity/tp_weather_09_colab").resolve(),
)

# Pure-CPU thread cap (shared 4 vCPU / 15 GiB RAM VM with @tp08-t2m-lead)
DEFAULT_MAX_THREADS: int = 2
MAX_RAM_GIB_BUDGET: float = 6.0


def enforce_pure_cpu(max_threads: int = DEFAULT_MAX_THREADS) -> dict[str, Any]:
    """Enforce deterministic pure-CPU runtime (`num_threads <= 2`) and suppress `.pyc` writes."""
    if max_threads > 2 or max_threads < 1:
        raise ValueError(f"TP-0.8 CPU discipline requires 1 <= max_threads <= 2, got {max_threads}")
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    ):
        os.environ[var] = str(int(max_threads))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    info = dict(_tp07_enforce_pure_cpu(max_threads=max_threads, strict=False))
    info["dont_write_bytecode"] = True
    return info


def assert_safe_output_path(path: Path | str, *, allow_tmp: bool = True) -> Path:
    """Enforce writes stay strictly inside `/home/antigravity/tp_weather_08/ext_vars/` (or `/tmp`)."""
    resolved = Path(path).resolve()
    for bad in FORBIDDEN_WRITE_ROOTS:
        if resolved == bad or resolved.is_relative_to(bad):
            raise PermissionError(f"Write blocked: {resolved} lies inside read-only/foreign directory {bad}")

    allowed = [TP08_EXTVARS_ROOT.resolve()]
    if allow_tmp:
        allowed.append(Path(tempfile.gettempdir()).resolve())
    if not any(resolved == root or resolved.is_relative_to(root) for root in allowed):
        raise PermissionError(
            f"Write blocked: {resolved} is outside exclusive write boundary {TP08_EXTVARS_ROOT}"
        )
    return resolved


def json_sanitize(obj: Any) -> Any:
    """Convert NumPy/Pandas/Path/datetime objects to strict finite RFC 8259 JSON values."""
    if obj is None or obj is pd.NaT or obj is pd.NA or isinstance(obj, (type(pd.NaT), type(pd.NA))):
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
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


def atomic_write_text(text: str, dest: Path | str, *, allow_tmp: bool = True) -> Path:
    safe_dest = assert_safe_output_path(dest, allow_tmp=allow_tmp)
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


def atomic_write_json(payload: Mapping[str, Any], dest: Path | str, *, allow_tmp: bool = True) -> Path:
    clean = json_sanitize(payload)
    text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return atomic_write_text(text, dest, allow_tmp=allow_tmp)


def atomic_write_csv(
    df: pd.DataFrame,
    dest: Path | str,
    *,
    float_format: str = "%.6f",
    allow_tmp: bool = True,
) -> Path:
    safe_dest = assert_safe_output_path(dest, allow_tmp=allow_tmp)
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
    safe_dest = assert_safe_output_path(dest, allow_tmp=allow_tmp)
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
) -> Path:
    root = Path(root_dir).resolve()
    dest = Path(out_path) if out_path is not None else root / "SHA256SUMS"
    safe_dest = assert_safe_output_path(dest, allow_tmp=allow_tmp)
    file_paths = [Path(f) if Path(f).is_absolute() else root / f for f in files]
    out = write_sha256sums(root, file_paths, safe_dest)
    os.chmod(out, 0o644)
    return out


def utc_now_ns() -> pd.Timestamp:
    return pd.Timestamp(dt.datetime.now(dt.timezone.utc))


def current_peak_rss_mib() -> float:
    import resource
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


__all__ = [
    "BOOTSTRAP_DRAWS",
    "BOOTSTRAP_SEED",
    "BOOTSTRAP_WEEK_FREQ",
    "CORE_26_SHORT_IDS",
    "CORE_27_YR_IDS",
    "CORE_53_IDS",
    "DEFAULT_FUTURE_CANARY_CUT_UTC",
    "DEFAULT_MAX_THREADS",
    "DEFAULT_STAGING_ROOT",
    "DEFAULT_V11_ROOT",
    "DZ_CLIP_M",
    "EXT_DATA_CACHE_DIR",
    "FORBIDDEN_WRITE_ROOTS",
    "HOLDOUT_9_IDS",
    "HOLDOUT_9_WMOS",
    "LEGACY_EVAL_ROOT",
    "LEGACY_TP07_ROOT",
    "M3_EXT_VARS_DIR",
    "MAX_RAM_GIB_BUDGET",
    "OPERATIONAL_STRICT_V11_PATH",
    "RESEARCH_AWS_30_IDS",
    "RESEARCH_AWS_PAIRS_V11_PATH",
    "RESEARCH_AWS_STATIONS_V11_PATH",
    "TIBET_14_IDS",
    "TIBET_WINTER_4_IDS",
    "TP06_PRIOR_WEIGHTS",
    "TP08_ABLATIONS_DIR",
    "TP08_ARTIFACTS_DIR",
    "TP08_DIAGNOSTICS_DIR",
    "TP08_EXTVARS_ROOT",
    "TP08_FINAL_EVAL_DIR",
    "TP08_FROZEN_DIR",
    "TP08_MODELS_DIR",
    "TP08_ROOT",
    "TRAIN_VALID_MAX_UTC",
    "VAL_INIT_MIN_UTC",
    "VAL_VALID_MIN_UTC",
    "WIN_RATE_TOL",
    "WINTER_2526_END_UTC",
    "WINTER_2526_START_UTC",
    "assert_lgb_cpu_params",
    "assert_safe_output_path",
    "atomic_write_csv",
    "atomic_write_json",
    "atomic_write_parquet",
    "atomic_write_text",
    "current_peak_rss_mib",
    "enforce_pure_cpu",
    "json_sanitize",
    "sha256_bytes",
    "sha256_file",
    "to_utc_ns",
    "utc_now_ns",
    "write_dir_sha256sums",
]
