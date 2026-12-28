"""Pure-CPU runtime enforcement, pandas 3.x UTC helpers, atomic I/O, and SHA-256 helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from tp08_t2m.constants import TP08_T2M_ROOT

DEFAULT_MAX_THREADS: int = 2
CPU_ENV_VARS: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
    "OPENCL_VISIBLE_DEVICES": "",
}
_FORBIDDEN_GPU_MODULES: tuple[str, ...] = ("cupy", "cudf", "cuml", "rmm", "pycuda")
_FORBIDDEN_LGB_DEVICES: frozenset[str] = frozenset({"gpu", "cuda", "opencl", "cuda_exp"})
_FORBIDDEN_LGB_GPU_KEYS: frozenset[str] = frozenset(
    {"gpu_platform_id", "gpu_device_id", "gpu_use_dp"}
)
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def assert_safe_output_path(path: Path) -> Path:
    """Enforce strict write boundary: ONLY inside `/home/antigravity/tp_weather_08/t2m/`."""
    resolved = Path(path).resolve()
    root = TP08_T2M_ROOT.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PermissionError(
            f"Write boundary violation: {resolved} is outside exclusive TP-0.8 T2m directory {root}"
        ) from exc
    return resolved


def enforce_pure_cpu(max_threads: int = DEFAULT_MAX_THREADS) -> dict[str, Any]:
    """Enforce pure-CPU environment variables, thread caps <= 2, and zero bytecode writes."""
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for k, v in CPU_ENV_VARS.items():
        os.environ[k] = v
    n_threads = max(1, min(int(max_threads), 2))
    for tk in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[tk] = str(n_threads)

    for mod in _FORBIDDEN_GPU_MODULES:
        if mod in sys.modules:
            raise RuntimeError(f"GPU module {mod!r} loaded in pure-CPU mode")

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": int(os.cpu_count() or 1),
        "threads": n_threads,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "dont_write_bytecode": bool(sys.dont_write_bytecode),
    }


def assert_lgb_cpu_params(params: Mapping[str, Any]) -> None:
    """Verify LightGBM parameter dict is strictly pure CPU and `num_threads <= 2`."""
    for key in ("device", "device_type"):
        if key in params and params[key] is not None:
            dev = str(params[key]).strip().lower()
            if dev != "cpu" or dev in _FORBIDDEN_LGB_DEVICES:
                raise ValueError(f"Forbidden LightGBM {key}={params[key]!r} in pure-CPU mode")
    for key in _FORBIDDEN_LGB_GPU_KEYS:
        if key in params and params[key] is not None:
            raise ValueError(f"Forbidden LightGBM GPU parameter {key}={params[key]!r}")
    if "num_threads" in params and int(params["num_threads"]) > 2:
        raise ValueError(f"LightGBM num_threads={params['num_threads']} exceeds cap 2")


def to_utc_ns(series: pd.Series | pd.Index | Any) -> pd.Series:
    """Normalize any datetime-like input to UTC nanosecond precision (`datetime64[ns, UTC]`)."""
    if isinstance(series, pd.Series):
        return pd.to_datetime(series, utc=True).dt.as_unit("ns")
    ts = pd.to_datetime(series, utc=True)
    if isinstance(ts, pd.DatetimeIndex):
        return pd.Series(ts.as_unit("ns"))
    return pd.Series(ts).dt.as_unit("ns")


def to_days_float(series: pd.Series | pd.Index | Any) -> np.ndarray:
    """Convert any datetime-like input to exact float64 days since 1970-01-01T00:00:00Z."""
    ts = to_utc_ns(series)
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    return ((ts - epoch) / pd.Timedelta(days=1)).to_numpy(dtype=np.float64)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_sha256sums(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "  " in line:
            digest, rel = line.split("  ", 1)
        elif " *" in line:
            digest, rel = line.split(" *", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"Malformed SHA256SUMS line {line_no}: {raw!r}")
            digest, rel = parts
        digest = digest.strip().lower()
        if not _HEX64_RE.match(digest):
            raise ValueError(f"Invalid SHA256 digest on line {line_no}: {digest!r}")
        rel = rel.strip().lstrip("*")
        while rel.startswith("./"):
            rel = rel[2:]
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts or rel == "":
            raise ValueError(f"Unsafe relative path on line {line_no}: {rel!r}")
        entries.append((digest, rel_p.as_posix()))
    return entries


def atomic_write_text(text: str, dest: Path) -> Path:
    target = assert_safe_output_path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(payload: Mapping[str, Any], dest: Path) -> Path:
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    return atomic_write_text(text, dest)


def write_sha256sums(root_dir: Path, files: Iterable[Path], out_path: Path) -> Path:
    root = assert_safe_output_path(root_dir)
    dest = assert_safe_output_path(out_path)
    lines: list[str] = []
    for fp in sorted(Path(f).resolve() for f in files):
        if not fp.is_file():
            raise FileNotFoundError(f"Cannot hash non-file: {fp}")
        rel = fp.relative_to(root).as_posix()
        lines.append(f"{sha256_file(fp)}  {rel}\n")
    return atomic_write_text("".join(lines), dest)
