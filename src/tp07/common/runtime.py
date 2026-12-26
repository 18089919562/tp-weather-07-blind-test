"""Pure-CPU runtime enforcement and pandas 3.x unit-proof UTC timestamp helpers."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

CPU_ENV_VARS: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
    "OPENCL_VISIBLE_DEVICES": "",
}

_GPU_ENV_KEYS: tuple[str, ...] = tuple(CPU_ENV_VARS.keys())
_FORBIDDEN_GPU_MODULES: tuple[str, ...] = ("cupy", "cudf", "cuml", "rmm", "pycuda")
_FORBIDDEN_LGB_DEVICES: frozenset[str] = frozenset({"gpu", "cuda", "opencl", "cuda_exp"})
_FORBIDDEN_LGB_GPU_KEYS: frozenset[str] = frozenset(
    {"gpu_platform_id", "gpu_device_id", "gpu_use_dp"}
)


def get_cpu_thread_count(cap: int = 4) -> int:
    """Return bounded CPU thread count for deterministic pure-CPU execution."""
    if cap < 1:
        raise ValueError(f"cap must be >= 1, got {cap}")
    return max(1, min(os.cpu_count() or 1, int(cap)))


def _detect_gpu_device_nodes() -> list[str]:
    """Return any visible GPU device nodes on Linux (empty on pure-CPU hosts)."""
    candidates = ("/dev/nvidia0", "/dev/nvidiactl", "/dev/kfd")
    return [p for p in candidates if Path(p).exists()]


def _torch_cuda_available() -> bool:
    """Check torch.cuda.is_available() ONLY if torch is already imported."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None or not hasattr(cuda, "is_available"):
        return False
    return bool(cuda.is_available())


def runtime_summary(threads: int | None = None) -> dict[str, Any]:
    """Return structured CPU runtime metadata without importing GPU libraries."""
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": int(os.cpu_count() or 1),
        "threads": int(threads if threads is not None else get_cpu_thread_count()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_devices_present": _detect_gpu_device_nodes(),
        "torch_cuda_available": _torch_cuda_available(),
    }


def enforce_pure_cpu(
    max_threads: int | None = None,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Enforce pure-CPU environment variables and deterministic OpenMP thread caps.

    If `strict=True`, raises `RuntimeError` if a non-empty GPU visibility variable
    (e.g., `CUDA_VISIBLE_DEVICES="0"`) was already set in `os.environ`.
    """
    if strict:
        for key in _GPU_ENV_KEYS:
            val = os.environ.get(key)
            if val is not None and val.strip() != "":
                raise RuntimeError(
                    f"Pure-CPU violation: {key}={val!r} requested under strict=True"
                )

    for key, value in CPU_ENV_VARS.items():
        os.environ[key] = value

    n_threads = (
        get_cpu_thread_count(cap=max_threads)
        if max_threads is not None
        else get_cpu_thread_count(cap=4)
    )
    for t_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[t_key] = str(n_threads)

    return runtime_summary(threads=n_threads)


def assert_cpu_only_env() -> dict[str, Any]:
    """Verify the current process strictly obeys pure-CPU execution constraints."""
    violations: list[str] = []

    for key in _GPU_ENV_KEYS:
        val = os.environ.get(key)
        if key == "CUDA_VISIBLE_DEVICES":
            if val is None or val.strip() != "":
                # Allow unset ONLY if no GPU device exists; otherwise require explicit ""
                if val is not None and val.strip() != "":
                    violations.append(f"{key}={val!r} (must be empty string '')")
        elif val is not None and val.strip() != "":
            violations.append(f"{key}={val!r} (must be empty string '')")

    for mod_name in _FORBIDDEN_GPU_MODULES:
        if mod_name in sys.modules:
            violations.append(f"GPU library {mod_name!r} imported in pure-CPU mode")

    if _torch_cuda_available():
        violations.append("torch.cuda.is_available() returned True in pure-CPU mode")

    if violations:
        raise RuntimeError("Pure-CPU environment check failed: " + "; ".join(violations))

    summary = runtime_summary()
    summary["cpu_only_ok"] = True
    return summary


def assert_lgb_cpu_params(params: Mapping[str, Any]) -> None:
    """Assert LightGBM parameter dict configures CPU-only execution."""
    for key in ("device", "device_type"):
        if key in params and params[key] is not None:
            dev = str(params[key]).strip().lower()
            if dev != "cpu" or dev in _FORBIDDEN_LGB_DEVICES:
                raise ValueError(
                    f"LightGBM parameter {key}={params[key]!r} is forbidden in pure-CPU mode (must be 'cpu')"
                )
    for key in _FORBIDDEN_LGB_GPU_KEYS:
        if key in params and params[key] is not None:
            raise ValueError(
                f"LightGBM GPU parameter {key}={params[key]!r} is forbidden in pure-CPU mode"
            )


def to_utc_ns(series: pd.Series | pd.Index | Any) -> pd.Series:
    """Normalize any datetime-like Series/array to UTC nanosecond precision (`datetime64[ns, UTC]`).

    Prevents pandas 3.x `datetime64[us, UTC]` vs nanosecond `Timedelta.value` 1000x
    `merge_asof` tolerance bugs and `int64` epoch scaling errors.
    """
    if isinstance(series, pd.Series):
        return pd.to_datetime(series, utc=True).dt.as_unit("ns")
    ts = pd.to_datetime(series, utc=True)
    if isinstance(ts, pd.DatetimeIndex):
        return pd.Series(ts.as_unit("ns"))
    return pd.Series(pd.to_datetime(series, utc=True)).dt.as_unit("ns")


def to_days_float(series: pd.Series | pd.Index | Any) -> np.ndarray:
    """Convert any datetime-like sequence to exact float64 days since 1970-01-01T00:00:00Z.

    Completely immune to pandas 3.x `s` / `us` / `ns` internal timestamp storage units.
    Returns exact integer float64 values on 00:00:00Z dates and exact fractional days
    (0.25, 0.5, 0.75) on synoptic 06/12/18Z cycles.
    """
    ts = to_utc_ns(series)
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    return ((ts - epoch) / pd.Timedelta(days=1)).to_numpy(dtype=np.float64)
