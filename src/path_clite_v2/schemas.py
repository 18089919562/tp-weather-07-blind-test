"""Portable Path Resolution, Write-Boundary Guard, Canonical Station Universe & Strict Arrow Schemas for Path C-Lite v2.

Features covered:
- F12: Exact 6-tuple `SHADOW_FORECASTS_V2_PK`, strict Arrow contracts (`timestamp[ns, tz=UTC]`,
  100% `pa.string()`, ZERO `pa.large_string()`), hardened `upsert_live_forecasts_v2()`, and strictly
  append-only `append_shadow_forecasts_v2()` refusing overwrites with `SnapshotImmutabilityError`.
- Portable path resolution supporting BOTH devbox read-only paths and standalone GitHub Actions
  bundle paths (`--bundle-dir` / `PATH_CLITE_V2_BUNDLE_DIR`) with zero hardcoded `/home/antigravity`
  requirement in CI.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Integral
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tp07.common.constants import (
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    TIBET_WINTER_4_IDS,
)

# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------


class SnapshotImmutabilityError(FileExistsError):
    """Raised on any attempt to overwrite or mutate an immutable snapshot or sealed shadow PK."""


class LedgerIntegrityError(ValueError):
    """Raised when `ledger_chain.jsonl` or any referenced snapshot fails cryptographic verification."""


class ModelIntegrityError(ValueError):
    """Raised when a frozen model bundle is missing or fails SHA-256 verification."""


class RegimeRoutingViolationError(RuntimeError):
    """Raised if an existing-only model (e.g., `tp06_d100`) is fed cold-start/holdout rows."""


# ---------------------------------------------------------------------------
# Closed Vocabularies & Constants
# ---------------------------------------------------------------------------

TS_UTC_NS: Final[pa.DataType] = pa.timestamp("ns", tz="UTC")
WALLCLOCK_VERIFIED_WINDOW_S: Final[float] = 3600.0

AVAILABILITY_TIERS: Final[frozenset[str]] = frozenset(
    {
        "live_wallclock_verified",
        "live_late_catchup",
        "live_unavailable",
    }
)

# Exact 13-value closed vocabulary (union of legacy Path C-Lite + M4 official_pp + F12 cutoff_exceeded)
MISSING_REASONS_V2: Final[frozenset[str]] = frozenset(
    {
        "ok",
        "cutoff_exceeded",
        "lead_unsupported",
        "cycle_unsupported",
        "http_404_not_published",
        "http_403_forbidden",
        "http_400_bad_request",
        "http_429_rate_limited",
        "timeout",
        "network_error",
        "decode_error",
        "upstream_sentinel_missing",
        "invalid_coordinates",
    }
)

CUTOFF_CHANNELS: Final[frozenset[str]] = frozenset({"fast", "full"})
CUTOFF_MODES: Final[frozenset[str]] = frozenset({"prospective_strict", "retroactive_catchup_audit"})
TARGET_VARS: Final[tuple[str, ...]] = ("t2m_c", "wind10m_ms", "tmax_24h_c", "tmin_24h_c")
STATION_REGIMES: Final[frozenset[str]] = frozenset({"existing", "new_cold_start"})
HARD_COLD_START_PREFIXES: Final[tuple[str, ...]] = ("RES_", "T22_", "TARGET")

DEFAULT_LEADS_V2: Final[tuple[int, ...]] = (6, 12, 24, 48, 72, 120, 168)
DEFAULT_EXTREMA_LEADS_V2: Final[tuple[int, ...]] = (24, 48, 72)

# Exact 24 verified exact-WMO DWD MOSMIX_L stations overlapping Tibetan Plateau / High Asia (120/120 parity with M4!)
MOSMIX_24_EXACT_WMO_IDS: Final[tuple[str, ...]] = (
    "36974",
    "38462",
    "38851",
    "38856",
    "38869",
    "38875",
    "38954",
    "40904",
    "42042",
    "42295",
    "44454",
    "51709",
    "51730",
    "51818",
    "52436",
    "52495",
    "52866",
    "52889",
    "55472",
    "55578",
    "55591",
    "56187",
    "56571",
    "56778",
)

# Canonical pinned frozen model SHA-256 digests
FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256: Final[str] = (
    "7f3f9c386c66f56cc60226dc271fac962401ec8f01e7ecc00e664348d377e2ac"
)
FROZEN_TP07_DIR_BUNDLE_SHA256: Final[str] = (
    "3384fae9054ab782704c87ecdbf7497be8d310d561d02182e80f310bedbd4134"
)
FROZEN_TP07_EXT_T2M_BUNDLE_SHA256: Final[str] = (
    "25c099b356d856671b4a298084a7dcdc25b694d6cdc64264322bdb312181df82"
)
FROZEN_TP07_PRIOR_SHA256: Final[str] = (
    "0114ee514cb7d561149615243967bb94e81304307db6d9b6e2a6dc73e9b0c89d"
)
FROZEN_DIURNAL_PRIOR_SHA256: Final[str] = (
    "f7a2dd46b4b73e0f08a828e60ada65ba43d20507864c8cfe6a5f15299acb70f2"
)
FROZEN_TP06_D100_SHA256: Final[dict[str, str]] = {
    "D100_4041.txt": "2f2a897dfc14f6b2e2522e610f5aceebb9c4bad246ef60bc73a9a04fb01430cd",
    "D100_4049.txt": "483600a968e651efbd118acbc79bed51e6319017da8da4467cfcf976d19d9290",
}
FROZEN_V04_LEGACY_SHA256: Final[dict[str, str]] = {
    "legacy_weights.npz": "4efbf9604865f3a4accf7bc7bbc012807f679dcb8f3ad1916c45c5be9c2faf68",
}

# ---------------------------------------------------------------------------
# Strictly Protected Red-Line Write Guard (Portable Across Devbox & CI)
# ---------------------------------------------------------------------------

_DEVBOX_LEGACY_TP07: Final[Path] = Path("/home/antigravity/tp_weather_07")
_DEVBOX_D4_D8: Final[Path] = Path("/home/antigravity/tp_weather_d4_d8")
_DEVBOX_EVAL_ROOT: Final[Path] = Path("/home/antigravity/tp_weather_07_eval")

FORBIDDEN_WRITE_ROOTS_V2: Final[tuple[Path, ...]] = (
    _DEVBOX_LEGACY_TP07.resolve(),
    _DEVBOX_D4_D8.resolve(),
    _DEVBOX_EVAL_ROOT.resolve(),
    Path("/home/antigravity/tp_weather_08").resolve(),
    Path("/home/antigravity/tp_weather_09_colab").resolve(),
    Path("/home/antigravity/tp_weather_path_clite_v21").resolve(),
)

FORBIDDEN_WRITE_FILES_V2: Final[tuple[Path, ...]] = (
    Path("/home/antigravity/PROJECT.md").resolve(),
    Path("/home/antigravity/TEST_INFRA.md").resolve(),
    Path("/home/antigravity/TEST_READY.md").resolve(),
    (_DEVBOX_EVAL_ROOT / "PROJECT.md").resolve(),
    (_DEVBOX_EVAL_ROOT / "TEST_INFRA.md").resolve(),
    (_DEVBOX_EVAL_ROOT / "TEST_READY.md").resolve(),
    (_DEVBOX_EVAL_ROOT / "pyproject.toml").resolve(),
    (_DEVBOX_EVAL_ROOT / "tests" / "test_m1_fair_baseline.py").resolve(),
    (_DEVBOX_EVAL_ROOT / "tests" / "test_m2_ext_t2m.py").resolve(),
    (_DEVBOX_EVAL_ROOT / "tests" / "test_m3_ext_vars.py").resolve(),
    (_DEVBOX_EVAL_ROOT / "tests" / "test_m4_official_pp.py").resolve(),
)


def assert_safe_v2_output_path(
    path: Path | str,
    *,
    allow_tmp: bool = True,
    allowed_roots: Sequence[Path | str] | None = None,
) -> Path:
    """Block all read-only red-line paths while permitting portable devbox + CI artifacts dirs."""
    # Preserve the original components. A later symlink or ".." can leave a
    # protected tree and hide the traversal from a check of only the final path.
    original = Path(path).absolute()
    for component in (*reversed(original.parents), original):
        resolved = component.resolve()
        for froot in FORBIDDEN_WRITE_ROOTS_V2:
            if resolved.is_relative_to(froot):
                raise PermissionError(
                    f"Write blocked: {resolved} lies inside protected read-only root {froot}"
                )
        if resolved in FORBIDDEN_WRITE_FILES_V2:
            raise PermissionError(f"Write blocked: {resolved} is a protected read-only file")

    if allowed_roots is not None:
        roots = [Path(r).resolve() for r in allowed_roots]
        if allow_tmp:
            roots.append(Path(tempfile.gettempdir()).resolve())
        if not any(resolved == r or resolved.is_relative_to(r) for r in roots):
            raise PermissionError(
                f"Write blocked: {resolved} is outside allowed roots {[str(r) for r in roots]}"
            )
    return resolved


# ---------------------------------------------------------------------------
# Portable Path Resolver (Devbox Read-Only + Standalone CI Bundle)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathConfig:
    """Resolved runtime paths for devbox or standalone GitHub Actions execution."""

    mode: str  # "devbox" | "standalone_bundle"
    artifacts_dir: Path
    snapshots_dir: Path
    verification_dir: Path
    seed_dir: Path
    live_forecasts_path: Path
    live_obs_path: Path
    shadow_forecasts_path: Path
    ledger_path: Path
    tp07_round1_dir: Path
    tp07_ext_t2m_dir: Path
    tp06_outputs_dir: Path
    master_stations_csv: Path
    target22_csv: Path | None
    station_terrain_parquet: Path | None
    target22_terrain_parquet: Path | None
    per_model_elev_parquet: Path | None
    legacy_live_obs_parquet: Path | None
    m4_live_forecasts_parquet: Path | None
    model_grid_elevations_parquet: Path | None
    devbox_readonly_available: bool
    bundle_dir: Path | None = None
    registry_dir: Path | None = None
    tp08_t2m_dir: Path | None = None
    tp08_extvars_dir: Path | None = None


def resolve_paths(
    *,
    artifacts_dir: Path | str | None = None,
    bundle_dir: Path | str | None = None,
    seed_dir: Path | str | None = None,
) -> PathConfig:
    """Resolve all input/output paths portably across devbox and standalone CI runners."""
    env_bundle = os.environ.get("PATH_CLITE_V2_BUNDLE_DIR") or os.environ.get(
        "PATH_CLITE_V2_DATA_BUNDLE_DIR"
    )
    env_art = os.environ.get("PATH_CLITE_V2_ARTIFACTS_DIR")
    env_seed = os.environ.get("PATH_CLITE_V2_SEED_DIR")

    bdir: Path | None = None
    if bundle_dir is not None:
        bdir = Path(bundle_dir).resolve()
    elif env_bundle:
        bdir = Path(env_bundle).resolve()

    pkg_root = Path(__file__).resolve().parents[2]
    if bdir is None:
        for root in (pkg_root, Path.cwd()):
            if (root / "bundle").is_dir():
                bdir = (root / "bundle").resolve()
                break

    devbox_avail = (
        (_DEVBOX_LEGACY_TP07 / "artifacts" / "models" / "tp07_round1_frozen").is_dir()
        and (_DEVBOX_D4_D8 / "data_staging" / "D4_D8_v1.1").is_dir()
    )
    if bdir is None and not devbox_avail:
        for cand in (Path.cwd() / "data", pkg_root / "data"):
            if (cand / "models" / "tp07_round1_frozen").is_dir() or (cand / "seed").is_dir():
                bdir = cand.resolve()
                break

    if bdir is not None:
        mode = "standalone_bundle"
        if artifacts_dir is not None:
            art = Path(artifacts_dir).resolve()
        elif env_art:
            art = Path(env_art).resolve()
        else:
            art = (bdir.parent / "artifacts" / "path_clite_v2").resolve()

        sdir = Path(seed_dir).resolve() if seed_dir is not None else (
            Path(env_seed).resolve() if env_seed else (bdir / "seed").resolve()
        )
        tp07_r1 = (bdir / "models" / "tp07_round1_frozen").resolve()
        tp07_ext = (bdir / "models" / "tp07_ext_t2m").resolve()
        tp06_out = (bdir / "models" / "tp06_frozen").resolve()
        master_csv = (bdir / "static" / "master_stations.csv").resolve()
        t22_csv = (bdir / "static" / "d2_target_22_baseline.csv").resolve()
        st_ter = (bdir / "static" / "station_terrain_features.parquet").resolve()
        t22_ter = (bdir / "static" / "target22_terrain_features.parquet").resolve()
        pm_elev = (bdir / "static" / "per_model_elevation_diff.parquet").resolve()
        mge = (bdir / "static" / "model_grid_elevations.parquet").resolve()
        leg_obs = (bdir / "seed" / "live_obs_seed.parquet").resolve()
        return PathConfig(
            mode=mode,
            artifacts_dir=art,
            snapshots_dir=art / "snapshots",
            verification_dir=art / "verification",
            seed_dir=sdir,
            live_forecasts_path=art / "live_forecasts_v2.parquet",
            live_obs_path=art / "live_obs_v2.parquet",
            shadow_forecasts_path=art / "shadow_forecasts_v2.parquet",
            ledger_path=art / "ledger_chain.jsonl",
            tp07_round1_dir=tp07_r1,
            tp07_ext_t2m_dir=tp07_ext,
            tp06_outputs_dir=tp06_out,
            master_stations_csv=master_csv,
            target22_csv=t22_csv if t22_csv.is_file() else None,
            station_terrain_parquet=st_ter if st_ter.is_file() else None,
            target22_terrain_parquet=t22_ter if t22_ter.is_file() else None,
            per_model_elev_parquet=pm_elev if pm_elev.is_file() else None,
            legacy_live_obs_parquet=leg_obs if leg_obs.is_file() else None,
            m4_live_forecasts_parquet=None,
            model_grid_elevations_parquet=mge if mge.is_file() else None,
            devbox_readonly_available=devbox_avail,
            bundle_dir=bdir,
            registry_dir=bdir / "registry",
            tp08_t2m_dir=bdir / "models" / "tp08_t2m_frozen",
            tp08_extvars_dir=bdir / "models" / "tp08_extvars_frozen",
        )

    # Devbox default resolution (read-only inputs untouched; outputs under artifacts/path_clite_v2/)
    art = (
        Path(artifacts_dir).resolve()
        if artifacts_dir is not None
        else (Path(env_art).resolve() if env_art else (pkg_root / "artifacts" / "path_clite_v2").resolve())
    )
    sdir = (
        Path(seed_dir).resolve()
        if seed_dir is not None
        else (Path(env_seed).resolve() if env_seed else (art / "seed").resolve())
    )
    staging = _DEVBOX_D4_D8 / "data_staging"
    d1d3 = _DEVBOX_D4_D8 / "cache" / "d1_d3_readonly"
    bdir = pkg_root / "bundle"
    return PathConfig(
        mode="devbox",
        artifacts_dir=art,
        snapshots_dir=art / "snapshots",
        verification_dir=art / "verification",
        seed_dir=sdir,
        live_forecasts_path=art / "live_forecasts_v2.parquet",
        live_obs_path=art / "live_obs_v2.parquet",
        shadow_forecasts_path=art / "shadow_forecasts_v2.parquet",
        ledger_path=art / "ledger_chain.jsonl",
        tp07_round1_dir=(_DEVBOX_LEGACY_TP07 / "artifacts" / "models" / "tp07_round1_frozen").resolve(),
        tp07_ext_t2m_dir=(_DEVBOX_EVAL_ROOT / "artifacts" / "ext_t2m" / "models" / "tp07_ext_t2m").resolve(),
        tp06_outputs_dir=(_DEVBOX_LEGACY_TP07 / "baseline_tp06_readonly" / "TP06" / "outputs").resolve(),
        master_stations_csv=(staging / "D4_地面观测与历史业务预报" / "station_metadata" / "master_stations.csv").resolve(),
        target22_csv=(d1d3 / "D2" / "d2_target_22_baseline.csv").resolve(),
        station_terrain_parquet=(
            staging / "D6_特殊地形与下垫面" / "terrain_features" / "station_terrain_features.parquet"
        ).resolve(),
        target22_terrain_parquet=(
            staging / "D6_特殊地形与下垫面" / "terrain_features" / "target22_terrain_features.parquet"
        ).resolve(),
        per_model_elev_parquet=(
            staging / "D6_特殊地形与下垫面" / "terrain_features" / "per_model_elevation_diff.parquet"
        ).resolve(),
        legacy_live_obs_parquet=(_DEVBOX_LEGACY_TP07 / "artifacts" / "path_clite" / "live_obs.parquet").resolve(),
        m4_live_forecasts_parquet=(
            _DEVBOX_EVAL_ROOT / "artifacts" / "official_pp" / "live_official_pp_forecasts.parquet"
        ).resolve(),
        model_grid_elevations_parquet=(
            staging / "D4_地面观测与历史业务预报" / "station_metadata" / "model_grid_elevations.parquet"
        ).resolve(),
        devbox_readonly_available=devbox_avail,
        bundle_dir=bdir,
        registry_dir=bdir / "registry",
        tp08_t2m_dir=bdir / "models" / "tp08_t2m_frozen",
        tp08_extvars_dir=bdir / "models" / "tp08_extvars_frozen",
    )


# ---------------------------------------------------------------------------
# Timestamp, Hash & Atomic I/O Utilities
# ---------------------------------------------------------------------------


def utc_now() -> pd.Timestamp:
    """Return current real UTC wall-clock timestamp at nanosecond precision."""
    return pd.Timestamp(dt.datetime.now(dt.timezone.utc)).as_unit("ns")


def to_utc_ns(values: Any) -> Any:
    """Normalize Series, Index, array, or scalar timestamp to `datetime64[ns, UTC]`."""
    if isinstance(values, pd.Series):
        ts = pd.to_datetime(values, utc=True, errors="coerce")
        return ts.dt.as_unit("ns")
    if isinstance(values, pd.DatetimeIndex):
        ts = pd.to_datetime(values, utc=True, errors="coerce")
        return ts.as_unit("ns")
    if isinstance(values, (pd.Timestamp, dt.datetime, np.datetime64, str)):
        ts = pd.to_datetime(values, utc=True, errors="coerce")
        if pd.isna(ts):
            return pd.NaT
        return pd.Timestamp(ts).as_unit("ns")
    if values is None or (isinstance(values, float) and math.isnan(values)):
        return pd.NaT
    ts = pd.to_datetime(values, utc=True, errors="coerce")
    if isinstance(ts, pd.DatetimeIndex):
        return ts.as_unit("ns")
    if pd.isna(ts):
        return pd.NaT
    return pd.Timestamp(ts).as_unit("ns")


def format_utc_iso(ts: pd.Timestamp | dt.datetime | str | None) -> str | None:
    """Format a UTC timestamp canonically as `YYYY-MM-DDTHH:MM:SSZ`."""
    if ts is None:
        return None
    t = to_utc_ns(ts)
    if pd.isna(t):
        return None
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_file_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase 64-hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas/Path/datetime objects to strict RFC 8259 JSON values."""
    if obj is None or obj is pd.NaT or obj is pd.NA:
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
        t = obj.tz_convert("UTC") if obj.tzinfo is not None else obj.tz_localize("UTC")
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(obj, dt.datetime):
        du = (
            obj.astimezone(dt.timezone.utc)
            if obj.tzinfo is not None and obj.utcoffset() is not None
            else obj.replace(tzinfo=dt.timezone.utc)
        )
        return du.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(obj, dt.date):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [json_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [json_sanitize(v) for v in obj]
    return obj


def atomic_write_text(text: str, dest: Path | str) -> Path:
    """Atomically write UTF-8 text via sibling temporary file + fsync + `os.replace`."""
    safe_dest = assert_safe_v2_output_path(dest)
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
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, safe_dest)
        return safe_dest
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_json(payload: Any, dest: Path | str, *, indent: int = 2) -> Path:
    """Atomically write strict RFC 8259 JSON (`allow_nan=False`)."""
    clean = json_sanitize(payload)
    body = json.dumps(clean, indent=indent, sort_keys=False, ensure_ascii=False, allow_nan=False) + "\n"
    return atomic_write_text(body, dest)


def atomic_write_csv(df: pd.DataFrame, dest: Path | str) -> Path:
    """Atomically write a DataFrame to UTF-8 CSV without index."""
    safe_dest = assert_safe_v2_output_path(dest)
    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=safe_dest.parent,
            prefix=f".{safe_dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            df.to_csv(fh, index=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, safe_dest)
        return safe_dest
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def write_dir_sha256sums(directory: Path | str, *, filename: str = "SHA256SUMS") -> Path:
    """Generate GNU-format `SHA256SUMS` covering 100% of files recursively inside `directory`."""
    base = assert_safe_v2_output_path(directory)
    lines: list[str] = []
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(base).as_posix()
        if rel == filename or p.name.endswith(".tmp"):
            continue
        lines.append(f"{compute_file_sha256(p)}  {rel}")
    return atomic_write_text("\n".join(lines) + ("\n" if lines else ""), base / filename)


# ---------------------------------------------------------------------------
# Strict Arrow Schemas (ZERO large_string, 100% timestamp[ns, tz=UTC])
# ---------------------------------------------------------------------------

LIVE_FORECASTS_V2_PK: Final[tuple[str, ...]] = (
    "station_id",
    "model_name",
    "forecast_init_time_utc",
    "forecast_lead_hours",
)

FORECAST_FIELD_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "t2m": ("forecast_t2m_c", "fc_t2m_spread_c", "fc_t2m_p10_c", "fc_t2m_p50_c", "fc_t2m_p90_c"),
    "wind": ("fc_wind_ms", "fc_wind_raw_ms", "fc_u10_ms", "fc_v10_ms", "fc_wind_dir_deg", "fc_wind_err_est_ms"),
    "extrema": ("fc_tmax_c", "fc_tmin_c", "fc_extrema_window_hours", "fc_tmax_24h_c", "fc_tmin_24h_c", "extrema_method"),
    "aux": ("fc_dpt_c", "fc_rh_pct", "fc_cloud_pct", "fc_sp_hpa"),
}

LIVE_FORECASTS_V2_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("station_id", pa.string(), nullable=False),
        pa.field("model_name", pa.string(), nullable=False),
        pa.field("model_short", pa.string(), nullable=True),
        pa.field("provenance_class", pa.string(), nullable=False),
        pa.field("provenance_class_code", pa.int8(), nullable=False),
        pa.field("is_official_agency", pa.bool_(), nullable=False),
        pa.field("elevation_adjusted", pa.bool_(), nullable=False),
        pa.field("is_spread", pa.bool_(), nullable=False),
        pa.field("forecast_init_time_utc", TS_UTC_NS, nullable=False),
        pa.field("forecast_lead_hours", pa.int16(), nullable=False),
        pa.field("forecast_valid_time_utc", TS_UTC_NS, nullable=False),
        pa.field("upstream_last_modified_utc", TS_UTC_NS, nullable=True),
        pa.field("wall_clock_first_seen_utc", TS_UTC_NS, nullable=False),
        pa.field("collector_fetch_done_utc", TS_UTC_NS, nullable=False),
        pa.field("effective_avail_utc", TS_UTC_NS, nullable=True),
        pa.field("availability_tier", pa.string(), nullable=False),
        pa.field("missing_reason", pa.string(), nullable=False),
        *(
            pa.field(f"{group}_{suffix}", dtype, nullable=True)
            for group in FORECAST_FIELD_GROUPS
            for suffix, dtype in (
                ("upstream_lm_utc", TS_UTC_NS),
                ("first_seen_utc", TS_UTC_NS),
                ("effective_avail_utc", TS_UTC_NS),
                ("availability_tier", pa.string()),
            )
        ),
        pa.field("forecast_t2m_c", pa.float64(), nullable=True),
        pa.field("fc_t2m_spread_c", pa.float64(), nullable=True),
        pa.field("fc_t2m_p10_c", pa.float64(), nullable=True),
        pa.field("fc_t2m_p50_c", pa.float64(), nullable=True),
        pa.field("fc_t2m_p90_c", pa.float64(), nullable=True),
        pa.field("fc_tmax_c", pa.float64(), nullable=True),
        pa.field("fc_tmin_c", pa.float64(), nullable=True),
        pa.field("fc_extrema_window_hours", pa.int16(), nullable=True),
        pa.field("fc_tmax_24h_c", pa.float64(), nullable=True),
        pa.field("fc_tmin_24h_c", pa.float64(), nullable=True),
        pa.field("extrema_method", pa.string(), nullable=True),
        pa.field("fc_wind_ms", pa.float64(), nullable=True),
        pa.field("fc_wind_raw_ms", pa.float64(), nullable=True),
        pa.field("fc_u10_ms", pa.float64(), nullable=True),
        pa.field("fc_v10_ms", pa.float64(), nullable=True),
        pa.field("fc_wind_dir_deg", pa.float64(), nullable=True),
        pa.field("fc_wind_err_est_ms", pa.float64(), nullable=True),
        pa.field("fc_dpt_c", pa.float64(), nullable=True),
        pa.field("fc_rh_pct", pa.float64(), nullable=True),
        pa.field("fc_cloud_pct", pa.float64(), nullable=True),
        pa.field("fc_sp_hpa", pa.float64(), nullable=True),
        pa.field("n_members", pa.int16(), nullable=True),
        pa.field("mosmix_match_type", pa.string(), nullable=True),
        pa.field("mosmix_wmo_id", pa.string(), nullable=True),
        pa.field("mosmix_dist_km", pa.float64(), nullable=True),
        pa.field("mosmix_elev_diff_m", pa.float64(), nullable=True),
        pa.field("dem_elevation_m", pa.float64(), nullable=True),
        pa.field("model_grid_elevation_m", pa.float64(), nullable=True),
        pa.field("latitude", pa.float64(), nullable=True),
        pa.field("longitude", pa.float64(), nullable=True),
        pa.field("station_elev_m", pa.float64(), nullable=True),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_url", pa.string(), nullable=True),
    ]
)

LIVE_OBS_V2_PK: Final[tuple[str, ...]] = ("station_id", "valid_time_utc")
LIVE_OBS_FORBIDDEN_LEAD_COLS: Final[frozenset[str]] = frozenset(
    {
        "lead",
        "lead_h",
        "lead_hours",
        "forecast_lead_hours",
        "forecast_init_time",
        "forecast_init_time_utc",
        "init_time_utc",
    }
)

LIVE_OBS_V2_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("station_id", pa.string(), nullable=False),
        pa.field("valid_time_utc", TS_UTC_NS, nullable=False),
        pa.field("obs_t2m_c", pa.float64(), nullable=True),
        pa.field("obs_source_primary", pa.string(), nullable=False),
        pa.field("obs_first_seen_utc", TS_UTC_NS, nullable=False),
        pa.field("obs_reconciled_ghcnh_c", pa.float64(), nullable=True),
        pa.field("obs_reconciled_source", pa.string(), nullable=True),
        pa.field("obs_reconciled_utc", TS_UTC_NS, nullable=True),
        pa.field("obs_dpt_c", pa.float64(), nullable=True),
        pa.field("obs_station_pressure_hpa", pa.float64(), nullable=True),
        pa.field("obs_wind_ms", pa.float64(), nullable=True),
        pa.field("obs_quality_flag", pa.string(), nullable=False),
        pa.field("raw_report", pa.string(), nullable=True),
        pa.field("obs_tmax_24h_c", pa.float64(), nullable=True),
        pa.field("obs_tmin_24h_c", pa.float64(), nullable=True),
        pa.field("obs_extrema_window_hours", pa.int16(), nullable=True),
        pa.field("obs_extrema_qc_flag", pa.string(), nullable=True),
    ]
)

# Exact 6-tuple primary key enforced inside EVERY immutable snapshot AND consolidated shadow_forecasts_v2.parquet
SHADOW_FORECASTS_V2_PK: Final[tuple[str, ...]] = (
    "station_id",
    "model_tag",
    "forecast_init_time_utc",
    "forecast_lead_hours",
    "cutoff_channel",
    "target_var",
)

SHADOW_FORECASTS_V2_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("station_id", pa.string(), nullable=False),
        pa.field("model_tag", pa.string(), nullable=False),
        pa.field("forecast_init_time_utc", TS_UTC_NS, nullable=False),
        pa.field("forecast_lead_hours", pa.int16(), nullable=False),
        pa.field("cutoff_channel", pa.string(), nullable=False),
        pa.field("target_var", pa.string(), nullable=False),
        pa.field("cutoff_mode", pa.string(), nullable=False),
        pa.field("forecast_valid_time_utc", TS_UTC_NS, nullable=False),
        pa.field("cutoff_utc", TS_UTC_NS, nullable=False),
        pa.field("shadow_forecast_issued_utc", TS_UTC_NS, nullable=False),
        pa.field("pred_value", pa.float64(), nullable=False),
        pa.field("pred_raw_unclamped", pa.float64(), nullable=True),
        pa.field("wind_clamped", pa.bool_(), nullable=False),
        pa.field("extrema_method", pa.string(), nullable=True),
        pa.field("is_official_agency", pa.bool_(), nullable=False),
        pa.field("provenance_class", pa.string(), nullable=False),
        pa.field("station_regime", pa.string(), nullable=False),
        pa.field("model_artifact_sha256", pa.string(), nullable=False),
        pa.field("routed_model", pa.string(), nullable=True),
        pa.field("n_models_used", pa.int16(), nullable=True),
        pa.field("n_hist_unique_days", pa.int32(), nullable=True),
        pa.field("models_used_csv", pa.string(), nullable=True),
        pa.field("max_input_effective_avail_utc", TS_UTC_NS, nullable=True),
        pa.field("effective_avail_utc", TS_UTC_NS, nullable=True),
        pa.field("upstream_last_modified_utc", TS_UTC_NS, nullable=True),
        pa.field("wall_clock_first_seen_utc", TS_UTC_NS, nullable=True),
        pa.field("availability_tier", pa.string(), nullable=True),
        pa.field("snapshot_id", pa.string(), nullable=False),
        pa.field("domain_note", pa.string(), nullable=True),
    ]
)


# ---------------------------------------------------------------------------
# Strict Arrow Conversion & Parquet Contract Validation
# ---------------------------------------------------------------------------


def exact_extrema_window_hours(
    value: Any, *, strict: bool = False, int16_bounds: bool = False,
) -> int | None:
    """Parse exact hours without rounding decimal inputs or treating booleans as hours."""
    def invalid() -> None:
        if strict:
            raise ValueError(f"fc_extrema_window_hours must be an exact integer, got {value!r}")
        return None

    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return invalid()
    if isinstance(value, Integral):
        result = int(value)
    elif isinstance(value, (Decimal, str)):
        if isinstance(value, str):
            s = value.strip()
            if not s:
                return invalid()
            try:
                d = Decimal(s)
            except (InvalidOperation, ValueError):
                return invalid()
        else:
            d = value
        if not d.is_finite():
            return invalid()
        if d.is_zero():
            result = 0
        else:
            # Bound the exponent unconditionally before constructing a potentially huge int.
            if abs(d.adjusted()) > 30:
                return invalid()
            if int16_bounds and not Decimal(-32768) <= d <= Decimal(32767):
                return invalid()
            if d != d.to_integral_value():
                return invalid()
            result = int(d)
    elif isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return None
        if not np.isfinite(value) or value != np.trunc(value):
            return invalid()
        result = int(value)
    else:
        return invalid()
    if int16_bounds and not -32768 <= result <= 32767:
        return invalid()
    return result


def _series_to_arrow_strict(series: pd.Series, field: pa.Field) -> pa.Array:
    ftype = field.type
    if pa.types.is_string(ftype):
        vals: list[str | None] = []
        for v in series.tolist():
            if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
                vals.append(None)
            else:
                vals.append(str(v))
        arr = pa.array(vals, type=pa.string())
    elif pa.types.is_timestamp(ftype):
        ts = to_utc_ns(series)
        arr = pa.Array.from_pandas(ts, type=TS_UTC_NS)
    elif pa.types.is_boolean(ftype):
        vals_b: list[bool | None] = []
        for v in series.tolist():
            if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
                vals_b.append(False if not field.nullable else None)
            else:
                vals_b.append(bool(v))
        arr = pa.array(vals_b, type=pa.bool_())
    elif pa.types.is_integer(ftype) and field.name == "fc_extrema_window_hours":
        arr = pa.array(
            [exact_extrema_window_hours(v, strict=True, int16_bounds=True) for v in series], type=ftype
        )
    elif pa.types.is_integer(ftype):
        num = pd.to_numeric(series, errors="coerce")
        vals_i: list[int | None] = []
        for v in num.tolist():
            if v is None or v is pd.NA or (isinstance(v, float) and not math.isfinite(v)):
                vals_i.append(None)
            else:
                vals_i.append(int(round(float(v))))
        arr = pa.array(vals_i, type=ftype)
    elif pa.types.is_floating(ftype):
        num = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        arr = pa.array(num, type=ftype, from_pandas=True)
    else:
        arr = pa.array(series, type=ftype)

    if not field.nullable and arr.null_count > 0:
        raise ValueError(f"Non-nullable column {field.name!r} contains {arr.null_count} null values")
    return arr


def dataframe_to_strict_arrow_table(df: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    """Convert a DataFrame into a strict PyArrow Table conforming 100% to `schema`."""
    arrays: list[pa.Array] = []
    n_rows = len(df)
    for field in schema:
        if field.name in df.columns:
            col_s = df[field.name]
        else:
            if not field.nullable:
                raise KeyError(f"Missing required non-nullable column {field.name!r}")
            col_s = pd.Series([None] * n_rows, dtype="object")
        arrays.append(_series_to_arrow_strict(col_s, field))
    return pa.Table.from_arrays(arrays, schema=schema)


def empty_df_for_schema(schema: pa.Schema) -> pd.DataFrame:
    """Create a 0-row pandas DataFrame with exact column names matching `schema`."""
    tbl = pa.Table.from_arrays([pa.array([], type=f.type) for f in schema], schema=schema)
    return tbl.to_pandas()


def validate_parquet_contract(
    path: Path | str,
    expected_schema: pa.Schema,
    *,
    primary_key: Sequence[str] | None = None,
    forbidden_cols: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate Arrow types (zero `large_string`, 100% `timestamp[ns, tz=UTC]`), PK uniqueness, and enums."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Parquet file not found: {p}")

    pf = pq.ParquetFile(p)
    actual_schema = pf.schema_arrow

    for f in actual_schema:
        if pa.types.is_large_string(f.type):
            raise ValueError(f"{p}: forbidden Arrow large_string type in column {f.name!r}")
        if pa.types.is_timestamp(f.type) and f.type != TS_UTC_NS:
            raise ValueError(f"{p}: timestamp column {f.name!r} has type {f.type} != {TS_UTC_NS}")

    actual_names = set(actual_schema.names)
    bad_forb = set(forbidden_cols).intersection(actual_names)
    if bad_forb:
        raise ValueError(f"{p}: forbidden columns present: {sorted(bad_forb)}")

    for exp_f in expected_schema:
        if exp_f.name not in actual_names:
            raise ValueError(f"{p}: missing required column {exp_f.name!r}")
        act_f = actual_schema.field(exp_f.name)
        if act_f.type != exp_f.type:
            raise ValueError(f"{p}: column {exp_f.name!r} type mismatch: {act_f.type} != {exp_f.type}")
        if act_f.nullable != exp_f.nullable:
            raise ValueError(
                f"{p}: column {exp_f.name!r} nullability mismatch: "
                f"nullable={act_f.nullable} != expected nullable={exp_f.nullable}"
            )
    if list(actual_schema.names) != list(expected_schema.names):
        raise ValueError(
            f"{p}: schema column names/order mismatch: "
            f"actual={list(actual_schema.names)} != expected={list(expected_schema.names)}"
        )

    tbl = pq.read_table(p)
    df = tbl.to_pandas()

    for exp_f in expected_schema:
        if not exp_f.nullable and tbl.column(exp_f.name).null_count > 0:
            raise ValueError(f"{p}: non-nullable column {exp_f.name!r} has nulls")

    dup_count = 0
    if primary_key and len(df) > 0:
        dup_count = int(df.duplicated(subset=list(primary_key)).sum())
        if dup_count > 0:
            raise ValueError(f"{p}: {dup_count} duplicate rows on PK {list(primary_key)}")

    # Closed vocabulary checks when applicable
    if "missing_reason" in df.columns and len(df) > 0:
        bad_mr = sorted(set(df["missing_reason"].dropna().astype(str)) - MISSING_REASONS_V2)
        if bad_mr:
            raise ValueError(f"{p}: unknown missing_reason values: {bad_mr}")
    for col in ("availability_tier", *(f"{g}_availability_tier" for g in FORECAST_FIELD_GROUPS)):
        if col in df.columns:
            bad_at = sorted(set(df[col].dropna().astype(str)) - AVAILABILITY_TIERS)
            if bad_at:
                raise ValueError(f"{p}: unknown {col} values: {bad_at}")
    if "cutoff_channel" in df.columns and len(df) > 0:
        bad_cc = sorted(set(df["cutoff_channel"].dropna().astype(str)) - CUTOFF_CHANNELS)
        if bad_cc:
            raise ValueError(f"{p}: unknown cutoff_channel values: {bad_cc}")
    if "cutoff_mode" in df.columns and len(df) > 0:
        bad_cm = sorted(set(df["cutoff_mode"].dropna().astype(str)) - CUTOFF_MODES)
        if bad_cm:
            raise ValueError(f"{p}: unknown cutoff_mode values: {bad_cm}")
    if "station_regime" in df.columns and len(df) > 0:
        bad_sr = sorted(set(df["station_regime"].dropna().astype(str)) - STATION_REGIMES)
        if bad_sr:
            raise ValueError(f"{p}: unknown station_regime values: {bad_sr}")
    if "pred_value" in df.columns and len(df) > 0:
        pred_vals = pd.to_numeric(df["pred_value"], errors="coerce").to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(pred_vals)):
            n_bad = int(np.sum(~np.isfinite(pred_vals)))
            raise ValueError(f"{p}: {n_bad} non-finite pred_value entries (NaN/+inf/-inf) detected")
    if "target_var" in df.columns and len(df) > 0:
        bad_tv = sorted(set(df["target_var"].dropna().astype(str)) - set(TARGET_VARS))
        if bad_tv:
            raise ValueError(f"{p}: unknown target_var values: {bad_tv}")
        wind_mask = df["target_var"].astype(str) == "wind10m_ms"
        if bool(wind_mask.any()):
            wvals = pd.to_numeric(df.loc[wind_mask, "pred_value"], errors="coerce").to_numpy(dtype=np.float64)
            if np.any(~np.isfinite(wvals)) or np.any(wvals < 0.0):
                raise ValueError(f"{p}: invalid/negative wind10m_ms prediction detected: min={float(np.nanmin(wvals))}")

    return {
        "path": str(p),
        "rows": int(len(df)),
        "columns": int(len(actual_schema)),
        "bytes": int(p.stat().st_size),
        "sha256": compute_file_sha256(p),
        "pk_duplicates": dup_count,
    }


def atomic_write_parquet(
    df: pd.DataFrame,
    dest: Path | str,
    schema: pa.Schema,
    *,
    sort_by: Sequence[str] | None = None,
    compression: str = "zstd",
    compression_level: int = 3,
) -> dict[str, Any]:
    """Deterministically sort and atomically write a strict Arrow Parquet file."""
    safe_dest = assert_safe_v2_output_path(dest)
    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    if sort_by and len(work) > 0:
        work = work.sort_values(list(sort_by), kind="mergesort").reset_index(drop=True)
    table = dataframe_to_strict_arrow_table(work, schema)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=safe_dest.parent,
            prefix=f".{safe_dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        pq.write_table(
            table,
            tmp_path,
            compression=compression,
            compression_level=compression_level,
            use_dictionary=True,
            write_statistics=True,
        )
        with tmp_path.open("rb") as fh_sync:
            os.fsync(fh_sync.fileno())
        os.replace(tmp_path, safe_dest)
        return {
            "path": str(safe_dest),
            "rows": int(table.num_rows),
            "bytes": int(safe_dest.stat().st_size),
            "sha256": compute_file_sha256(safe_dest),
        }
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Hardened Upsert (`live_forecasts_v2`) & Append-Only (`shadow_forecasts_v2`)
# ---------------------------------------------------------------------------


def classify_availability_tier_scalar(
    upstream_lm: Any,
    first_seen: Any,
    missing_reason: str,
    *,
    verified_window_s: float = WALLCLOCK_VERIFIED_WINDOW_S,
) -> str:
    """Classify availability tier strictly from `(upstream_lm, first_seen, missing_reason)`."""
    if str(missing_reason) != "ok":
        return "live_unavailable"
    lm = to_utc_ns(upstream_lm)
    fs = to_utc_ns(first_seen)
    if pd.isna(lm) or pd.isna(fs):
        return "live_late_catchup"
    lag_s = (fs.value - lm.value) / 1_000_000_000
    # Allow small clock skew down to -120s; require lag <= 3600s for wallclock verified
    if -120.0 <= lag_s <= float(verified_window_s):
        return "live_wallclock_verified"
    return "live_late_catchup"


def _classify_arrivals(
    lm: pd.Series, fs: pd.Series, ok: pd.Series, prior: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """A missing prior can be classified, but an explicit restriction cannot be lifted."""
    both = lm.notna() & fs.notna()
    effective = lm.where(lm >= fs, fs).where(both)
    lag = fs - lm
    verified = (
        both & lag.between(pd.Timedelta(seconds=-120), pd.Timedelta(seconds=WALLCLOCK_VERIFIED_WINDOW_S))
        & (prior.isna() | prior.eq("live_wallclock_verified"))
    )
    tier = pd.Series("live_late_catchup", index=lm.index)
    tier.loc[verified] = "live_wallclock_verified"
    tier.loc[~ok | prior.eq("live_unavailable")] = "live_unavailable"
    return effective, tier


def _missing_group_timestamps(input_cols: set[str]) -> set[str]:
    return {
        f"{group}_{suffix}" for group in FORECAST_FIELD_GROUPS
        for suffix in ("first_seen_utc", "upstream_lm_utc")
    } - input_cols


def recompute_effective_avail_and_tier(
    df: pd.DataFrame, *, _legacy_inherit_groups: set[str] | None = None,
) -> pd.DataFrame:
    """Rebuild arrival times and downgrade tiers independently for each populated group."""
    out = df.copy()
    empty_ts = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    all_group_ts_keys = {
        f"{g}_{s}" for g in FORECAST_FIELD_GROUPS for s in ("first_seen_utc", "upstream_lm_utc")
    }
    if _legacy_inherit_groups is None:
        _legacy_inherit_groups = _missing_group_timestamps(set(df.columns))
    has_explicit_group_schema = len(_legacy_inherit_groups) < len(all_group_ts_keys)
    empty_tier = pd.Series(None, index=out.index, dtype=object)
    lm = to_utc_ns(out.get("upstream_last_modified_utc", empty_ts))
    fs = to_utc_ns(out.get("wall_clock_first_seen_utc", empty_ts))
    out["upstream_last_modified_utc"] = lm
    out["wall_clock_first_seen_utc"] = fs
    ok = out.get("missing_reason", empty_tier).eq("ok").fillna(False)
    out["effective_avail_utc"], out["availability_tier"] = _classify_arrivals(
        lm, fs, ok, out.get("availability_tier", empty_tier)
    )

    other_non_aux_cols = [
        col for g, vals in FORECAST_FIELD_GROUPS.items() if g != "aux" for col in vals if col in out
    ]
    other_non_aux_pop = (
        out[other_non_aux_cols].notna().any(axis=1)
        if other_non_aux_cols
        else pd.Series(False, index=out.index, dtype=bool)
    )
    sp_pop = (
        out["fc_sp_hpa"].notna()
        if "fc_sp_hpa" in out
        else pd.Series(False, index=out.index, dtype=bool)
    )

    for group, values in FORECAST_FIELD_GROUPS.items():
        populated = out[[col for col in values if col in out]].notna().any(axis=1)
        lm_key, fs_key = f"{group}_upstream_lm_utc", f"{group}_first_seen_utc"
        tier_key = f"{group}_availability_tier"
        # Legacy fallback is per column. A present column containing NaT is
        # explicit evidence that this group's timestamp is unknown.
        # Never let populated fc_sp_hpa inherit row-level clocks from non-aux
        # fields or partial group-timestamp schemas without explicit aux_* provenance.
        block_aux_sp_inherit = (
            (sp_pop & (other_non_aux_pop | has_explicit_group_schema))
            if group == "aux"
            else pd.Series(False, index=out.index, dtype=bool)
        )
        inherit_fs = (fs_key in _legacy_inherit_groups) & ~block_aux_sp_inherit
        inherit_lm = (lm_key in _legacy_inherit_groups) & ~block_aux_sp_inherit
        raw_fs = to_utc_ns(out[fs_key]) if fs_key in out else empty_ts
        raw_lm = to_utc_ns(out[lm_key]) if lm_key in out else empty_ts
        group_fs = fs.where(inherit_fs, raw_fs).where(populated)
        group_lm = lm.where(inherit_lm, raw_lm).where(populated)
        prior = out.get(tier_key, empty_tier).fillna(out["availability_tier"])
        if fs_key in _legacy_inherit_groups or lm_key in _legacy_inherit_groups:
            prior = prior.mask(out["availability_tier"].eq("live_unavailable"), "live_unavailable")
            prior = prior.mask(prior.eq("live_wallclock_verified"), out["availability_tier"])
        eff, tier = _classify_arrivals(group_lm, group_fs, ok, prior)
        out[lm_key], out[fs_key] = group_lm, group_fs
        out[f"{group}_effective_avail_utc"] = eff
        out[tier_key] = tier.where(populated)
    return out


Arrival = tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, str | None]


def forecast_group_arrival(row: Mapping[str, Any] | pd.Series, group: str) -> Arrival:
    """Read group provenance, falling back only for legacy frames without these columns."""
    tier = row.get(f"{group}_availability_tier", row.get("availability_tier"))
    return (
        to_utc_ns(row.get(f"{group}_effective_avail_utc", row.get("effective_avail_utc"))),
        to_utc_ns(row.get(f"{group}_upstream_lm_utc", row.get("upstream_last_modified_utc"))),
        to_utc_ns(row.get(f"{group}_first_seen_utc", row.get("wall_clock_first_seen_utc"))),
        str(tier) if pd.notna(tier) else None,
    )


def combine_arrivals(items: Sequence[Arrival]) -> Arrival:
    """Compute component maxima across the actual inputs, retaining the weakest tier."""
    def latest(index: int) -> pd.Timestamp:
        return max((item[index] for item in items if pd.notna(item[index])), default=pd.NaT)

    tiers = {t[3] for t in items}
    tier = "live_late_catchup"
    if "live_unavailable" in tiers:
        tier = "live_unavailable"
    elif tiers == {"live_wallclock_verified"}:
        tier = "live_wallclock_verified"
    return latest(0), latest(1), latest(2), tier


CANONICAL_MODEL_ALIASES: Final[dict[str, str]] = {"naefs_bc_gemed": "naefs_bc_ge50pt"}
NATIVE_IFS_MODELS: Final = frozenset({"ecmwf_ifs_0p1_hres", "ecmwf_ifs_hres"})
NATIVE_6H_BLOCK_MODELS: Final = frozenset({"noaa_gfs", "naefs_bc_geavg", "naefs_bc_ge50pt"})
NATIVE_12H_MOSMIX_MODELS: Final = frozenset({"dwd_mosmix_l"})


def canonical_model_name(name: str) -> str:
    return CANONICAL_MODEL_ALIASES.get(name, name)


def expected_native_extrema_window(model_name: str, lead_h: int) -> int | None:
    model_name = canonical_model_name(model_name)
    if model_name in NATIVE_IFS_MODELS:
        return 3 if lead_h <= 144 else 6
    if model_name in NATIVE_6H_BLOCK_MODELS:
        return 6
    if model_name in NATIVE_12H_MOSMIX_MODELS:
        return 12
    return None


def valid_native_extrema(frame: pd.DataFrame, *, admitted: bool = False) -> pd.Series:
    """Check native measurements and, before cutoff admission, strict group provenance.

    Aggregation receives already gated rows, which may be retrospective.
    """
    required = {"model_name", "forecast_lead_hours", "fc_tmax_c", "fc_tmin_c", "fc_extrema_window_hours"}
    if not admitted:
        required.update({"missing_reason", "extrema_upstream_lm_utc", "extrema_first_seen_utc",
                         "extrema_effective_avail_utc", "extrema_availability_tier"})
    if not required <= set(frame):
        return pd.Series(False, index=frame.index)
    tx, tn = (pd.to_numeric(frame[col], errors="coerce") for col in ("fc_tmax_c", "fc_tmin_c"))
    windows = pd.Series([
        (expected := expected_native_extrema_window(name, lead)) is not None
        and exact_extrema_window_hours(window) == expected
        for name, lead, window in zip(frame.model_name, frame.forecast_lead_hours, frame.fc_extrema_window_hours)
    ], index=frame.index, dtype=bool)
    valid = windows & np.isfinite(tx) & np.isfinite(tn) & tx.ge(tn - 1e-9)
    if admitted:
        return valid.fillna(False)
    return (
        valid & frame["missing_reason"].eq("ok") & frame["extrema_first_seen_utc"].notna() & frame["extrema_effective_avail_utc"].notna()
        & frame["extrema_upstream_lm_utc"].notna()
        & frame["extrema_availability_tier"].eq("live_wallclock_verified")
    ).fillna(False)


def _forecast_tie_breakers(df: pd.DataFrame) -> list[str]:
    # Schema order is independent of the order of both rows and input columns.
    return ["_is_alias", *(c for c in LIVE_FORECASTS_V2_SCHEMA.names
                           if c in df and c not in LIVE_FORECASTS_V2_PK)]


def canonicalize_live_models(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve median collisions even for partial, in-memory frames before gating."""
    if df is None or df.empty or "model_name" not in df:
        return df
    alias = df["model_name"].isin(CANONICAL_MODEL_ALIASES)
    median = alias | df["model_name"].isin(CANONICAL_MODEL_ALIASES.values())
    pk = list(LIVE_FORECASTS_V2_PK)
    out = df.copy()
    if alias.any():
        out["model_name"] = out["model_name"].replace(CANONICAL_MODEL_ALIASES)
    if not set(pk) <= set(out) or not out.loc[median, pk].duplicated().any():
        return out
    rows = out.loc[median].copy()
    rows["_is_alias"] = alias.loc[median].astype(np.int8)
    rows["_failed"] = rows["missing_reason"].ne("ok") if "missing_reason" in rows else False
    lm, fs = "upstream_last_modified_utc", "wall_clock_first_seen_utc"
    rows["_undated"] = rows[lm].isna() if lm in rows else True
    order = [*pk, "_failed", "_undated", *([fs] if fs in rows else []), *_forecast_tie_breakers(rows)]
    best = rows.sort_values(list(dict.fromkeys(order))).drop_duplicates(pk)
    return pd.concat([out.loc[~median], best[out.columns]], ignore_index=True)


def normalize_live_forecasts_v2_df(df: pd.DataFrame, *, _for_upsert: bool = False) -> pd.DataFrame:
    """Normalize a forecast DataFrame to the exact `LIVE_FORECASTS_V2_SCHEMA`."""
    if df is None or len(df) == 0:
        return empty_df_for_schema(LIVE_FORECASTS_V2_SCHEMA)
    existing_input_cols = set(df.columns)
    out = df.copy()
    for field in LIVE_FORECASTS_V2_SCHEMA:
        if field.name not in out.columns:
            if field.name == "effective_avail_utc":
                out[field.name] = pd.NaT
            elif pa.types.is_boolean(field.type):
                out[field.name] = False
            elif field.name == "provenance_class_code":
                out[field.name] = 1
            elif field.name == "provenance_class":
                out[field.name] = "official_raw_nwp"
            elif field.name == "source":
                out[field.name] = "UNKNOWN"
            else:
                out[field.name] = np.nan if pa.types.is_floating(field.type) else None

    for ts_col in (
        "forecast_init_time_utc",
        "forecast_valid_time_utc",
        "upstream_last_modified_utc",
        "wall_clock_first_seen_utc",
        "collector_fetch_done_utc",
    ):
        out[ts_col] = to_utc_ns(out[ts_col])

    out["fc_extrema_window_hours"] = pd.array(
        [exact_extrema_window_hours(v, strict=False, int16_bounds=True) for v in out["fc_extrema_window_hours"]],
        dtype="Int16",
    )

    # Ensure non-spread wind values are clamped >= 0.0 (mapping non-finite to NaN & -0.0 -> +0.0) while preserving fc_wind_raw_ms
    is_spread = out["is_spread"].fillna(False).astype(bool).to_numpy()
    raw_w = pd.to_numeric(out["fc_wind_raw_ms"], errors="coerce").to_numpy(dtype=np.float64)
    cur_w = pd.to_numeric(out["fc_wind_ms"], errors="coerce").to_numpy(dtype=np.float64)
    raw_w = np.where(np.isfinite(raw_w), raw_w, cur_w)
    non_spread = ~is_spread
    non_spread_fin = non_spread & np.isfinite(raw_w)
    clamped_ns = np.where(non_spread_fin, np.maximum(0.0, raw_w) + 0.0, np.nan)
    clamped_w = np.where(non_spread, clamped_ns, cur_w)
    out["fc_wind_raw_ms"] = raw_w
    out["fc_wind_ms"] = clamped_w

    # An explicit missing clock in a persisted group cannot be reconstructed
    # from the other clocks. Raw provider frames omit derived clocks entirely.
    if "wind_effective_avail_utc" in existing_input_cols:
        unknown = out.wind_effective_avail_utc.isna() & out.fc_wind_ms.notna()
        if unknown.any():
            out.loc[unknown, "wind_availability_tier"] = "live_unavailable"
    if "extrema_effective_avail_utc" in existing_input_cols:
        clocks = ["extrema_first_seen_utc", "extrema_effective_avail_utc", "extrema_availability_tier"]
        unknown = out[clocks].isna().any(axis=1) & out[["fc_tmax_c", "fc_tmin_c"]].notna().any(axis=1)
        if unknown.any():
            out.loc[unknown, "extrema_availability_tier"] = "live_unavailable"
    out = recompute_effective_avail_and_tier(
        out, _legacy_inherit_groups=_missing_group_timestamps(existing_input_cols)
    )
    out = out[LIVE_FORECASTS_V2_SCHEMA.names]
    if _for_upsert:
        # Retain all donors and the original spelling until the merge is ranked.
        out["_is_alias"] = out["model_name"].isin(CANONICAL_MODEL_ALIASES).astype(np.int8)
        out["model_name"] = out["model_name"].replace(CANONICAL_MODEL_ALIASES)
        return out
    return canonicalize_live_models(out)


def complete_ensemble_inventory(frame: pd.DataFrame) -> pd.Series:
    """Only ensemble means require a count. Absent and null counts fail closed."""
    from tp07_eval.official_pp.collectors import ENSEMBLE_MEMBER_COUNTS

    expected = frame.model_name.map(ENSEMBLE_MEMBER_COUNTS)
    counts = frame.get("n_members", pd.Series(pd.NA, index=frame.index, dtype="Int16"))
    return expected.isna() | counts.eq(expected).fillna(False)


def quarantine_incomplete_ensembles(frame: pd.DataFrame) -> None:
    """Apply the production inventory contract before merging or admitting a cached mean."""
    incomplete = frame.missing_reason.eq("ok") & ~complete_ensemble_inventory(frame)
    if incomplete.any():
        frame.loc[incomplete, "missing_reason"] = "incomplete_ensemble"
        columns = [c for group in FORECAST_FIELD_GROUPS.values() for c in group if c in frame]
        frame.loc[incomplete, columns] = np.nan
        frame.loc[incomplete, "upstream_last_modified_utc"] = pd.NaT


def upsert_live_forecasts_v2(
    new_df: pd.DataFrame,
    dest_path: Path | str,
    *,
    repair_windowless_extrema: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Hardened upsert into `live_forecasts_v2.parquet`:

    Invariants:
    1. NEVER overwrites an existing `missing_reason == "ok"` row with a non-`"ok"` row.
    2. Preserves the earliest non-null `wall_clock_first_seen_utc` across waves for every PK.
    3. For existing `"ok"` rows receiving another `"ok"` row, preserves original `"ok"` values and
       earliest `wall_clock_first_seen_utc`. Incomplete native extrema pairs can be recovered
       atomically from a complete, verified group with its own arrival timestamps.
    4. ALWAYS recomputes `effective_avail_utc` and `availability_tier` from preserved timestamps!
    """
    safe_dest = assert_safe_v2_output_path(dest_path)
    inc = normalize_live_forecasts_v2_df(new_df, _for_upsert=True)

    if safe_dest.is_file():
        old = normalize_live_forecasts_v2_df(pd.read_parquet(safe_dest), _for_upsert=True)
    else:
        old = empty_df_for_schema(LIVE_FORECASTS_V2_SCHEMA)

    if len(old) == 0 and len(inc) == 0:
        info = atomic_write_parquet(old, safe_dest, LIVE_FORECASTS_V2_SCHEMA, sort_by=LIVE_FORECASTS_V2_PK)
        return old, info

    pk = list(LIVE_FORECASTS_V2_PK)
    # Quarantine old subset means even if another poll is incomplete. Invalid
    # rows cannot donate measurements or receipt times to a later full mean.
    for frame in (old, inc):
        quarantine_incomplete_ensembles(frame)

    old["_origin"] = 0
    inc["_origin"] = 1
    comb = pd.concat([old, inc], axis=0, ignore_index=True)
    comb["_is_alias"] = comb["_is_alias"].fillna(0).astype(np.int8)

    # Track earliest wall_clock_first_seen_utc per PK across ALL attempts (matched to winner LM class)
    comb["_is_ok"] = (comb["missing_reason"].astype(str) == "ok").astype(np.int8)
    # An authoritative "ok" row with non-NaT upstream_last_modified_utc upgrades an earlier
    # NaT-LM fallback "ok" row (e.g., ECMWF_DATA_INT), while keeping all dated "ok" rows
    # strictly immutable (preventing late-catchup laundering!).
    comb["_has_lm_ok"] = ((comb["_is_ok"] == 1) & comb["upstream_last_modified_utc"].notna()).astype(np.int8)
    comb["_fs_ns"] = comb["wall_clock_first_seen_utc"].astype("int64")

    # Sort so the winning row for each PK comes FIRST:
    # 1) _is_ok DESC (so "ok" ALWAYS beats non-"ok"!),
    # 2) _has_lm_ok DESC (authoritative dated "ok" upgrades NaT-LM fallback "ok"),
    # 3) For "ok" rows: _origin ASC (keep original existing dated "ok" immutable!), then earliest _fs_ns ASC
    # 4) For non-"ok" rows: _origin DESC (keep latest failure status for diagnostics), preserving earliest _fs_ns
    comb["_rank_origin"] = np.where(comb["_is_ok"] == 1, comb["_origin"], -comb["_origin"])
    # An old alias cannot win an exact timestamp tie just because it was cached.
    if comb["_is_alias"].any():
        same = [*pk, "missing_reason", "upstream_last_modified_utc", "_fs_ns"]
        ties = comb.groupby(same, dropna=False, sort=False)
        has_alias = ties["_is_alias"].transform("max").eq(1)
        comb["_rank_origin"] = comb["_rank_origin"].mask(has_alias, ties["_rank_origin"].transform("min"))
    tie = _forecast_tie_breakers(comb)
    comb = comb.sort_values(
        by=[*pk, "_is_ok", "_has_lm_ok", "_rank_origin", "_fs_ns", *tie],
        ascending=[True] * len(pk) + [False, False, True, True] + [True] * len(tie),
        kind="mergesort",
    )

    # Compute earliest wall_clock_first_seen_utc per PK separately for LM-dated vs NaT-LM ok rows
    # so an earlier NaT-LM DATA_INT fallback never poisons a recovered AWS_S3/GCS first_seen timestamp.
    ok_rows = comb[comb["_is_ok"] == 1]
    lm_ok_rows = ok_rows[ok_rows["_has_lm_ok"] == 1]
    earliest_lm_ok_fs = lm_ok_rows.groupby(pk, sort=False)["wall_clock_first_seen_utc"].min() if len(lm_ok_rows) else None
    earliest_any_ok_fs = ok_rows.groupby(pk, sort=False)["wall_clock_first_seen_utc"].min() if len(ok_rows) else None

    dedup = comb.drop_duplicates(subset=pk, keep="first").copy()
    if earliest_any_ok_fs is not None and len(earliest_any_ok_fs) > 0:
        pk_idx = pd.MultiIndex.from_frame(dedup[pk])
        cur_fs = dedup["wall_clock_first_seen_utc"].to_numpy()
        has_lm_win = (dedup["_is_ok"].to_numpy() == 1) & (dedup["_has_lm_ok"].to_numpy() == 1)
        no_lm_win = (dedup["_is_ok"].to_numpy() == 1) & (dedup["_has_lm_ok"].to_numpy() == 0)
        mapped = cur_fs.copy()
        if earliest_lm_ok_fs is not None and len(earliest_lm_ok_fs) > 0 and bool(np.any(has_lm_win)):
            m_lm = earliest_lm_ok_fs.reindex(pk_idx).to_numpy()
            use_lm = has_lm_win & pd.notna(m_lm)
            mapped = np.where(use_lm, m_lm, mapped)
        if bool(np.any(no_lm_win)):
            m_any = earliest_any_ok_fs.reindex(pk_idx).to_numpy()
            use_any = no_lm_win & pd.notna(m_any)
            mapped = np.where(use_any, m_any, mapped)
        dedup["wall_clock_first_seen_utc"] = pd.to_datetime(mapped, utc=True).as_unit("ns")

    # Recompute winning row's canonical tier BEFORE evaluating partial-row backfill eligibility
    dedup = recompute_effective_avail_and_tier(dedup)

    # When the winning "ok" row is `live_wallclock_verified`, only backfill from a donor
    #   "ok" row that is ALSO `live_wallclock_verified` AND has `donor_first_seen <= winner_first_seen + 3600s`
    #   (blocking late post-cutoff extrema from inheriting an earlier on-time timestamp, while allowing
    #   same-wave extrema-first <-> wind-second merges cleanly).
    if len(ok_rows) > 0:
        win_ok = dedup.loc[dedup["_is_ok"] == 1, [*pk, "wall_clock_first_seen_utc", "availability_tier"]].rename(
            columns={
                "wall_clock_first_seen_utc": "_win_fs",
                "availability_tier": "_win_tier",
            }
        )
        ok_join = ok_rows.merge(win_ok, on=pk, how="inner", sort=False, validate="m:1")
        donor_fs = to_utc_ns(ok_join["wall_clock_first_seen_utc"])
        win_fs = to_utc_ns(ok_join["_win_fs"])
        win_is_wc = ok_join["_win_tier"].astype(str).to_numpy() == "live_wallclock_verified"
        donor_is_wc = ok_join["availability_tier"].astype(str).to_numpy() == "live_wallclock_verified"
        both_ts = donor_fs.notna().to_numpy(dtype=bool) & win_fs.notna().to_numpy(dtype=bool)
        win_ns = int(round(WALLCLOCK_VERIFIED_WINDOW_S * 1_000_000_000))
        within_1h = both_ts & ((donor_fs.astype("int64").to_numpy() - win_fs.astype("int64").to_numpy()) <= win_ns)
        eligible_ok = ok_join.loc[(~win_is_wc) | (donor_is_wc & within_1h)]

        # A resumed wind request can succeed well after the temperature wave.
        # Copy only complete, independently dated wind groups, never their row clocks.
        ens = dedup.model_name.isin(("ecmwf_aifs_ens_mean", "ecmwf_aifs_ens_cf", "ecmwf_ifs_0p1_ens_mean"))
        repair = ens & dedup["_is_ok"].eq(1) & (
            dedup.fc_wind_ms.isna() | dedup.wind_first_seen_utc.isna() | dedup.wind_upstream_lm_utc.isna()
            | dedup.wind_availability_tier.eq("live_unavailable")
        )
        if repair.any():
            donors = ok_rows.loc[np.isfinite(ok_rows.fc_wind_ms) & ok_rows.wind_first_seen_utc.notna()
                                 & ok_rows.wind_upstream_lm_utc.notna()
                                 & ok_rows.wind_availability_tier.eq("live_wallclock_verified")]
            donors = donors.drop_duplicates(pk).set_index(pk)
            keys = pd.MultiIndex.from_frame(dedup[pk])
            target = repair.to_numpy() & keys.isin(donors.index)
            if target.any():
                wind = donors.reindex(keys[target])
                wind.index = dedup.index[target]
                cols = [*FORECAST_FIELD_GROUPS["wind"], "wind_first_seen_utc", "wind_upstream_lm_utc",
                        "wind_effective_avail_utc", "wind_availability_tier"]
                dedup.loc[target, cols] = wind[cols]

        if len(eligible_ok) > 0:
            pk_idx = pd.MultiIndex.from_frame(dedup[pk])
            native = dedup.model_name.isin(NATIVE_IFS_MODELS | NATIVE_6H_BLOCK_MODELS | NATIVE_12H_MOSMIX_MODELS)
            # Each group has one set of timestamps, so every value (including
            # nulls) must come from the same wave. Elevation is independent.
            for group, cols in [*FORECAST_FIELD_GROUPS.items(), (None, ("model_grid_elevation_m",))]:
                group_empty = dedup[list(cols)].isna().all(axis=1) & dedup["_is_ok"].eq(1)
                if group == "extrema":
                    # Native rows use the atomic path below, including empty groups.
                    group_empty &= ~native
                if group_empty.any():
                    populated = eligible_ok[list(cols)].notna().any(axis=1)
                    first = eligible_ok.loc[populated].drop_duplicates(pk, keep="first").set_index(pk)
                    target = group_empty.to_numpy() & pk_idx.isin(first.index)
                    if target.any():
                        donor = first.reindex(pk_idx[target])
                        donor.index = dedup.index[target]
                        copy_cols = list(cols)
                        if group is not None:
                            copy_cols.extend(f"{group}_{suffix}" for suffix in (
                                "upstream_lm_utc", "first_seen_utc", "effective_avail_utc", "availability_tier",
                            ))
                        dedup.loc[target, copy_cols] = donor[copy_cols]

                if group is not None:
                    group_nat_lm = (
                        dedup["_is_ok"].eq(1)
                        & dedup[list(cols)].notna().any(axis=1)
                        & dedup[f"{group}_upstream_lm_utc"].isna()
                    )
                    if group == "extrema":
                        group_nat_lm &= ~native
                    if group_nat_lm.any():
                        upg_donors = eligible_ok.loc[
                            eligible_ok[list(cols)].notna().any(axis=1)
                            & eligible_ok[f"{group}_upstream_lm_utc"].notna()
                            & eligible_ok[f"{group}_availability_tier"].eq("live_wallclock_verified")
                        ]
                        if len(upg_donors) > 0:
                            first_u = upg_donors.drop_duplicates(pk, keep="first").set_index(pk)
                            t_upg = group_nat_lm.to_numpy() & pk_idx.isin(first_u.index)
                            if t_upg.any():
                                d_u = first_u.reindex(pk_idx[t_upg])
                                d_u.index = dedup.index[t_upg]
                                copy_cols = [
                                    *cols,
                                    *(f"{group}_{s}" for s in (
                                        "upstream_lm_utc", "first_seen_utc", "effective_avail_utc", "availability_tier",
                                    )),
                                ]
                                dedup.loc[t_upg, copy_cols] = d_u[copy_cols]

            # Never splice a later component onto the earlier group's arrival.
            # The entire native pair, window and clocks must travel together.
            pair = ["fc_tmax_c", "fc_tmin_c"]

            partial = native & dedup["_is_ok"].eq(1) & ~valid_native_extrema(dedup)
            if not repair_windowless_extrema:
                # A legacy pair without any declared window is immutable in
                # ordinary merges. Collector retries can replace it as a unit.
                partial &= ~(dedup.fc_extrema_window_hours.isna() & dedup[pair].notna().all(axis=1))
            if partial.any():
                complete = eligible_ok.loc[valid_native_extrema(eligible_ok)].drop_duplicates(pk).set_index(pk)
                target = partial.to_numpy() & pk_idx.isin(complete.index)
                if target.any():
                    donor = complete.reindex(pk_idx[target])
                    donor.index = dedup.index[target]
                    cols = [*FORECAST_FIELD_GROUPS["extrema"], "extrema_upstream_lm_utc",
                            "extrema_first_seen_utc", "extrema_effective_avail_utc", "extrema_availability_tier"]
                    dedup.loc[target, cols] = donor[cols]

    dedup = dedup.drop(columns=["_origin", "_is_ok", "_has_lm_ok", "_fs_ns", "_rank_origin"])
    dedup = normalize_live_forecasts_v2_df(dedup)
    info = atomic_write_parquet(dedup, safe_dest, LIVE_FORECASTS_V2_SCHEMA, sort_by=LIVE_FORECASTS_V2_PK)
    return dedup, info


def normalize_shadow_forecasts_v2_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a shadow forecast DataFrame to the exact `SHADOW_FORECASTS_V2_SCHEMA`."""
    if df is None or len(df) == 0:
        return empty_df_for_schema(SHADOW_FORECASTS_V2_SCHEMA)
    out = df.copy()
    if "effective_avail_utc" not in out.columns and "max_input_effective_avail_utc" in out.columns:
        out["effective_avail_utc"] = out["max_input_effective_avail_utc"]
    for field in SHADOW_FORECASTS_V2_SCHEMA:
        if field.name not in out.columns:
            if not field.nullable:
                raise KeyError(f"Missing required shadow column {field.name!r}")
            out[field.name] = np.nan if pa.types.is_floating(field.type) else None
    for ts_col in (
        "forecast_init_time_utc",
        "forecast_valid_time_utc",
        "cutoff_utc",
        "shadow_forecast_issued_utc",
        "max_input_effective_avail_utc",
        "effective_avail_utc",
        "upstream_last_modified_utc",
        "wall_clock_first_seen_utc",
    ):
        out[ts_col] = to_utc_ns(out[ts_col])
    return out[[f.name for f in SHADOW_FORECASTS_V2_SCHEMA]]


def _values_equal_strict(a: Any, b: Any) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)) and bool(a == b)
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return bool(np.isclose(float(a), float(b), rtol=0.0, atol=1e-9))
    return bool(a == b)


_SHADOW_APPEND_COMPARE_COLS: Final[tuple[str, ...]] = (
    "cutoff_mode",
    "forecast_valid_time_utc",
    "cutoff_utc",
    "shadow_forecast_issued_utc",
    "pred_value",
    "pred_raw_unclamped",
    "wind_clamped",
    "extrema_method",
    "is_official_agency",
    "provenance_class",
    "station_regime",
    "model_artifact_sha256",
    "routed_model",
    "n_models_used",
    "n_hist_unique_days",
    "models_used_csv",
    "effective_avail_utc",
    "max_input_effective_avail_utc",
    "upstream_last_modified_utc",
    "wall_clock_first_seen_utc",
    "availability_tier",
    "snapshot_id",
    "domain_note",
)


def _prepare_shadow_append(
    new_df: pd.DataFrame,
    dest_path: Path | str,
) -> tuple[Path, pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Read-only conflict check & diff preparation shared by `validate_shadow_append_no_conflict` and `append_shadow_forecasts_v2`."""
    safe_dest = assert_safe_v2_output_path(dest_path)
    inc = normalize_shadow_forecasts_v2_df(new_df)
    pk = list(SHADOW_FORECASTS_V2_PK)

    if len(inc) > 0:
        dup_inc = int(inc.duplicated(subset=pk).sum())
        if dup_inc > 0:
            raise SnapshotImmutabilityError(
                f"Incoming shadow frame has {dup_inc} duplicate 6-tuple PKs {pk}"
            )

    if safe_dest.is_file():
        old = normalize_shadow_forecasts_v2_df(pd.read_parquet(safe_dest))
    else:
        old = empty_df_for_schema(SHADOW_FORECASTS_V2_SCHEMA)

    if len(inc) == 0:
        return safe_dest, old, inc, inc, 0

    if len(old) > 0:
        old_idx = old.set_index(pk)
        inc_idx = inc.set_index(pk)
        overlap = inc_idx.index.intersection(old_idx.index)
        if len(overlap) > 0:
            for key in overlap:
                r_old = old_idx.loc[key]
                r_inc = inc_idx.loc[key]
                for c in _SHADOW_APPEND_COMPARE_COLS:
                    if not _values_equal_strict(r_old[c], r_inc[c]):
                        raise SnapshotImmutabilityError(
                            f"Refusing to mutate/overwrite existing shadow PK {key!r}: "
                            f"column {c!r} differs ({r_old[c]!r} vs {r_inc[c]!r})"
                        )
        new_only = inc_idx.loc[inc_idx.index.difference(old_idx.index)].reset_index()
        n_idem = int(len(overlap))
    else:
        new_only = inc
        n_idem = 0

    return safe_dest, old, inc, new_only, n_idem


def validate_shadow_append_no_conflict(
    new_df: pd.DataFrame,
    dest_path: Path | str,
) -> dict[str, int]:
    """Read-only pre-flight PK conflict check against consolidated `shadow_forecasts_v2.parquet`.

    Raises `SnapshotImmutabilityError` with ZERO disk mutations if any incoming 6-tuple PK
    collides with an existing differing row (enabling atomic `ShadowEngineV2.seal_cutoff()`).
    """
    _, old, inc, new_only, n_idem = _prepare_shadow_append(new_df, dest_path)
    return {
        "existing_rows": int(len(old)),
        "incoming_rows": int(len(inc)),
        "new_rows": int(len(new_only)),
        "idempotent_existing_rows": int(n_idem),
    }


def append_shadow_forecasts_v2(
    new_df: pd.DataFrame,
    dest_path: Path | str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strictly append-only writer for consolidated `shadow_forecasts_v2.parquet`.

    Enforces exact 6-tuple `SHADOW_FORECASTS_V2_PK` uniqueness:
    - If an incoming PK does not exist: appends it.
    - If an incoming PK already exists:
      - If every non-key field matches (absolute float tolerance 1e-9), the append is an idempotent no-op.
      - Otherwise (e.g., `retroactive_catchup_audit` colliding with `prospective_strict`, or differing
        prediction/hash/channel) -> **raises `SnapshotImmutabilityError`**, leaving existing file intact!
    """
    pk = list(SHADOW_FORECASTS_V2_PK)
    safe_dest, old, inc, new_only, n_idem = _prepare_shadow_append(new_df, dest_path)

    if len(inc) == 0:
        if not safe_dest.is_file():
            info = atomic_write_parquet(old, safe_dest, SHADOW_FORECASTS_V2_SCHEMA, sort_by=pk)
            return old, {**info, "added_rows": 0, "idempotent_existing_rows": 0}
        return old, {
            "path": str(safe_dest),
            "rows": int(len(old)),
            "bytes": int(safe_dest.stat().st_size),
            "sha256": compute_file_sha256(safe_dest),
            "added_rows": 0,
            "idempotent_existing_rows": 0,
        }

    if len(new_only) == 0 and safe_dest.is_file():
        return old, {
            "path": str(safe_dest),
            "rows": int(len(old)),
            "bytes": int(safe_dest.stat().st_size),
            "sha256": compute_file_sha256(safe_dest),
            "added_rows": 0,
            "idempotent_existing_rows": n_idem,
        }

    combined = pd.concat([old, new_only], axis=0, ignore_index=True) if len(old) > 0 else new_only.copy()
    combined = normalize_shadow_forecasts_v2_df(combined)
    info = atomic_write_parquet(combined, safe_dest, SHADOW_FORECASTS_V2_SCHEMA, sort_by=pk)
    return combined, {**info, "added_rows": int(len(new_only)), "idempotent_existing_rows": n_idem}


# ---------------------------------------------------------------------------
# Canonical M4_120 Station Universe Loader (Portable Devbox + CI)
# ---------------------------------------------------------------------------


def _extract_wmo5(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if re.fullmatch(r"\d{5}\.0+", s):
        return s[:5]
    if re.fullmatch(r"\d{5}", s):
        return s
    return None


def is_hard_cold_start_station(station_id: str, extra_locked: Sequence[str] = ()) -> bool:
    """Return True iff `station_id` is locked cold-start (`HOLDOUT_9`, `RES_*`, `T22_*`, `TARGET*`)."""
    sid = str(station_id)
    if sid in HOLDOUT_9_IDS or sid in extra_locked:
        return True
    match = re.match(r"^WMO_(\d{5})(?:$|_)", sid)
    return sid.startswith(HARD_COLD_START_PREFIXES) or bool(match and match[1] in HOLDOUT_9_WMOS)


def load_v2_stations(paths: PathConfig | None = None, *, prefer_seed: bool = True) -> pd.DataFrame:
    """Load the canonical deduplicated `M4_120` station universe (`0` NaN elevs, `WMO_56187=545.64m`).

    Uses compact pre-exported `seed/m4_120_stations.parquet` if present (100% portable for CI),
    otherwise delegates cleanly to M4 `build_m4_station_universe(mosmix_wmo_ids=MOSMIX_24_EXACT_WMO_IDS)`
    keeping `WMO_52866`, `WMO_52866_LOC2`, and `WMO_52866_AIRPORT` strictly distinct.
    """
    cfg = paths or resolve_paths()
    seed_stns = cfg.seed_dir / "m4_120_stations.parquet"
    if prefer_seed and seed_stns.is_file():
        df = pd.read_parquet(seed_stns)
        if int(df["station_elev_m"].isna().sum()) > 0:
            raise ValueError(f"NaN station_elev_m in {seed_stns}")
        if "is_mosmix_exact" not in df.columns:
            mos_set = set(MOSMIX_24_EXACT_WMO_IDS)
            df["is_mosmix_exact"] = df["wmo_id"].astype(str).isin(mos_set)
        return df.reset_index(drop=True)

    from tp07_eval.official_pp.live_scorer import build_m4_station_universe

    out = build_m4_station_universe(
        mosmix_wmo_ids=MOSMIX_24_EXACT_WMO_IDS,
        live_obs_path=cfg.legacy_live_obs_parquet if cfg.legacy_live_obs_parquet is not None else Path("/home/antigravity/tp_weather_07/artifacts/path_clite/live_obs.parquet"),
        master_csv_path=cfg.master_stations_csv,
    ).copy()
    mos_set = set(MOSMIX_24_EXACT_WMO_IDS)
    out["is_mosmix_exact"] = out["wmo_id"].map(lambda w: (str(w) in mos_set) if pd.notna(w) else False).astype(bool)
    if int(out["station_elev_m"].isna().sum()) > 0:
        raise ValueError("Non-finite station_elev_m in M4_120 station universe")
    if out["station_id"].duplicated().any():
        raise ValueError("Duplicate station_id in M4_120 station universe")
    return out.reset_index(drop=True)
