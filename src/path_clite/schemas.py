"""Canonical Arrow/Parquet schemas, contracts, and station metadata for Path C-Lite.

Defines the exact column contracts from ``PROJECT.md`` §4 for all three live tables:
  1. ``live_forecasts.parquet`` keyed on ``(station_id, model_name, forecast_init_time_utc, forecast_lead_hours)``
  2. ``live_obs.parquet`` keyed strictly on ``(station_id, valid_time_utc)`` (ZERO lead column!)
  3. ``shadow_forecasts.parquet`` keyed on ``(station_id, model_tag, forecast_init_time_utc, forecast_lead_hours)``

All timestamp columns are enforced as strict Arrow ``timestamp[ns, tz=UTC]`` and all string
columns as ``pa.string()`` (zero ``large_string``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tp07.common.constants import (
    ARTIFACTS_ROOT,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    CORE_TRAIN_ONLY_6_IDS,
    DEFAULT_DATA_ROOT,
    HOLDOUT_9_IDS,
    MASTER_STATIONS_CSV_PATH,
    MODEL_NAME_TO_SHORT,
)
from tp07.common.runtime import to_utc_ns

# ---------------------------------------------------------------------------
# Canonical Paths & Arrow Primitive Types
# ---------------------------------------------------------------------------

TS_UTC_NS: Final[pa.TimestampType] = pa.timestamp("ns", tz="UTC")

PATH_CLITE_ARTIFACTS_DIR: Final[Path] = ARTIFACTS_ROOT / "path_clite"
LIVE_FORECASTS_PATH: Final[Path] = PATH_CLITE_ARTIFACTS_DIR / "live_forecasts.parquet"
FORECAST_COLLECTOR_RUN_PATH: Final[Path] = PATH_CLITE_ARTIFACTS_DIR / "forecast_collector_run.json"
LIVE_OBS_PATH: Final[Path] = PATH_CLITE_ARTIFACTS_DIR / "live_obs.parquet"
OBS_COLLECTOR_RUN_PATH: Final[Path] = PATH_CLITE_ARTIFACTS_DIR / "obs_collector_run.json"
SHADOW_FORECASTS_PATH: Final[Path] = PATH_CLITE_ARTIFACTS_DIR / "shadow_forecasts.parquet"
SHADOW_MODEL_CONFIG_PATH: Final[Path] = PATH_CLITE_ARTIFACTS_DIR / "shadow_model_config.json"
DAY1_LIVE_SUMMARY_PATH: Final[Path] = PATH_CLITE_ARTIFACTS_DIR / "day1_live_summary.json"

MODEL_GRID_ELEVATIONS_PATH: Final[Path] = (
    DEFAULT_DATA_ROOT / "D4_地面观测与历史业务预报" / "processed" / "model_grid_elevations.parquet"
)
TARGET_22_BASELINE_CSV_PATH: Final[Path] = (
    DEFAULT_DATA_ROOT / "D4_D8_Documentation" / "d2_target_22_baseline.csv"
)

# ---------------------------------------------------------------------------
# Closed Vocabularies & Model Registry
# ---------------------------------------------------------------------------

AVAILABILITY_TIERS: Final[frozenset[str]] = frozenset(
    {
        "live_wallclock_verified",
        "live_late_catchup",
        "live_unavailable",
    }
)

MISSING_REASONS: Final[frozenset[str]] = frozenset(
    {
        "ok",
        "http_404_not_published",
        "http_429_rate_limited",
        "timeout",
        "decode_error",
        "cutoff_exceeded",
        "lead_unsupported",
        "network_error",
    }
)

STATION_REGIMES: Final[frozenset[str]] = frozenset(
    {
        "existing",
        "new_cold_start",
    }
)

OBS_SOURCES_PRIMARY: Final[frozenset[str]] = frozenset(
    {
        "OGIMET_SYNOP",
        "AWC_METAR",
        "NOAA_GHCNH",
        "NOAA_IGRA",
    }
)

PATH_CLITE_MODEL_SHORT_MAP: Final[dict[str, str]] = {
    **MODEL_NAME_TO_SHORT,
    "dwd_aicon_global": "AICON",
}

PATH_CLITE_CORE_MODELS: Final[tuple[str, ...]] = (
    "ecmwf_aifs_single",
    "ecmwf_ifs_hres",
    "noaa_gfs",
    "noaa_aigfs",
    "dwd_icon_global",
    "cma_grapes_global",
)

# ---------------------------------------------------------------------------
# 1. live_forecasts.parquet Schema & Contract (PROJECT.md §4)
# ---------------------------------------------------------------------------

LIVE_FORECASTS_PK: Final[tuple[str, ...]] = (
    "station_id",
    "model_name",
    "forecast_init_time_utc",
    "forecast_lead_hours",
)

LIVE_FORECASTS_REQUIRED_COLS: Final[tuple[str, ...]] = (
    "station_id",
    "model_name",
    "forecast_init_time_utc",
    "forecast_lead_hours",
    "forecast_valid_time_utc",
    "upstream_last_modified_utc",
    "wall_clock_first_seen_utc",
    "collector_fetch_done_utc",
    "availability_tier",
    "missing_reason",
    "forecast_t2m_c",
)

LIVE_FORECASTS_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        # Primary key + valid time
        pa.field("station_id", pa.string(), nullable=False),
        pa.field("model_name", pa.string(), nullable=False),
        pa.field("model_short", pa.string(), nullable=False),
        pa.field("model_version", pa.string(), nullable=False),
        pa.field("forecast_init_time_utc", TS_UTC_NS, nullable=False),
        pa.field("forecast_lead_hours", pa.int16(), nullable=False),
        pa.field("forecast_valid_time_utc", TS_UTC_NS, nullable=False),
        # Dual arrival-time & availability audit columns (100% UTC ns)
        pa.field("upstream_last_modified_utc", TS_UTC_NS, nullable=True),
        pa.field("wall_clock_first_seen_utc", TS_UTC_NS, nullable=False),
        pa.field("collector_fetch_done_utc", TS_UTC_NS, nullable=False),
        pa.field("availability_tier", pa.string(), nullable=False),
        pa.field("missing_reason", pa.string(), nullable=False),
        # Core forecast T2m and meteorological auxiliary variables
        pa.field("forecast_t2m_c", pa.float64(), nullable=True),
        pa.field("fc_dpt_c", pa.float64(), nullable=True),
        pa.field("fc_rh_pct", pa.float64(), nullable=True),
        pa.field("fc_cloud_pct", pa.float64(), nullable=True),
        pa.field("fc_wind_ms", pa.float64(), nullable=True),
        pa.field("fc_u10_ms", pa.float64(), nullable=True),
        pa.field("fc_v10_ms", pa.float64(), nullable=True),
        pa.field("fc_sp_hpa", pa.float64(), nullable=True),
        pa.field("fc_pblh_m", pa.float64(), nullable=True),
        # Station metadata & provenance
        pa.field("station_cohort", pa.string(), nullable=False),
        pa.field("latitude", pa.float64(), nullable=False),
        pa.field("longitude", pa.float64(), nullable=False),
        pa.field("station_elev_m", pa.float64(), nullable=True),
        pa.field("model_grid_elevation_m", pa.float64(), nullable=True),
        pa.field("elevation_adjusted", pa.bool_(), nullable=False),
        pa.field("provenance_class", pa.int8(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_url", pa.string(), nullable=False),
    ]
)

# ---------------------------------------------------------------------------
# 2. live_obs.parquet Schema & Contract (PROJECT.md §4 — ZERO lead column!)
# ---------------------------------------------------------------------------

LIVE_OBS_PK: Final[tuple[str, ...]] = (
    "station_id",
    "valid_time_utc",
)

LIVE_OBS_REQUIRED_COLS: Final[tuple[str, ...]] = (
    "station_id",
    "valid_time_utc",
    "obs_t2m_c",
    "obs_source_primary",
    "obs_first_seen_utc",
    "obs_reconciled_ghcnh_c",
)

LIVE_OBS_FORBIDDEN_LEAD_COLS: Final[frozenset[str]] = frozenset(
    {
        "lead",
        "lead_hours",
        "forecast_lead_hours",
        "forecast_init_time",
        "forecast_init_time_utc",
    }
)

LIVE_OBS_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        # Strict (station_id, valid_time_utc) key — ZERO lead column!
        pa.field("station_id", pa.string(), nullable=False),
        pa.field("valid_time_utc", TS_UTC_NS, nullable=False),
        pa.field("obs_t2m_c", pa.float64(), nullable=True),
        pa.field("obs_source_primary", pa.string(), nullable=False),
        pa.field("obs_first_seen_utc", TS_UTC_NS, nullable=False),
        pa.field("obs_reconciled_ghcnh_c", pa.float64(), nullable=True),
        # Optional helper fields (safe defaults if omitted by caller)
        pa.field("obs_reconciled_source", pa.string(), nullable=True),
        pa.field("obs_reconciled_utc", TS_UTC_NS, nullable=True),
        pa.field("obs_dpt_c", pa.float64(), nullable=True),
        pa.field("obs_station_pressure_hpa", pa.float64(), nullable=True),
        pa.field("obs_wind_ms", pa.float64(), nullable=True),
        pa.field("obs_quality_flag", pa.string(), nullable=False),
        pa.field("raw_report", pa.string(), nullable=True),
    ]
)

# ---------------------------------------------------------------------------
# 3. shadow_forecasts.parquet Schema & Contract (PROJECT.md §4)
# ---------------------------------------------------------------------------

SHADOW_FORECASTS_PK: Final[tuple[str, ...]] = (
    "station_id",
    "model_tag",
    "forecast_init_time_utc",
    "forecast_lead_hours",
)

SHADOW_FORECASTS_REQUIRED_COLS: Final[tuple[str, ...]] = (
    "station_id",
    "model_tag",
    "forecast_init_time_utc",
    "forecast_lead_hours",
    "forecast_valid_time_utc",
    "shadow_forecast_issued_utc",
    "pred_t2m_c",
    "station_regime",
    "model_artifact_sha256",
)

SHADOW_FORECASTS_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("station_id", pa.string(), nullable=False),
        pa.field("model_tag", pa.string(), nullable=False),
        pa.field("forecast_init_time_utc", TS_UTC_NS, nullable=False),
        pa.field("forecast_lead_hours", pa.int16(), nullable=False),
        pa.field("forecast_valid_time_utc", TS_UTC_NS, nullable=False),
        pa.field("shadow_forecast_issued_utc", TS_UTC_NS, nullable=False),
        pa.field("pred_t2m_c", pa.float64(), nullable=True),
        pa.field("station_regime", pa.string(), nullable=False),
        pa.field("model_artifact_sha256", pa.string(), nullable=False),
        # Optional helper diagnostics (nullable; filled safely if omitted)
        pa.field("routed_model", pa.string(), nullable=True),
        pa.field("n_models_used", pa.int16(), nullable=True),
        pa.field("n_hist_unique_days", pa.int32(), nullable=True),
        pa.field("models_used_csv", pa.string(), nullable=True),
        pa.field("cutoff_channel", pa.string(), nullable=True),
    ]
)

_OPTIONAL_DEFAULTS: Final[dict[str, Any]] = {
    "obs_quality_flag": "pass",
    "elevation_adjusted": False,
    "provenance_class": np.int8(1),
}

# ---------------------------------------------------------------------------
# Strict Arrow Conversion, Atomic Parquet/JSON & Validation Helpers
# ---------------------------------------------------------------------------


def utc_now() -> pd.Timestamp:
    """Return real current UTC wall-clock timestamp with nanosecond precision."""
    return pd.Timestamp.now(tz="UTC").as_unit("ns")


def _series_to_arrow_strict(series: pd.Series, field: pa.Field) -> pa.Array:
    """Convert a pandas Series to an exact PyArrow array matching ``field`` (zero ``large_string``)."""
    dtype = field.type
    n = len(series)

    if pa.types.is_timestamp(dtype):
        if n == 0:
            arr = pa.array([], type=dtype)
        else:
            ts_ns = to_utc_ns(series)
            arr = pa.Array.from_pandas(ts_ns, type=dtype)
    elif pa.types.is_string(dtype):
        if n == 0:
            arr = pa.array([], type=pa.string())
        else:
            vals: list[str | None] = []
            for v in series.tolist():
                if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
                    vals.append(None)
                else:
                    vals.append(str(v))
            arr = pa.array(vals, type=pa.string())
    elif pa.types.is_boolean(dtype):
        if n == 0:
            arr = pa.array([], type=pa.bool_())
        else:
            bvals: list[bool | None] = []
            for v in series.tolist():
                if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
                    bvals.append(None)
                else:
                    bvals.append(bool(v))
            arr = pa.array(bvals, type=pa.bool_())
    elif pa.types.is_integer(dtype):
        if n == 0:
            arr = pa.array([], type=dtype)
        else:
            ivals: list[int | None] = []
            for v in series.tolist():
                if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
                    ivals.append(None)
                else:
                    ivals.append(int(v))
            arr = pa.array(ivals, type=dtype)
    elif pa.types.is_floating(dtype):
        if n == 0:
            arr = pa.array([], type=dtype)
        else:
            fvals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
            arr = pa.array(fvals, type=dtype, from_pandas=True)
    else:
        arr = pa.array(series.tolist(), type=dtype)

    if not field.nullable and arr.null_count > 0:
        raise ValueError(
            f"Non-nullable column {field.name!r} contains {arr.null_count} null value(s)"
        )
    return arr


def dataframe_to_strict_arrow_table(
    df: pd.DataFrame,
    schema: pa.Schema,
    *,
    fill_missing_optional: bool = True,
) -> pa.Table:
    """Convert ``df`` to a PyArrow Table strictly conforming to ``schema``."""
    work = df.copy()
    if schema is LIVE_OBS_SCHEMA:
        bad = LIVE_OBS_FORBIDDEN_LEAD_COLS.intersection(work.columns)
        if bad:
            raise ValueError(
                f"live_obs.parquet strictly forbids lead/init columns; found {sorted(bad)}"
            )

    n = len(work)
    arrays: list[pa.Array] = []
    for field in schema:
        if field.name not in work.columns:
            if not fill_missing_optional:
                raise KeyError(f"Missing required schema column: {field.name!r}")
            if field.name in _OPTIONAL_DEFAULTS:
                col_series = pd.Series([_OPTIONAL_DEFAULTS[field.name]] * n)
            elif field.nullable:
                if pa.types.is_timestamp(field.type):
                    col_series = pd.Series([pd.NaT] * n, dtype="datetime64[ns, UTC]")
                elif pa.types.is_floating(field.type):
                    col_series = pd.Series([np.nan] * n, dtype=np.float64)
                else:
                    col_series = pd.Series([None] * n, dtype=object)
            else:
                raise KeyError(f"Missing required non-nullable column: {field.name!r}")
        else:
            col_series = work[field.name]
        arrays.append(_series_to_arrow_strict(col_series, field))

    return pa.Table.from_arrays(arrays, schema=schema)


def atomic_write_parquet(
    df: pd.DataFrame,
    path: Path | str,
    schema: pa.Schema,
    *,
    dedup_pk: Sequence[str] | None = None,
    sort_by: Sequence[str] | None = None,
    fill_missing_optional: bool = True,
    compression: str = "zstd",
    compression_level: int = 3,
) -> Path:
    """Atomically write ``df`` to a strict-schema Parquet file with optional PK dedup & sort."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    out_df = df.copy()
    if dedup_pk and len(out_df) > 0:
        out_df = out_df.drop_duplicates(subset=list(dedup_pk), keep="last")
    if sort_by and len(out_df) > 0:
        present_sort = [c for c in sort_by if c in out_df.columns]
        if present_sort:
            out_df = out_df.sort_values(present_sort, kind="mergesort")
    out_df = out_df.reset_index(drop=True)

    table = dataframe_to_strict_arrow_table(
        out_df, schema, fill_missing_optional=fill_missing_optional
    )

    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        pq.write_table(
            table,
            tmp_path,
            compression=compression,
            compression_level=compression_level,
            use_dictionary=True,
            write_statistics=True,
        )
        with tmp_path.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def upsert_parquet(
    new_df: pd.DataFrame,
    path: Path | str,
    schema: pa.Schema,
    *,
    pk: Sequence[str],
    sort_by: Sequence[str] | None = None,
    fill_missing_optional: bool = True,
    preserve_first_seen_col: str | None = None,
) -> pd.DataFrame:
    """Idempotently upsert ``new_df`` into an existing Parquet table on primary key ``pk``.

    If ``preserve_first_seen_col`` is specified (e.g., ``wall_clock_first_seen_utc`` or
    ``obs_first_seen_utc``), preserves the earliest non-null first-seen timestamp for
    existing primary keys across re-runs (never overwriting a truthful first-seen clock).
    """
    target = Path(path)
    pk_list = list(pk)
    if target.is_file():
        existing_df = pq.read_table(target).to_pandas()
    else:
        existing_df = pd.DataFrame(columns=schema.names)

    if len(existing_df) == 0:
        merged = new_df.copy()
    elif len(new_df) == 0:
        merged = existing_df.copy()
    else:
        first_seen_map: dict[tuple[Any, ...], pd.Timestamp] = {}
        if preserve_first_seen_col and preserve_first_seen_col in existing_df.columns:
            existing_df[preserve_first_seen_col] = to_utc_ns(existing_df[preserve_first_seen_col])
            for key_vals, ts_val in zip(
                zip(*(existing_df[c].tolist() for c in pk_list)),
                existing_df[preserve_first_seen_col].tolist(),
            ):
                if pd.notna(ts_val):
                    prev = first_seen_map.get(key_vals)
                    if prev is None or ts_val < prev:
                        first_seen_map[key_vals] = ts_val

        # Align timestamp columns before concat to avoid pandas dtype warnings
        for field in schema:
            if pa.types.is_timestamp(field.type):
                if field.name in existing_df.columns:
                    existing_df[field.name] = to_utc_ns(existing_df[field.name])
                if field.name in new_df.columns:
                    new_df = new_df.copy()
                    new_df[field.name] = to_utc_ns(new_df[field.name])

        merged = pd.concat([existing_df, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=pk_list, keep="last").reset_index(drop=True)

        if preserve_first_seen_col and first_seen_map and preserve_first_seen_col in merged.columns:
            merged[preserve_first_seen_col] = to_utc_ns(merged[preserve_first_seen_col])
            restored: list[Any] = []
            for key_vals, cur_ts in zip(
                zip(*(merged[c].tolist() for c in pk_list)),
                merged[preserve_first_seen_col].tolist(),
            ):
                old_ts = first_seen_map.get(key_vals)
                if old_ts is not None and (pd.isna(cur_ts) or old_ts < cur_ts):
                    restored.append(old_ts)
                else:
                    restored.append(cur_ts)
            merged[preserve_first_seen_col] = to_utc_ns(pd.Series(restored))

    atomic_write_parquet(
        merged,
        target,
        schema,
        dedup_pk=pk_list,
        sort_by=sort_by or pk_list,
        fill_missing_optional=fill_missing_optional,
    )
    return pq.read_table(target).to_pandas()


def validate_parquet_contract(
    path_or_table: Path | str | pa.Table,
    expected_schema: pa.Schema,
    *,
    pk: Sequence[str] | None = None,
    forbidden_columns: Iterable[str] = (),
) -> dict[str, Any]:
    """Validate strict Arrow schema, timestamp[ns, tz=UTC], zero large_string, and PK uniqueness."""
    table = (
        path_or_table
        if isinstance(path_or_table, pa.Table)
        else pq.read_table(Path(path_or_table))
    )
    actual_schema = table.schema

    bad_forbidden = set(forbidden_columns).intersection(actual_schema.names)
    if bad_forbidden:
        raise AssertionError(f"Forbidden columns present: {sorted(bad_forbidden)}")

    for field in actual_schema:
        if pa.types.is_large_string(field.type):
            raise AssertionError(f"Column {field.name!r} uses forbidden large_string dtype")
        if pa.types.is_timestamp(field.type) and field.type != TS_UTC_NS:
            raise AssertionError(
                f"Timestamp column {field.name!r} has type {field.type}, expected {TS_UTC_NS}"
            )

    for exp_field in expected_schema:
        if exp_field.name not in actual_schema.names:
            raise AssertionError(f"Missing expected column: {exp_field.name!r}")
        act_field = actual_schema.field(exp_field.name)
        if act_field.type != exp_field.type:
            raise AssertionError(
                f"Column {exp_field.name!r} type mismatch: got {act_field.type}, expected {exp_field.type}"
            )
        if not exp_field.nullable and table.column(exp_field.name).null_count > 0:
            raise AssertionError(
                f"Non-nullable column {exp_field.name!r} has {table.column(exp_field.name).null_count} nulls"
            )

    dup_count = 0
    if pk and table.num_rows > 0:
        df_pk = table.select(list(pk)).to_pandas()
        dup_count = int(df_pk.duplicated(subset=list(pk)).sum())
        if dup_count > 0:
            raise AssertionError(f"Found {dup_count} duplicate rows on primary key {tuple(pk)}")

    return {
        "rows": int(table.num_rows),
        "columns": int(table.num_columns),
        "pk_duplicates": dup_count,
        "schema_valid": True,
    }


def compute_file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(payload: Any, path: Path | str) -> Path:
    """Atomically write JSON with UTF-8 encoding and deterministic sorted formatting."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n"
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_text(text, encoding="utf-8")
        with tmp_path.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Canonical Path C-Lite Station & Model-Grid-Elevation Loaders
# ---------------------------------------------------------------------------


def _clean_opt_str(val: Any) -> str | None:
    if val is None or val is pd.NA or (isinstance(val, float) and math.isnan(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def load_path_clite_stations(
    *,
    include_target_22: bool = True,
    include_train_only_6: bool = False,
    master_csv: Path = MASTER_STATIONS_CSV_PATH,
    target_22_csv: Path = TARGET_22_BASELINE_CSV_PATH,
) -> pd.DataFrame:
    """Load canonical Path C-Lite stations: 53 core + 9 locked holdout (+ 22 Tibet target coords).

    Enforces canonical elevation contract: ``station_elev_m = COALESCE(elevation_m, dem_30m_elevation_m)``.
    Assigns ``station_regime`` strictly: ``'existing'`` for core stations, ``'new_cold_start'`` for
    the 9 locked holdout stations and 22 target coordinates.
    """
    ms = pd.read_csv(master_csv)
    ms_idx = ms.set_index("station_id")

    core_27_set = set(CORE_27_YR_IDS)
    core_26_set = set(CORE_26_SHORT_IDS)
    holdout_set = set(HOLDOUT_9_IDS)
    train_only_set = set(CORE_TRAIN_ONLY_6_IDS)

    ordered_ids: list[str] = list(CORE_53_IDS) + list(HOLDOUT_9_IDS)
    if include_train_only_6:
        ordered_ids.extend(CORE_TRAIN_ONLY_6_IDS)

    rows: list[dict[str, Any]] = []
    for sid in ordered_ids:
        if sid not in ms_idx.index:
            raise KeyError(f"Canonical station {sid!r} missing from {master_csv}")
        r = ms_idx.loc[sid]
        elev_raw = float(r["elevation_m"]) if pd.notna(r["elevation_m"]) else math.nan
        dem_30 = float(r["dem_30m_elevation_m"]) if pd.notna(r["dem_30m_elevation_m"]) else math.nan
        station_elev = elev_raw if math.isfinite(elev_raw) else dem_30

        if sid in core_27_set:
            cohort = "core_27_yr"
            regime = "existing"
        elif sid in core_26_set:
            cohort = "core_26_short"
            regime = "existing"
        elif sid in holdout_set:
            cohort = "holdout_9"
            regime = "new_cold_start"
        elif sid in train_only_set:
            cohort = "core_train_only_6"
            regime = "existing"
        else:
            cohort = "other"
            regime = "new_cold_start"

        rows.append(
            {
                "station_id": sid,
                "wmo_id": _clean_opt_str(r.get("wmo_id")),
                "icao_id": _clean_opt_str(r.get("icao_id")),
                "station_name": _clean_opt_str(r.get("station_name")) or sid,
                "region": _clean_opt_str(r.get("region")) or "",
                "latitude": float(r["latitude"]),
                "longitude": float(r["longitude"]),
                "station_elev_m": station_elev,
                "station_cohort": cohort,
                "station_regime": regime,
                "is_core_53": sid in core_27_set or sid in core_26_set,
                "is_holdout_9": sid in holdout_set,
                "is_target_22": bool(r.get("is_target_22")) if pd.notna(r.get("is_target_22")) else False,
            }
        )

    if include_target_22 and target_22_csv.is_file():
        t22 = pd.read_csv(target_22_csv)
        qoms_row = ms_idx.loc["RES_QOMS"] if "RES_QOMS" in ms_idx.index else None
        for _, r in t22.iterrows():
            d2_id = str(r["d2_id"]).strip()
            t_sid = f"T22_{d2_id}"
            if d2_id == "QOMS" and qoms_row is not None:
                lat = float(qoms_row["latitude"])
                lon = float(qoms_row["longitude"])
                elev = float(qoms_row["elevation_m"])
            else:
                lat = float(r["query_lat"]) if pd.notna(r["query_lat"]) else float(r["d3_lat"])
                lon = float(r["query_lon"]) if pd.notna(r["query_lon"]) else float(r["d3_lon"])
                elev = (
                    float(r["api_elevation_m"])
                    if pd.notna(r["api_elevation_m"])
                    else (
                        float(r["feb_station_elevation_m"])
                        if pd.notna(r["feb_station_elevation_m"])
                        else math.nan
                    )
                )
            rows.append(
                {
                    "station_id": t_sid,
                    "wmo_id": d2_id if (d2_id.isdigit() and len(d2_id) == 5) else None,
                    "icao_id": None,
                    "station_name": str(r["requested"]).strip(),
                    "region": str(r["region"]).strip(),
                    "latitude": lat,
                    "longitude": lon,
                    "station_elev_m": elev,
                    "station_cohort": "target_22",
                    "station_regime": "new_cold_start",
                    "is_core_53": False,
                    "is_holdout_9": False,
                    "is_target_22": True,
                }
            )

    return pd.DataFrame(rows)


def load_model_grid_elevations(
    elev_parquet: Path = MODEL_GRID_ELEVATIONS_PATH,
) -> dict[tuple[str, str], float]:
    """Load pre-verified native model grid elevations keyed by ``(station_id_or_entity_id, model_name)``."""
    if not elev_parquet.is_file():
        return {}
    df = pq.read_table(
        elev_parquet, columns=["entity_id", "station_id", "model_name", "model_grid_elevation_m"]
    ).to_pandas()
    lookup: dict[tuple[str, str], float] = {}
    for eid, sid, mname, elev in zip(
        df["entity_id"].tolist(),
        df["station_id"].tolist(),
        df["model_name"].tolist(),
        df["model_grid_elevation_m"].tolist(),
    ):
        if elev is None or (isinstance(elev, float) and math.isnan(elev)):
            continue
        ef = float(elev)
        m = str(mname)
        if eid is not None and str(eid):
            lookup[(str(eid), m)] = ef
        if sid is not None and not (isinstance(sid, float) and math.isnan(sid)) and str(sid):
            lookup[(str(sid), m)] = ef
    # Map shared grids: noaa_aigfs shares 0.25 deg GFS grid; dwd_aicon_global shares ICON R03B07 grid
    extra: dict[tuple[str, str], float] = {}
    for (ent, m), ef in lookup.items():
        if m == "noaa_gfs":
            extra[(ent, "noaa_aigfs")] = ef
        elif m == "dwd_icon_global":
            extra[(ent, "dwd_aicon_global")] = ef
    lookup.update(extra)
    return lookup


__all__ = [
    "AVAILABILITY_TIERS",
    "DAY1_LIVE_SUMMARY_PATH",
    "FORECAST_COLLECTOR_RUN_PATH",
    "LIVE_FORECASTS_PATH",
    "LIVE_FORECASTS_PK",
    "LIVE_FORECASTS_REQUIRED_COLS",
    "LIVE_FORECASTS_SCHEMA",
    "LIVE_OBS_FORBIDDEN_LEAD_COLS",
    "LIVE_OBS_PATH",
    "LIVE_OBS_PK",
    "LIVE_OBS_REQUIRED_COLS",
    "LIVE_OBS_SCHEMA",
    "MISSING_REASONS",
    "MODEL_GRID_ELEVATIONS_PATH",
    "OBS_COLLECTOR_RUN_PATH",
    "OBS_SOURCES_PRIMARY",
    "PATH_CLITE_ARTIFACTS_DIR",
    "PATH_CLITE_CORE_MODELS",
    "PATH_CLITE_MODEL_SHORT_MAP",
    "SHADOW_FORECASTS_PATH",
    "SHADOW_FORECASTS_PK",
    "SHADOW_FORECASTS_REQUIRED_COLS",
    "SHADOW_FORECASTS_SCHEMA",
    "SHADOW_MODEL_CONFIG_PATH",
    "STATION_REGIMES",
    "TARGET_22_BASELINE_CSV_PATH",
    "TS_UTC_NS",
    "atomic_write_json",
    "atomic_write_parquet",
    "compute_file_sha256",
    "dataframe_to_strict_arrow_table",
    "load_model_grid_elevations",
    "load_path_clite_stations",
    "upsert_parquet",
    "utc_now",
    "validate_parquet_contract",
]
