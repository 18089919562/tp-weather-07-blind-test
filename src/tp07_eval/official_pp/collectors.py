"""Feature F11: Production Live Official Post-Processing & High-Res Collectors (Reusable API for M4 & M5).

Exported collectors (strictly matching `PROJECT.md § Interface Contracts #4`):
1. `fetch_dwd_mosmix(stations_df, cycle_utc=None, ...)`       -> `provenance_class="official_station_mos"`
2. `fetch_naefs_bc(stations_df, init_utc, leads, ...)`        -> `provenance_class="official_gridded_bc_ensemble"`
3. `fetch_ecmwf_ifs_0p1(stations_df, init_utc, leads, ...)`   -> `provenance_class="official_highres_nwp"`
4. `fetch_ecmwf_aifs_ens(stations_df, init_utc, leads, ...)`  -> `provenance_class="official_ai_ensemble"`
5. `fetch_open_meteo_dem_ref(stations_df, init_utc, leads)`   -> `provenance_class="class4_third_party_dem_ref"` (`is_official_agency=False`)
6. `fetch_raw_nwp_comparators(stations_df, init_utc, leads)`  -> `provenance_class="official_raw_nwp"` (includes GFS Block-A aux)

CRITICAL EMPIRICAL SAFEGUARDS ENFORCED:
- Pure stdlib `zipfile` + `xml.etree.ElementTree` for DWD MOSMIX (zero `lxml`/`defusedxml`).
- `E_TTT` (MOSMIX) and `naefs_gespr` (NAEFS BC spread) are temperature error/std-dev magnitudes (`ΔK = Δ°C`):
  NEVER subtract `273.15` from `E_TTT` or `naefs_gespr`!
- DWD MOSMIX default `include_prefix_matches=False` matches strictly on exact 5-digit WMO IDs (`mosmix_match_type="exact_wmo"`),
  never silently conflating urban `56778` (1892m) with `WMO_56778_AIRPORT` (2103m).
- NAEFS BC `06Z`/`18Z` emit clean `missing_reason="cycle_unsupported"` without retrying `HTTP 403`;
  additive bias-corrected `10si` is clamped `>= 0.0` across scalar wind columns (`fc_wind_ms`, `fc_wind_raw_ms`)
  while preserving unclamped `decode_naefs_grib2_bytes()["10si_raw"]`, signed `fc_u10_ms`/`fc_v10_ms`, and `wind_clamp_audit`.
- Universal `bilinear_sample_regular_ll` handles BOTH `lon1=0.0` (NOAA) AND `lon1=180.0` (ECMWF `0p1`/`0p25`).
- AIFS-ENS computes per-member scalar wind speed `hypot(u_m, v_m)` BEFORE taking the 51-member ensemble mean.
- Open-Meteo strictly uses `IPv4HTTPAdapter`, `single-runs-api` primary (with per-model retry on `HTTP 400` and
  `previous-runs-api` fallback for `00Z` runs), and strict Class-4 segregation (`is_official_agency=False`).
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import io
import json
import math
import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from numbers import Integral
from typing import Any, Callable, Final, Iterable, Mapping, Sequence, TypeVar

import eccodes
import numpy as np
import pandas as pd
import requests

from tp07_eval.common.config import (
    HOLDOUT_9_IDS,
    MASTER_STATIONS_CSV_PATH,
    RESEARCH_AWS_30_IDS,
    to_utc_ns,
)
from tp07_eval.official_pp.http_utils import (
    MAX_HTTP_THREADS,
    MIN_DEADLINE_BUDGET_S,
    HttpResponseRecord,
    _close_response_quietly,
    _spawn_socket_abort,
    bilinear_sample_regular_ll,
    build_http_session,
    decode_regular_ll_grib2_message,
    grib_interval_hours,
    grib_step_metadata,
    matches_extrema_interval,
    matches_grib_field,
    haversine_km,
    normalize_cloud_pct,
    parse_http_last_modified,
    request_with_retry,
    split_grib2_messages,
    utc_now,
    validate_single_grib2_message,
)

_ORIG_REQUEST_WITH_RETRY: Final[Any] = request_with_retry

# ---------------------------------------------------------------------------
# Upstream Endpoints & Constants
# ---------------------------------------------------------------------------

DWD_MOSMIX_SINGLE_BASE: Final[str] = "https://opendata.dwd.de/weather/local_forecasts/mos/MOSMIX_L/single_stations"
DWD_MOSMIX_CYCLES_UTC: Final[tuple[int, ...]] = (3, 9, 15, 21)
DWD_NS: Final[dict[str, str]] = {
    "kml": "http://www.opengis.net/kml/2.2",
    "dwd": "https://opendata.dwd.de/weather/lib/pointforecast_dwd_extension_V1_0.xsd",
}

NAEFS_NOMADS_BASE: Final[str] = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/naefs/prod"
NAEFS_DEFAULT_STATS: Final[tuple[str, ...]] = ("geavg", "ge50pt", "ge10pt", "ge90pt", "gespr")

ECMWF_MIRRORS: Final[tuple[tuple[str, str], ...]] = (
    ("ECMWF_AWS_S3", "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"),
    ("ECMWF_GCS", "https://storage.googleapis.com/ecmwf-open-data"),
    ("ECMWF_DATA_INT", "https://data.ecmwf.int/forecasts"),
)
ECMWF_AUTHORITATIVE_LM_MIRRORS: Final[frozenset[str]] = frozenset({"ECMWF_AWS_S3", "ECMWF_GCS"})
_ECMWF_AUTHORITATIVE_MIRROR_INDICES: Final[tuple[int, ...]] = (0, 1)
_ECMWF_STICKY_MIRROR_IDX: int = 0  # Only authoritative mirrors may become sticky.
NOAA_GFS_MIRRORS: Final[tuple[tuple[str, str], ...]] = (
    ("NOAA_GFS_AWS_S3", "https://noaa-gfs-bdp-pds.s3.amazonaws.com"),
    ("NOAA_GFS_NOMADS", "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"),
)
NOAA_GEFS_MIRRORS: Final[tuple[tuple[str, str], ...]] = (
    ("NOAA_GEFS_AWS_S3", "https://noaa-gefs-pds.s3.amazonaws.com"),
    ("NOAA_GEFS_NOMADS", "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gefs/prod"),
)

OPEN_METEO_SINGLE_RUNS_URL: Final[str] = "https://single-runs-api.open-meteo.com/v1/forecast"
OPEN_METEO_PREV_RUNS_URL: Final[str] = "https://previous-runs-api.open-meteo.com/v1/forecast"
OPEN_METEO_DEFAULT_MODELS: Final[tuple[str, ...]] = (
    "ecmwf_ifs025",
    "ecmwf_aifs025_single",
    "gfs_global",
    "ecmwf_ifs",
)

G0_STD: Final[float] = 9.80665

# Closed collector missing_reason vocabulary (shared with M5 path_clite_v2)
MISSING_REASONS: Final[frozenset[str]] = frozenset(
    {
        "ok",
        "http_404_not_published",
        "http_403_forbidden",
        "http_400_bad_request",
        "http_429_rate_limited",
        "network_error",
        "timeout",
        "decode_error",
        "incomplete_ensemble",
        "cycle_unsupported",
        "upstream_sentinel_missing",
        "invalid_coordinates",
    }
)

# Unified Arrow-strict output schema shared by M4 & M5
UNIFIED_FORECAST_COLUMNS: Final[tuple[str, ...]] = (
    "station_id",
    "model_name",
    "model_short",
    "provenance_class",
    "provenance_class_code",
    "is_official_agency",
    "elevation_adjusted",
    "is_spread",
    "forecast_init_time_utc",
    "forecast_lead_hours",
    "forecast_valid_time_utc",
    "upstream_last_modified_utc",
    "wall_clock_first_seen_utc",
    "collector_fetch_done_utc",
    "availability_tier",
    "missing_reason",
    "forecast_t2m_c",
    "fc_t2m_spread_c",
    "fc_t2m_p10_c",
    "fc_t2m_p50_c",
    "fc_t2m_p90_c",
    "fc_tmax_c",
    "fc_tmin_c",
    "fc_extrema_window_hours",
    "fc_wind_ms",
    "fc_wind_raw_ms",
    "fc_u10_ms",
    "fc_v10_ms",
    "fc_wind_dir_deg",
    "fc_wind_err_est_ms",
    "fc_dpt_c",
    "fc_rh_pct",
    "fc_cloud_pct",
    "fc_sp_hpa",
    "n_members",
    "mosmix_match_type",
    "mosmix_wmo_id",
    "mosmix_dist_km",
    "mosmix_elev_diff_m",
    "dem_elevation_m",
    "model_grid_elevation_m",
    "latitude",
    "longitude",
    "station_elev_m",
    "source",
    "source_url",
)

_GROUPS = ("t2m", "wind", "extrema", "aux")
GROUP_PROVENANCE_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"{group}_{suffix}"
    for group in _GROUPS
    for suffix in ("upstream_lm_utc", "first_seen_utc", "effective_avail_utc", "availability_tier")
)
ClassifiedArrival = tuple[pd.Timestamp, pd.Timestamp, str | None]
PayloadArrival = tuple[pd.Timestamp, pd.Timestamp] | ClassifiedArrival
_TIER_RANK = {"live_wallclock_verified": 0, "live_late_catchup": 1, "live_unavailable": 2}


def classify_payload_tier(
    lm: pd.Timestamp, seen: pd.Timestamp, prior_tier: str | None = None,
) -> str:
    """Classify a single receipt without lifting a restriction from an earlier merge."""
    if prior_tier == "live_unavailable":
        return "live_unavailable"
    if prior_tier in (None, "live_wallclock_verified") and pd.notna(lm) and pd.notna(seen):
        if pd.Timedelta(seconds=-120) <= seen - lm <= pd.Timedelta(seconds=3600):
            return "live_wallclock_verified"
    return "live_late_catchup"


def latest_payload_arrival(arrivals: Iterable[PayloadArrival]) -> ClassifiedArrival:
    """Classify before taking maxima, which can hide the lag of a stale input."""
    items = list(arrivals)
    if not items:
        return pd.NaT, pd.NaT, None
    weakest = max((classify_payload_tier(*item) for item in items), key=_TIER_RANK.__getitem__)
    lms = [item[0] for item in items]
    seens = [item[1] for item in items]
    return (
        max(lms) if all(pd.notna(t) for t in lms) else pd.NaT,
        max(seens) if all(pd.notna(t) for t in seens) else pd.NaT,
        weakest,
    )


def payload_group_arrivals(times: Mapping[str, PayloadArrival]) -> dict[str, ClassifiedArrival]:
    """Group decoded parameters, requiring both vector components for wind."""
    def latest(*keys: str) -> ClassifiedArrival:
        return latest_payload_arrival(times[k] for k in keys if k in times)

    return {
        "t2m": latest("2t"),
        "wind": latest("10u", "10v") if "10u" in times and "10v" in times else latest(),
        "extrema": latest("tmax", "tmin", "mx2t3", "mn2t3", "mx2t6", "mn2t6"),
        "aux": latest("2d", "rh", "tcc", "sp"),
    }


def group_timestamp_columns(arrivals: Mapping[str, PayloadArrival]) -> dict[str, Any]:
    stamps = {}
    for group in _GROUPS:
        arrival = arrivals.get(group, (pd.NaT, pd.NaT, None))
        lm, seen = arrival[:2]
        empty = len(arrival) == 3 and arrival[2] is None and pd.isna(lm) and pd.isna(seen)
        stamps[f"{group}_upstream_lm_utc"] = lm
        stamps[f"{group}_first_seen_utc"] = seen
        stamps[f"{group}_availability_tier"] = None if empty else classify_payload_tier(*arrival)
    return stamps


def _single_payload_groups(row: Mapping[str, Any]) -> dict[str, PayloadArrival]:
    """MOSMIX, Open-Meteo DEM and individual NAEFS stats each use one response."""
    arrival = row["upstream_last_modified_utc"], row["wall_clock_first_seen_utc"]
    fields = {
        "t2m": ("forecast_t2m_c", "fc_t2m_spread_c"),
        "wind": ("fc_wind_ms", "fc_wind_raw_ms", "fc_u10_ms", "fc_v10_ms", "fc_wind_err_est_ms", "fc_wind_dir_deg"),
        "extrema": ("fc_tmax_c", "fc_tmin_c"),
        "aux": ("fc_dpt_c", "fc_rh_pct", "fc_cloud_pct", "fc_sp_hpa"),
    }
    return {g: arrival for g, cols in fields.items() if any(pd.notna(row.get(c)) for c in cols)}


_TS_COLS: Final[tuple[str, ...]] = (
    "forecast_init_time_utc",
    "forecast_valid_time_utc",
    "upstream_last_modified_utc",
    "wall_clock_first_seen_utc",
    "collector_fetch_done_utc",
)
_STR_COLS: Final[tuple[str, ...]] = (
    "station_id",
    "model_name",
    "model_short",
    "provenance_class",
    "availability_tier",
    "missing_reason",
    "mosmix_match_type",
    "mosmix_wmo_id",
    "source",
    "source_url",
)
_BOOL_COLS: Final[tuple[str, ...]] = ("is_official_agency", "elevation_adjusted", "is_spread")
_FLOAT_COLS: Final[tuple[str, ...]] = (
    "forecast_t2m_c",
    "fc_t2m_spread_c",
    "fc_t2m_p10_c",
    "fc_t2m_p50_c",
    "fc_t2m_p90_c",
    "fc_tmax_c",
    "fc_tmin_c",
    "fc_wind_ms",
    "fc_wind_raw_ms",
    "fc_u10_ms",
    "fc_v10_ms",
    "fc_wind_dir_deg",
    "fc_wind_err_est_ms",
    "fc_dpt_c",
    "fc_rh_pct",
    "fc_cloud_pct",
    "fc_sp_hpa",
    "mosmix_dist_km",
    "mosmix_elev_diff_m",
    "dem_elevation_m",
    "model_grid_elevation_m",
    "latitude",
    "longitude",
    "station_elev_m",
)


# ---------------------------------------------------------------------------
# Schema & Input Normalization Helpers
# ---------------------------------------------------------------------------


SCALAR_WIND_COLUMNS: Final[tuple[str, ...]] = ("fc_wind_ms", "fc_wind_raw_ms")
VECTOR_WIND_COLUMNS: Final[tuple[str, ...]] = ("fc_u10_ms", "fc_v10_ms")


def _empty_wind_clamp_audit() -> dict[str, Any]:
    return {
        "clamped_columns": list(SCALAR_WIND_COLUMNS),
        "vector_columns_preserved_unclamped": list(VECTOR_WIND_COLUMNS),
        "raw_clipped_row_count": 0,
        "pre_clip_min_wind_ms": None,
        "post_clip_min_wind_ms": None,
        "clipped_by_model": {},
    }


def merge_wind_clamp_audits(audits: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """Aggregate per-collector scalar wind clamping audits across DataFrame concatenation boundaries."""
    total_clipped = 0
    pre_mins: list[float] = []
    post_mins: list[float] = []
    by_model: dict[str, dict[str, Any]] = {}

    for audit in audits:
        if not audit or not isinstance(audit, Mapping):
            continue
        total_clipped += int(audit.get("raw_clipped_row_count") or 0)
        pre_v = audit.get("pre_clip_min_wind_ms")
        if pre_v is not None and math.isfinite(float(pre_v)):
            pre_mins.append(float(pre_v))
        post_v = audit.get("post_clip_min_wind_ms")
        if post_v is not None and math.isfinite(float(post_v)):
            post_mins.append(float(post_v))

        cbm = audit.get("clipped_by_model")
        if isinstance(cbm, Mapping):
            for mname, info in cbm.items():
                if not isinstance(info, Mapping):
                    continue
                cnt = int(info.get("count") or 0)
                if cnt <= 0:
                    continue
                mkey = str(mname)
                mmin = info.get("pre_clip_min_wind_ms")
                mmin_f = float(mmin) if (mmin is not None and math.isfinite(float(mmin))) else None
                if mkey not in by_model:
                    by_model[mkey] = {
                        "count": cnt,
                        "pre_clip_min_wind_ms": round(mmin_f, 6) if mmin_f is not None else None,
                    }
                else:
                    by_model[mkey]["count"] = int(by_model[mkey]["count"]) + cnt
                    prev_m = by_model[mkey]["pre_clip_min_wind_ms"]
                    if mmin_f is not None:
                        if prev_m is None:
                            by_model[mkey]["pre_clip_min_wind_ms"] = round(mmin_f, 6)
                        else:
                            by_model[mkey]["pre_clip_min_wind_ms"] = round(min(float(prev_m), mmin_f), 6)

    return {
        "clamped_columns": list(SCALAR_WIND_COLUMNS),
        "vector_columns_preserved_unclamped": list(VECTOR_WIND_COLUMNS),
        "raw_clipped_row_count": int(total_clipped),
        "pre_clip_min_wind_ms": round(min(pre_mins), 6) if pre_mins else None,
        "post_clip_min_wind_ms": round(min(post_mins), 6) if post_mins else None,
        "clipped_by_model": {k: by_model[k] for k in sorted(by_model.keys())},
    }


def clamp_official_pp_scalar_winds(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Enforce physical `>= 0.0 m/s` bounds on non-spread scalar wind columns while recording pre-clip audit.

    NEVER clamps signed vector components (`fc_u10_ms`, `fc_v10_ms`), wind direction (`fc_wind_dir_deg`),
    or spread/error estimates (`fc_wind_err_est_ms`). Non-spread `±inf` scalar values are mapped to `NaN`,
    and IEEE `-0.0` is canonicalized to `+0.0`.
    """
    out = df.copy()
    if len(out) == 0:
        audit = _empty_wind_clamp_audit()
        out.attrs["wind_clamp_audit"] = audit
        return out, audit

    if "is_spread" in out.columns:
        non_spread = ~out["is_spread"].fillna(False).astype(bool).to_numpy(dtype=bool)
    else:
        non_spread = np.ones(len(out), dtype=bool)

    row_clipped = np.zeros(len(out), dtype=bool)
    row_neg_min = np.full(len(out), np.inf, dtype=np.float64)
    pre_finite_mins: list[float] = []
    post_finite_mins: list[float] = []

    for col in SCALAR_WIND_COLUMNS:
        if col not in out.columns:
            continue
        arr = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        # Map +/-inf to NaN on non-spread rows
        inf_mask = non_spread & np.isinf(arr)
        if np.any(inf_mask):
            arr[inf_mask] = np.nan

        fin = non_spread & np.isfinite(arr)
        if np.any(fin):
            pre_finite_mins.append(float(np.min(arr[fin])))
            neg = fin & (arr < 0.0)
            if np.any(neg):
                row_clipped |= neg
                row_neg_min = np.where(neg, np.minimum(row_neg_min, arr), row_neg_min)
            # Clamp >= 0.0 and eliminate IEEE -0.0 -> +0.0
            arr[fin] = np.maximum(0.0, arr[fin]) + 0.0
            post_finite_mins.append(float(np.min(arr[fin])))
        out[col] = arr

    clipped_by_model: dict[str, dict[str, Any]] = {}
    if np.any(row_clipped):
        if "model_name" in out.columns:
            models = out["model_name"].astype(str).to_numpy()
        else:
            models = np.full(len(out), "unknown", dtype=object)
        for mkey in sorted(set(models[row_clipped])):
            m_mask = row_clipped & (models == mkey)
            clipped_by_model[str(mkey)] = {
                "count": int(m_mask.sum()),
                "pre_clip_min_wind_ms": round(float(np.min(row_neg_min[m_mask])), 6),
            }

    audit: dict[str, Any] = {
        "clamped_columns": list(SCALAR_WIND_COLUMNS),
        "vector_columns_preserved_unclamped": list(VECTOR_WIND_COLUMNS),
        "raw_clipped_row_count": int(row_clipped.sum()),
        "pre_clip_min_wind_ms": round(min(pre_finite_mins), 6) if pre_finite_mins else None,
        "post_clip_min_wind_ms": round(min(post_finite_mins), 6) if post_finite_mins else None,
        "clipped_by_model": clipped_by_model,
    }
    out.attrs["wind_clamp_audit"] = audit
    return out, audit


def empty_unified_forecast_df() -> pd.DataFrame:
    """Return an empty DataFrame with the exact unified Arrow-strict column schema."""
    data: dict[str, Any] = {}
    for col in UNIFIED_FORECAST_COLUMNS:
        if col in _TS_COLS:
            data[col] = pd.Series(dtype="datetime64[ns, UTC]")
        elif col in _STR_COLS:
            data[col] = pd.Series(dtype="object")
        elif col in _BOOL_COLS:
            data[col] = pd.Series(dtype="bool")
        elif col == "provenance_class_code":
            data[col] = pd.Series(dtype="int8")
        elif col in ("forecast_lead_hours", "fc_extrema_window_hours", "n_members"):
            data[col] = pd.Series(dtype="Int16")
        else:
            data[col] = pd.Series(dtype="float64")
    df = pd.DataFrame(data, columns=list(UNIFIED_FORECAST_COLUMNS))
    df.attrs["wind_clamp_audit"] = _empty_wind_clamp_audit()
    return df


def _normalize_extrema_window_hours(value: Any) -> int | None:
    """Keep exact Int16 hours without rounding decimal inputs through binary floats."""
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except (InvalidOperation, ValueError):
            return None
    if isinstance(value, Decimal):
        if not value.is_finite() or not -32768 <= value <= 32767 or value != value.to_integral_value():
            return None
    elif isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or value != np.trunc(value):
            return None
    elif not isinstance(value, Integral):
        return None
    hours = int(value)
    return hours if -32768 <= hours <= 32767 else None


def normalize_unified_forecast_df(rows_or_df: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Normalize a list of row dicts or DataFrame into the strict unified schema."""
    prior_audit: Mapping[str, Any] | None = None
    if isinstance(rows_or_df, pd.DataFrame):
        prior_audit = rows_or_df.attrs.get("wind_clamp_audit")
        if len(rows_or_df) == 0:
            out_empty = empty_unified_forecast_df()
            for col in GROUP_PROVENANCE_COLUMNS:
                if col in rows_or_df:
                    out_empty[col] = pd.Series(dtype="datetime64[ns, UTC]" if col.endswith("_utc") else object)
            if prior_audit is not None:
                out_empty.attrs["wind_clamp_audit"] = merge_wind_clamp_audits([prior_audit])
            return out_empty
        df = rows_or_df.copy()
    else:
        if not rows_or_df:
            return empty_unified_forecast_df()
        df = pd.DataFrame(rows_or_df)

    for col in UNIFIED_FORECAST_COLUMNS:
        if col not in df.columns:
            if col in _TS_COLS:
                df[col] = pd.NaT
            elif col in _BOOL_COLS:
                df[col] = False
            elif col == "provenance_class_code":
                df[col] = np.int8(1)
            elif col in ("forecast_lead_hours", "fc_extrema_window_hours", "n_members"):
                df[col] = pd.NA
            elif col in _STR_COLS:
                df[col] = None
            else:
                df[col] = np.nan

    optional = [col for col in GROUP_PROVENANCE_COLUMNS if col in df]
    df = df.loc[:, [*UNIFIED_FORECAST_COLUMNS, *optional]].copy()
    for col in optional:
        if col.endswith("_utc"):
            df[col] = to_utc_ns(df[col])
        else:
            df[col] = pd.Series([str(x) if pd.notna(x) else None for x in df[col]], index=df.index, dtype=object)

    for col in _TS_COLS:
        df[col] = to_utc_ns(df[col])
    for col in _BOOL_COLS:
        df[col] = df[col].fillna(False).astype(bool)
    df["provenance_class_code"] = pd.to_numeric(df["provenance_class_code"], errors="coerce").fillna(1).astype(np.int8)
    for col in ("forecast_lead_hours", "n_members"):
        df[col] = pd.to_numeric(df[col], errors="coerce").round().astype("Int16")
    df["fc_extrema_window_hours"] = pd.array(
        [_normalize_extrema_window_hours(v) for v in df["fc_extrema_window_hours"]], dtype="Int16"
    )
    for col in _FLOAT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    for col in _STR_COLS:
        df[col] = df[col].where(df[col].notna(), None)
        df[col] = df[col].map(lambda x: str(x) if x is not None else None)
    df, clamp_audit = clamp_official_pp_scalar_winds(df)
    merged_audit = (
        merge_wind_clamp_audits([prior_audit, clamp_audit])
        if prior_audit is not None
        else clamp_audit
    )
    df = df.reset_index(drop=True)
    df.attrs["wind_clamp_audit"] = merged_audit
    return df


def normalize_stations_df(stations_df: pd.DataFrame | None) -> pd.DataFrame:
    """Validate and normalize caller-supplied `stations_df`, computing canonical `station_elev_m`."""
    if stations_df is None or len(stations_df) == 0:
        return pd.DataFrame(columns=["station_id", "latitude", "longitude", "station_elev_m", "wmo_id"])
    req = {"station_id", "latitude", "longitude"}
    missing = req - set(stations_df.columns)
    if missing:
        raise ValueError(f"stations_df missing required columns: {sorted(missing)}")

    df = stations_df.copy().reset_index(drop=True)
    df["station_id"] = df["station_id"].astype(str)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce").astype(np.float64)
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce").astype(np.float64)

    # Canonical elevation: COALESCE(station_elev_m, elevation_m, elevation, dem_30m_elevation_m, d6_dem_30m_elevation_m)
    elev = np.full(len(df), np.nan, dtype=np.float64)
    for col in ("station_elev_m", "elevation_m", "elevation", "dem_30m_elevation_m", "d6_dem_30m_elevation_m"):
        if col in df.columns:
            cand = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            elev = np.where(np.isfinite(elev), elev, cand)
    df["station_elev_m"] = elev
    return df


def _valid_station_coord_mask(stns: pd.DataFrame) -> np.ndarray:
    """Boolean mask for stations with finite Earth coordinates (`|lat| <= 90`, `|lon| <= 180`)."""
    lats = stns["latitude"].to_numpy(dtype=np.float64)
    lons = stns["longitude"].to_numpy(dtype=np.float64)
    return (
        np.isfinite(lats)
        & np.isfinite(lons)
        & (np.abs(lats) <= 90.0)
        & (np.abs(lons) <= 180.0)
    )


def _safe_nanmean_axis0(mat: np.ndarray) -> np.ndarray:
    """Compute column-wise `nanmean` without emitting `Mean of empty slice` RuntimeWarnings."""
    n_cols = mat.shape[1]
    out = np.full(n_cols, np.nan, dtype=np.float64)
    has_val = np.any(np.isfinite(mat), axis=0)
    if np.any(has_val):
        out[has_val] = np.nanmean(mat[:, has_val], axis=0)
    return out


def _safe_ensemble_t2m_stats(
    mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute warning-free column-wise `(mean, std_ddof1, p10, p50, p90)` across ensemble members (axis=0)."""
    n_cols = mat.shape[1]
    mean = np.full(n_cols, np.nan, dtype=np.float64)
    std = np.full(n_cols, np.nan, dtype=np.float64)
    p10 = np.full(n_cols, np.nan, dtype=np.float64)
    p50 = np.full(n_cols, np.nan, dtype=np.float64)
    p90 = np.full(n_cols, np.nan, dtype=np.float64)

    finite_counts = np.sum(np.isfinite(mat), axis=0)
    mask1 = finite_counts >= 1
    if np.any(mask1):
        sub1 = mat[:, mask1]
        mean[mask1] = np.nanmean(sub1, axis=0)
        q10, q50, q90 = np.nanpercentile(sub1, [10.0, 50.0, 90.0], axis=0)
        p10[mask1] = q10
        p50[mask1] = q50
        p90[mask1] = q90
    mask2 = finite_counts >= 2
    if np.any(mask2):
        std[mask2] = np.nanstd(mat[:, mask2], axis=0, ddof=1)
    return mean, std, p10, p50, p90


def _ecmwf_source_for_url(url: str, fallback: str) -> str:
    """Map an ECMWF `.grib2`/`.index` URL back to its canonical mirror tag."""
    for src, base in ECMWF_MIRRORS:
        if url.startswith(f"{base}/") or url == base:
            return src
    return fallback


def _reject_non_rfc8259_constant(val: str) -> Any:
    """Reject non-RFC8259 JSON constants (`NaN`, `Infinity`, `-Infinity`) in `json.loads`."""
    raise ValueError(f"Non-RFC8259 JSON constant not allowed: {val!r}")


def _coerce_open_meteo_float(val: Any) -> float:
    """Convert Open-Meteo JSON numeric value (`int | float | None`) strictly without strings/bools/non-finite."""
    if val is None:
        return np.nan
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"Open-Meteo numeric value must be int/float/None, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite Open-Meteo float value: {val!r}")
    return fval


def _to_utc_ts(val: str | pd.Timestamp | dt.datetime) -> pd.Timestamp:
    ts = to_utc_ns(pd.Series([val])).iloc[0]
    if pd.isna(ts):
        raise ValueError(f"Invalid UTC timestamp: {val!r}")
    return ts


def _make_base_row(
    *,
    station_row: Mapping[str, Any],
    model_name: str,
    model_short: str,
    provenance_class: str,
    provenance_class_code: int,
    is_official_agency: bool,
    elevation_adjusted: bool,
    init_ts: pd.Timestamp,
    lead_h: int,
    valid_ts: pd.Timestamp,
    upstream_lm: pd.Timestamp,
    first_seen: pd.Timestamp,
    fetch_done: pd.Timestamp,
    missing_reason: str,
    source: str,
    source_url: str,
    is_spread: bool = False,
    group_arrivals: Mapping[str, PayloadArrival] | None = None,
) -> dict[str, Any]:
    stamps = group_timestamp_columns(group_arrivals or {})
    return {
        **stamps,
        "station_id": str(station_row["station_id"]),
        "model_name": model_name,
        "model_short": model_short,
        "provenance_class": provenance_class,
        "provenance_class_code": int(provenance_class_code),
        "is_official_agency": bool(is_official_agency),
        "elevation_adjusted": bool(elevation_adjusted),
        "is_spread": bool(is_spread),
        "forecast_init_time_utc": init_ts,
        "forecast_lead_hours": int(lead_h),
        "forecast_valid_time_utc": valid_ts,
        "upstream_last_modified_utc": upstream_lm,
        "wall_clock_first_seen_utc": first_seen,
        "collector_fetch_done_utc": fetch_done,
        "availability_tier": (
            classify_payload_tier(upstream_lm, first_seen, stamps["t2m_availability_tier"])
            if missing_reason == "ok" else "live_unavailable"
        ),
        "missing_reason": missing_reason,
        "latitude": float(station_row["latitude"]),
        "longitude": float(station_row["longitude"]),
        "station_elev_m": float(station_row["station_elev_m"]) if pd.notna(station_row["station_elev_m"]) else np.nan,
        "source": source,
        "source_url": source_url,
    }


# ---------------------------------------------------------------------------
# Feed #1: DWD MOSMIX (`fetch_dwd_mosmix`) — Pure Stdlib zipfile + ElementTree
# ---------------------------------------------------------------------------


def resolve_causal_mosmix_cycle(cycle_utc: str | pd.Timestamp | dt.datetime) -> pd.Timestamp:
    """Resolve the closest-preceding DWD `MOSMIX_L` cycle `{03, 09, 15, 21} UTC <= cycle_utc` (strict causality)."""
    ts = _to_utc_ts(cycle_utc)
    # Build candidate MOSMIX_L cycle timestamps covering yesterday and today
    base_day = ts.floor("D")
    candidates: list[pd.Timestamp] = []
    for day_delta in (-1, 0):
        d = base_day + pd.Timedelta(days=day_delta)
        for hr in DWD_MOSMIX_CYCLES_UTC:
            c = d + pd.Timedelta(hours=hr)
            if c <= ts:
                candidates.append(c)
    if not candidates:
        raise ValueError(f"Could not resolve causal MOSMIX cycle for {ts}")
    return max(candidates).as_unit("ns")


def _extract_exact_5digit_wmo(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    # Handle float-formatted CSV integers like "55591.0"
    if re.fullmatch(r"\d{5}\.0+", s):
        return s[:5]
    if re.fullmatch(r"\d{5}", s):
        return s
    return None


def match_stations_to_mosmix(
    stations_df: pd.DataFrame,
    available_wmos: set[str] | None = None,
    *,
    include_prefix_matches: bool = False,
) -> pd.DataFrame:
    r"""Match rows in `stations_df` to DWD MOSMIX 5-digit WMO IDs without silently conflating airport splits.

    - If `wmo_id` column is present: exact 5-digit `wmo_id` -> `mosmix_match_type="exact_wmo"`.
      Rows with `wmo_id = NaN` (such as `WMO_56778_AIRPORT`, `WMO_52866_LOC2`) are matched ONLY when
      `include_prefix_matches=True` (`mosmix_match_type="prefix_relocated_or_airport"`).
    - If `wmo_id` column is absent: exact `^WMO_(\d{5})$` -> `"exact_wmo"`, and `^WMO_(\d{5})_.+`
      only when `include_prefix_matches=True`.
    """
    stns = normalize_stations_df(stations_df)
    if len(stns) == 0:
        return stns.assign(mosmix_wmo_id=pd.Series(dtype="object"), mosmix_match_type=pd.Series(dtype="object"))

    has_wmo_col = "wmo_id" in stations_df.columns
    matched_rows: list[dict[str, Any]] = []

    for idx, row in stns.iterrows():
        sid = str(row["station_id"])
        wmo: str | None = None
        mtype: str | None = None

        if has_wmo_col:
            wmo = _extract_exact_5digit_wmo(row.get("wmo_id"))
            if wmo is not None:
                mtype = "exact_wmo"
            elif include_prefix_matches:
                m_pref = re.match(r"^WMO_(\d{5})(?:_.+)?$", sid)
                if m_pref:
                    wmo = m_pref.group(1)
                    mtype = "prefix_relocated_or_airport"
        else:
            m_exact = re.fullmatch(r"WMO_(\d{5})", sid)
            if m_exact:
                wmo = m_exact.group(1)
                mtype = "exact_wmo"
            elif include_prefix_matches:
                m_pref = re.match(r"^WMO_(\d{5})_.+$", sid)
                if m_pref:
                    wmo = m_pref.group(1)
                    mtype = "prefix_relocated_or_airport"

        if wmo is None or mtype is None:
            continue
        if available_wmos is not None and wmo not in available_wmos:
            continue

        rec = row.to_dict()
        rec["mosmix_wmo_id"] = wmo
        rec["mosmix_match_type"] = mtype
        matched_rows.append(rec)

    if not matched_rows:
        return stns.iloc[0:0].assign(
            mosmix_wmo_id=pd.Series(dtype="object"),
            mosmix_match_type=pd.Series(dtype="object"),
        )
    return pd.DataFrame(matched_rows).reset_index(drop=True)


def parse_mosmix_kmz_bytes(kmz_bytes: bytes) -> dict[str, Any]:
    """Decode DWD `MOSMIX_L` `.kmz` archive using pure stdlib `zipfile` + `xml.etree.ElementTree`.

    CRITICAL UNIT RULES:
    - `TTT`, `TX`, `TN`, `Td` are Kelvin -> subtract `273.15` to convert to `°C`.
    - `E_TTT` is an absolute temperature error magnitude (`ΔK = Δ°C`) -> DO NOT subtract `273.15`!
    - `PPPP` is Pascals -> divide by `100.0` to convert to `hPa`.
    - `FF`, `E_FF` are `m/s`; `DD` is degrees (`fc_u10 = -FF*sin(DD)`, `fc_v10 = -FF*cos(DD)`).
    - Sentinel `"-"` is mapped cleanly to `np.nan` (including trailing step index 246).
    """
    with zipfile.ZipFile(io.BytesIO(kmz_bytes), "r") as zf:
        kml_names = [n for n in zf.namelist() if n.lower().endswith(".kml")]
        if not kml_names:
            raise ValueError("MOSMIX KMZ archive contains no .kml member")
        kml_bytes = zf.read(kml_names[0])

    root = ET.fromstring(kml_bytes)
    issue_txt = root.findtext(".//dwd:ProductDefinition/dwd:IssueTime", default="", namespaces=DWD_NS).strip()
    if not issue_txt:
        raise ValueError("MOSMIX KML missing dwd:IssueTime")
    issue_ts = _to_utc_ts(issue_txt)

    step_nodes = root.findall(".//dwd:ForecastTimeSteps/dwd:TimeStep", DWD_NS)
    if not step_nodes:
        raise ValueError("MOSMIX KML missing dwd:ForecastTimeSteps/dwd:TimeStep")
    timesteps = to_utc_ns(pd.Series([(el.text or "").strip() for el in step_nodes]))
    n_steps = len(timesteps)

    pm = root.find(".//kml:Placemark", DWD_NS)
    if pm is None:
        raise ValueError("MOSMIX KML missing kml:Placemark")
    pm_name = (pm.findtext("kml:name", default="", namespaces=DWD_NS) or "").strip()
    pm_desc = (pm.findtext("kml:description", default="", namespaces=DWD_NS) or "").strip()
    coord_txt = (pm.findtext(".//kml:Point/kml:coordinates", default="", namespaces=DWD_NS) or "").strip()
    coord_parts = [p.strip() for p in coord_txt.split(",") if p.strip()]

    def _finite_float_or_nan(tok: str) -> float:
        val = float(tok)
        return val if math.isfinite(val) else np.nan

    pm_lon = _finite_float_or_nan(coord_parts[0]) if len(coord_parts) >= 1 else np.nan
    pm_lat = _finite_float_or_nan(coord_parts[1]) if len(coord_parts) >= 2 else np.nan
    pm_elev = _finite_float_or_nan(coord_parts[2]) if len(coord_parts) >= 3 else np.nan

    attr_key = f"{{{DWD_NS['dwd']}}}elementName"
    raw_elems: dict[str, np.ndarray] = {}
    wanted = {"TTT", "E_TTT", "TX", "TN", "FF", "DD", "Td", "E_FF", "PPPP"}
    for fc_node in pm.findall(".//dwd:Forecast", DWD_NS):
        ename = fc_node.attrib.get(attr_key, "")
        if ename not in wanted:
            continue
        val_txt = (fc_node.findtext("dwd:value", default="", namespaces=DWD_NS) or "").strip()
        tokens = val_txt.split()
        if len(tokens) != n_steps:
            raise ValueError(f"MOSMIX element {ename} length {len(tokens)} != n_steps {n_steps}")
        arr = np.full(n_steps, np.nan, dtype=np.float64)
        for i, tok in enumerate(tokens):
            if tok != "-":
                val = float(tok)
                arr[i] = val if math.isfinite(val) else np.nan
        raw_elems[ename] = arr

    def _get_arr(key: str) -> np.ndarray:
        return raw_elems.get(key, np.full(n_steps, np.nan, dtype=np.float64))

    ttt_c = _get_arr("TTT") - 273.15
    e_ttt_c = _get_arr("E_TTT")  # ΔK == Δ°C: NEVER subtract 273.15!
    tx_c = _get_arr("TX") - 273.15
    tn_c = _get_arr("TN") - 273.15
    td_c = _get_arr("Td") - 273.15
    ff_raw_ms = _get_arr("FF")
    ff_ms = np.where(np.isfinite(ff_raw_ms), np.maximum(0.0, ff_raw_ms) + 0.0, np.nan)
    dd_deg = _get_arr("DD")
    e_ff_ms = _get_arr("E_FF")
    pppp_hpa = _get_arr("PPPP") / 100.0

    valid_vec = np.isfinite(ff_ms) & np.isfinite(dd_deg)
    rad = np.deg2rad(np.where(valid_vec, dd_deg, 0.0))
    u10 = np.where(valid_vec, -ff_ms * np.sin(rad), np.nan)
    v10 = np.where(valid_vec, -ff_ms * np.cos(rad), np.nan)

    return {
        "issue_time_utc": issue_ts,
        "timesteps_utc": timesteps,
        "wmo_id": pm_name,
        "placemark_description": pm_desc,
        "placemark_lat": pm_lat,
        "placemark_lon": pm_lon,
        "placemark_elev_m": pm_elev,
        "forecast_t2m_c": ttt_c,
        "fc_t2m_spread_c": e_ttt_c,
        "fc_tmax_c": tx_c,
        "fc_tmin_c": tn_c,
        "fc_wind_ms": ff_ms,
        "fc_wind_dir_deg": dd_deg,
        "fc_u10_ms": u10,
        "fc_v10_ms": v10,
        "fc_wind_err_est_ms": e_ff_ms,
        "fc_dpt_c": td_c,
        "fc_sp_hpa": pppp_hpa,
    }


def fetch_dwd_mosmix_station_index(session: requests.Session | None = None) -> set[str]:
    """Fetch the live DWD `MOSMIX_L/single_stations/` directory listing (~6,045 stations)."""
    own_sess = session is None
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=2)
    try:
        rec = request_with_retry(sess, "GET", f"{DWD_MOSMIX_SINGLE_BASE}/", timeout=(10.0, 30.0))
        if rec.error_reason != "ok":
            raise RuntimeError(f"Failed to list DWD MOSMIX single_stations index: {rec.error_detail}")
        html = rec.content.decode("utf-8", errors="replace")
        return set(re.findall(r'href="([A-Za-z0-9]{4,6})/"', html))
    finally:
        if own_sess:
            sess.close()


def audit_dwd_mosmix_station_coverage(
    master_df: pd.DataFrame | None = None,
    *,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Audit exact DWD MOSMIX coverage over `master_stations.csv`, `HOLDOUT_9`, and `RESEARCH_AWS_30`."""
    mdf = pd.read_csv(MASTER_STATIONS_CSV_PATH) if master_df is None else master_df.copy()
    avail_ids = fetch_dwd_mosmix_station_index(session=session)

    matched_all = match_stations_to_mosmix(mdf, available_wmos=avail_ids, include_prefix_matches=True)
    matched_exact = matched_all.loc[matched_all["mosmix_match_type"] == "exact_wmo"].copy()
    matched_prefix = matched_all.loc[matched_all["mosmix_match_type"] == "prefix_relocated_or_airport"].copy()

    # Check ICAO overlap (expected 0)
    icao_matches: list[str] = []
    if "icao_id" in mdf.columns:
        for val in mdf["icao_id"].dropna().astype(str):
            code = val.strip().upper()
            if code in avail_ids:
                icao_matches.append(code)

    matched_sids = set(matched_all["station_id"].astype(str))
    holdout_cov = sorted(matched_sids & set(HOLDOUT_9_IDS))
    aws_cov = sorted(matched_sids & set(RESEARCH_AWS_30_IDS))

    return {
        "dwd_total_single_stations": len(avail_ids),
        "master_total_rows": int(len(mdf)),
        "master_matched_rows_total": int(len(matched_all)),
        "master_exact_wmo_rows": int(len(matched_exact)),
        "master_prefix_airport_or_reloc_rows": int(len(matched_prefix)),
        "unique_wmo_ids_matched": sorted(matched_all["mosmix_wmo_id"].astype(str).unique().tolist()),
        "exact_wmo_station_ids": sorted(matched_exact["station_id"].astype(str).tolist()),
        "prefix_airport_or_reloc_station_ids": sorted(matched_prefix["station_id"].astype(str).tolist()),
        "icao_matches": sorted(set(icao_matches)),
        "holdout_9_coverage_count": len(holdout_cov),
        "holdout_9_covered_ids": holdout_cov,
        "research_aws_30_coverage_count": len(aws_cov),
        "research_aws_30_covered_ids": aws_cov,
    }


def fetch_dwd_mosmix(
    stations_df: pd.DataFrame,
    cycle_utc: str | pd.Timestamp | dt.datetime | None = None,
    *,
    valid_times_utc: Sequence[str | pd.Timestamp | dt.datetime] | None = None,
    include_prefix_matches: bool = False,
    available_wmos: set[str] | None = None,
    max_workers: int = 4,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch and decode live DWD `MOSMIX_L` station forecasts (`provenance_class="official_station_mos"`).

    - `cycle_utc=None` fetches `MOSMIX_L_LATEST_{wmo}.kmz`.
    - Explicit `cycle_utc` resolves the strictly causal closest-preceding `{03, 09, 15, 21}Z <= cycle_utc`.
    - Default `include_prefix_matches=False` enforces exact 5-digit WMO matching (no airport conflation).
    """
    stns = normalize_stations_df(stations_df)
    if len(stns) == 0:
        return empty_unified_forecast_df()

    matched = match_stations_to_mosmix(stations_df, available_wmos=available_wmos, include_prefix_matches=include_prefix_matches)
    if len(matched) == 0:
        return empty_unified_forecast_df()

    resolved_cycle = resolve_causal_mosmix_cycle(cycle_utc) if cycle_utc is not None else None
    valid_filter: set[pd.Timestamp] | None = None
    if valid_times_utc is not None:
        valid_filter = {_to_utc_ts(v) for v in valid_times_utc}
        if len(valid_filter) == 0:
            return empty_unified_forecast_df()

    own_sess = session is None
    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS))
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=workers)

    # When querying many stations without a pre-filtered index, fetch DWD's single_stations index once
    # so we only request stations that actually exist in DWD MOSMIX (zero wasted 404 requests).
    if available_wmos is None and matched["mosmix_wmo_id"].nunique() > 10:
        try:
            live_avail = fetch_dwd_mosmix_station_index(session=sess)
            matched = matched.loc[matched["mosmix_wmo_id"].isin(live_avail)].reset_index(drop=True)
            if len(matched) == 0:
                if own_sess:
                    sess.close()
                return empty_unified_forecast_df()
        except Exception:
            pass

    unique_wmos = sorted(matched["mosmix_wmo_id"].astype(str).unique().tolist())

    def _fetch_one_wmo(wmo: str) -> tuple[str, HttpResponseRecord, dict[str, Any] | None, str]:
        if resolved_cycle is None:
            fname = f"MOSMIX_L_LATEST_{wmo}.kmz"
        else:
            fname = f"MOSMIX_L_{resolved_cycle.strftime('%Y%m%d%H')}_{wmo}.kmz"
        url = f"{DWD_MOSMIX_SINGLE_BASE}/{wmo}/kml/{fname}"
        rec = request_with_retry(sess, "GET", url, timeout=(10.0, 30.0))
        if rec.error_reason != "ok":
            return wmo, rec, None, rec.error_reason
        try:
            parsed = parse_mosmix_kmz_bytes(rec.content)
            return wmo, rec, parsed, "ok"
        except Exception:
            return wmo, rec, None, "decode_error"

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_fetch_one_wmo, unique_wmos))
    finally:
        if own_sess:
            sess.close()

    by_wmo = {wmo: (rec, parsed, reason) for wmo, rec, parsed, reason in results}
    rows: list[dict[str, Any]] = []
    done_ts = utc_now()

    for _, srow in matched.iterrows():
        wmo = str(srow["mosmix_wmo_id"])
        mtype = str(srow["mosmix_match_type"])
        rec, parsed, reason = by_wmo[wmo]
        lm_ts = parse_http_last_modified(rec.headers.get("Last-Modified"))

        if reason != "ok" or parsed is None:
            fallback_init = resolved_cycle if resolved_cycle is not None else rec.wall_clock_seen_utc.floor("h")
            target_valids = sorted(valid_filter) if valid_filter else [fallback_init]
            for vts in target_valids:
                lead_h = int(round((vts - fallback_init).total_seconds() / 3600.0))
                r = _make_base_row(
                    station_row=srow,
                    model_name="dwd_mosmix_l",
                    model_short="MOSMIX",
                    provenance_class="official_station_mos",
                    provenance_class_code=1,
                    is_official_agency=True,
                    elevation_adjusted=True,
                    init_ts=fallback_init,
                    lead_h=lead_h,
                    valid_ts=vts,
                    upstream_lm=lm_ts,
                    first_seen=rec.wall_clock_seen_utc,
                    fetch_done=done_ts,
                    missing_reason=reason,
                    source="DWD_OPENDATA_MOSMIX_L",
                    source_url=rec.url,
                )
                r["mosmix_match_type"] = mtype
                r["mosmix_wmo_id"] = wmo
                r["n_members"] = 1
                rows.append(r)
            continue

        issue_ts = parsed["issue_time_utc"]
        pm_lat = parsed["placemark_lat"]
        pm_lon = parsed["placemark_lon"]
        pm_elev = parsed["placemark_elev_m"]
        s_lat = float(srow["latitude"])
        s_lon = float(srow["longitude"])
        dist_km = (
            float(haversine_km(s_lat, s_lon, pm_lat, pm_lon))
            if (
                np.isfinite(s_lat)
                and np.isfinite(s_lon)
                and np.isfinite(pm_lat)
                and np.isfinite(pm_lon)
            )
            else np.nan
        )
        stn_elev = float(srow["station_elev_m"]) if pd.notna(srow["station_elev_m"]) else np.nan
        elev_diff = (stn_elev - pm_elev) if (np.isfinite(stn_elev) and np.isfinite(pm_elev)) else np.nan

        timesteps = parsed["timesteps_utc"]
        for i, vts in enumerate(timesteps):
            if valid_filter is not None and vts not in valid_filter:
                continue
            lead_h = int(round((vts - issue_ts).total_seconds() / 3600.0))
            t2m_val = float(parsed["forecast_t2m_c"][i])
            spread_val = float(parsed["fc_t2m_spread_c"][i])
            tmax_val = float(parsed["fc_tmax_c"][i])
            tmin_val = float(parsed["fc_tmin_c"][i])
            wind_val = float(parsed["fc_wind_ms"][i])
            u10_val = float(parsed["fc_u10_ms"][i])
            v10_val = float(parsed["fc_v10_ms"][i])
            wdir_val = float(parsed["fc_wind_dir_deg"][i])
            werr_val = float(parsed["fc_wind_err_est_ms"][i])
            dpt_val = float(parsed["fc_dpt_c"][i])
            sp_val = float(parsed["fc_sp_hpa"][i])
            # DWD serves "-" sentinels across all 247 timesteps on certain inactive WMO stations
            # (e.g., WMO_38869 IRHT, WMO_42295 DARJEELING); never mislabel missing steps as "ok".
            step_reason = "ok" if np.isfinite(t2m_val) else "upstream_sentinel_missing"
            r = _make_base_row(
                station_row=srow,
                model_name="dwd_mosmix_l",
                model_short="MOSMIX",
                provenance_class="official_station_mos",
                provenance_class_code=1,
                is_official_agency=True,
                elevation_adjusted=True,
                init_ts=issue_ts,
                lead_h=lead_h,
                valid_ts=vts,
                upstream_lm=lm_ts,
                first_seen=rec.wall_clock_seen_utc,
                fetch_done=done_ts,
                missing_reason=step_reason,
                source="DWD_OPENDATA_MOSMIX_L",
                source_url=rec.url,
            )
            r["forecast_t2m_c"] = t2m_val
            r["fc_t2m_spread_c"] = spread_val
            r["fc_tmax_c"] = tmax_val
            r["fc_tmin_c"] = tmin_val
            r["fc_extrema_window_hours"] = 12 if (np.isfinite(tmax_val) or np.isfinite(tmin_val)) else pd.NA
            r["fc_wind_ms"] = wind_val
            r["fc_wind_raw_ms"] = wind_val
            r["fc_u10_ms"] = u10_val
            r["fc_v10_ms"] = v10_val
            r["fc_wind_dir_deg"] = wdir_val
            r["fc_wind_err_est_ms"] = werr_val
            r["fc_dpt_c"] = dpt_val
            r["fc_sp_hpa"] = sp_val
            r["n_members"] = 1
            r["mosmix_match_type"] = mtype
            r["mosmix_wmo_id"] = wmo
            r["mosmix_dist_km"] = round(dist_km, 3) if np.isfinite(dist_km) else np.nan
            r["mosmix_elev_diff_m"] = round(elev_diff, 2) if np.isfinite(elev_diff) else np.nan
            r["model_grid_elevation_m"] = pm_elev
            r.update(group_timestamp_columns(_single_payload_groups(r)))
            rows.append(r)

    return normalize_unified_forecast_df(rows)


# ---------------------------------------------------------------------------
# Feed #2: NOAA/ECCC NAEFS Bias-Corrected (`fetch_naefs_bc`)
# ---------------------------------------------------------------------------

_NAEFS_SHORT_MAP: Final[dict[str, str]] = {
    "geavg": "NAEFS_AVG",
    "ge50pt": "NAEFS_P50",
    "ge10pt": "NAEFS_P10",
    "ge90pt": "NAEFS_P90",
    "gespr": "NAEFS_SPR",
    "gemode": "NAEFS_MODE",
}


def decode_naefs_grib2_bytes(
    grib_bytes: bytes,
    *,
    stat: str,
    lead_h: int | None = None,
    lats: np.ndarray,
    lons: np.ndarray,
) -> dict[str, np.ndarray]:
    """Decode surface/2m/10m variables from a full 51-message NAEFS BC GRIB2 buffer in memory.

    CRITICAL:
    - Upper-air pressure-level messages are skipped without decoding values.
    - Converts `K -> °C` (`- 273.15`) ONLY when `stat != "gespr"` (NEVER subtract `273.15` from `gespr`!).
    - Clamps `10si >= 0.0` for non-spread stats while preserving raw `10si` in `"10si_raw"`.
    """
    is_spread = str(stat).lower() == "gespr"
    msgs = split_grib2_messages(grib_bytes)
    if not msgs:
        raise ValueError("Empty or invalid GRIB2 buffer in decode_naefs_grib2_bytes")

    wanted_hag = {"2t", "tmax", "tmin", "10u", "10v", "10si", "2d", "2r"}
    intervals: set[tuple[int, int] | None] = set()
    out: dict[str, np.ndarray] = {}
    for mbytes in msgs:
        clean_mbytes = validate_single_grib2_message(mbytes)
        gid = eccodes.codes_new_from_message(clean_mbytes)
        try:
            sname = str(eccodes.codes_get(gid, "shortName"))
            if sname not in wanted_hag and sname != "sp":
                continue
            meta = grib_step_metadata(gid)
            if not matches_grib_field(meta, sname) or (sname in ("tmax", "tmin") and sname in out):
                raise ValueError(f"Invalid or duplicate NAEFS field {sname}")
            if sname in ("tmax", "tmin"):
                intervals.add(grib_interval_hours(meta))
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            di = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
            dj = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
            j_pos = int(eccodes.codes_get(gid, "jScansPositively"))
            i_neg = int(eccodes.codes_get(gid, "iScansNegatively"))
            n_miss = int(eccodes.codes_get(gid, "numberOfMissing"))
            miss_val = float(eccodes.codes_get(gid, "missingValue"))
            vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
            if n_miss > 0 and math.isfinite(miss_val):
                vals = np.where(vals == miss_val, np.nan, vals)
        finally:
            eccodes.codes_release(gid)

        sampled = bilinear_sample_regular_ll(
            vals,
            ni=ni,
            nj=nj,
            lat1=lat1,
            lon1=lon1,
            di=di,
            dj=dj,
            j_scans_pos=j_pos,
            lats=lats,
            lons=lons,
            i_scans_neg=i_neg,
        )

        if is_spread and sname in ("2t", "10si"):
            valid_mask = np.isfinite(lats) & np.isfinite(lons)
            valid_vals = sampled[valid_mask]
            if (
                valid_vals.size == 0
                or bool(np.any(~np.isfinite(valid_vals)))
                or bool(np.any(valid_vals < 0.0))
                or bool(np.any(valid_vals > 100.0))
            ):
                raise ValueError(f"NAEFS gespr {sname} spread invalid (non-finite or outside [0, 100])")

        if sname in ("2t", "tmax", "tmin", "2d"):
            out[sname] = sampled if is_spread else (sampled - 273.15)
        elif sname == "sp":
            out["sp_hpa"] = sampled / 100.0
        elif sname == "10si":
            out["10si_raw"] = sampled
            out["10si"] = sampled if is_spread else (np.maximum(0.0, sampled) + 0.0)
        else:
            out[sname] = sampled

    if intervals:
        bounds = next(iter(intervals)) if len(intervals) == 1 else None
        if bounds is None or bounds[1] - bounds[0] != 6 or (lead_h is not None and bounds[1] != lead_h):
            out.pop("tmax", None)
            out.pop("tmin", None)
            out["fc_extrema_window_hours"] = np.full(len(lats), np.nan)
        else:
            out["fc_extrema_window_hours"] = np.full(len(lats), 6)
    return out


def _is_det_http_status(code: int | None) -> bool:
    return code is not None and 400 <= int(code) < 500 and int(code) not in (404, 408, 429)


def _select_final_http_status(statuses: Sequence[int | None], *, had_decode_error: bool) -> int | None:
    """Return deterministic 4xx status ONLY when all attempted mirrors returned deterministic 4xx."""
    if not statuses or had_decode_error:
        return None
    det = [int(s) for s in statuses if _is_det_http_status(s)]
    if len(det) == len(statuses):
        return det[-1]
    non_det = [int(s) for s in statuses if s is not None and not _is_det_http_status(s)]
    return non_det[-1] if non_det else None


def _has_transient_mirror_failure(
    reasons: Sequence[str], statuses: Sequence[int | None],
) -> str | None:
    """Return an explicit transient reason whenever ANY attempted mirror failed transiently (order-independent)."""
    for r, sc in zip(reasons, statuses):
        rs = str(r or "").strip().lower()
        if rs == "decode_error":
            continue
        if sc is not None:
            code = int(sc)
            if code in (404, 408, 429) or code >= 500:
                if code == 404:
                    return "http_404_not_published"
                if code == 429:
                    return "http_429_rate_limited"
                return "timeout" if rs == "timeout" else "network_error"
        elif rs in ("timeout", "network_error", "http_404_not_published", "http_429_rate_limited"):
            return rs
    return None


def _run_cancellable_pool(
    fn: Callable[[Any], Any], items: Sequence[Any], *, workers: int, deadline_ts: pd.Timestamp | None,
    cancel_event: threading.Event, on_timeout: Callable[[Any, bool], Any],
    active_resps: list[Any] | None = None, active_lock: threading.Lock | None = None,
    attempted_events: Sequence[threading.Event] | None = None,
) -> list[Any]:
    """Execute tasks with hard cancellable daemon-thread deadline (NEVER bypassed when deadline_ts is set)."""
    n = len(items)
    if n == 0:
        return []
    if deadline_ts is None:
        if workers <= 1 or n <= 1:
            return [fn(it) for it in items]
        with ThreadPoolExecutor(max_workers=max(1, min(int(workers), n))) as ex:
            return list(ex.map(fn, items))
    if cancel_event.is_set() or float((deadline_ts - utc_now()).total_seconds()) < MIN_DEADLINE_BUDGET_S:
        cancel_event.set()
        return [on_timeout(it, True) for it in items]

    lock, done_evt, state = threading.Lock(), threading.Event(), {"next_idx": 0, "done_count": 0}
    started, finished, results, errors = [False] * n, [False] * n, [None] * n, [None] * n

    def _worker() -> None:
        while True:
            with lock:
                if cancel_event.is_set() or state["next_idx"] >= n:
                    return
                idx = state["next_idx"]
                state["next_idx"] += 1
                started[idx] = True
            err, val = None, None
            try:
                val = fn(items[idx])
            except BaseException as exc:
                err = exc
            with lock:
                results[idx], errors[idx], finished[idx] = val, err, True
                state["done_count"] += 1
                if state["done_count"] >= n:
                    done_evt.set()

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(max(1, min(int(workers), n)))]
    for t in threads:
        t.start()
    done_evt.wait(timeout=max(0.0, float((deadline_ts - utc_now()).total_seconds())))
    with lock:
        snap_finished, snap_started = list(finished), list(started)
        snap_results, snap_errors = list(results), list(errors)
    timed_out = not done_evt.is_set()
    if timed_out:
        cancel_event.set()
        if active_resps is not None:
            if active_lock is not None:
                with active_lock:
                    snap = list(active_resps)
            else:
                snap = list(active_resps)
            _spawn_socket_abort(snap)

    out, first_err = [], None
    for i, it in enumerate(items):
        if snap_finished[i]:
            if snap_errors[i] is not None and first_err is None:
                first_err = snap_errors[i]
            out.append(snap_results[i])
        else:
            was_unattempted = (
                (not attempted_events[i].is_set()) if attempted_events is not None else (not snap_started[i])
            )
            out.append(on_timeout(it, was_unattempted))
    if not timed_out:
        for t in threads:
            t.join(timeout=0.05)
    if first_err is not None:
        raise first_err
    return out


def fetch_naefs_bc(
    stations_df: pd.DataFrame,
    init_utc: str | pd.Timestamp | dt.datetime,
    leads: Sequence[int],
    *,
    stats: Sequence[str] = NAEFS_DEFAULT_STATS,
    max_workers: int = 4,
    session: requests.Session | None = None,
    deadline_utc: pd.Timestamp | dt.datetime | None = None,
) -> pd.DataFrame:
    """Fetch NOAA/ECCC NAEFS Bias-Corrected (`0.50°`) from NOMADS (`provenance_class="official_gridded_bc_ensemble"`).

    - Supports `00Z` and `12Z` cycles ONLY (`06Z`/`18Z` cleanly emit `missing_reason="cycle_unsupported"` without retrying 403).
    - Attaches `ge10pt`/`ge50pt`/`ge90pt` quantile columns onto `naefs_bc_geavg` rows while keeping
      `naefs_bc_gespr` isolated on its own spread row (`is_spread=True`, `forecast_t2m_c=NaN`, `fc_t2m_spread_c=Δ°C`).
    """
    stns = normalize_stations_df(stations_df)
    lead_list = [int(h) for h in leads]
    stat_list = list(dict.fromkeys("ge50pt" if str(s).lower() == "gemed" else str(s).lower() for s in stats))
    if len(stns) == 0 or not lead_list or not stat_list:
        return empty_unified_forecast_df()

    init_ts = _to_utc_ts(init_utc)
    ymd = init_ts.strftime("%Y%m%d")
    cc = init_ts.strftime("%H")
    slats = stns["latitude"].to_numpy(dtype=np.float64)
    slons = stns["longitude"].to_numpy(dtype=np.float64)
    valid_coord = _valid_station_coord_mask(stns)
    sample_lats = np.where(valid_coord, slats, np.nan)
    sample_lons = np.where(valid_coord, slons, np.nan)

    # 06Z and 18Z return HTTP 403 on NOMADS — fail cleanly without network retries
    early_reason = "cycle_unsupported" if init_ts.hour not in (0, 12) else ("invalid_coordinates" if not np.any(valid_coord) else None)
    if early_reason is not None:
        now = utc_now()
        rows = [
            _make_base_row(
                station_row=srow, model_name=f"naefs_bc_{st}", model_short=_NAEFS_SHORT_MAP.get(st, f"NAEFS_{st.upper()}"),
                provenance_class="official_gridded_bc_ensemble", provenance_class_code=1, is_official_agency=True,
                elevation_adjusted=False, is_spread=(st == "gespr"), init_ts=init_ts, lead_h=lead_h,
                valid_ts=init_ts + pd.Timedelta(hours=lead_h), upstream_lm=pd.NaT, first_seen=now, fetch_done=now,
                missing_reason=early_reason, source="NOAA_ECCC_NAEFS_BC_NOMADS",
                source_url=f"{NAEFS_NOMADS_BASE}/naefs.{ymd}/{cc}/pgrb2ap5_bc/naefs_{st}.t{cc}z.pgrb2a.0p50_bcf{lead_h:03d}",
            )
            for lead_h in lead_list for st in stat_list for _, srow in stns.iterrows()
        ]
        return normalize_unified_forecast_df(rows)

    own_sess = session is None
    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS))
    deadline_ts = _to_utc_ts(deadline_utc) if deadline_utc is not None else None
    use_per_worker_sess = own_sess and (deadline_ts is not None)
    sess = None if use_per_worker_sess else (session or build_http_session(ipv4_only=False, pool_maxsize=workers))
    cancel_event = threading.Event()
    active_resps: list[Any] = []
    active_lock = threading.Lock()
    is_spread_only = stat_list == ["gespr"]

    def _naefs_rem() -> float | None:
        return None if deadline_ts is None else float((deadline_ts - utc_now()).total_seconds())

    def _naefs_exp() -> bool:
        rem = _naefs_rem()
        return cancel_event.is_set() or (rem is not None and rem < MIN_DEADLINE_BUDGET_S)

    tasks = [(lead_h, st) for lead_h in lead_list for st in stat_list]
    indexed_tasks = list(enumerate(tasks))
    task_http_events = [threading.Event() for _ in tasks]
    deferred_leads: set[tuple[str, int]] = set()
    lead_http_statuses: dict[tuple[str, int], int] = {}
    lead_deterministic_error: dict[tuple[str, int], bool] = {}

    def _mk_to(lh: int, st: str, detail: str, deferred: bool) -> tuple[int, str, HttpResponseRecord, None, str, bool, pd.Timestamp]:
        u = f"{NAEFS_NOMADS_BASE}/naefs.{ymd}/{cc}/pgrb2ap5_bc/naefs_{st}.t{cc}z.pgrb2a.0p50_bcf{lh:03d}"
        now_t = utc_now()
        return lh, st, HttpResponseRecord(None, b"", {}, u, now_t, "timeout", detail, attempted_http=not deferred), None, "timeout", deferred, now_t

    def _fetch_one(it: tuple[int, tuple[int, str]]) -> tuple[int, str, HttpResponseRecord, dict[str, np.ndarray] | None, str, bool, pd.Timestamp]:
        idx, (lead_h, st) = it
        url = f"{NAEFS_NOMADS_BASE}/naefs.{ymd}/{cc}/pgrb2ap5_bc/naefs_{st}.t{cc}z.pgrb2a.0p50_bcf{lead_h:03d}"
        if _naefs_exp():
            return _mk_to(lead_h, st, "deadline_exceeded", True)
        local_sess = build_http_session(ipv4_only=False, pool_maxsize=1) if use_per_worker_sess else sess
        assert local_sess is not None
        try:
            if _naefs_exp():
                return _mk_to(lead_h, st, "deadline_exceeded", True)
            rem = _naefs_rem()
            req_kw: dict[str, Any] = {}
            to: tuple[float, float] = (15.0, 45.0)
            if deadline_ts is not None and rem is not None:
                to = (min(15.0, rem), min(45.0, rem))
                req_kw = {"deadline_utc": deadline_ts, "cancel_event": cancel_event}
                if request_with_retry is _ORIG_REQUEST_WITH_RETRY:
                    req_kw.update(
                        active_resps=active_resps,
                        active_lock=active_lock,
                        http_entered_event=task_http_events[idx],
                        _in_cancellable_worker=True,
                    )
                if is_spread_only:
                    req_kw["max_attempts"] = 1
            if request_with_retry is not _ORIG_REQUEST_WITH_RETRY:
                task_http_events[idx].set()
            rec = request_with_retry(local_sess, "GET", url, timeout=to, **req_kw)
            if not getattr(rec, "attempted_http", True):
                return _mk_to(lead_h, st, "deadline_exceeded_preflight", True)
            if deadline_ts is not None and (
                utc_now() > deadline_ts
                or cancel_event.is_set()
                or (pd.notna(rec.wall_clock_seen_utc) and rec.wall_clock_seen_utc > deadline_ts)
            ):
                return _mk_to(lead_h, st, "deadline_exceeded_post_response", False)
            if rec.error_reason != "ok":
                return lead_h, st, rec, None, rec.error_reason, False, utc_now()
            if not rec.content or len(rec.content) < 16 or b"GRIB" not in rec.content[:16]:
                return lead_h, st, rec, None, "decode_error", False, utc_now()
            if deadline_ts is not None and (utc_now() > deadline_ts or cancel_event.is_set()):
                return _mk_to(lead_h, st, "deadline_exceeded_pre_decode", False)
            try:
                decoded = decode_naefs_grib2_bytes(rec.content, stat=st, lead_h=lead_h, lats=sample_lats, lons=sample_lons)
                comp_ts = utc_now()
                if deadline_ts is not None and (comp_ts > deadline_ts or cancel_event.is_set()):
                    return _mk_to(lead_h, st, "deadline_exceeded_post_decode", False)
                return lead_h, st, rec, decoded, "ok", False, comp_ts
            except Exception:
                if deadline_ts is not None and (utc_now() > deadline_ts or cancel_event.is_set()):
                    return _mk_to(lead_h, st, "deadline_exceeded_decode_error", False)
                return lead_h, st, rec, None, "decode_error", False, utc_now()
        finally:
            if use_per_worker_sess:
                local_sess.close()

    try:
        fetched = _run_cancellable_pool(
            _fetch_one,
            indexed_tasks,
            workers=workers,
            deadline_ts=deadline_ts,
            cancel_event=cancel_event,
            on_timeout=lambda it, un: _mk_to(it[1][0], it[1][1], "deadline_exceeded", un),
            active_resps=active_resps,
            active_lock=active_lock,
            attempted_events=task_http_events,
        )
    finally:
        if own_sess and sess is not None:
            sess.close()

    by_key: dict[tuple[int, str], tuple[Any, dict[str, np.ndarray] | None, str]] = {}
    for lead_h, st, rec, dec, reason, was_deferred, comp_ts in fetched:
        if reason == "ok" and deadline_ts is not None:
            late_rec = pd.notna(rec.wall_clock_seen_utc) and rec.wall_clock_seen_utc > deadline_ts
            late_comp = pd.notna(comp_ts) and comp_ts > deadline_ts
            if late_rec or late_comp:
                _, _, rec, dec, reason, was_deferred, comp_ts = _mk_to(lead_h, st, "deadline_exceeded", False)
        by_key[(lead_h, st)] = (rec, dec, reason)
        mkey = (f"naefs_bc_{st}", int(lead_h))
        if was_deferred:
            deferred_leads.add(mkey)
        elif reason != "ok":
            sc = getattr(rec, "status_code", None)
            if sc is not None:
                lead_http_statuses[mkey] = int(sc)
            tr = _has_transient_mirror_failure([reason], [sc])
            lead_deterministic_error[mkey] = (tr is None) and (
                reason in ("decode_error", "invalid_coordinates", "http_400_bad_request", "http_403_forbidden")
                or _is_det_http_status(sc)
            )
    done_ts = utc_now()
    rows = []

    for lead_h in lead_list:
        vts = init_ts + pd.Timedelta(hours=lead_h)
        stat_times = {
            stat: (parse_http_last_modified(response.headers.get("Last-Modified")), response.wall_clock_seen_utc)
            for stat in stat_list
            for response, _, _ in [by_key[(lead_h, stat)]]
        }
        for st in stat_list:
            rec, dec, reason = by_key[(lead_h, st)]
            lm_ts = stat_times[st][0]
            is_spr = st == "gespr"

            for i, (_, srow) in enumerate(stns.iterrows()):
                if not valid_coord[i]:
                    row_reason = "invalid_coordinates"
                    row_lm = pd.NaT
                elif reason != "ok" or dec is None:
                    row_reason = reason if reason != "ok" else "decode_error"
                    row_lm = pd.NaT
                elif is_spr:
                    has_2t = "2t" in dec
                    has_10si = "10si" in dec
                    ok_2t = (not has_2t) or (bool(np.isfinite(dec["2t"][i])) and 0.0 <= float(dec["2t"][i]) <= 100.0)
                    ok_10si = (not has_10si) or (bool(np.isfinite(dec["10si"][i])) and 0.0 <= float(dec["10si"][i]) <= 100.0)
                    has_spr = (has_2t or has_10si) and ok_2t and ok_10si
                    row_reason = "ok" if has_spr else "decode_error"
                    row_lm = lm_ts if row_reason == "ok" else pd.NaT
                else:
                    has_2t = ("2t" in dec) and bool(np.isfinite(dec["2t"][i]))
                    row_reason = "ok" if has_2t else "decode_error"
                    row_lm = lm_ts if row_reason == "ok" else pd.NaT

                r = _make_base_row(
                    station_row=srow,
                    model_name=f"naefs_bc_{st}",
                    model_short=_NAEFS_SHORT_MAP.get(st, f"NAEFS_{st.upper()}"),
                    provenance_class="official_gridded_bc_ensemble",
                    provenance_class_code=1,
                    is_official_agency=True,
                    elevation_adjusted=False,
                    is_spread=is_spr,
                    init_ts=init_ts,
                    lead_h=lead_h,
                    valid_ts=vts,
                    upstream_lm=row_lm,
                    first_seen=rec.wall_clock_seen_utc,
                    fetch_done=done_ts,
                    missing_reason=row_reason,
                    source="NOAA_ECCC_NAEFS_BC_NOMADS",
                    source_url=rec.url,
                )
                if row_reason == "ok" and dec is not None:
                    if is_spr:
                        # Spread stat: NEVER write ensemble spread magnitudes into physical point-forecast
                        # state columns; store 2t spread strictly in fc_t2m_spread_c and 10si spread in
                        # fc_wind_err_est_ms while keeping all point-forecast state columns strictly NaN/NA.
                        r["forecast_t2m_c"] = np.nan
                        r["fc_t2m_spread_c"] = float(dec["2t"][i]) if "2t" in dec else np.nan
                        r["fc_wind_err_est_ms"] = float(dec["10si"][i]) if "10si" in dec else np.nan
                        r["fc_tmax_c"] = np.nan
                        r["fc_tmin_c"] = np.nan
                        r["fc_extrema_window_hours"] = pd.NA
                        r["fc_wind_ms"] = np.nan
                        r["fc_wind_raw_ms"] = np.nan
                        r["fc_u10_ms"] = np.nan
                        r["fc_v10_ms"] = np.nan
                        r["fc_wind_dir_deg"] = np.nan
                        r["fc_dpt_c"] = np.nan
                        r["fc_rh_pct"] = np.nan
                        r["fc_sp_hpa"] = np.nan
                    else:
                        r["forecast_t2m_c"] = float(dec["2t"][i])
                        if st == "ge10pt" and "2t" in dec:
                            r["fc_t2m_p10_c"] = float(dec["2t"][i])
                        elif st == "ge50pt" and "2t" in dec:
                            r["fc_t2m_p50_c"] = float(dec["2t"][i])
                        elif st == "ge90pt" and "2t" in dec:
                            r["fc_t2m_p90_c"] = float(dec["2t"][i])

                        r["fc_tmax_c"] = float(dec["tmax"][i]) if "tmax" in dec else np.nan
                        r["fc_tmin_c"] = float(dec["tmin"][i]) if "tmin" in dec else np.nan
                        if np.isfinite(r["fc_tmax_c"]) or np.isfinite(r["fc_tmin_c"]):
                            window = dec.get("fc_extrema_window_hours", 6)
                            r["fc_extrema_window_hours"] = window[i] if isinstance(window, np.ndarray) else window
                        else:
                            r["fc_extrema_window_hours"] = pd.NA
                        r["fc_wind_ms"] = float(dec["10si"][i]) if "10si" in dec else np.nan
                        r["fc_wind_raw_ms"] = float(dec["10si_raw"][i]) if "10si_raw" in dec else np.nan
                        r["fc_u10_ms"] = float(dec["10u"][i]) if "10u" in dec else np.nan
                        r["fc_v10_ms"] = float(dec["10v"][i]) if "10v" in dec else np.nan
                        r["fc_dpt_c"] = float(dec["2d"][i]) if "2d" in dec else np.nan
                        r["fc_rh_pct"] = float(dec["2r"][i]) if "2r" in dec else np.nan
                        r["fc_sp_hpa"] = float(dec["sp_hpa"][i]) if "sp_hpa" in dec else np.nan

                    groups = _single_payload_groups(r)
                    if st == "geavg":
                        # B-03-R5-4: Merge ONLY point-quantile companions (`ge10pt`/`ge50pt`/`ge90pt`);
                        # NEVER merge optional diagnostic `gespr` arrival or spread values into `naefs_bc_geavg`!
                        for stat, key, column, group in (
                            ("ge10pt", "2t", "fc_t2m_p10_c", "t2m"),
                            ("ge50pt", "2t", "fc_t2m_p50_c", "t2m"),
                            ("ge90pt", "2t", "fc_t2m_p90_c", "t2m"),
                        ):
                            companion = by_key.get((lead_h, stat))
                            if companion is None or companion[1] is None or key not in companion[1]:
                                continue
                            value = float(companion[1][key][i])
                            if np.isfinite(value):
                                r[column] = value
                                arrival = stat_times[stat]
                                groups[group] = latest_payload_arrival([groups.get(group, stat_times[st]), arrival])
                        lm, seen, tier = latest_payload_arrival(groups.values())
                        r["upstream_last_modified_utc"] = lm
                        r["wall_clock_first_seen_utc"] = seen
                        r["availability_tier"] = tier
                    r.update(group_timestamp_columns(groups))
                rows.append(r)

    result = normalize_unified_forecast_df(rows)
    result.attrs["step_errors"] = {
        ("naefs_bc_" + stat, h): "invalid_extrema_window"
        for (h, stat), (_, decoded, _) in by_key.items()
        if decoded is not None and "fc_extrema_window_hours" in decoded
        and np.asarray(pd.isna(decoded["fc_extrema_window_hours"])).all()
    }
    result.attrs["lead_http_statuses"] = lead_http_statuses
    result.attrs["lead_deterministic_error"] = lead_deterministic_error
    result.attrs["deferred_leads"] = sorted(deferred_leads)
    return result


# ---------------------------------------------------------------------------
# Shared ECMWF `.index` Range-GET Helpers (AWS S3 -> GCS -> data.ecmwf.int)
# ---------------------------------------------------------------------------


def parse_ecmwf_ndjson_index(index_text: str) -> list[dict[str, Any]]:
    """Parse and strictly validate ECMWF NDJSON `.index` manifest lines into list of dicts."""
    entries: list[dict[str, Any]] = []
    for raw in index_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line, parse_constant=_reject_non_rfc8259_constant)
        if not isinstance(obj, dict):
            raise ValueError(f"ECMWF NDJSON index entry must be a JSON object, got {type(obj).__name__}")
        if "_offset" not in obj or "_length" not in obj:
            raise ValueError("ECMWF NDJSON index entry missing required '_offset' or '_length'")
        raw_off = obj["_offset"]
        raw_len = obj["_length"]
        if isinstance(raw_off, bool) or not isinstance(raw_off, int):
            raise ValueError(f"ECMWF NDJSON index '_offset' must be an int, got {raw_off!r}")
        if isinstance(raw_len, bool) or not isinstance(raw_len, int):
            raise ValueError(f"ECMWF NDJSON index '_length' must be an int, got {raw_len!r}")
        if raw_off < 0 or raw_len <= 0:
            raise ValueError(f"ECMWF NDJSON index invalid byte range: _offset={raw_off}, _length={raw_len}")
        entries.append(obj)
    if not entries:
        raise ValueError("Empty ECMWF NDJSON index")
    return entries


def _coalesce_byte_entries(
    entries: Sequence[Mapping[str, Any]],
    *,
    max_gap_bytes: int = 65_536,
    max_chunk_bytes: int = 16 * 1024 * 1024,
) -> list[tuple[int, int, list[dict[str, Any]]]]:
    """Group sorted ECMWF `.index` entries into coalesced HTTP Range chunks `(start, end, [entries])`."""
    ordered = sorted((dict(e) for e in entries), key=lambda e: int(e["_offset"]))
    chunks: list[tuple[int, int, list[dict[str, Any]]]] = []
    for entry in ordered:
        off = int(entry["_offset"])
        length = int(entry["_length"])
        end = off + length - 1
        if not chunks:
            chunks.append((off, end, [entry]))
            continue
        c_start, c_end, c_list = chunks[-1]
        if (off - c_end - 1) <= max_gap_bytes and (end - c_start + 1) <= max_chunk_bytes:
            chunks[-1] = (c_start, max(c_end, end), [*c_list, entry])
        else:
            chunks.append((off, end, [entry]))
    return chunks


def _is_mirror_outage(rec: HttpResponseRecord) -> bool:
    """Only throttle, server and transport failures justify switching the preferred mirror."""
    return rec.error_reason in {"http_429_rate_limited", "timeout", "network_error"} or (
        rec.status_code is not None and rec.status_code in {429, 500, 502, 503, 504}
    )


def _ecmwf_start_mirror() -> int:
    preferred = _ECMWF_STICKY_MIRROR_IDX
    return preferred if preferred in _ECMWF_AUTHORITATIVE_MIRROR_INDICES else 0


_Decoded = TypeVar("_Decoded")


def _fetch_ecmwf_with_failover(
    session: requests.Session,
    rel_path: str,
    decode: Callable[[HttpResponseRecord, str], _Decoded],
    *,
    read_timeout: float,
    headers: dict[str, str] | None = None,
) -> tuple[int, HttpResponseRecord, _Decoded | None]:
    """Apply the same publication, failover and stickiness rules to indexes and byte ranges."""
    global _ECMWF_STICKY_MIRROR_IDX
    start_m = _ecmwf_start_mirror()
    auth_order = [start_m] + [i for i in _ECMWF_AUTHORITATIVE_MIRROR_INDICES if i != start_m]
    had_auth_outage = False
    switch_preference = False
    for m_idx in [*auth_order, 2]:
        authoritative = m_idx in _ECMWF_AUTHORITATIVE_MIRROR_INDICES
        if not authoritative and not had_auth_outage:
            # Both clouds returned 404. Wait for publication on a trusted mirror.
            break
        src, base = ECMWF_MIRRORS[m_idx]
        rec = request_with_retry(
            session, "GET", f"{base}/{rel_path}", headers=headers,
            timeout=(10.0, read_timeout), max_attempts=2, backoff_base_s=0.5, backoff_max_s=2.0,
        )
        if rec.error_reason == "ok":
            try:
                decoded = decode(rec, src)
            except Exception as exc:
                rec = replace(rec, error_reason="decode_error", error_detail=str(exc))
            else:
                if authoritative and m_idx != start_m and switch_preference:
                    _ECMWF_STICKY_MIRROR_IDX = m_idx
                return m_idx, rec, decoded
        last_idx, last_rec = m_idx, rec
        if authoritative and rec.status_code != 404 and rec.error_reason != "http_404_not_published":
            had_auth_outage = True
            switch_preference |= _is_mirror_outage(rec)
    return last_idx, last_rec, None


def _fetch_ecmwf_index_with_failover(
    session: requests.Session,
    rel_base: str,
) -> tuple[str, str, HttpResponseRecord, list[dict[str, Any]] | None]:
    """Fetch and validate the index before accepting a mirror."""
    def _decode_index(rec: HttpResponseRecord, _src: str) -> list[dict[str, Any]]:
        if not rec.content or not rec.content.strip():
            raise ValueError("Empty ECMWF .index body")
        try:
            return parse_ecmwf_ndjson_index(rec.content.decode("utf-8", errors="replace"))
        except ValueError as exc:
            raise ValueError(f"Malformed ECMWF NDJSON index: {exc}") from exc

    idx, rec, entries = _fetch_ecmwf_with_failover(
        session, f"{rel_base}.index", _decode_index, read_timeout=20.0,
    )
    src, base = ECMWF_MIRRORS[idx]
    return src, base, rec, entries


def ecmwf_payload_arrivals(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, ClassifiedArrival], ClassifiedArrival]:
    """Collect all contributing chunks, pairing wind components within each member."""
    wind_members = {
        key: {str(e.get("number", "0")) for e in entries if e["param"] == key}
        for key in ("10u", "10v")
    }
    paired = wind_members["10u"] & wind_members["10v"]
    by_param: dict[str, list[PayloadArrival]] = {}
    all_times = []
    for entry in entries:
        param = entry["param"]
        arrival = entry.get("_chunk_lm_utc", pd.NaT), entry.get("_chunk_seen_utc", pd.NaT)
        all_times.append(arrival)
        if param in wind_members and str(entry.get("number", "0")) not in paired:
            continue
        by_param.setdefault(param, []).append(arrival)
    times = {key: latest_payload_arrival(items) for key, items in by_param.items()}
    return payload_group_arrivals(times), latest_payload_arrival(all_times)


def _ecmwf_forecast_arrivals(
    entries: Sequence[Mapping[str, Any]], failure_seen: pd.Timestamp,
) -> tuple[dict[str, ClassifiedArrival], pd.Timestamp, pd.Timestamp]:
    groups, all_chunks = ecmwf_payload_arrivals(entries)
    lm, seen, _ = groups["t2m"] if any(e["param"] == "2t" for e in entries) else all_chunks
    return groups, lm, seen if entries else failure_seen


def _verified_ecmwf_entry(entry, meta, rel_base):
    """Use the wire member ID only after matching it to the requested file and index."""
    param = entry["param"]
    if not matches_grib_field(meta, param):
        if param in ("mx2t3", "mn2t3", "mx2t6", "mn2t6"):
            bounds = grib_interval_hours(meta)
            if bounds is None or bounds[1] - bounds[0] != int(param[-1]):
                raise ValueError("invalid_extrema_window")
        raise ValueError(f"Unexpected GRIB2 field for {param}")
    stamped = dict(entry, _grib_meta=meta)
    if not meta:
        return stamped
    kind = entry.get("type")
    requested = ("cf" if rel_base.endswith("-cf") else
                 "pf" if rel_base.endswith(("-pf", "-ef-sfc")) else kind)
    if requested not in ("cf", "pf"):
        return stamped
    number = meta.get("perturbationNumber")
    if kind not in (None, requested) or meta.get("dataType") != requested:
        raise ValueError("Unexpected GRIB2 ensemble dataType")
    if requested == "cf":
        if number not in (None, 0) or entry.get("number") not in (None, 0, "0"):
            raise ValueError("Unexpected control member number")
    elif type(number) is not int or number <= 0 or str(number) != str(entry.get("number")):
        raise ValueError("Unexpected perturbationNumber")
    stamped.update(type=requested, number=number or 0)
    return stamped


def _fetch_ecmwf_entries_parallel(
    session: requests.Session,
    *,
    rel_base: str,
    primary_mirror_idx: int,
    selected_entries: Sequence[Mapping[str, Any]],
    slats: np.ndarray,
    slons: np.ndarray,
    max_workers: int = 4,
) -> tuple[list[tuple[dict[str, Any], np.ndarray]], pd.Timestamp, pd.Timestamp, str, str]:
    """Range-GET and decode selected ECMWF `.index` GRIB2 messages with sticky fast mirror failover & <=4 threads."""
    if not selected_entries:
        idx = primary_mirror_idx if primary_mirror_idx in _ECMWF_AUTHORITATIVE_MIRROR_INDICES else _ecmwf_start_mirror()
        return [], pd.NaT, utc_now(), "ok", f"{ECMWF_MIRRORS[idx][1]}/{rel_base}.grib2"

    chunks = _coalesce_byte_entries(selected_entries)

    def _fetch_chunk(
        chunk: tuple[int, int, list[dict[str, Any]]],
    ) -> tuple[list[tuple[dict[str, Any], np.ndarray]], pd.Timestamp, pd.Timestamp, str, str]:
        c_start, c_end, c_entries = chunk
        expected_len = c_end - c_start + 1

        def _decode_chunk(
            rec: HttpResponseRecord, src_tag: str,
        ) -> tuple[list[tuple[dict[str, Any], np.ndarray]], pd.Timestamp]:
            if (c_start > 0 and rec.status_code != 206) or rec.status_code not in (200, 206):
                raise ValueError("Invalid ECMWF Range response status")
            if len(rec.content) < expected_len:
                raise ValueError("Truncated ECMWF Range response")
            if src_tag in ECMWF_AUTHORITATIVE_LM_MIRRORS:
                lm = parse_http_last_modified(rec.headers.get("Last-Modified"))
            else:
                # data.ecmwf.int reports a synthetic schedule (+16..70 min for AIFS), not upload time.
                lm = pd.NaT
            decoded_pairs: list[tuple[dict[str, Any], np.ndarray]] = []
            for entry in c_entries:
                rel_off = int(entry["_offset"]) - c_start
                length = int(entry["_length"])
                msg_slice = rec.content[rel_off : rel_off + length]
                if len(msg_slice) < 20 or msg_slice[:4] != b"GRIB":
                    raise ValueError("Corrupt or non-GRIB2 payload slice from ECMWF mirror")
                vals, _meta = decode_regular_ll_grib2_message(msg_slice, slats, slons)
                stamped = _verified_ecmwf_entry(entry, _meta, rel_base)
                stamped.update(_chunk_lm_utc=lm, _chunk_seen_utc=rec.wall_clock_seen_utc)
                decoded_pairs.append((stamped, vals))
            return decoded_pairs, lm

        idx, rec, decoded = _fetch_ecmwf_with_failover(
            session, f"{rel_base}.grib2", _decode_chunk, read_timeout=35.0,
            headers={"Range": f"bytes={c_start}-{c_end}"},
        )
        if decoded is None:
            reason = "invalid_extrema_window" if rec.error_detail == "invalid_extrema_window" else rec.error_reason
            return [], pd.NaT, rec.wall_clock_seen_utc, reason, rec.url
        pairs, lm = decoded
        return pairs, lm, rec.wall_clock_seen_utc, "ok", f"{ECMWF_MIRRORS[idx][1]}/{rel_base}.grib2"

    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS, len(chunks)))
    if workers <= 1 or len(chunks) == 1:
        chunk_results = [_fetch_chunk(c) for c in chunks]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            chunk_results = list(ex.map(_fetch_chunk, chunks))

    all_pairs: list[tuple[dict[str, Any], np.ndarray]] = []
    lms: list[pd.Timestamp] = []
    seens = [result[2] for result in chunk_results]
    used_url = chunk_results[-1][4]

    for pairs, lm, seen, reason, url in chunk_results:
        if reason != "ok":
            return [], pd.NaT, max(seens), reason, url
        if pd.notna(lm):
            lms.append(lm)
        all_pairs.extend(pairs)

    identities = [(e["param"], e["type"], e["number"]) for e, _ in all_pairs
                  if e.get("_grib_meta") and e.get("type") in ("cf", "pf")]
    if len(identities) != len(set(identities)):
        return [], pd.NaT, max(seens), "decode_error", used_url
    lm_out = max(lms) if lms and len(lms) == len(chunk_results) else pd.NaT
    seen_out = max(seens) if seens else utc_now()
    return all_pairs, lm_out, seen_out, "ok", used_url


def _fetch_ecmwf_surface_orography_m(
    session: requests.Session,
    *,
    rel_base_f000: str,
    slats: np.ndarray,
    slons: np.ndarray,
) -> np.ndarray | None:
    """Decode `f000` surface geopotential `z` (`z / 9.80665`) for exact `model_grid_elevation_m`."""
    src, _base, rec, entries = _fetch_ecmwf_index_with_failover(session, rel_base_f000)
    if rec.error_reason != "ok" or not entries:
        return None
    z_entries = [e for e in entries if e.get("param") == "z" and e.get("levtype") == "sfc"]
    if not z_entries:
        return None
    m_idx = next((i for i, m in enumerate(ECMWF_MIRRORS) if m[0] == src), 0)
    pairs, _lm, _seen, reason, _url = _fetch_ecmwf_entries_parallel(
        session,
        rel_base=rel_base_f000,
        primary_mirror_idx=m_idx,
        selected_entries=z_entries[:1],
        slats=slats,
        slons=slons,
        max_workers=1,
    )
    if reason != "ok" or not pairs:
        return None
    return pairs[0][1] / G0_STD


# ---------------------------------------------------------------------------
# Feed #3A: ECMWF IFS `0.1°` (~9 km HRES & 50-member ENS) (`fetch_ecmwf_ifs_0p1`)
# ---------------------------------------------------------------------------


def ifs_extrema_intervals_valid(pairs: Sequence[tuple[dict, np.ndarray]], lead: int) -> bool:
    width = 3 if lead <= 144 else 6
    return all(matches_extrema_interval(entry.get("_grib_meta", {}), lead, width)
               for entry, _ in pairs if entry["param"] in (f"mx2t{width}", f"mn2t{width}"))


AIFS_ENS_EXPECTED_PF_MEMBERS: Final = 50
IFS_0P1_ENS_EXPECTED_PF_MEMBERS: Final = 50
ENSEMBLE_MEMBER_COUNTS: Final = {
    "ecmwf_aifs_ens_mean": AIFS_ENS_EXPECTED_PF_MEMBERS + 1,
    "ecmwf_ifs_0p1_ens_mean": IFS_0P1_ENS_EXPECTED_PF_MEMBERS,
}


def _ensemble_wind(temperatures, u, v):
    """One scalar speed per member. Missing pairs invalidate only the affected stations."""
    keys = sorted(temperatures)
    if not keys or u.keys() != temperatures.keys() or v.keys() != temperatures.keys():
        return None
    um = np.vstack([u[k] for k in keys])
    vm = np.vstack([v[k] for k in keys])
    complete = (np.isfinite(um) & np.isfinite(vm)).all(axis=0)
    result = np.full((3, len(complete)), np.nan)
    if complete.any():
        us, vs = um[:, complete], vm[:, complete]
        result[:, complete] = np.hypot(us, vs).mean(axis=0), us.mean(axis=0), vs.mean(axis=0)
    return result


def _publish_wind(row, wind, i):
    if row["missing_reason"] == "ok" and wind is not None and np.isfinite(wind[:, i]).all():
        speed, u, v = map(float, wind[:, i])
        row.update(fc_wind_ms=speed, fc_wind_raw_ms=speed, fc_u10_ms=u, fc_v10_ms=v)
    else:
        row.update(wind_first_seen_utc=pd.NaT, wind_upstream_lm_utc=pd.NaT, wind_availability_tier=None)


def _one_control(entries: Sequence[Mapping[str, Any]], expected: int | None) -> bool:
    temps = [e for e in entries if e["param"] == "2t"]
    return len(temps) == 1 and (expected is None or temps[0].get("type") == "cf")


def _complete_pf_inventory(selected, decoded, expected: int | None) -> bool:
    """Check both inventories before member dictionaries can collapse duplicate IDs."""
    def ids(entries):
        return [str(e.get("number")) for e in entries if e["param"] == "2t"]

    requested, received = ids(selected), ids(decoded)
    required = set(requested) if expected is None else {str(i) for i in range(1, expected + 1)}
    return (bool(required) and len(requested) == len(received) == len(required)
            and set(requested) == set(received) == required)


def fetch_ecmwf_ifs_0p1(
    stations_df: pd.DataFrame,
    init_utc: str | pd.Timestamp | dt.datetime,
    leads: Sequence[int],
    include_ens: bool = True,
    *,
    include_ens_wind: bool = False,
    expected_pf_members: int | None = None,
    fetch_orography: bool = True,
    max_workers: int = 4,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch ECMWF IFS `0.1°` (~9 km) HRES (`oper`) and optional 50-member ENS (`enfo`, default `2t` only).

    Set expected_pf_members=50 for production. None accepts the supplied index
    as the requested subset for legacy low-level callers.
    """
    stns = normalize_stations_df(stations_df)
    lead_list = [int(h) for h in leads]
    if len(stns) == 0 or not lead_list:
        return empty_unified_forecast_df()

    init_ts = _to_utc_ts(init_utc)
    ymd = init_ts.strftime("%Y%m%d")
    cc = init_ts.strftime("%H")
    slats = stns["latitude"].to_numpy(dtype=np.float64)
    slons = stns["longitude"].to_numpy(dtype=np.float64)
    valid_coord = _valid_station_coord_mask(stns)
    sample_lats = np.where(valid_coord, slats, np.nan)
    sample_lons = np.where(valid_coord, slons, np.nan)

    if not np.any(valid_coord):
        now = utc_now()
        default_src, default_base = ECMWF_MIRRORS[_ecmwf_start_mirror()]
        rows_inv: list[dict[str, Any]] = []
        for lead_h in lead_list:
            vts = init_ts + pd.Timedelta(hours=lead_h)
            oper_url = f"{default_base}/{ymd}/{cc}z/ifs/0p1/oper/{ymd}{cc}0000-{lead_h}h-oper-fc-sfc.grib2"
            for _, srow in stns.iterrows():
                rows_inv.append(
                    _make_base_row(
                        station_row=srow,
                        model_name="ecmwf_ifs_0p1_hres",
                        model_short="IFS01",
                        provenance_class="official_highres_nwp",
                        provenance_class_code=1,
                        is_official_agency=True,
                        elevation_adjusted=False,
                        init_ts=init_ts,
                        lead_h=lead_h,
                        valid_ts=vts,
                        upstream_lm=pd.NaT,
                        first_seen=now,
                        fetch_done=now,
                        missing_reason="invalid_coordinates",
                        source=default_src,
                        source_url=oper_url,
                    )
                )
            if include_ens:
                enfo_url = f"{default_base}/{ymd}/{cc}z/ifs/0p1/enfo/{ymd}{cc}0000-{lead_h}h-enfo-ef-sfc.grib2"
                for _, srow in stns.iterrows():
                    rows_inv.append(
                        _make_base_row(
                            station_row=srow,
                            model_name="ecmwf_ifs_0p1_ens_mean",
                            model_short="IFS01_ENS",
                            provenance_class="official_highres_nwp",
                            provenance_class_code=1,
                            is_official_agency=True,
                            elevation_adjusted=False,
                            init_ts=init_ts,
                            lead_h=lead_h,
                            valid_ts=vts,
                            upstream_lm=pd.NaT,
                            first_seen=now,
                            fetch_done=now,
                            missing_reason="invalid_coordinates",
                            source=default_src,
                            source_url=enfo_url,
                        )
                    )
        return normalize_unified_forecast_df(rows_inv)

    own_sess = session is None
    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS))
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=workers)

    rows: list[dict[str, Any]] = []
    try:
        orog_m: np.ndarray | None = None
        if fetch_orography:
            f000_base = f"{ymd}/{cc}z/ifs/0p1/oper/{ymd}{cc}0000-0h-oper-fc-sfc"
            orog_m = _fetch_ecmwf_surface_orography_m(
                sess, rel_base_f000=f000_base, slats=sample_lats, slons=sample_lons
            )

        for lead_h in lead_list:
            vts = init_ts + pd.Timedelta(hours=lead_h)

            # 1. IFS 0.1° HRES (`oper-fc-sfc`)
            oper_base = f"{ymd}/{cc}z/ifs/0p1/oper/{ymd}{cc}0000-{lead_h}h-oper-fc-sfc"
            src, _base, idx_rec, entries = _fetch_ecmwf_index_with_failover(sess, oper_base)
            m_idx = next((i for i, m in enumerate(ECMWF_MIRRORS) if m[0] == src), 0)
            if idx_rec.error_reason != "ok" or not entries:
                done = utc_now()
                idx_reason = idx_rec.error_reason if idx_rec.error_reason != "ok" else "decode_error"
                for i, (_, srow) in enumerate(stns.iterrows()):
                    row_reason = "invalid_coordinates" if not valid_coord[i] else idx_reason
                    r = _make_base_row(
                        station_row=srow,
                        model_name="ecmwf_ifs_0p1_hres",
                        model_short="IFS01",
                        provenance_class="official_highres_nwp",
                        provenance_class_code=1,
                        is_official_agency=True,
                        elevation_adjusted=False,
                        init_ts=init_ts,
                        lead_h=lead_h,
                        valid_ts=vts,
                        upstream_lm=pd.NaT,
                        first_seen=done,
                        fetch_done=done,
                        missing_reason=row_reason,
                        source=src,
                        source_url=idx_rec.url,
                    )
                    if orog_m is not None and valid_coord[i]:
                        r["model_grid_elevation_m"] = float(orog_m[i])
                    rows.append(r)
            else:
                width = 3 if lead_h <= 144 else 6
                tx_key, tn_key = f"mx2t{width}", f"mn2t{width}"
                oper_params = {"2t", "10u", "10v", tx_key, tn_key}
                sel = [e for e in entries if e.get("param") in oper_params and e.get("levtype") == "sfc"]
                pairs, lm_ts, seen_ts, reason, grib_url = _fetch_ecmwf_entries_parallel(
                    sess,
                    rel_base=oper_base,
                    primary_mirror_idx=m_idx,
                    selected_entries=sel,
                    slats=sample_lats,
                    slons=sample_lons,
                    max_workers=workers,
                )
                src = _ecmwf_source_for_url(grib_url, fallback=src)
                groups, lm_ts, seen_ts = _ecmwf_forecast_arrivals([e for e, _ in pairs], seen_ts)
                pdict = {str(e["param"]): vals for e, vals in pairs}
                if not ifs_extrema_intervals_valid(pairs, lead_h):
                    pdict.pop(tx_key, None)
                    pdict.pop(tn_key, None)
                hres_ok = (reason == "ok") and ("2t" in pdict)
                base_reason = "ok" if hres_ok else (reason if reason != "ok" else "decode_error")
                done = utc_now()
                for i, (_, srow) in enumerate(stns.iterrows()):
                    if not valid_coord[i]:
                        row_reason = "invalid_coordinates"
                        row_lm = pd.NaT
                    elif hres_ok and not np.isfinite(pdict["2t"][i]):
                        row_reason = "decode_error"
                        row_lm = pd.NaT
                    else:
                        row_reason = base_reason
                        row_lm = lm_ts if row_reason == "ok" else pd.NaT
                    r = _make_base_row(
                        station_row=srow,
                        model_name="ecmwf_ifs_0p1_hres",
                        model_short="IFS01",
                        provenance_class="official_highres_nwp",
                        provenance_class_code=1,
                        is_official_agency=True,
                        elevation_adjusted=False,
                        init_ts=init_ts,
                        lead_h=lead_h,
                        valid_ts=vts,
                        upstream_lm=row_lm,
                        first_seen=seen_ts,
                        group_arrivals=groups,
                        fetch_done=done,
                        missing_reason=row_reason,
                        source=src,
                        source_url=grib_url,
                    )
                    if row_reason == "ok":
                        r["forecast_t2m_c"] = float(pdict["2t"][i] - 273.15)
                        r["fc_tmax_c"] = float(pdict[tx_key][i] - 273.15) if tx_key in pdict else np.nan
                        r["fc_tmin_c"] = float(pdict[tn_key][i] - 273.15) if tn_key in pdict else np.nan
                        r["fc_extrema_window_hours"] = (
                            width if np.isfinite(r["fc_tmax_c"]) or np.isfinite(r["fc_tmin_c"]) else pd.NA
                        )
                        if "10u" in pdict and "10v" in pdict:
                            u, v = float(pdict["10u"][i]), float(pdict["10v"][i])
                            w = float(math.hypot(u, v))
                            r["fc_u10_ms"] = u
                            r["fc_v10_ms"] = v
                            r["fc_wind_ms"] = w
                            r["fc_wind_raw_ms"] = w
                        r["n_members"] = 1
                    if orog_m is not None and valid_coord[i]:
                        r["model_grid_elevation_m"] = float(orog_m[i])
                    rows.append(r)

            # 2. IFS 0.1° 50-member ENS (`enfo-ef-sfc`, default 2t only -> ~11.5 s/lead on 4 vCPU)
            if include_ens:
                enfo_base = f"{ymd}/{cc}z/ifs/0p1/enfo/{ymd}{cc}0000-{lead_h}h-enfo-ef-sfc"
                e_src, _e_base, e_idx_rec, e_entries = _fetch_ecmwf_index_with_failover(sess, enfo_base)
                e_m_idx = next((i for i, m in enumerate(ECMWF_MIRRORS) if m[0] == e_src), 0)
                if e_idx_rec.error_reason != "ok" or not e_entries:
                    done = utc_now()
                    e_idx_reason = e_idx_rec.error_reason if e_idx_rec.error_reason != "ok" else "incomplete_ensemble"
                    for i, (_, srow) in enumerate(stns.iterrows()):
                        row_reason = "invalid_coordinates" if not valid_coord[i] else e_idx_reason
                        r = _make_base_row(
                            station_row=srow,
                            model_name="ecmwf_ifs_0p1_ens_mean",
                            model_short="IFS01_ENS",
                            provenance_class="official_highres_nwp",
                            provenance_class_code=1,
                            is_official_agency=True,
                            elevation_adjusted=False,
                            init_ts=init_ts,
                            lead_h=lead_h,
                            valid_ts=vts,
                            upstream_lm=pd.NaT,
                            first_seen=done,
                            fetch_done=done,
                            missing_reason=row_reason,
                            source=e_src,
                            source_url=e_idx_rec.url,
                        )
                        if orog_m is not None and valid_coord[i]:
                            r["model_grid_elevation_m"] = float(orog_m[i])
                        rows.append(r)
                else:
                    ens_params = {"2t", "10u", "10v"} if include_ens_wind else {"2t"}
                    sel = [
                        e
                        for e in e_entries
                        if e.get("param") in ens_params and e.get("levtype") == "sfc" and e.get("type") == "pf"
                    ]
                    pairs, lm_ts, seen_ts, reason, grib_url = _fetch_ecmwf_entries_parallel(
                        sess,
                        rel_base=enfo_base,
                        primary_mirror_idx=e_m_idx,
                        selected_entries=sel,
                        slats=sample_lats,
                        slons=sample_lons,
                        max_workers=workers,
                    )
                    e_src = _ecmwf_source_for_url(grib_url, fallback=e_src)
                    groups, lm_ts, seen_ts = _ecmwf_forecast_arrivals([e for e, _ in pairs], seen_ts)

                    t2m_by_mem: dict[str, np.ndarray] = {}
                    u10_by_mem: dict[str, np.ndarray] = {}
                    v10_by_mem: dict[str, np.ndarray] = {}
                    for entry, vals in pairs:
                        num = str(entry.get("number", "0"))
                        p = str(entry.get("param"))
                        if p == "2t":
                            t2m_by_mem[num] = vals - 273.15
                        elif p == "10u":
                            u10_by_mem[num] = vals
                        elif p == "10v":
                            v10_by_mem[num] = vals

                    done = utc_now()
                    t2m_mat = np.vstack(list(t2m_by_mem.values())) if t2m_by_mem else None
                    n_mem = int(t2m_mat.shape[0]) if t2m_mat is not None else 0
                    if t2m_mat is not None:
                        t_mean, t_std, t_p10, t_p50, t_p90 = _safe_ensemble_t2m_stats(t2m_mat)
                    else:
                        t_mean = t_std = t_p10 = t_p50 = t_p90 = None

                    wind = _ensemble_wind(t2m_by_mem, u10_by_mem, v10_by_mem)
                    ens_ok = reason == "ok" and _complete_pf_inventory(sel, (e for e, _ in pairs), expected_pf_members)
                    base_ens_reason = "ok" if ens_ok else (reason if reason != "ok" else "incomplete_ensemble")
                    if not ens_ok:
                        groups = {}

                    for i, (_, srow) in enumerate(stns.iterrows()):
                        if not valid_coord[i]:
                            row_reason = "invalid_coordinates"
                            row_lm = pd.NaT
                        elif ens_ok and not np.isfinite(t2m_mat[:, i]).all():
                            row_reason = "decode_error"
                            row_lm = pd.NaT
                        else:
                            row_reason = base_ens_reason
                            row_lm = lm_ts if row_reason == "ok" else pd.NaT
                        r = _make_base_row(
                            station_row=srow,
                            model_name="ecmwf_ifs_0p1_ens_mean",
                            model_short="IFS01_ENS",
                            provenance_class="official_highres_nwp",
                            provenance_class_code=1,
                            is_official_agency=True,
                            elevation_adjusted=False,
                            init_ts=init_ts,
                            lead_h=lead_h,
                            valid_ts=vts,
                            upstream_lm=row_lm,
                            first_seen=seen_ts,
                            group_arrivals=groups,
                            fetch_done=done,
                            missing_reason=row_reason,
                            source=e_src,
                            source_url=grib_url,
                        )
                        if row_reason == "ok" and t_mean is not None:
                            r["forecast_t2m_c"] = float(t_mean[i])
                            r["fc_t2m_spread_c"] = float(t_std[i]) if t_std is not None else np.nan
                            r["fc_t2m_p10_c"] = float(t_p10[i]) if t_p10 is not None else np.nan
                            r["fc_t2m_p50_c"] = float(t_p50[i]) if t_p50 is not None else np.nan
                            r["fc_t2m_p90_c"] = float(t_p90[i]) if t_p90 is not None else np.nan
                            r["n_members"] = n_mem
                        _publish_wind(r, wind, i)
                        if orog_m is not None and valid_coord[i]:
                            r["model_grid_elevation_m"] = float(orog_m[i])
                        rows.append(r)
    finally:
        if own_sess:
            sess.close()

    return normalize_unified_forecast_df(rows)


# ---------------------------------------------------------------------------
# Feed #3B: ECMWF AIFS-ENS (`fetch_ecmwf_aifs_ens`, 1 cf + 50 pf = 51 members)
# ---------------------------------------------------------------------------


def fetch_ecmwf_aifs_ens(
    stations_df: pd.DataFrame,
    init_utc: str | pd.Timestamp | dt.datetime,
    leads: Sequence[int],
    *,
    expected_pf_members: int | None = None,
    fetch_orography: bool = True,
    max_workers: int = 4,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch ECMWF AIFS-ENS (`0.25°`, 1 `cf` + 50 `pf` = 51 members) for `2t, 10u, 10v`.

    Set expected_pf_members=50 for production. None accepts the supplied index
    as the requested subset for legacy low-level callers.
    Computes per-member scalar wind speed `hypot(u_m, v_m)` BEFORE taking the 51-member ensemble mean,
    and emits BOTH `ecmwf_aifs_ens_mean` (`n_members=51`) and `ecmwf_aifs_ens_cf` (`n_members=1`).
    """
    stns = normalize_stations_df(stations_df)
    lead_list = [int(h) for h in leads]
    if len(stns) == 0 or not lead_list:
        return empty_unified_forecast_df()

    init_ts = _to_utc_ts(init_utc)
    ymd = init_ts.strftime("%Y%m%d")
    cc = init_ts.strftime("%H")
    slats = stns["latitude"].to_numpy(dtype=np.float64)
    slons = stns["longitude"].to_numpy(dtype=np.float64)
    valid_coord = _valid_station_coord_mask(stns)
    sample_lats = np.where(valid_coord, slats, np.nan)
    sample_lons = np.where(valid_coord, slons, np.nan)

    if not np.any(valid_coord):
        now = utc_now()
        default_src, default_base = ECMWF_MIRRORS[_ecmwf_start_mirror()]
        rows_inv: list[dict[str, Any]] = []
        for lead_h in lead_list:
            vts = init_ts + pd.Timedelta(hours=lead_h)
            cf_url_inv = f"{default_base}/{ymd}/{cc}z/aifs-ens/0p25/enfo/{ymd}{cc}0000-{lead_h}h-enfo-cf.grib2"
            pf_url_inv = f"{default_base}/{ymd}/{cc}z/aifs-ens/0p25/enfo/{ymd}{cc}0000-{lead_h}h-enfo-pf.grib2"
            for _, srow in stns.iterrows():
                rows_inv.append(
                    _make_base_row(
                        station_row=srow,
                        model_name="ecmwf_aifs_ens_cf",
                        model_short="AENS_CF",
                        provenance_class="official_ai_ensemble",
                        provenance_class_code=1,
                        is_official_agency=True,
                        elevation_adjusted=False,
                        init_ts=init_ts,
                        lead_h=lead_h,
                        valid_ts=vts,
                        upstream_lm=pd.NaT,
                        first_seen=now,
                        fetch_done=now,
                        missing_reason="invalid_coordinates",
                        source=default_src,
                        source_url=cf_url_inv,
                    )
                )
            for _, srow in stns.iterrows():
                rows_inv.append(
                    _make_base_row(
                        station_row=srow,
                        model_name="ecmwf_aifs_ens_mean",
                        model_short="AENS",
                        provenance_class="official_ai_ensemble",
                        provenance_class_code=1,
                        is_official_agency=True,
                        elevation_adjusted=False,
                        init_ts=init_ts,
                        lead_h=lead_h,
                        valid_ts=vts,
                        upstream_lm=pd.NaT,
                        first_seen=now,
                        fetch_done=now,
                        missing_reason="invalid_coordinates",
                        source=default_src,
                        source_url=pf_url_inv,
                    )
                )
        return normalize_unified_forecast_df(rows_inv)

    own_sess = session is None
    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS))
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=workers)
    rows: list[dict[str, Any]] = []

    try:
        orog_m: np.ndarray | None = None
        if fetch_orography:
            f000_cf = f"{ymd}/{cc}z/aifs-ens/0p25/enfo/{ymd}{cc}0000-0h-enfo-cf"
            orog_m = _fetch_ecmwf_surface_orography_m(
                sess, rel_base_f000=f000_cf, slats=sample_lats, slons=sample_lons
            )

        want_params = {"2t", "10u", "10v"}
        for lead_h in lead_list:
            vts = init_ts + pd.Timedelta(hours=lead_h)
            cf_base = f"{ymd}/{cc}z/aifs-ens/0p25/enfo/{ymd}{cc}0000-{lead_h}h-enfo-cf"
            pf_base = f"{ymd}/{cc}z/aifs-ens/0p25/enfo/{ymd}{cc}0000-{lead_h}h-enfo-pf"

            cf_src, _cb, cf_idx_rec, cf_entries = _fetch_ecmwf_index_with_failover(sess, cf_base)
            pf_src, _pb, pf_idx_rec, pf_entries = _fetch_ecmwf_index_with_failover(sess, pf_base)

            t2m_mems: dict[str, np.ndarray] = {}
            u10_mems: dict[str, np.ndarray] = {}
            v10_mems: dict[str, np.ndarray] = {}

            cf_ok = False
            sel_cf = []
            cf_chunks: list[dict[str, Any]] = []
            cf_seen = utc_now()
            cf_url = cf_idx_rec.url
            cf_reason = cf_idx_rec.error_reason if cf_idx_rec.error_reason != "ok" else ("ok" if cf_entries else "incomplete_ensemble")

            if cf_idx_rec.error_reason == "ok" and cf_entries:
                cf_m_idx = next((i for i, m in enumerate(ECMWF_MIRRORS) if m[0] == cf_src), 0)
                sel_cf = [e for e in cf_entries if e.get("param") in want_params and e.get("levtype") == "sfc"]
                pairs, lm_ts, seen_ts, reason, grib_url = _fetch_ecmwf_entries_parallel(
                    sess,
                    rel_base=cf_base,
                    primary_mirror_idx=cf_m_idx,
                    selected_entries=sel_cf,
                    slats=sample_lats,
                    slons=sample_lons,
                    max_workers=workers,
                )
                cf_src = _ecmwf_source_for_url(grib_url, fallback=cf_src)
                cf_reason = reason
                cf_url = grib_url
                cf_seen = seen_ts
                if reason == "ok":
                    cf_ok = True
                    cf_chunks = [entry for entry, _ in pairs]
                    for entry, vals in pairs:
                        p = str(entry["param"])
                        if p == "2t":
                            t2m_mems["cf"] = vals - 273.15
                        elif p == "10u":
                            u10_mems["cf"] = vals
                        elif p == "10v":
                            v10_mems["cf"] = vals

            pf_ok = False
            sel_pf = []
            pf_chunks: list[dict[str, Any]] = []
            pf_seen = utc_now()
            pf_url = pf_idx_rec.url
            pf_reason = pf_idx_rec.error_reason if pf_idx_rec.error_reason != "ok" else ("ok" if pf_entries else "incomplete_ensemble")

            if pf_idx_rec.error_reason == "ok" and pf_entries:
                pf_m_idx = next((i for i, m in enumerate(ECMWF_MIRRORS) if m[0] == pf_src), 0)
                sel_pf = [
                    e
                    for e in pf_entries
                    if e.get("param") in want_params and e.get("levtype") == "sfc" and e.get("type") == "pf"
                ]
                pairs, lm_ts, seen_ts, reason, grib_url = _fetch_ecmwf_entries_parallel(
                    sess,
                    rel_base=pf_base,
                    primary_mirror_idx=pf_m_idx,
                    selected_entries=sel_pf,
                    slats=sample_lats,
                    slons=sample_lons,
                    max_workers=workers,
                )
                pf_src = _ecmwf_source_for_url(grib_url, fallback=pf_src)
                pf_reason = reason
                pf_url = grib_url
                pf_seen = seen_ts
                if reason == "ok":
                    pf_ok = True
                    pf_chunks = [entry for entry, _ in pairs]
                    for entry, vals in pairs:
                        num = f"pf_{entry.get('number', '0')}"
                        p = str(entry["param"])
                        if p == "2t":
                            t2m_mems[num] = vals - 273.15
                        elif p == "10u":
                            u10_mems[num] = vals
                        elif p == "10v":
                            v10_mems[num] = vals

            done = utc_now()
            # Emit control member `ecmwf_aifs_ens_cf` (strictly require decoded `2t`; never stamp "ok" with NaN!)
            cf_groups, cf_lm, cf_seen = _ecmwf_forecast_arrivals(cf_chunks, cf_seen)
            cf_has_2t = (cf_ok and _one_control(sel_cf, expected_pf_members)
                         and _one_control(cf_chunks, expected_pf_members))
            control_wind = None
            if "cf" in u10_mems and "cf" in v10_mems:
                u, v = u10_mems["cf"], v10_mems["cf"]
                control_wind = np.vstack([np.hypot(u, v), u, v])
            cf_base_reason = "ok" if cf_has_2t else ("decode_error" if cf_reason == "ok" else cf_reason)
            for i, (_, srow) in enumerate(stns.iterrows()):
                if not valid_coord[i]:
                    row_reason = "invalid_coordinates"
                    row_lm = pd.NaT
                elif cf_has_2t and not np.isfinite(t2m_mems["cf"][i]):
                    row_reason = "decode_error"
                    row_lm = pd.NaT
                else:
                    row_reason = cf_base_reason
                    row_lm = cf_lm if row_reason == "ok" else pd.NaT
                r_cf = _make_base_row(
                    station_row=srow,
                    model_name="ecmwf_aifs_ens_cf",
                    model_short="AENS_CF",
                    provenance_class="official_ai_ensemble",
                    provenance_class_code=1,
                    is_official_agency=True,
                    elevation_adjusted=False,
                    init_ts=init_ts,
                    lead_h=lead_h,
                    valid_ts=vts,
                    upstream_lm=row_lm,
                    first_seen=cf_seen,
                    group_arrivals=cf_groups,
                    fetch_done=done,
                    missing_reason=row_reason,
                    source=cf_src,
                    source_url=cf_url,
                )
                if row_reason == "ok":
                    r_cf["forecast_t2m_c"] = float(t2m_mems["cf"][i])
                    r_cf["n_members"] = 1
                _publish_wind(r_cf, control_wind, i)
                if orog_m is not None and valid_coord[i]:
                    r_cf["model_grid_elevation_m"] = float(orog_m[i])
                rows.append(r_cf)

            # Emit 51-member ensemble mean `ecmwf_aifs_ens_mean` (per-member scalar wind speed!)
            t_keys = sorted(t2m_mems.keys())
            pf_has_2t = pf_ok and _complete_pf_inventory(sel_pf, pf_chunks, expected_pf_members)
            ens_ok = cf_has_2t and pf_has_2t
            if ens_ok:
                ens_base_reason = "ok"
            elif not cf_has_2t:
                ens_base_reason = cf_reason if cf_reason != "ok" else "incomplete_ensemble"
            elif pf_reason != "ok":
                ens_base_reason = pf_reason
            else:
                ens_base_reason = "incomplete_ensemble"
            # Distinguish the control member from perturbed member number zero.
            ens_chunks = ([dict(entry, number="cf") for entry in cf_chunks] + pf_chunks) if ens_ok else []
            ens_groups, ens_lm, ens_seen = _ecmwf_forecast_arrivals(ens_chunks, max(cf_seen, pf_seen))
            ens_src = pf_src if pf_has_2t else (cf_src if cf_has_2t else (pf_src if pf_ok else cf_src))
            ens_url = pf_url if pf_has_2t else (cf_url if cf_has_2t else (pf_url if pf_ok else cf_url))

            t_mat = np.vstack([t2m_mems[k] for k in t_keys]) if t_keys else None
            n_mem = int(t_mat.shape[0]) if t_mat is not None else 0
            if t_mat is not None:
                t_mean, t_std, t_p10, t_p50, t_p90 = _safe_ensemble_t2m_stats(t_mat)
            else:
                t_mean = t_std = t_p10 = t_p50 = t_p90 = None

            wind = _ensemble_wind(t2m_mems, u10_mems, v10_mems) if ens_ok else None
            for i, (_, srow) in enumerate(stns.iterrows()):
                if not valid_coord[i]:
                    row_reason = "invalid_coordinates"
                    row_lm = pd.NaT
                elif ens_ok and not np.isfinite(t_mat[:, i]).all():
                    row_reason = "decode_error"
                    row_lm = pd.NaT
                else:
                    row_reason = ens_base_reason
                    row_lm = ens_lm if row_reason == "ok" else pd.NaT
                r_ens = _make_base_row(
                    station_row=srow,
                    model_name="ecmwf_aifs_ens_mean",
                    model_short="AENS",
                    provenance_class="official_ai_ensemble",
                    provenance_class_code=1,
                    is_official_agency=True,
                    elevation_adjusted=False,
                    init_ts=init_ts,
                    lead_h=lead_h,
                    valid_ts=vts,
                    upstream_lm=row_lm,
                    first_seen=ens_seen,
                    group_arrivals=ens_groups,
                    fetch_done=done,
                    missing_reason=row_reason,
                    source=ens_src,
                    source_url=ens_url,
                )
                if row_reason == "ok" and t_mean is not None:
                    r_ens["forecast_t2m_c"] = float(t_mean[i])
                    r_ens["fc_t2m_spread_c"] = float(t_std[i]) if t_std is not None else np.nan
                    r_ens["fc_t2m_p10_c"] = float(t_p10[i]) if t_p10 is not None else np.nan
                    r_ens["fc_t2m_p50_c"] = float(t_p50[i]) if t_p50 is not None else np.nan
                    r_ens["fc_t2m_p90_c"] = float(t_p90[i]) if t_p90 is not None else np.nan
                    r_ens["n_members"] = n_mem
                _publish_wind(r_ens, wind, i)
                if orog_m is not None and valid_coord[i]:
                    r_ens["model_grid_elevation_m"] = float(orog_m[i])
                rows.append(r_ens)
    finally:
        if own_sess:
            sess.close()

    return normalize_unified_forecast_df(rows)


# ---------------------------------------------------------------------------
# Feed #4: Strictly Segregated Class-4 Open-Meteo DEM Reference (`fetch_open_meteo_dem_ref`)
# ---------------------------------------------------------------------------


def parse_open_meteo_single_runs_json(
    payload: Any,
    batch_stations: pd.DataFrame,
    *,
    models: Sequence[str],
    init_ts: pd.Timestamp,
    leads: Sequence[int],
    wall_clock_seen_utc: pd.Timestamp,
    source_url: str,
    source_tag: str = "OPEN_METEO_SINGLE_RUNS_DEM",
) -> list[dict[str, Any]]:
    """Parse Open-Meteo `single-runs-api` JSON (both 1-station dict and multi-station list, 1 or N models)."""
    if isinstance(payload, Mapping) and payload.get("error"):
        raise ValueError(f"Open-Meteo returned error payload: {payload.get('reason')}")
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(batch_stations):
        raise ValueError(f"Open-Meteo response length {len(items)} != batch_stations {len(batch_stations)}")

    model_list = list(models)
    single_model = len(model_list) == 1
    done = utc_now()
    rows: list[dict[str, Any]] = []

    for idx_stn, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise TypeError(f"Expected dict item in Open-Meteo response, got {type(item).__name__}")
        if item.get("error"):
            raise ValueError(f"Open-Meteo station item error: {item.get('reason')}")
        srow = batch_stations.iloc[idx_stn]
        dem_elev = _coerce_open_meteo_float(item.get("elevation"))
        if "hourly" not in item or not isinstance(item["hourly"], Mapping):
            raise ValueError("Open-Meteo response item missing valid 'hourly' mapping")
        hourly = item["hourly"]
        if "time" not in hourly or not isinstance(hourly["time"], list):
            raise ValueError("Open-Meteo `hourly` mapping missing valid `time` list")
        time_strs = hourly["time"]
        if any(not isinstance(ts_item, str) for ts_item in time_strs):
            raise TypeError("Open-Meteo `hourly.time` entries must be ISO timestamp strings")
        time_map: dict[pd.Timestamp, int] = {}
        if time_strs:
            ts_series = to_utc_ns(pd.Series(time_strs))
            for pos, ts_val in enumerate(ts_series):
                if pd.notna(ts_val):
                    time_map[ts_val] = pos

        for m in model_list:
            t_key = "temperature_2m" if (single_model and "temperature_2m" in hourly) else f"temperature_2m_{m}"
            w_key = "wind_speed_10m" if (single_model and "wind_speed_10m" in hourly) else f"wind_speed_10m_{m}"
            raw_t = hourly.get(t_key)
            if raw_t is not None and not isinstance(raw_t, list):
                raise TypeError(f"Open-Meteo `{t_key}` must be a list, got {type(raw_t).__name__}")
            t_arr = raw_t if raw_t is not None else []
            raw_w = hourly.get(w_key)
            if raw_w is not None and not isinstance(raw_w, list):
                raise TypeError(f"Open-Meteo `{w_key}` must be a list, got {type(raw_w).__name__}")
            w_arr = raw_w if raw_w is not None else []

            for lead_h in leads:
                vts = init_ts + pd.Timedelta(hours=int(lead_h))
                pos = time_map.get(vts)
                t_val = _coerce_open_meteo_float(t_arr[pos]) if (pos is not None and pos < len(t_arr)) else np.nan
                w_val = _coerce_open_meteo_float(w_arr[pos]) if (pos is not None and pos < len(w_arr)) else np.nan
                reason = "ok" if np.isfinite(t_val) else "http_404_not_published"
                r = _make_base_row(
                    station_row=srow,
                    model_name=f"open_meteo_dem_{m}",
                    model_short=f"OM_DEM_{m.upper()}",
                    provenance_class="class4_third_party_dem_ref",
                    provenance_class_code=4,
                    is_official_agency=False,
                    elevation_adjusted=True,
                    init_ts=init_ts,
                    lead_h=int(lead_h),
                    valid_ts=vts,
                    upstream_lm=pd.NaT,
                    first_seen=wall_clock_seen_utc,
                    fetch_done=done,
                    missing_reason=reason,
                    source=source_tag,
                    source_url=source_url,
                )
                r["forecast_t2m_c"] = t_val
                r["fc_wind_ms"] = w_val
                r["fc_wind_raw_ms"] = w_val
                r["dem_elevation_m"] = dem_elev
                r.update(group_timestamp_columns(_single_payload_groups(r)))
                r["n_members"] = 1
                rows.append(r)

    return rows


def _fetch_open_meteo_prev_runs_fallback(
    session: requests.Session,
    batch: pd.DataFrame,
    *,
    model: str,
    init_ts: pd.Timestamp,
    leads: Sequence[int],
) -> list[dict[str, Any]] | None:
    """Fallback to `previous-runs-api` strictly for `00Z` runs when `single-runs-api` rejects a model."""
    if init_ts.hour != 0:
        return None
    valid_leads = [int(h) for h in leads if int(h) % 24 == 0 and 1 <= int(h) // 24 <= 5]
    if not valid_leads:
        return None

    days_needed = sorted({h // 24 for h in valid_leads})
    hourly_vars: list[str] = []
    for d in days_needed:
        hourly_vars.append(f"temperature_2m_previous_day{d}")
        hourly_vars.append(f"wind_speed_10m_previous_day{d}")

    min_v = init_ts + pd.Timedelta(hours=min(valid_leads))
    max_v = init_ts + pd.Timedelta(hours=max(valid_leads))
    params = {
        "latitude": ",".join(f"{x:.4f}" for x in batch["latitude"].to_numpy()),
        "longitude": ",".join(f"{x:.4f}" for x in batch["longitude"].to_numpy()),
        "hourly": ",".join(hourly_vars),
        "wind_speed_unit": "ms",
        "models": model,
        "start_date": min_v.strftime("%Y-%m-%d"),
        "end_date": max_v.strftime("%Y-%m-%d"),
        "timezone": "GMT",
    }
    rec = request_with_retry(session, "GET", OPEN_METEO_PREV_RUNS_URL, params=params, timeout=(10.0, 30.0))
    if rec.error_reason != "ok" or not rec.content:
        return None
    try:
        payload = json.loads(
            rec.content.decode("utf-8", errors="replace"),
            parse_constant=_reject_non_rfc8259_constant,
        )
        if isinstance(payload, Mapping) and payload.get("error"):
            return None
        items = payload if isinstance(payload, list) else [payload]
        if len(items) != len(batch):
            return None

        done = utc_now()
        rows: list[dict[str, Any]] = []
        for idx_stn, item in enumerate(items):
            if not isinstance(item, Mapping) or item.get("error"):
                return None
            srow = batch.iloc[idx_stn]
            dem_elev = _coerce_open_meteo_float(item.get("elevation"))
            if "hourly" not in item or not isinstance(item["hourly"], Mapping):
                return None
            hourly = item["hourly"]
            if "time" not in hourly or not isinstance(hourly["time"], list):
                return None
            time_strs = hourly["time"]
            if any(not isinstance(ts_item, str) for ts_item in time_strs):
                return None
            ts_series = to_utc_ns(pd.Series(time_strs)) if time_strs else pd.Series(dtype="datetime64[ns, UTC]")
            time_map = {ts_v: p for p, ts_v in enumerate(ts_series) if pd.notna(ts_v)}

            # Strictly validate array types AND require at least one requested temperature_2m_previous_day{d} list
            # BEFORE indexing so empty/missing-key fallback payloads never mask a primary decode_error!
            has_any_temp_list = False
            for d in days_needed:
                raw_t = hourly.get(f"temperature_2m_previous_day{d}")
                if raw_t is not None:
                    if not isinstance(raw_t, list):
                        return None
                    has_any_temp_list = True
                raw_w = hourly.get(f"wind_speed_10m_previous_day{d}")
                if raw_w is not None and not isinstance(raw_w, list):
                    return None
            if not has_any_temp_list:
                return None

            for lead_h in leads:
                vts = init_ts + pd.Timedelta(hours=int(lead_h))
                d = int(lead_h) // 24
                t_val = w_val = np.nan
                if int(lead_h) in valid_leads and vts in time_map:
                    pos = time_map[vts]
                    raw_t = hourly.get(f"temperature_2m_previous_day{d}")
                    raw_w = hourly.get(f"wind_speed_10m_previous_day{d}")
                    t_arr = raw_t if raw_t is not None else []
                    w_arr = raw_w if raw_w is not None else []
                    if pos < len(t_arr):
                        t_val = _coerce_open_meteo_float(t_arr[pos])
                    if pos < len(w_arr):
                        w_val = _coerce_open_meteo_float(w_arr[pos])
                reason = "ok" if np.isfinite(t_val) else "http_404_not_published"
                r = _make_base_row(
                    station_row=srow,
                    model_name=f"open_meteo_dem_{model}",
                    model_short=f"OM_DEM_{model.upper()}",
                    provenance_class="class4_third_party_dem_ref",
                    provenance_class_code=4,
                    is_official_agency=False,
                    elevation_adjusted=True,
                    init_ts=init_ts,
                    lead_h=int(lead_h),
                    valid_ts=vts,
                    upstream_lm=pd.NaT,
                    first_seen=rec.wall_clock_seen_utc,
                    fetch_done=done,
                    missing_reason=reason,
                    source="OPEN_METEO_PREV_RUNS_DEM_FALLBACK",
                    source_url=rec.url,
                )
                r["forecast_t2m_c"] = t_val
                r["fc_wind_ms"] = w_val
                r["fc_wind_raw_ms"] = w_val
                r["dem_elevation_m"] = dem_elev
                r.update(group_timestamp_columns(_single_payload_groups(r)))
                r["n_members"] = 1
                rows.append(r)
        return rows
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def fetch_open_meteo_dem_ref(
    stations_df: pd.DataFrame,
    init_utc: str | pd.Timestamp | dt.datetime,
    leads: Sequence[int],
    *,
    models: Sequence[str] = OPEN_METEO_DEFAULT_MODELS,
    batch_size: int = 80,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch strictly segregated Class-4 Open-Meteo 90m DEM-adjusted reference (`is_official_agency=False`).

    - Uses strict IPv4 (`IPv4HTTPAdapter`) avoiding IPv6 TLS timeouts.
    - Partitions valid vs invalid (`NaN`/out-of-range) coordinates BEFORE batch HTTP requests so invalid
      coordinates NEVER poison valid stations in the same batch (`missing_reason="invalid_coordinates"`).
    - Primary endpoint: `single-runs-api.open-meteo.com/v1/forecast` (`run=...`, `forecast_days=...`, NO `elevation` param).
    - Guards all JSON parsing against HTTP 200 HTML/malformed payloads (`missing_reason="decode_error"`),
      splits per-model on `HTTP 400`, and falls back to `previous-runs-api` on `00Z` if needed.
    """
    stns = normalize_stations_df(stations_df)
    lead_list = [int(h) for h in leads]
    model_list = [str(m) for m in models]
    if len(stns) == 0 or not lead_list or not model_list:
        return empty_unified_forecast_df()

    init_ts = _to_utc_ts(init_utc)
    forecast_days = max(1, math.ceil((max(lead_list) + 1) / 24))
    run_param = init_ts.strftime("%Y-%m-%dT%H:00")

    # Partition valid vs invalid coordinates BEFORE making any HTTP batch requests!
    valid_mask = _valid_station_coord_mask(stns)
    valid_stns = stns.loc[valid_mask].reset_index(drop=True)
    invalid_stns = stns.loc[~valid_mask].reset_index(drop=True)

    bsize = max(1, min(int(batch_size), 85))
    all_rows: list[dict[str, Any]] = []

    def _emit_missing_rows(
        batch: pd.DataFrame,
        model_names: Sequence[str],
        reason: str,
        first_seen: pd.Timestamp,
        source_url: str,
    ) -> None:
        done = utc_now()
        for _, srow in batch.iterrows():
            for m in model_names:
                for lead_h in lead_list:
                    vts = init_ts + pd.Timedelta(hours=lead_h)
                    all_rows.append(
                        _make_base_row(
                            station_row=srow,
                            model_name=f"open_meteo_dem_{m}",
                            model_short=f"OM_DEM_{m.upper()}",
                            provenance_class="class4_third_party_dem_ref",
                            provenance_class_code=4,
                            is_official_agency=False,
                            elevation_adjusted=True,
                            init_ts=init_ts,
                            lead_h=lead_h,
                            valid_ts=vts,
                            upstream_lm=pd.NaT,
                            first_seen=first_seen,
                            fetch_done=done,
                            missing_reason=reason,
                            source="OPEN_METEO_SINGLE_RUNS_DEM",
                            source_url=source_url,
                        )
                    )

    if len(invalid_stns) > 0:
        _emit_missing_rows(
            invalid_stns,
            model_list,
            "invalid_coordinates",
            utc_now(),
            OPEN_METEO_SINGLE_RUNS_URL,
        )

    if len(valid_stns) == 0:
        return normalize_unified_forecast_df(all_rows)

    own_sess = session is None
    sess = session or build_http_session(ipv4_only=True, pool_maxsize=2)
    try:
        for start in range(0, len(valid_stns), bsize):
            batch = valid_stns.iloc[start : start + bsize].reset_index(drop=True)
            base_params = {
                "latitude": ",".join(f"{x:.4f}" for x in batch["latitude"].to_numpy()),
                "longitude": ",".join(f"{x:.4f}" for x in batch["longitude"].to_numpy()),
                "hourly": "temperature_2m,wind_speed_10m",
                "wind_speed_unit": "ms",
                "models": ",".join(model_list),
                "run": run_param,
                "forecast_days": str(forecast_days),
                "timezone": "GMT",
            }
            rec = request_with_retry(
                sess,
                "GET",
                OPEN_METEO_SINGLE_RUNS_URL,
                params=base_params,
                timeout=(10.0, 25.0),
                max_attempts=4,
            )
            decode_failed = False
            if rec.error_reason == "ok" and rec.content:
                try:
                    payload = json.loads(
                        rec.content.decode("utf-8", errors="replace"),
                        parse_constant=_reject_non_rfc8259_constant,
                    )
                    parsed_rows = parse_open_meteo_single_runs_json(
                        payload,
                        batch,
                        models=model_list,
                        init_ts=init_ts,
                        leads=lead_list,
                        wall_clock_seen_utc=rec.wall_clock_seen_utc,
                        source_url=rec.url,
                    )
                    all_rows.extend(parsed_rows)
                    continue
                except (ValueError, KeyError, TypeError):
                    decode_failed = True

            # On HTTP 400 with >1 models (e.g., 1 model not yet published), retry each model individually!
            if rec.status_code == 400 and len(model_list) > 1:
                for m in model_list:
                    m_params = dict(base_params)
                    m_params["models"] = m
                    m_rec = request_with_retry(
                        sess,
                        "GET",
                        OPEN_METEO_SINGLE_RUNS_URL,
                        params=m_params,
                        timeout=(10.0, 25.0),
                        max_attempts=3,
                    )
                    m_decode_failed = False
                    if m_rec.error_reason == "ok" and m_rec.content:
                        try:
                            payload = json.loads(
                                m_rec.content.decode("utf-8", errors="replace"),
                                parse_constant=_reject_non_rfc8259_constant,
                            )
                            parsed_rows = parse_open_meteo_single_runs_json(
                                payload,
                                batch,
                                models=[m],
                                init_ts=init_ts,
                                leads=lead_list,
                                wall_clock_seen_utc=m_rec.wall_clock_seen_utc,
                                source_url=m_rec.url,
                            )
                            all_rows.extend(parsed_rows)
                            continue
                        except (ValueError, KeyError, TypeError):
                            m_decode_failed = True
                    fb = _fetch_open_meteo_prev_runs_fallback(sess, batch, model=m, init_ts=init_ts, leads=lead_list)
                    fb_usable = fb is not None and (
                        (not m_decode_failed) or any(r["missing_reason"] == "ok" for r in fb)
                    )
                    if fb_usable and fb is not None:
                        all_rows.extend(fb)
                    else:
                        if m_decode_failed or (m_rec.error_reason == "ok" and not m_rec.content):
                            reason = "decode_error"
                        else:
                            reason = "http_404_not_published" if m_rec.status_code == 400 else m_rec.error_reason
                        _emit_missing_rows(batch, [m], reason, m_rec.wall_clock_seen_utc, m_rec.url)
            else:
                # Try previous-runs fallback per model for 00Z runs before emitting missing rows
                for m in model_list:
                    fb = _fetch_open_meteo_prev_runs_fallback(sess, batch, model=m, init_ts=init_ts, leads=lead_list)
                    fb_usable = fb is not None and (
                        (not decode_failed) or any(r["missing_reason"] == "ok" for r in fb)
                    )
                    if fb_usable and fb is not None:
                        all_rows.extend(fb)
                    else:
                        if decode_failed or (rec.error_reason == "ok" and not rec.content):
                            reason = "decode_error"
                        else:
                            reason = "http_404_not_published" if rec.status_code == 400 else rec.error_reason
                        _emit_missing_rows(batch, [m], reason, rec.wall_clock_seen_utc, rec.url)
    finally:
        if own_sess:
            sess.close()

    return normalize_unified_forecast_df(all_rows)


# ---------------------------------------------------------------------------
# Feed #5: Raw Official NWP Comparators (`AIFS`, `IFS 0.25°`, `GFS + Block-A Aux`, `GEFS`)
# ---------------------------------------------------------------------------


def parse_noaa_idx_ranges(idx_text: str) -> list[dict[str, Any]]:
    """Parse NOAA `.idx` into exact inclusive byte ranges (`start_byte`, `end_byte`)."""
    raw_items: list[tuple[int, str, str, str, str]] = []
    for raw in idx_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 6:
            continue
        try:
            start = int(parts[1])
        except ValueError:
            continue
        if start < 0:
            continue
        raw_items.append((start, parts[3].strip(), parts[4].strip(), parts[5].strip(), line))

    records: list[dict[str, Any]] = []
    n = len(raw_items)
    for i, (start, var, level, fcst, line) in enumerate(raw_items):
        end: int | None = None
        for j in range(i + 1, n):
            if raw_items[j][0] > start:
                end = raw_items[j][0] - 1
                break
        records.append(
            {
                "start_byte": start,
                "end_byte": end,
                "var": var,
                "level": level,
                "fcst": fcst,
                "raw_line": line,
            }
        )
    return records


def match_noaa_idx_entry(
    entries: Sequence[Mapping[str, Any]],
    *,
    var: str,
    level: str,
    lead_hours: int,
) -> dict[str, Any] | None:
    """Strictly match instantaneous `(var, level, '{H} hour fcst')` (NEVER picking `ave fcst` for `TMP`/`RH`)."""
    expected = f"{int(lead_hours)} hour fcst" if int(lead_hours) > 0 else "anl"
    hits = [dict(e) for e in entries if e["var"] == var and e["level"] == level and e["fcst"] == expected]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        return hits[0]
    return None


def _fetch_raw_ecmwf_0p25(
    session: requests.Session,
    *,
    model_name: str,
    stns: pd.DataFrame,
    init_ts: pd.Timestamp,
    leads: Sequence[int],
    max_workers: int,
) -> list[dict[str, Any]]:
    ymd = init_ts.strftime("%Y%m%d")
    cc = init_ts.strftime("%H")
    slats = stns["latitude"].to_numpy(dtype=np.float64)
    slons = stns["longitude"].to_numpy(dtype=np.float64)
    valid_coord = _valid_station_coord_mask(stns)
    sample_lats = np.where(valid_coord, slats, np.nan)
    sample_lons = np.where(valid_coord, slons, np.nan)
    if model_name == "ecmwf_aifs_single":
        subpath = "aifs-single/0p25/oper"
        mshort = "AIFS"
    elif model_name == "ecmwf_ifs_hres":
        subpath = "ifs/0p25/oper"
        mshort = "IFS"
    else:
        raise ValueError(f"Unsupported raw ECMWF comparator: {model_name}")

    rows: list[dict[str, Any]] = []
    if not np.any(valid_coord):
        now = utc_now()
        default_src, default_base = ECMWF_MIRRORS[_ecmwf_start_mirror()]
        for lead_h in leads:
            vts = init_ts + pd.Timedelta(hours=int(lead_h))
            url_inv = f"{default_base}/{ymd}/{cc}z/{subpath}/{ymd}{cc}0000-{int(lead_h)}h-oper-fc.grib2"
            for _, srow in stns.iterrows():
                rows.append(
                    _make_base_row(
                        station_row=srow,
                        model_name=model_name,
                        model_short=mshort,
                        provenance_class="official_raw_nwp",
                        provenance_class_code=1,
                        is_official_agency=True,
                        elevation_adjusted=False,
                        init_ts=init_ts,
                        lead_h=int(lead_h),
                        valid_ts=vts,
                        upstream_lm=pd.NaT,
                        first_seen=now,
                        fetch_done=now,
                        missing_reason="invalid_coordinates",
                        source=default_src,
                        source_url=url_inv,
                    )
                )
        return rows

    want_params = {"2t", "10u", "10v", "2d", "sp"}
    for lead_h in leads:
        vts = init_ts + pd.Timedelta(hours=int(lead_h))
        rel_base = f"{ymd}/{cc}z/{subpath}/{ymd}{cc}0000-{int(lead_h)}h-oper-fc"
        src, _base, idx_rec, entries = _fetch_ecmwf_index_with_failover(session, rel_base)
        m_idx = next((i for i, m in enumerate(ECMWF_MIRRORS) if m[0] == src), 0)

        if idx_rec.error_reason != "ok" or not entries:
            done = utc_now()
            idx_reason = idx_rec.error_reason if idx_rec.error_reason != "ok" else "decode_error"
            for i, (_, srow) in enumerate(stns.iterrows()):
                row_reason = "invalid_coordinates" if not valid_coord[i] else idx_reason
                rows.append(
                    _make_base_row(
                        station_row=srow,
                        model_name=model_name,
                        model_short=mshort,
                        provenance_class="official_raw_nwp",
                        provenance_class_code=1,
                        is_official_agency=True,
                        elevation_adjusted=False,
                        init_ts=init_ts,
                        lead_h=int(lead_h),
                        valid_ts=vts,
                        upstream_lm=pd.NaT,
                        first_seen=done,
                        fetch_done=done,
                        missing_reason=row_reason,
                        source=src,
                        source_url=idx_rec.url,
                    )
                )
            continue

        sel = [e for e in entries if e.get("param") in want_params and e.get("levtype") == "sfc"]
        pairs, lm_ts, seen_ts, reason, grib_url = _fetch_ecmwf_entries_parallel(
            session,
            rel_base=rel_base,
            primary_mirror_idx=m_idx,
            selected_entries=sel,
            slats=sample_lats,
            slons=sample_lons,
            max_workers=max_workers,
        )
        src = _ecmwf_source_for_url(grib_url, fallback=src)
        groups, lm_ts, seen_ts = _ecmwf_forecast_arrivals([e for e, _ in pairs], seen_ts)
        pdict = {str(e["param"]): vals for e, vals in pairs}
        raw_ok = (reason == "ok") and ("2t" in pdict)
        base_reason = "ok" if raw_ok else (reason if reason != "ok" else "decode_error")
        done = utc_now()

        for i, (_, srow) in enumerate(stns.iterrows()):
            if not valid_coord[i]:
                row_reason = "invalid_coordinates"
                row_lm = pd.NaT
            elif raw_ok and not np.isfinite(pdict["2t"][i]):
                row_reason = "decode_error"
                row_lm = pd.NaT
            else:
                row_reason = base_reason
                row_lm = lm_ts if row_reason == "ok" else pd.NaT
            r = _make_base_row(
                station_row=srow,
                model_name=model_name,
                model_short=mshort,
                provenance_class="official_raw_nwp",
                provenance_class_code=1,
                is_official_agency=True,
                elevation_adjusted=False,
                init_ts=init_ts,
                lead_h=int(lead_h),
                valid_ts=vts,
                upstream_lm=row_lm,
                first_seen=seen_ts,
                group_arrivals=groups,
                fetch_done=done,
                missing_reason=row_reason,
                source=src,
                source_url=grib_url,
            )
            if row_reason == "ok":
                r["forecast_t2m_c"] = float(pdict["2t"][i] - 273.15)
                r["fc_dpt_c"] = float(pdict["2d"][i] - 273.15) if "2d" in pdict else np.nan
                r["fc_sp_hpa"] = float(pdict["sp"][i] / 100.0) if "sp" in pdict else np.nan
                if "10u" in pdict and "10v" in pdict:
                    u, v = float(pdict["10u"][i]), float(pdict["10v"][i])
                    w = float(math.hypot(u, v))
                    r["fc_u10_ms"] = u
                    r["fc_v10_ms"] = v
                    r["fc_wind_ms"] = w
                    r["fc_wind_raw_ms"] = w
                r["n_members"] = 1
            rows.append(r)
    return rows


_GESPR_EXPECTED_UNITS: Final[dict[str, frozenset[str]]] = {
    "2t": frozenset({"K"}),
    "10u": frozenset({"m s**-1", "m/s"}),
    "10v": frozenset({"m s**-1", "m/s"}),
}
_GRIB_STEP_UNIT_SECONDS: Final[dict[str, int]] = {
    "0": 60,
    "1": 3600,
    "2": 86400,
    "10": 10800,
    "11": 21600,
    "12": 43200,
    "13": 1,
    "h": 3600,
    "m": 60,
    "s": 1,
}


def _validate_gespr_decoded(
    key: str,
    vals: np.ndarray,
    meta: Mapping[str, Any],
    *,
    valid_mask: np.ndarray | None = None,
    expected_lead_h: int | None = None,
    expected_init_utc: pd.Timestamp | dt.datetime | None = None,
    expected_n_members: int | None = 30,
) -> None:
    """Fail-closed GRIB2 spread guard for GEFS `gespr` (`derivedForecast == 2`)."""
    if not isinstance(meta, Mapping) or not meta:
        raise ValueError(f"GEFS gespr {key} requires non-empty GRIB2 metadata")

    df_code = meta.get("derivedForecast")
    if not isinstance(df_code, Integral) or isinstance(df_code, bool) or int(df_code) != 2:
        raise ValueError(f"GEFS gespr {key} requires integral GRIB2 derivedForecast=2, got {df_code!r}")

    if not matches_grib_field(dict(meta), key):
        raise ValueError(
            f"GEFS gespr field mismatch for {key!r}: "
            f"shortName={meta.get('shortName')!r}, typeOfLevel={meta.get('typeOfLevel')!r}, "
            f"level={meta.get('level')!r}"
        )

    step_type = meta.get("stepType")
    if step_type != "instant":
        raise ValueError(f"GEFS gespr {key} requires instantaneous stepType='instant', got {step_type!r}")

    allowed_units = _GESPR_EXPECTED_UNITS.get(key)
    units = meta.get("units")
    if allowed_units is not None and (not isinstance(units, str) or units.strip() not in allowed_units):
        raise ValueError(
            f"GEFS gespr {key} unexpected GRIB2 units {units!r}; expected one of {sorted(allowed_units)}"
        )

    if expected_lead_h is not None:
        start_s = meta.get("startStep")
        end_s = meta.get("endStep")
        step_range = meta.get("stepRange")
        step_unit_raw = meta.get("stepUnits")
        sec_per_unit = _GRIB_STEP_UNIT_SECONDS.get(str(step_unit_raw))
        if (
            sec_per_unit is None
            or isinstance(start_s, bool)
            or isinstance(end_s, bool)
            or not all(str(v).isascii() and str(v).isdigit() for v in (start_s, end_s))
        ):
            raise ValueError(
                f"GEFS gespr {key} invalid GRIB2 step metadata: startStep={start_s!r}, "
                f"endStep={end_s!r}, stepRange={step_range!r}, stepUnits={step_unit_raw!r}"
            )
        start_sec = int(start_s) * sec_per_unit
        end_sec = int(end_s) * sec_per_unit
        exp_sec = int(expected_lead_h) * 3600
        if start_sec != end_sec or start_sec != exp_sec or str(step_range) != str(int(start_s)):
            raise ValueError(
                f"GEFS gespr {key} forecast lead mismatch: expected {expected_lead_h}h, "
                f"got startStep={start_s!r}, endStep={end_s!r}, stepRange={step_range!r}, stepUnits={step_unit_raw!r}"
            )

    if expected_init_utc is not None:
        init_ts = _to_utc_ts(expected_init_utc)
        exp_date = int(init_ts.strftime("%Y%m%d"))
        exp_time = int(init_ts.strftime("%H%M"))
        d_date = meta.get("dataDate")
        d_time = meta.get("dataTime")
        if (
            not isinstance(d_date, Integral)
            or isinstance(d_date, bool)
            or not isinstance(d_time, Integral)
            or isinstance(d_time, bool)
            or int(d_date) != exp_date
            or int(d_time) != exp_time
        ):
            raise ValueError(
                f"GEFS gespr {key} cycle init mismatch: expected {exp_date}/{exp_time:04d}, "
                f"got dataDate={d_date!r}, dataTime={d_time!r}"
            )

    n_ens = meta.get("numberOfForecastsInEnsemble")
    if (
        not isinstance(n_ens, Integral)
        or isinstance(n_ens, bool)
        or int(n_ens) <= 0
        or (expected_n_members is not None and int(n_ens) != int(expected_n_members))
    ):
        raise ValueError(
            f"GEFS gespr {key} ensemble inventory mismatch: expected {expected_n_members}, got {n_ens!r}"
        )

    arr = np.asarray(vals, dtype=np.float64)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != arr.shape:
            raise ValueError(f"GEFS gespr {key} valid_mask shape mismatch: {mask.shape} != {arr.shape}")
        arr = arr[mask]
    if arr.size == 0:
        raise ValueError(f"GEFS gespr {key} produced empty valid station array")
    if bool(np.any(~np.isfinite(arr))):
        raise ValueError(f"GEFS gespr {key} contains non-finite values (NaN/Inf)")
    if bool(np.any(arr < 0.0)) or bool(np.any(arr > 100.0)):
        raise ValueError(
            f"GEFS gespr {key} spread out of physical bounds [0, 100]: "
            f"min={float(np.min(arr)):.4f}, max={float(np.max(arr)):.4f}"
        )


def _fetch_raw_noaa_idx_model(
    session: requests.Session | None,
    *,
    model_name: str,
    stns: pd.DataFrame,
    init_ts: pd.Timestamp,
    leads: Sequence[int],
    max_workers: int,
    deadline_utc: pd.Timestamp | dt.datetime | None = None,
    out_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    ymd = init_ts.strftime("%Y%m%d")
    cc = init_ts.strftime("%H")
    slats = stns["latitude"].to_numpy(dtype=np.float64)
    slons = stns["longitude"].to_numpy(dtype=np.float64)
    valid_coord = _valid_station_coord_mask(stns)
    sample_lats = np.where(valid_coord, slats, np.nan)
    sample_lons = np.where(valid_coord, slons, np.nan)
    deadline_ts = _to_utc_ts(deadline_utc) if deadline_utc is not None else None
    use_per_worker_sess = session is None
    cancel_event = threading.Event()
    active_resps: list[Any] = []
    active_lock = threading.Lock()
    lead_http_statuses: dict[tuple[str, int], int] = (
        out_meta.setdefault("lead_http_statuses", {}) if out_meta is not None else {}
    )
    lead_deterministic_error: dict[tuple[str, int], bool] = (
        out_meta.setdefault("lead_deterministic_error", {}) if out_meta is not None else {}
    )
    deferred_leads: set[tuple[str, int]] = (
        out_meta.setdefault("deferred_leads", set()) if out_meta is not None else set()
    )

    def _remaining_s() -> float | None:
        if deadline_ts is None:
            return None
        return float((deadline_ts - utc_now()).total_seconds())

    def _deadline_expired() -> bool:
        if cancel_event.is_set():
            return True
        rem = _remaining_s()
        return rem is not None and rem < MIN_DEADLINE_BUDGET_S

    def _capped_timeout(default_to: tuple[float, float]) -> tuple[float, float]:
        rem = _remaining_s()
        return default_to if rem is None else (min(float(default_to[0]), rem), min(float(default_to[1]), rem))

    def _req_kw() -> dict[str, Any]:
        if deadline_ts is None:
            return {}
        kw: dict[str, Any] = {"deadline_utc": deadline_ts, "cancel_event": cancel_event}
        if request_with_retry is _ORIG_REQUEST_WITH_RETRY:
            kw.update(active_resps=active_resps, active_lock=active_lock, _in_cancellable_worker=True)
        return kw

    is_spread_model = False
    if model_name == "noaa_gfs":
        mirrors = NOAA_GFS_MIRRORS
        mshort = "GFS"
        var_specs = [
            ("2t", "TMP", "2 m above ground", True),
            ("2d", "DPT", "2 m above ground", False),
            ("rh", "RH", "2 m above ground", False),
            ("tcc", "TCDC", "entire atmosphere", False),
            ("10u", "UGRD", "10 m above ground", False),
            ("10v", "VGRD", "10 m above ground", False),
            ("sp", "PRES", "surface", False),
        ]
    elif model_name == "noaa_gefs_avg":
        mirrors = NOAA_GEFS_MIRRORS
        mshort = "G_ENS"
        var_specs = [
            ("2t", "TMP", "2 m above ground", True),
            ("rh", "RH", "2 m above ground", False),
            ("tcc", "TCDC", "entire atmosphere", False),
            ("10u", "UGRD", "10 m above ground", False),
            ("10v", "VGRD", "10 m above ground", False),
            ("sp", "PRES", "surface", False),
        ]
    elif model_name == "noaa_gefs_spr":
        mirrors = NOAA_GEFS_MIRRORS
        mshort = "G_ENS_SPR"
        is_spread_model = True
        var_specs = [
            ("2t", "TMP", "2 m above ground", True),
            ("10u", "UGRD", "10 m above ground", False),
            ("10v", "VGRD", "10 m above ground", False),
        ]
    else:
        raise ValueError(f"Unsupported raw NOAA comparator: {model_name}")

    def _rel_grib_for_lead(lead_h: int) -> str:
        hhh = f"{int(lead_h):03d}"
        if model_name == "noaa_gfs":
            return f"gfs.{ymd}/{cc}/atmos/gfs.t{cc}z.pgrb2.0p25.f{hhh}"
        if model_name == "noaa_gefs_spr":
            return f"gefs.{ymd}/{cc}/atmos/pgrb2ap5/gespr.t{cc}z.pgrb2a.0p50.f{hhh}"
        return f"gefs.{ymd}/{cc}/atmos/pgrb2ap5/geavg.t{cc}z.pgrb2a.0p50.f{hhh}"

    def _mk_row(srow: pd.Series, lead_h: int, vts: pd.Timestamp, lm: Any, seen: pd.Timestamp, done: pd.Timestamp, rsn: str, src: str, url: str) -> dict[str, Any]:
        return _make_base_row(
            station_row=srow, model_name=model_name, model_short=mshort, provenance_class="official_raw_nwp",
            provenance_class_code=1, is_official_agency=True, elevation_adjusted=False, is_spread=is_spread_model,
            init_ts=init_ts, lead_h=int(lead_h), valid_ts=vts, upstream_lm=lm, first_seen=seen, fetch_done=done,
            missing_reason=rsn, source=src, source_url=url,
        )

    rows: list[dict[str, Any]] = []
    if not np.any(valid_coord):
        now = utc_now()
        dsrc, dbase = mirrors[0]
        for lead_h in leads:
            vts, rg = init_ts + pd.Timedelta(hours=int(lead_h)), _rel_grib_for_lead(int(lead_h))
            for _, srow in stns.iterrows():
                rows.append(_mk_row(srow, lead_h, vts, pd.NaT, now, now, "invalid_coordinates", dsrc, f"{dbase}/{rg}"))
        return rows

    req_max_attempts = 1 if (is_spread_model and deadline_ts is not None) else 3
    for lead_h in leads:
        vts = init_ts + pd.Timedelta(hours=int(lead_h))
        rel_grib = _rel_grib_for_lead(int(lead_h))
        rel_idx = f"{rel_grib}.idx"
        used_src, used_base = mirrors[0]
        if _deadline_expired():
            deferred_leads.add((model_name, int(lead_h)))
            done = utc_now()
            for i, (_, srow) in enumerate(stns.iterrows()):
                rows.append(_mk_row(srow, lead_h, vts, pd.NaT, done, done, "invalid_coordinates" if not valid_coord[i] else "timeout", used_src, f"{used_base}/{rel_idx}"))
            continue

        _mk_to_rec = lambda u, d, att=True: HttpResponseRecord(None, b"", {}, u, utc_now(), "timeout", d, attempted_http=att)

        idx_http_evt = threading.Event()

        def _fetch_idx_task(_lh: int) -> tuple[HttpResponseRecord, list[dict[str, Any]], str, str, list[int | None], list[str], bool, bool, int]:
            idx_rec_l: HttpResponseRecord | None = None
            entries_l: list[dict[str, Any]] = []
            u_src, u_base = mirrors[0]
            statuses_l, reasons_l, skipped_dl, had_dec_err, http_calls_l = [], [], False, False, 0
            local_sess = build_http_session(ipv4_only=False, pool_maxsize=1) if use_per_worker_sess else session
            assert local_sess is not None
            try:
                for src, base in mirrors:
                    if _deadline_expired():
                        skipped_dl = True
                        if idx_rec_l is None:
                            idx_rec_l = _mk_to_rec(f"{base}/{rel_idx}", "deadline_exceeded", False)
                        break
                    rkw = _req_kw()
                    if request_with_retry is _ORIG_REQUEST_WITH_RETRY:
                        rkw["http_entered_event"] = idx_http_evt
                    else:
                        idx_http_evt.set()
                    rec = request_with_retry(local_sess, "GET", f"{base}/{rel_idx}", timeout=_capped_timeout((10.0, 30.0)), max_attempts=req_max_attempts, **rkw)
                    if not getattr(rec, "attempted_http", True):
                        skipped_dl, idx_rec_l, u_src, u_base = True, rec, src, base
                        break
                    http_calls_l += 1
                    if deadline_ts is not None and (utc_now() > deadline_ts or cancel_event.is_set() or (pd.notna(rec.wall_clock_seen_utc) and rec.wall_clock_seen_utc > deadline_ts)):
                        skipped_dl, idx_rec_l, u_src, u_base = True, _mk_to_rec(f"{base}/{rel_idx}", "deadline_exceeded_post_idx", True), src, base
                        break
                    idx_rec_l, u_src, u_base = rec, src, base
                    statuses_l.append(getattr(rec, "status_code", None))
                    if rec.error_reason == "ok":
                        parsed_idx = parse_noaa_idx_ranges(rec.content.decode("utf-8", errors="replace")) if (rec.content and rec.content.strip()) else []
                        if parsed_idx:
                            entries_l = parsed_idx
                            reasons_l.append("ok")
                            break
                        had_dec_err = True
                        reasons_l.append("decode_error")
                        idx_rec_l = HttpResponseRecord(rec.status_code, rec.content, rec.headers, rec.url, rec.wall_clock_seen_utc, "decode_error", "Empty or unparseable NOAA .idx manifest")
                    else:
                        reasons_l.append(rec.error_reason)
                assert idx_rec_l is not None
                return idx_rec_l, entries_l, u_src, u_base, statuses_l, reasons_l, skipped_dl, had_dec_err, http_calls_l
            finally:
                if use_per_worker_sess:
                    local_sess.close()

        idx_rec, entries, used_src, used_base, idx_statuses, idx_reasons, idx_skipped_on_deadline, idx_had_decode_error, idx_http_calls = _run_cancellable_pool(
            _fetch_idx_task, [int(lead_h)], workers=1, deadline_ts=deadline_ts, cancel_event=cancel_event,
            on_timeout=lambda _lh, un: (_mk_to_rec(f"{mirrors[0][1]}/{rel_idx}", "deadline_exceeded", not un), [], mirrors[0][0], mirrors[0][1], [], [], True, False, 0 if un else 1),
            active_resps=active_resps, active_lock=active_lock, attempted_events=[idx_http_evt],
        )[0]

        if idx_rec.error_reason != "ok" or not entries:
            done, mkey = utc_now(), (model_name, int(lead_h))
            if idx_skipped_on_deadline and idx_http_calls == 0:
                deferred_leads.add(mkey)
                idx_reason = "timeout"
            elif idx_skipped_on_deadline:
                idx_reason = "timeout"
                lead_deterministic_error[mkey] = False
            else:
                tr_reason = _has_transient_mirror_failure(idx_reasons, idx_statuses)
                if tr_reason is not None:
                    idx_reason, lead_deterministic_error[mkey] = tr_reason, False
                else:
                    idx_reason = "decode_error" if idx_had_decode_error else (idx_rec.error_reason if idx_rec.error_reason != "ok" else "decode_error")
                    sel_st = _select_final_http_status(idx_statuses, had_decode_error=idx_had_decode_error)
                    if sel_st is not None:
                        lead_http_statuses[mkey] = sel_st
                    lead_deterministic_error[mkey] = True
            for i, (_, srow) in enumerate(stns.iterrows()):
                rows.append(_mk_row(srow, lead_h, vts, pd.NaT, done, done, "invalid_coordinates" if not valid_coord[i] else idx_reason, used_src, idx_rec.url))
            continue

        matched_specs = [(k, req, hit) for k, var, lvl, req in var_specs if (hit := match_noaa_idx_entry(entries, var=var, level=lvl, lead_hours=int(lead_h))) is not None]
        mirror_order = [(used_src, used_base)] + [(s, b) for s, b in mirrors if s != used_src]

        def _fetch_var(item: tuple[str, bool, dict[str, Any]]) -> tuple[str, bool, np.ndarray | None, pd.Timestamp, pd.Timestamp, str, str, str, int | None, bool, pd.Timestamp]:
            key, req, entry = item
            start_b = int(entry["start_byte"])
            end_b = int(entry["end_byte"]) if entry["end_byte"] is not None else None
            expected_len = (end_b - start_b + 1) if end_b is not None else None
            rng = f"bytes={start_b}-{end_b}" if end_b is not None else f"bytes={start_b}-"
            last_rec: HttpResponseRecord | None = None
            last_reason, last_src, last_url = "network_error", used_src, f"{used_base}/{rel_grib}"
            had_dec, skip_dl, m_statuses, m_reasons = False, False, [], []
            local_sess = build_http_session(ipv4_only=False, pool_maxsize=1) if use_per_worker_sess else session
            assert local_sess is not None
            try:
                for m_src, m_base in mirror_order:
                    if _deadline_expired():
                        skip_dl, last_reason = True, "timeout"
                        break
                    m_url = f"{m_base}/{rel_grib}"
                    rec = request_with_retry(local_sess, "GET", m_url, headers={"Range": rng}, timeout=_capped_timeout((10.0, 35.0)), max_attempts=req_max_attempts, **_req_kw())
                    if not getattr(rec, "attempted_http", True) or (deadline_ts is not None and (utc_now() > deadline_ts or cancel_event.is_set() or (pd.notna(rec.wall_clock_seen_utc) and rec.wall_clock_seen_utc > deadline_ts))):
                        skip_dl, last_reason, last_src, last_url = True, "timeout", m_src, m_url
                        break
                    last_rec, last_src, last_url = rec, m_src, m_url
                    m_statuses.append(getattr(rec, "status_code", None))
                    if rec.error_reason != "ok":
                        last_reason = rec.error_reason
                        m_reasons.append(rec.error_reason)
                        continue
                    if (start_b > 0 and rec.status_code != 206) or rec.status_code not in (200, 206) or not rec.content or len(rec.content) < 20 or (expected_len is not None and len(rec.content) != expected_len) or rec.content[:4] != b"GRIB":
                        had_dec, last_reason = True, "decode_error"
                        m_reasons.append("decode_error")
                        continue
                    if deadline_ts is not None and (utc_now() > deadline_ts or cancel_event.is_set()):
                        skip_dl, last_reason = True, "timeout"
                        break
                    try:
                        if is_spread_model:
                            vals, meta = decode_regular_ll_grib2_message(rec.content, sample_lats, sample_lons, expected_derived_forecast=2)
                            _validate_gespr_decoded(key, vals, meta, valid_mask=valid_coord, expected_lead_h=int(lead_h), expected_init_utc=init_ts, expected_n_members=30)
                        else:
                            vals, meta = decode_regular_ll_grib2_message(rec.content, sample_lats, sample_lons)
                            if key == "tcc":
                                vals = normalize_cloud_pct(vals, input_unit=meta.get("units", "%"))
                        comp_ts = utc_now()
                        if deadline_ts is not None and (comp_ts > deadline_ts or cancel_event.is_set()):
                            skip_dl, last_reason = True, "timeout"
                            break
                        return key, req, vals, parse_http_last_modified(rec.headers.get("Last-Modified")), rec.wall_clock_seen_utc, "ok", m_src, m_url, getattr(rec, "status_code", None), False, comp_ts
                    except Exception:
                        if deadline_ts is not None and (utc_now() > deadline_ts or cancel_event.is_set()):
                            skip_dl, last_reason = True, "timeout"
                            break
                        had_dec, last_reason = True, "decode_error"
                        m_reasons.append("decode_error")
                        continue
                now_f = utc_now()
                seen_f = last_rec.wall_clock_seen_utc if last_rec is not None else now_f
                if skip_dl:
                    return key, req, None, pd.NaT, now_f, "timeout", last_src, last_url, None, False, now_f
                tr_r = _has_transient_mirror_failure(m_reasons, m_statuses)
                if tr_r is not None:
                    return key, req, None, pd.NaT, seen_f, tr_r, last_src, last_url, None, False, now_f
                return key, req, None, pd.NaT, seen_f, ("decode_error" if had_dec else last_reason), last_src, last_url, _select_final_http_status(m_statuses, had_decode_error=had_dec), True, now_f
            finally:
                if use_per_worker_sess:
                    local_sess.close()

        workers = max(1, min(int(max_workers), MAX_HTTP_THREADS, max(1, len(matched_specs))))
        var_results = _run_cancellable_pool(
            _fetch_var, matched_specs, workers=workers, deadline_ts=deadline_ts, cancel_event=cancel_event,
            on_timeout=lambda it, _c: (it[0], it[1], None, pd.NaT, utc_now(), "timeout", used_src, f"{used_base}/{rel_grib}", None, False, utc_now()),
            active_resps=active_resps, active_lock=active_lock,
        )

        decoded: dict[str, np.ndarray] = {}
        times: dict[str, PayloadArrival] = {}
        req_reason = "ok"
        grib_src = used_src
        grib_url = f"{used_base}/{rel_grib}"
        for key, req, vals, lm, seen, reason, m_src, m_url, var_status, var_det, comp_ts in var_results:
            post_dl = deadline_ts is not None and (
                (pd.notna(seen) and seen > deadline_ts)
                or (pd.notna(comp_ts) and comp_ts > deadline_ts)
            )
            if reason == "ok" and vals is not None and not post_dl:
                decoded[key] = vals
                times[key] = lm, seen
                if key == "2t":
                    grib_src, grib_url = m_src, m_url
            elif req:
                req_reason = "timeout" if post_dl else reason
                grib_src, grib_url = m_src, m_url
                mkey = (model_name, int(lead_h))
                if post_dl:
                    lead_deterministic_error[mkey] = False
                else:
                    if var_status is not None:
                        lead_http_statuses[mkey] = int(var_status)
                    lead_deterministic_error[mkey] = bool(var_det)

        if "2t" not in decoded and req_reason == "ok":
            req_reason = "decode_error"

        done = utc_now()
        groups = payload_group_arrivals(times)
        lm_out, seen_out = times.get("2t", (pd.NaT, max((t[1] for t in times.values()), default=done)))

        tcc_pct = decoded.get("tcc")

        for i, (_, srow) in enumerate(stns.iterrows()):
            if not valid_coord[i]:
                row_reason = "invalid_coordinates"
                row_lm = pd.NaT
            elif req_reason == "ok" and ("2t" not in decoded or not np.isfinite(decoded["2t"][i])):
                row_reason = "decode_error"
                row_lm = pd.NaT
            else:
                row_reason = req_reason
                row_lm = lm_out if row_reason == "ok" else pd.NaT
            r = _make_base_row(
                station_row=srow,
                model_name=model_name,
                model_short=mshort,
                provenance_class="official_raw_nwp",
                provenance_class_code=1,
                is_official_agency=True,
                elevation_adjusted=False,
                is_spread=is_spread_model,
                init_ts=init_ts,
                lead_h=int(lead_h),
                valid_ts=vts,
                upstream_lm=row_lm,
                first_seen=seen_out,
                group_arrivals=groups,
                fetch_done=done,
                missing_reason=row_reason,
                source=grib_src,
                source_url=grib_url,
            )
            if row_reason == "ok":
                if is_spread_model:
                    # GEFS gespr standard deviation: ΔK == Δ°C (ZERO -273.15 subtraction!).
                    # Keep ALL physical point-forecast state columns strictly NaN/NA.
                    r["forecast_t2m_c"] = np.nan
                    r["fc_t2m_spread_c"] = float(decoded["2t"][i])
                    r["fc_tmax_c"] = np.nan
                    r["fc_tmin_c"] = np.nan
                    r["fc_extrema_window_hours"] = pd.NA
                    r["fc_wind_ms"] = np.nan
                    r["fc_wind_raw_ms"] = np.nan
                    r["fc_u10_ms"] = np.nan
                    r["fc_v10_ms"] = np.nan
                    r["fc_wind_dir_deg"] = np.nan
                    if (
                        "10u" in decoded
                        and "10v" in decoded
                        and np.isfinite(decoded["10u"][i])
                        and np.isfinite(decoded["10v"][i])
                    ):
                        r["fc_wind_err_est_ms"] = float(
                            math.hypot(float(decoded["10u"][i]), float(decoded["10v"][i]))
                        )
                    else:
                        r["fc_wind_err_est_ms"] = np.nan
                    r["fc_dpt_c"] = np.nan
                    r["fc_rh_pct"] = np.nan
                    r["fc_cloud_pct"] = np.nan
                    r["fc_sp_hpa"] = np.nan
                    r["n_members"] = 30
                else:
                    r["forecast_t2m_c"] = float(decoded["2t"][i] - 273.15)
                    r["fc_dpt_c"] = float(decoded["2d"][i] - 273.15) if "2d" in decoded else np.nan
                    r["fc_rh_pct"] = float(decoded["rh"][i]) if "rh" in decoded else np.nan
                    r["fc_cloud_pct"] = float(tcc_pct[i]) if tcc_pct is not None else np.nan
                    r["fc_sp_hpa"] = float(decoded["sp"][i] / 100.0) if "sp" in decoded else np.nan
                    if "10u" in decoded and "10v" in decoded:
                        u, v = float(decoded["10u"][i]), float(decoded["10v"][i])
                        w = float(math.hypot(u, v))
                        r["fc_u10_ms"] = u
                        r["fc_v10_ms"] = v
                        r["fc_wind_ms"] = w
                        r["fc_wind_raw_ms"] = w
                    r["n_members"] = 30 if model_name == "noaa_gefs_avg" else 1
            rows.append(r)

    return rows


def fetch_raw_nwp_comparators(
    stations_df: pd.DataFrame,
    init_utc: str | pd.Timestamp | dt.datetime,
    leads: Sequence[int],
    *,
    models: Sequence[str] = ("ecmwf_aifs_single", "ecmwf_ifs_hres", "noaa_gfs", "noaa_gefs_avg"),
    max_workers: int = 4,
    session: requests.Session | None = None,
    deadline_utc: pd.Timestamp | dt.datetime | None = None,
) -> pd.DataFrame:
    """Fetch raw `0.25°`/`0.50°` official NWP comparators including GFS Block-A surface aux (`RH, TCDC, U10/V10`) and GEFS `gespr` spread."""
    stns = normalize_stations_df(stations_df)
    lead_list = [int(h) for h in leads]
    model_list = [str(m) for m in models]
    if len(stns) == 0 or not lead_list or not model_list:
        return empty_unified_forecast_df()

    init_ts = _to_utc_ts(init_utc)
    own_sess = session is None
    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS))
    need_shared_sess = any(
        (m in ("ecmwf_aifs_single", "ecmwf_ifs_hres")) or (deadline_utc is None)
        for m in model_list
    )
    sess = session if not own_sess else (build_http_session(ipv4_only=False, pool_maxsize=workers) if need_shared_sess else None)
    all_rows: list[dict[str, Any]] = []
    noaa_meta: dict[str, Any] = {"lead_http_statuses": {}, "lead_deterministic_error": {}, "deferred_leads": set()}

    try:
        for m in model_list:
            if m in ("ecmwf_aifs_single", "ecmwf_ifs_hres"):
                assert sess is not None
                all_rows.extend(
                    _fetch_raw_ecmwf_0p25(
                        sess,
                        model_name=m,
                        stns=stns,
                        init_ts=init_ts,
                        leads=lead_list,
                        max_workers=workers,
                    )
                )
            elif m in ("noaa_gfs", "noaa_gefs_avg", "noaa_gefs_spr"):
                noaa_kw: dict[str, Any] = {"out_meta": noaa_meta}
                if deadline_utc is not None:
                    noaa_kw["deadline_utc"] = deadline_utc
                # When owning the session under a deadline, pass session=None so workers create/close private sessions cleanly.
                noaa_sess = None if (own_sess and deadline_utc is not None) else sess
                all_rows.extend(
                    _fetch_raw_noaa_idx_model(
                        noaa_sess,
                        model_name=m,
                        stns=stns,
                        init_ts=init_ts,
                        leads=lead_list,
                        max_workers=workers,
                        **noaa_kw,
                    )
                )
            else:
                raise ValueError(f"Unsupported raw NWP comparator model: {m!r}")
    finally:
        if own_sess and sess is not None:
            sess.close()

    out_df = normalize_unified_forecast_df(all_rows)
    out_df.attrs["lead_http_statuses"] = dict(noaa_meta["lead_http_statuses"])
    out_df.attrs["lead_deterministic_error"] = dict(noaa_meta["lead_deterministic_error"])
    out_df.attrs["deferred_leads"] = sorted(noaa_meta["deferred_leads"])
    return out_df


__all__ = [
    "DWD_MOSMIX_CYCLES_UTC",
    "DWD_MOSMIX_SINGLE_BASE",
    "DWD_NS",
    "ECMWF_MIRRORS",
    "MISSING_REASONS",
    "NAEFS_DEFAULT_STATS",
    "NAEFS_NOMADS_BASE",
    "OPEN_METEO_DEFAULT_MODELS",
    "OPEN_METEO_PREV_RUNS_URL",
    "OPEN_METEO_SINGLE_RUNS_URL",
    "UNIFIED_FORECAST_COLUMNS",
    "audit_dwd_mosmix_station_coverage",
    "decode_naefs_grib2_bytes",
    "empty_unified_forecast_df",
    "fetch_dwd_mosmix",
    "fetch_dwd_mosmix_station_index",
    "fetch_ecmwf_aifs_ens",
    "fetch_ecmwf_ifs_0p1",
    "fetch_naefs_bc",
    "fetch_open_meteo_dem_ref",
    "fetch_raw_nwp_comparators",
    "match_noaa_idx_entry",
    "match_stations_to_mosmix",
    "normalize_stations_df",
    "normalize_unified_forecast_df",
    "parse_ecmwf_ndjson_index",
    "parse_mosmix_kmz_bytes",
    "parse_noaa_idx_ranges",
    "parse_open_meteo_single_runs_json",
    "resolve_causal_mosmix_cycle",
]
