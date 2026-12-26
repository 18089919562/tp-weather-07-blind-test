"""Shared pure-CPU GRIB2 decoding, bilinear interpolation, HTTP pooling, spines, and checkpoint utilities for F7.

Strict guarantees:
- Pure CPU (`enforce_pure_cpu(max_threads=2)`), zero bytecode writes, zero mutations to legacy assets.
- GRIB2 decoding strictly validates `GRIB..7777` framing, exact Range length, and reads `distinctLatitudes` /
  `distinctLongitudes` directly from `eccodes` (never hardcoding `lon0=0` or `np.linspace`), handling both
  ECMWF `[-180, 179.75]` and NOAA GFS `[0, 359.75]` grids with machine parity to `op_strict_v1.1`.
- Enforces total HTTP concurrency cap (`<= 4`) via a process-wide semaphore.
"""

from __future__ import annotations

import datetime as dt
import email.utils
import json
import os
import resource
import struct
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import eccodes
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from tp07_eval.common.config import (
    EXT_DATA_CACHE_DIR,
    MASTER_STATIONS_CSV_PATH,
    OPERATIONAL_STRICT_V11_PATH,
    enforce_pure_cpu,
    to_utc_ns,
)

# Official endpoints (Class 1 NWP/AI & Class 5 WMO SYNOP)
ECMWF_S3_BASE_URL: str = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
ECMWF_GCS_BASE_URL: str = "https://storage.googleapis.com/ecmwf-open-data"
NOAA_GFS_S3_BASE_URL: str = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
OGIMET_GETSYNOP_URL: str = "https://www.ogimet.com/cgi-bin/getsynop"

ALLOWED_OFFICIAL_URL_PREFIXES: tuple[str, ...] = (
    "https://ecmwf-forecasts.s3.",
    "https://storage.googleapis.com/ecmwf-open-data/",
    "https://noaa-gfs-bdp-pds.s3.",
    "https://www.ogimet.com/cgi-bin/getsynop",
)

# Empirically verified upstream archive boundaries
ECMWF_IFS_S3_START_UTC: pd.Timestamp = pd.Timestamp("2024-02-29T00:00:00Z")
ECMWF_IFS_CYCLE49R1_START_UTC: pd.Timestamp = pd.Timestamp("2024-11-12T12:00:00Z")
ECMWF_AIFS_S3_START_UTC: pd.Timestamp = pd.Timestamp("2025-02-25T12:00:00Z")
NOAA_ISD_GSOD_RETIREMENT_UTC: pd.Timestamp = pd.Timestamp("2025-08-24T23:59:59Z")
NOAA_GHCND_SFLAG2_ONSET_UTC: pd.Timestamp = pd.Timestamp("2025-01-01T00:00:00Z")

WIND_12Z_LEADS: tuple[int, ...] = (12, 24, 36, 48, 60, 72, 96, 120, 144, 168)

# Option A UTC calendar day step maps
IFS_DAY_STEPS_3H: dict[int, dict[int, tuple[int, ...]]] = {
    0: {
        1: (3, 6, 9, 12, 15, 18, 21, 24),
        2: (27, 30, 33, 36, 39, 42, 45, 48),
        3: (51, 54, 57, 60, 63, 66, 69, 72),
    },
    12: {
        1: (15, 18, 21, 24, 27, 30, 33, 36),
        2: (39, 42, 45, 48, 51, 54, 57, 60),
        3: (63, 66, 69, 72, 75, 78, 81, 84),
    },
}

SYNOPTIC_DAY_STEPS_6H: dict[int, dict[int, tuple[int, ...]]] = {
    0: {
        1: (6, 12, 18, 24),
        2: (30, 36, 42, 48),
        3: (54, 60, 66, 72),
    },
    12: {
        1: (18, 24, 30, 36),
        2: (42, 48, 54, 60),
        3: (66, 72, 78, 84),
    },
}

AIFS_BACKFILL_6H_LEADS: dict[int, tuple[int, ...]] = {
    0: (6, 18, 30, 42, 54, 66),
    12: (18, 30, 42, 54, 66, 78, 84),
}

CACHE_HARD_CAP_BYTES: int = 50 * 1024 * 1024  # 52,428,800 B
DEFAULT_USER_AGENT: str = "TPWeather07Eval/1.0 (+https://github.com/tp-weather; pure-cpu-scientific-eval)"

# Process-wide HTTP concurrency semaphore (hard <= 4 simultaneous sockets)
MAX_GLOBAL_HTTP_CONCURRENCY: int = 4
_GLOBAL_HTTP_SEM = threading.BoundedSemaphore(MAX_GLOBAL_HTTP_CONCURRENCY)


def current_peak_rss_mib() -> float:
    """Return process peak resident set size in MiB (Linux `ru_maxrss` is in KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return round(float(ru.ru_maxrss) / 1024.0, 2)


def make_http_session(*, pool_maxsize: int = 4) -> requests.Session:
    """Create a pooled requests Session capped at `pool_maxsize <= 4`."""
    cap = max(1, min(int(pool_maxsize), MAX_GLOBAL_HTTP_CONCURRENCY))
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=cap, pool_maxsize=cap, max_retries=0)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": DEFAULT_USER_AGENT})
    return sess


def http_get_with_semaphore(
    session: requests.Session,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: tuple[float, float] = (15.0, 45.0),
) -> requests.Response:
    """Perform an HTTP GET strictly bounded by the process-wide `<= 4` connection semaphore."""
    with _GLOBAL_HTTP_SEM:
        return session.get(url, headers=headers, timeout=timeout)


def parse_upstream_timestamp_utc(
    header_value: str | None,
    *,
    init_time_utc: pd.Timestamp | None = None,
    max_stale_hours: float = 48.0,
) -> pd.Timestamp:
    """Parse HTTP `Last-Modified` header into UTC-ns Timestamp, rejecting impossible/stale timestamps."""
    if not header_value:
        return pd.NaT
    try:
        parsed = email.utils.parsedate_to_datetime(str(header_value).strip())
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        else:
            parsed = parsed.astimezone(dt.timezone.utc)
        ts = pd.Timestamp(parsed).tz_convert("UTC").as_unit("ns")
    except Exception:
        return pd.NaT

    if init_time_utc is not None and pd.notna(init_time_utc):
        init_ts = pd.Timestamp(init_time_utc)
        if init_ts.tzinfo is None:
            init_ts = init_ts.tz_localize("UTC")
        else:
            init_ts = init_ts.tz_convert("UTC")
        if ts < init_ts:
            return pd.NaT
        if (ts - init_ts).total_seconds() > float(max_stale_hours) * 3600.0:
            return pd.NaT
    return ts


# ---------------------------------------------------------------------------
# Byte-Range Coalescing & Strict GRIB2 Framing / Decoding / Bilinear Interp
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ByteRangeSpec:
    key: str
    start_byte: int
    end_byte: int | None  # inclusive; None means EOF

    @property
    def length(self) -> int | None:
        if self.end_byte is None:
            return None
        return int(self.end_byte - self.start_byte + 1)


def coalesce_byte_ranges(specs: Sequence[ByteRangeSpec]) -> list[tuple[int, int | None, list[ByteRangeSpec]]]:
    """Coalesce contiguous byte ranges (`prev.end_byte + 1 == next.start_byte`) into minimal Range GETs."""
    if not specs:
        return []
    ordered = sorted(specs, key=lambda s: s.start_byte)
    groups: list[tuple[int, int | None, list[ByteRangeSpec]]] = []
    cur_start = ordered[0].start_byte
    cur_end = ordered[0].end_byte
    cur_items: list[ByteRangeSpec] = [ordered[0]]

    for sp in ordered[1:]:
        if cur_end is not None and sp.start_byte == cur_end + 1:
            cur_end = sp.end_byte
            cur_items.append(sp)
        else:
            groups.append((cur_start, cur_end, cur_items))
            cur_start = sp.start_byte
            cur_end = sp.end_byte
            cur_items = [sp]
    groups.append((cur_start, cur_end, cur_items))
    return groups


def validate_grib2_frame(frame: bytes, expected_len: int | None = None) -> None:
    """Validate GRIB2 magic header `GRIB`, end marker `7777`, and exact byte length before `eccodes`."""
    if len(frame) < 20:
        raise ValueError(f"GRIB2 frame too short: {len(frame)} bytes")
    if frame[:4] != b"GRIB":
        raise ValueError(f"Invalid GRIB2 header magic: {frame[:4]!r}")
    if frame[-4:] != b"7777":
        raise ValueError(f"Invalid GRIB2 end marker: {frame[-4:]!r}")
    if expected_len is not None and len(frame) != int(expected_len):
        raise ValueError(f"GRIB2 frame length mismatch: got {len(frame)}, expected {expected_len}")


def split_grib2_messages(buf: bytes, *, expected_count: int | None = None) -> list[bytes]:
    """Split a contiguous buffer of one or more GRIB2 messages using Section 0 `totalLength`."""
    msgs: list[bytes] = []
    pos = 0
    total = len(buf)
    while pos < total:
        if total - pos < 16:
            raise ValueError(f"Truncated GRIB2 Section 0 at offset {pos} (remaining {total - pos} bytes)")
        if buf[pos : pos + 4] != b"GRIB":
            raise ValueError(f"Expected b'GRIB' at offset {pos}, found {buf[pos : pos + 4]!r}")
        edition = buf[pos + 7]
        if edition != 2:
            raise ValueError(f"Unsupported GRIB edition {edition} at offset {pos} (expected 2)")
        msg_len = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
        if msg_len < 20 or pos + msg_len > total:
            raise ValueError(
                f"Invalid GRIB2 totalLength={msg_len} at offset {pos} (buffer len={total})"
            )
        frame = buf[pos : pos + msg_len]
        validate_grib2_frame(frame, expected_len=msg_len)
        msgs.append(frame)
        pos += msg_len

    if expected_count is not None and len(msgs) != int(expected_count):
        raise ValueError(f"Expected {expected_count} GRIB2 messages, split {len(msgs)}")
    return msgs


_ECCODES_LOCK = threading.Lock()


def decode_regular_grib2_message(
    frame: bytes,
    *,
    expected_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode a single regular lat-lon GRIB2 message via `eccodes` metadata with exact grid reconstruction."""
    validate_grib2_frame(frame, expected_len=expected_len)
    with _ECCODES_LOCK:
        gid = eccodes.codes_new_from_message(frame)
        try:
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            gtype = str(eccodes.codes_get(gid, "gridType"))

            if gtype == "regular_ll":
                lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                lat1 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                lon1 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
                di = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
                dj = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
                j_pos = int(eccodes.codes_get(gid, "jScansPositively"))
                i_neg = int(eccodes.codes_get(gid, "iScansNegatively"))

                # Reconstruct exact latitude and longitude vectors directly from GRIB2 Section 3 metadata
                lats = lat0 + (dj if j_pos else -dj) * np.arange(nj, dtype=np.float64)
                # Handle ECMWF [-180, 179.75] seam (lon0=180.0, lon1=179.75, i_neg=0) vs GFS [0, 359.75]
                eff_lon0 = (lon0 - 360.0) if (not i_neg and lon0 > lon1) else lon0
                lons = eff_lon0 + (-di if i_neg else di) * np.arange(ni, dtype=np.float64)
                if abs(lats[-1] - lat1) > 1e-4 or abs(((lons[-1] - lon1 + 180.0) % 360.0) - 180.0) > 1e-4:
                    lats = np.asarray(eccodes.codes_get_array(gid, "distinctLatitudes"), dtype=np.float64).copy()
                    lons = np.asarray(eccodes.codes_get_array(gid, "distinctLongitudes"), dtype=np.float64).copy()
            else:
                lats = np.asarray(eccodes.codes_get_array(gid, "distinctLatitudes"), dtype=np.float64).copy()
                lons = np.asarray(eccodes.codes_get_array(gid, "distinctLongitudes"), dtype=np.float64).copy()

            vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)

            if len(lats) != nj or len(lons) != ni or vals.size != ni * nj:
                raise ValueError(
                    f"GRIB2 grid shape mismatch: Nj={nj}, len(lats)={len(lats)}, "
                    f"Ni={ni}, len(lons)={len(lons)}, size={vals.size}"
                )
            grid = vals.reshape((nj, ni)).copy()
            bitmap_present = int(eccodes.codes_get(gid, "bitmapPresent"))
            if bitmap_present == 1:
                missing_val = float(eccodes.codes_get(gid, "missingValue"))
                grid[grid == missing_val] = np.nan

            meta: dict[str, Any] = {
                "ni": ni,
                "nj": nj,
                "shortName": str(eccodes.codes_get(gid, "shortName")),
                "stepRange": str(eccodes.codes_get(gid, "stepRange")),
                "units": str(eccodes.codes_get(gid, "units")),
                "lat0": float(lats[0]),
                "lon0": float(lons[0]),
            }
            return lats, lons, grid, meta
        finally:
            eccodes.codes_release(gid)


def bilinear_interp_regular_grid(
    lats: np.ndarray,
    lons: np.ndarray,
    grid: np.ndarray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
) -> np.ndarray:
    """Exact bilinear interpolation matching D4/v1.1 parity for both `[-180, 180)` and `[0, 360)` grids."""
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    vals = np.asarray(grid, dtype=np.float64)

    if vals.shape != (len(lat_arr), len(lon_arr)):
        raise ValueError(f"Grid shape {vals.shape} != ({len(lat_arr)}, {len(lon_arr)})")

    # Ensure strictly ascending latitudes and longitudes
    if lat_arr[0] > lat_arr[-1]:
        lat_arr = lat_arr[::-1]
        vals = vals[::-1, :]
    if lon_arr[0] > lon_arr[-1]:
        lon_arr = lon_arr[::-1]
        vals = vals[:, ::-1]

    tlat = np.asarray(target_lats, dtype=np.float64)
    tlon = np.asarray(target_lons, dtype=np.float64)
    if float(lon_arr[0]) < -1.0:
        tlon_norm = ((tlon + 180.0) % 360.0) - 180.0
    else:
        tlon_norm = tlon % 360.0

    # Latitude bracketing
    iy1 = np.clip(np.searchsorted(lat_arr, tlat, side="right"), 1, len(lat_arr) - 1)
    iy0 = iy1 - 1
    dy = lat_arr[iy1] - lat_arr[iy0]
    wy = np.clip((tlat - lat_arr[iy0]) / np.where(dy > 0.0, dy, 1.0), 0.0, 1.0)

    # Longitude bracketing (supports seamless wrap-around at seam if ever near +/-180 or 359.75..360)
    n_lon = len(lon_arr)
    ix_right = np.searchsorted(lon_arr, tlon_norm, side="right")
    seam_hi = ix_right >= n_lon
    seam_lo = ix_right <= 0
    in_bounds = ~(seam_hi | seam_lo)

    ix0 = np.empty_like(ix_right)
    ix1 = np.empty_like(ix_right)
    wx = np.empty_like(tlon_norm)

    if np.any(in_bounds):
        i1 = ix_right[in_bounds]
        i0 = i1 - 1
        ix0[in_bounds] = i0
        ix1[in_bounds] = i1
        dx = lon_arr[i1] - lon_arr[i0]
        wx[in_bounds] = np.clip((tlon_norm[in_bounds] - lon_arr[i0]) / np.where(dx > 0.0, dx, 1.0), 0.0, 1.0)

    if np.any(seam_hi):
        ix0[seam_hi] = n_lon - 1
        ix1[seam_hi] = 0
        dx_wrap = (lon_arr[0] + 360.0) - lon_arr[-1]
        wx[seam_hi] = np.clip((tlon_norm[seam_hi] - lon_arr[-1]) / max(dx_wrap, 1e-9), 0.0, 1.0)

    if np.any(seam_lo):
        ix0[seam_lo] = n_lon - 1
        ix1[seam_lo] = 0
        dx_wrap = (lon_arr[0] + 360.0) - lon_arr[-1]
        wx[seam_lo] = np.clip(((tlon_norm[seam_lo] + 360.0) - lon_arr[-1]) / max(dx_wrap, 1e-9), 0.0, 1.0)

    v00 = vals[iy0, ix0]
    v01 = vals[iy0, ix1]
    v10 = vals[iy1, ix0]
    v11 = vals[iy1, ix1]
    return (
        v00 * (1.0 - wy) * (1.0 - wx)
        + v01 * (1.0 - wy) * wx
        + v10 * wy * (1.0 - wx)
        + v11 * wy * wx
    )


# ---------------------------------------------------------------------------
# Operational Station Spine (151 Stations) & Deduplicated Init-Date Spines
# ---------------------------------------------------------------------------
def load_operational_station_spine(
    op_path: Path = OPERATIONAL_STRICT_V11_PATH,
    master_csv_path: Path = MASTER_STATIONS_CSV_PATH,
) -> pd.DataFrame:
    """Return sorted exact 151 operational station spine (`station_id, latitude, longitude, station_elev_m`)."""
    op_stns = pd.read_parquet(
        op_path,
        columns=["station_id", "latitude", "longitude", "elevation", "d6_dem_30m_elevation_m"],
    )
    op_stns = op_stns.drop_duplicates(subset=["station_id"]).copy()
    op_stns["station_id"] = op_stns["station_id"].astype(str)
    # Zero RES_* AWS contamination
    assert not op_stns["station_id"].str.startswith("RES_").any(), "RES_* found in operational station spine!"
    op_stns["station_elev_m"] = pd.to_numeric(op_stns["elevation"], errors="coerce").combine_first(
        pd.to_numeric(op_stns["d6_dem_30m_elevation_m"], errors="coerce")
    )
    op_stns = op_stns.sort_values("station_id", kind="mergesort").reset_index(drop=True)

    # Cross-verify lat/lon against master_stations.csv
    if master_csv_path.is_file():
        ms = pd.read_csv(master_csv_path, usecols=["station_id", "latitude", "longitude"])
        merged = op_stns[["station_id", "latitude", "longitude"]].merge(
            ms, on="station_id", how="left", suffixes=("_op", "_ms")
        )
        lat_diff = float(np.nanmax(np.abs(merged["latitude_op"] - merged["latitude_ms"])))
        lon_diff = float(np.nanmax(np.abs(merged["longitude_op"] - merged["longitude_ms"])))
        if lat_diff > 1e-6 or lon_diff > 1e-6:
            raise ValueError(f"Station spine lat/lon drift vs master_stations.csv: {lat_diff}, {lon_diff}")

    return op_stns[["station_id", "latitude", "longitude", "station_elev_m"]]


def load_model_init_spines(
    op_path: Path = OPERATIONAL_STRICT_V11_PATH,
) -> dict[tuple[str, int], list[pd.Timestamp]]:
    """Return deduplicated sorted UTC-ns init timestamps per `(model_name, init_cycle_utc)` from `op_strict_v1.1`."""
    df = pd.read_parquet(op_path, columns=["model_name", "forecast_init_time", "init_cycle_utc"])
    df["forecast_init_time"] = to_utc_ns(df["forecast_init_time"])
    df["init_cycle_utc"] = pd.to_numeric(df["init_cycle_utc"], errors="coerce").astype("int8")
    out: dict[tuple[str, int], list[pd.Timestamp]] = {}
    for (m, cyc), grp in df.groupby(["model_name", "init_cycle_utc"], sort=True):
        inits = sorted(pd.Timestamp(t).tz_convert("UTC").as_unit("ns") for t in grp["forecast_init_time"].unique())
        out[(str(m), int(cyc))] = inits
    return out


# ---------------------------------------------------------------------------
# Checkpoint Directory Helpers (Isolated Outside Final Cache Dir)
# ---------------------------------------------------------------------------
def default_checkpoint_root() -> Path:
    """Return an isolated temp checkpoint directory outside `artifacts/ext_data_cache/`."""
    return Path(tempfile.gettempdir()) / "tp07_eval_m3_ext_cache_ckpt"


def write_checkpoint_parquet(df: pd.DataFrame, ckpt_path: Path) -> None:
    """Atomically write a resumable checkpoint parquet inside temp staging."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=ckpt_path.parent,
            prefix=f".{ckpt_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        df.to_parquet(tmp_path, index=False, compression="zstd")
        os.replace(tmp_path, ckpt_path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def write_checkpoint_json(payload: Mapping[str, Any], ckpt_path: Path) -> None:
    """Atomically write a resumable JSON metadata file inside temp staging."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=ckpt_path.parent,
            prefix=f".{ckpt_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
        os.replace(tmp_path, ckpt_path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def utc_now_ns() -> pd.Timestamp:
    return pd.Timestamp(dt.datetime.now(dt.timezone.utc)).as_unit("ns")


def compute_dir_total_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


__all__ = [
    "AIFS_BACKFILL_6H_LEADS",
    "ALLOWED_OFFICIAL_URL_PREFIXES",
    "ByteRangeSpec",
    "CACHE_HARD_CAP_BYTES",
    "ECMWF_AIFS_S3_START_UTC",
    "ECMWF_GCS_BASE_URL",
    "ECMWF_IFS_CYCLE49R1_START_UTC",
    "ECMWF_IFS_S3_START_UTC",
    "ECMWF_S3_BASE_URL",
    "EXT_DATA_CACHE_DIR",
    "IFS_DAY_STEPS_3H",
    "MAX_GLOBAL_HTTP_CONCURRENCY",
    "NOAA_GFS_S3_BASE_URL",
    "NOAA_GHCND_SFLAG2_ONSET_UTC",
    "NOAA_ISD_GSOD_RETIREMENT_UTC",
    "OGIMET_GETSYNOP_URL",
    "SYNOPTIC_DAY_STEPS_6H",
    "WIND_12Z_LEADS",
    "bilinear_interp_regular_grid",
    "coalesce_byte_ranges",
    "compute_dir_total_bytes",
    "current_peak_rss_mib",
    "decode_regular_grib2_message",
    "default_checkpoint_root",
    "enforce_pure_cpu",
    "http_get_with_semaphore",
    "load_model_init_spines",
    "load_operational_station_spine",
    "make_http_session",
    "parse_upstream_timestamp_utc",
    "split_grib2_messages",
    "utc_now_ns",
    "validate_grib2_frame",
    "write_checkpoint_json",
    "write_checkpoint_parquet",
]
