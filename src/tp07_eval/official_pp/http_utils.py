"""Standalone HTTP/IPv4 utilities, retry/timestamp helpers, and universal GRIB2 regular-LL bilinear sampler.

Designed for Milestone M4 (`tp07_eval.official_pp`) and reused by Milestone M5 (`path_clite_v2`).
Does NOT mutate global `urllib3` state; forces `socket.AF_INET` strictly on sessions constructed with
`ipv4_only=True` to avoid IPv6 TLS handshake timeouts against Open-Meteo endpoints.
"""

from __future__ import annotations

import datetime as dt
import email.utils
import math
import socket
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any, Final

import eccodes
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import (
    ConnectTimeoutError,
    LocationParseError,
    NameResolutionError,
    NewConnectionError,
)

from tp07_eval.common.config import to_utc_ns

DEFAULT_USER_AGENT: Final[str] = "tp07-eval-official-pp/1.0 (+public-research; contact=connectpointerror@gmail.com)"
MAX_HTTP_THREADS: Final[int] = 4
RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
WALLCLOCK_VERIFIED_WINDOW_S: Final[float] = 3600.0
AVAILABILITY_TIERS: Final[frozenset[str]] = frozenset(
    {"live_wallclock_verified", "live_late_catchup", "live_unavailable"}
)


def utc_now() -> pd.Timestamp:
    """Return current real UTC wall-clock timestamp normalized to nanosecond precision."""
    return pd.Timestamp(dt.datetime.now(dt.timezone.utc)).as_unit("ns")


def _apply_socket_options(sock: socket.socket, socket_options: Any) -> None:
    if not socket_options:
        return
    for opt in socket_options:
        if len(opt) == 4:
            level, optname, value, proto_tag = opt
            if proto_tag == "udp":
                continue
            sock.setsockopt(level, optname, value)
        else:
            sock.setsockopt(*opt)


def _create_ipv4_connection(
    address: tuple[str, int],
    timeout: Any = None,
    source_address: tuple[str, int] | None = None,
    socket_options: Any = None,
) -> socket.socket:
    """Establish a TCP socket strictly over IPv4 (`socket.AF_INET`) without touching global urllib3 state."""
    host, port = address
    if host.startswith("["):
        host = host.strip("[]")
    try:
        host.encode("idna")
    except UnicodeError as exc:
        raise LocationParseError(f"'{host}', label empty or too long") from exc

    err: OSError | None = None
    for res in socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM):
        af, socktype, proto, _canon, sa = res
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            _apply_socket_options(sock, socket_options)
            if timeout is None or isinstance(timeout, (int, float)):
                sock.settimeout(timeout)
            if source_address is not None:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except OSError as exc:
            err = exc
            if sock is not None:
                sock.close()
    if err is not None:
        raise err
    raise OSError(f"getaddrinfo returned no IPv4 addresses for {host}:{port}")


class _IPv4Mixin:
    def _new_conn(self) -> socket.socket:
        if hasattr(self, "socket_kind"):
            self.socket_kind = socket.SOCK_STREAM
        dns_host = getattr(self, "_dns_host", self.host)
        port = self.port or self.default_port
        try:
            sock = _create_ipv4_connection(
                (dns_host, port),
                timeout=self.timeout,
                source_address=self.source_address,
                socket_options=getattr(self, "socket_options", None),
            )
        except socket.gaierror as exc:
            raise NameResolutionError(self.host, self, exc) from exc
        except TimeoutError as exc:
            raise ConnectTimeoutError(
                self, f"Connection to {self.host} timed out (timeout={self.timeout})"
            ) from exc
        except OSError as exc:
            raise NewConnectionError(self, f"Failed IPv4 connection to {self.host}: {exc}") from exc
        sys.audit("http.client.connect", self, self.host, port)
        return sock


class _IPv4HTTPConnection(_IPv4Mixin, HTTPConnection):
    pass


class _IPv4HTTPSConnection(_IPv4Mixin, HTTPSConnection):
    pass


class _IPv4HTTPConnectionPool(HTTPConnectionPool):
    ConnectionCls = _IPv4HTTPConnection


class _IPv4HTTPSConnectionPool(HTTPSConnectionPool):
    ConnectionCls = _IPv4HTTPSConnection


class IPv4HTTPAdapter(HTTPAdapter):
    """`requests` HTTPAdapter forcing IPv4 (`socket.AF_INET`) connections per-session."""

    def init_poolmanager(self, connections: int, maxsize: int, block: bool = False, **pool_kwargs: Any) -> None:
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _IPv4HTTPConnectionPool,
            "https": _IPv4HTTPSConnectionPool,
        }


def build_http_session(
    *,
    ipv4_only: bool = False,
    pool_maxsize: int = 4,
    user_agent: str = DEFAULT_USER_AGENT,
) -> requests.Session:
    """Create a pooled `requests.Session` bounded to `<= 4` connections with optional strict IPv4."""
    sess = requests.Session()
    sess.headers["User-Agent"] = user_agent
    cap = max(1, min(int(pool_maxsize), MAX_HTTP_THREADS))
    adapter: HTTPAdapter = (
        IPv4HTTPAdapter(pool_connections=cap, pool_maxsize=cap)
        if ipv4_only
        else HTTPAdapter(pool_connections=cap, pool_maxsize=cap)
    )
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


@dataclass(frozen=True)
class HttpResponseRecord:
    """Result of a retried HTTP request capturing real UTC receipt timestamp and closed-vocab error."""

    status_code: int | None
    content: bytes
    headers: dict[str, str]
    url: str
    wall_clock_seen_utc: pd.Timestamp
    error_reason: str
    error_detail: str | None = None


def request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    timeout: tuple[float, float] = (10.0, 45.0),
    max_attempts: int = 4,
    backoff_base_s: float = 1.5,
    backoff_max_s: float = 15.0,
) -> HttpResponseRecord:
    """Execute HTTP request with exponential backoff on `429/500/502/503/504`/network/TLS errors.

    NEVER retries `400`, `403`, or `404` responses.
    """
    attempts = max(1, int(max_attempts))
    last_record: HttpResponseRecord | None = None

    for attempt in range(attempts):
        try:
            resp = session.request(
                method=method.upper(),
                url=url,
                headers=headers,
                params=params,
                timeout=timeout,
            )
            seen = utc_now()
            status = int(resp.status_code)
            hdrs = {str(k): str(v) for k, v in resp.headers.items()}
            final_url = str(resp.url or url)
            body = resp.content if method.upper() != "HEAD" else b""

            if status in (200, 206):
                return HttpResponseRecord(
                    status_code=status,
                    content=body,
                    headers=hdrs,
                    url=final_url,
                    wall_clock_seen_utc=seen,
                    error_reason="ok",
                    error_detail=None,
                )

            if status == 404:
                return HttpResponseRecord(
                    status_code=status,
                    content=body,
                    headers=hdrs,
                    url=final_url,
                    wall_clock_seen_utc=seen,
                    error_reason="http_404_not_published",
                    error_detail=f"HTTP 404 for {final_url}",
                )

            if status == 403:
                return HttpResponseRecord(
                    status_code=status,
                    content=body,
                    headers=hdrs,
                    url=final_url,
                    wall_clock_seen_utc=seen,
                    error_reason="http_403_forbidden",
                    error_detail=f"HTTP 403 for {final_url}",
                )

            if status == 400:
                return HttpResponseRecord(
                    status_code=status,
                    content=body,
                    headers=hdrs,
                    url=final_url,
                    wall_clock_seen_utc=seen,
                    error_reason="http_400_bad_request",
                    error_detail=body[:240].decode("utf-8", errors="replace"),
                )

            reason = "http_429_rate_limited" if status == 429 else "network_error"
            last_record = HttpResponseRecord(
                status_code=status,
                content=body,
                headers=hdrs,
                url=final_url,
                wall_clock_seen_utc=seen,
                error_reason=reason,
                error_detail=f"HTTP {status}: {body[:160].decode('utf-8', errors='replace')}",
            )

            if status in RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                sleep_s = min(backoff_max_s, backoff_base_s * (2.0**attempt))
                retry_after = hdrs.get("Retry-After") or hdrs.get("retry-after")
                if retry_after is not None:
                    try:
                        ra_val = float(retry_after)
                        if ra_val > 60.0 and status == 429:
                            # Long daily quota block (e.g. 17,000s) — fail fast instead of stalling
                            return last_record
                        sleep_s = max(sleep_s, min(ra_val, backoff_max_s))
                    except ValueError:
                        pass
                time.sleep(sleep_s)
                continue
            return last_record

        except requests.exceptions.Timeout as exc:
            seen = utc_now()
            last_record = HttpResponseRecord(
                status_code=None,
                content=b"",
                headers={},
                url=url,
                wall_clock_seen_utc=seen,
                error_reason="timeout",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
            if attempt + 1 < attempts:
                time.sleep(min(backoff_max_s, backoff_base_s * (2.0**attempt)))
                continue
            return last_record

        except (requests.exceptions.RequestException, OSError) as exc:
            seen = utc_now()
            last_record = HttpResponseRecord(
                status_code=None,
                content=b"",
                headers={},
                url=url,
                wall_clock_seen_utc=seen,
                error_reason="network_error",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
            if attempt + 1 < attempts:
                time.sleep(min(backoff_max_s, backoff_base_s * (2.0**attempt)))
                continue
            return last_record

    assert last_record is not None
    return last_record


def parse_http_last_modified(raw_value: str | None) -> pd.Timestamp:
    """Parse HTTP `Last-Modified` header (or ISO-8601 string) into strict UTC-ns `pd.Timestamp` or `pd.NaT`."""
    if not raw_value:
        return pd.NaT
    text = str(raw_value).strip()
    if not text:
        return pd.NaT
    try:
        parsed_dt = email.utils.parsedate_to_datetime(text)
        if parsed_dt.tzinfo is None:
            parsed_dt = parsed_dt.replace(tzinfo=dt.timezone.utc)
        else:
            parsed_dt = parsed_dt.astimezone(dt.timezone.utc)
        return pd.Timestamp(parsed_dt).as_unit("ns")
    except (TypeError, ValueError):
        pass
    try:
        ts = pd.Timestamp(text)
        if pd.isna(ts):
            return pd.NaT
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts.as_unit("ns")
    except (TypeError, ValueError):
        return pd.NaT


def classify_availability_tier(
    upstream_lm: pd.Timestamp | None,
    first_seen: pd.Timestamp | None,
    missing_reason: str,
) -> str:
    """Classify capture provenance tier into `live_wallclock_verified`, `live_late_catchup`, or `live_unavailable`.

    Matches canonical `path_clite/forecast_collector.py` semantics:
    - Any non-`"ok"` `missing_reason` or missing `first_seen` -> `"live_unavailable"`.
    - Missing `upstream_lm` (e.g., Open-Meteo without HTTP `Last-Modified`) -> `"live_late_catchup"`
      (cannot verify proximity to upstream publish time).
    - Strictly `-60.0 <= (first_seen - upstream_lm).total_seconds() <= WALLCLOCK_VERIFIED_WINDOW_S`
      -> `"live_wallclock_verified"`, else `"live_late_catchup"`.
    """
    if str(missing_reason) != "ok":
        return "live_unavailable"
    if first_seen is None or pd.isna(first_seen):
        return "live_unavailable"
    if upstream_lm is None or pd.isna(upstream_lm):
        return "live_late_catchup"
    lm_ts = to_utc_ns(pd.Series([upstream_lm])).iloc[0]
    seen_ts = to_utc_ns(pd.Series([first_seen])).iloc[0]
    if pd.isna(seen_ts):
        return "live_unavailable"
    if pd.isna(lm_ts):
        return "live_late_catchup"
    lag_s = (seen_ts - lm_ts).total_seconds()
    if -60.0 <= lag_s <= WALLCLOCK_VERIFIED_WINDOW_S:
        return "live_wallclock_verified"
    return "live_late_catchup"


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> np.ndarray:
    """Compute great-circle Haversine distance in kilometers."""
    r_km = 6371.0088
    p1 = np.deg2rad(np.asarray(lat1, dtype=np.float64))
    p2 = np.deg2rad(np.asarray(lat2, dtype=np.float64))
    dp = p2 - p1
    dl = np.deg2rad(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


_GRIB2_MIN_SECTION_LEN: Final[dict[int, int]] = {
    1: 21,
    2: 5,
    3: 14,
    4: 9,
    5: 11,
    6: 6,
    7: 5,
}


def validate_single_grib2_message(msg_bytes: bytes | bytearray | memoryview) -> bytes:
    """Validate GRIB2 Section 0 header, section-length chain, and mandatory `7777` trailer.

    Prevents uncatchable C-level `SIGSEGV` inside `eccodes.codes_new_from_message` on truncated
    or malformed GRIB2 buffers and rejects truncated messages missing the final `7777` marker.
    """
    if not isinstance(msg_bytes, (bytes, bytearray, memoryview)):
        raise ValueError(f"Expected bytes-like GRIB2 payload, got {type(msg_bytes).__name__}")
    buf = bytes(msg_bytes) if not isinstance(msg_bytes, bytes) else msg_bytes
    if len(buf) < 20 or buf[:4] != b"GRIB" or buf[7] != 2:
        raise ValueError("Invalid GRIB2 Section 0 header")
    msg_len = struct.unpack(">Q", buf[8:16])[0]
    if msg_len < 20 or msg_len > len(buf) or buf[msg_len - 4 : msg_len] != b"7777":
        raise ValueError(
            f"Truncated or corrupt GRIB2 message (declared_len={msg_len}, actual_len={len(buf)})"
        )
    pos = 16
    end_pos = msg_len - 4
    seen_sections: set[int] = set()
    while pos < end_pos:
        if pos + 5 > end_pos:
            raise ValueError(f"Truncated GRIB2 section header at offset {pos} (declared_len={msg_len})")
        sec_len = struct.unpack(">I", buf[pos : pos + 4])[0]
        sec_num = buf[pos + 4]
        min_sec_len = _GRIB2_MIN_SECTION_LEN.get(sec_num, 0)
        if min_sec_len == 0 or sec_len < min_sec_len or pos + sec_len > end_pos:
            raise ValueError(
                f"Corrupt GRIB2 section (num={sec_num}, len={sec_len}, offset={pos}, end={end_pos})"
            )
        seen_sections.add(sec_num)
        pos += sec_len
    if pos != end_pos or not ({1, 3, 4, 5, 6, 7}.issubset(seen_sections)):
        raise ValueError(
            f"Incomplete GRIB2 section structure (seen={sorted(seen_sections)}, pos={pos}, end={end_pos})"
        )
    return buf[:msg_len]


def split_grib2_messages(buf: bytes) -> list[bytes]:
    """Split a concatenated GRIB2 byte buffer into validated individual GRIB2 messages."""
    msgs: list[bytes] = []
    n = len(buf)
    pos = 0
    while pos < n:
        if pos + 16 > n or buf[pos : pos + 4] != b"GRIB" or buf[pos + 7] != 2:
            raise ValueError(f"Truncated or corrupt GRIB2 header at offset {pos}")
        msg_len = struct.unpack_from(">Q", buf, pos + 8)[0]
        if msg_len < 20 or pos + msg_len > n:
            raise ValueError(f"Invalid GRIB2 length {msg_len} at offset {pos}")
        msgs.append(validate_single_grib2_message(buf[pos : pos + msg_len]))
        pos += msg_len
    return msgs


def bilinear_sample_regular_ll(
    values_1d: np.ndarray,
    *,
    ni: int,
    nj: int,
    lat1: float,
    lon1: float,
    di: float,
    dj: float,
    j_scans_pos: int,
    lats: np.ndarray,
    lons: np.ndarray,
    i_scans_neg: int = 0,
) -> np.ndarray:
    """Universal vectorized bilinear interpolation on any global `regular_ll` GRIB2 grid.

    Works accurately across BOTH `lon1 = 0.0` (NOAA NAEFS/GFS/GEFS) AND `lon1 = 180.0`
    (ECMWF IFS `0p1`/`0p25` and AIFS-ENS `0p25`), `j_scans_pos in {0, 1}`, and `i_scans_neg in {0, 1}`.
    """
    lats_arr, lons_arr = np.broadcast_arrays(
        np.asarray(lats, dtype=np.float64),
        np.asarray(lons, dtype=np.float64),
    )
    if lats_arr.size == 0:
        return np.empty(lats_arr.shape, dtype=np.float64)
    if ni < 2 or nj < 2:
        raise ValueError(f"regular_ll grid requires ni>=2 and nj>=2, got ni={ni}, nj={nj}")
    if di <= 0.0 or dj <= 0.0:
        raise ValueError(f"Grid increments di, dj must be > 0, got di={di}, dj={dj}")

    grid = np.asarray(values_1d, dtype=np.float64).reshape((int(nj), int(ni)))
    finite_mask = np.isfinite(lats_arr) & np.isfinite(lons_arr)
    out = np.full(lats_arr.shape, np.nan, dtype=np.float64)
    if not np.any(finite_mask):
        return out

    lats_f = lats_arr[finite_mask]
    lons_f = lons_arr[finite_mask]
    lon_step = ((float(lon1) - lons_f) % 360.0) if int(i_scans_neg) else ((lons_f - float(lon1)) % 360.0)
    fi = lon_step / float(di)
    fj = ((lats_f - float(lat1)) / float(dj)) if int(j_scans_pos) else ((float(lat1) - lats_f) / float(dj))

    fi_floor = np.floor(fi)
    fj_floor = np.floor(fj)
    i0 = fi_floor.astype(np.int64) % int(ni)
    i1 = (i0 + 1) % int(ni)
    j0 = np.clip(fj_floor.astype(np.int64), 0, int(nj) - 2)
    j1 = j0 + 1
    wi = fi - fi_floor
    wj = np.clip(fj - j0, 0.0, 1.0)

    v00 = grid[j0, i0]
    v01 = grid[j0, i1]
    v10 = grid[j1, i0]
    v11 = grid[j1, i1]
    def weighted(w: np.ndarray, v: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return np.where(w == 0.0, 0.0, w * v)

    out[finite_mask] = (
        weighted((1.0 - wj) * (1.0 - wi), v00)
        + weighted((1.0 - wj) * wi, v01)
        + weighted(wj * (1.0 - wi), v10)
        + weighted(wj * wi, v11)
    )
    return out


def grib_step_metadata(gid: int) -> dict[str, Any]:
    """ecCodes reports computed steps in stepUnits, independent of the wire unit."""
    def read(key: str) -> Any:
        try:
            return eccodes.codes_get(gid, key)
        except (eccodes.CodesInternalError, KeyError, ValueError):
            return None

    return {key: read(key) for key in (
        "startStep", "endStep", "stepRange", "stepUnits", "indicatorOfUnitOfTimeRange",
        "shortName", "typeOfLevel", "level", "stepType", "typeOfStatisticalProcessing",
        "discipline", "parameterCategory", "parameterNumber", "dataType", "perturbationNumber",
    )}


def matches_grib_field(meta: dict[str, Any], param: str) -> bool:
    """Verify decoded field identity independently of byte ranges and index labels."""
    if meta == {}:  # Legacy injected samplers have no metadata interface.
        return True
    name = meta.get("shortName")
    if param in ("tmax", "tmin"):
        code = tuple(meta.get(k) for k in ("discipline", "parameterCategory", "parameterNumber"))
        if name != param and code != (0, 0, 4 if param == "tmax" else 5):
            return False
    elif name != param:
        return False
    if param == "sp":
        return meta.get("typeOfLevel") == "surface"
    maximum = param in ("tmax", "mx2t3", "mx2t6")
    minimum = param in ("tmin", "mn2t3", "mn2t6")
    if maximum or minimum:
        if (meta.get("stepType"), meta.get("typeOfStatisticalProcessing")) != (
            ("max", 2) if maximum else ("min", 3)
        ):
            return False
    wind = param in ("10u", "10v", "10si")
    if maximum or minimum or wind or param in ("2t", "2d", "2r"):
        return meta.get("typeOfLevel") == "heightAboveGround" and meta.get("level") == (10 if wind else 2)
    return True


def grib_interval_hours(meta: dict[str, Any]) -> tuple[int, int] | None:
    """Only accept unambiguous, integral hour boundaries. Never round a step."""
    start, end = meta.get("startStep"), meta.get("endStep")
    if not all(str(value).isascii() and str(value).isdigit() for value in (start, end)):
        return None
    if str(meta.get("stepRange")) != f"{start}-{end}":
        return None
    seconds = {"0": 60, "1": 3600, "2": 86400, "10": 10800, "11": 21600,
               "12": 43200, "13": 1, "h": 3600, "m": 60, "s": 1}.get(str(meta.get("stepUnits")))
    if not seconds:
        return None
    a, b = int(start) * seconds, int(end) * seconds
    if b <= a or a % 3600 or b % 3600:
        return None
    return a // 3600, b // 3600


def matches_extrema_interval(meta: dict[str, Any], lead: int, width: int) -> bool:
    # Legacy injected samplers have no step interface. The real decoder always
    # supplies all step keys, including None when ecCodes cannot read a key.
    if not meta.keys() & {"startStep", "endStep", "stepRange", "step_range", "stepUnits",
                         "indicatorOfUnitOfTimeRange"}:
        return True
    return grib_interval_hours(meta) == (lead - width, lead)


def decode_regular_ll_grib2_message(
    msg_bytes: bytes,
    lats: np.ndarray,
    lons: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode one `regular_ll` GRIB2 message in memory with `eccodes` and bilinearly sample at `(lats, lons)`."""
    clean_bytes = validate_single_grib2_message(msg_bytes)
    gid = eccodes.codes_new_from_message(clean_bytes)
    try:
        grid_type = str(eccodes.codes_get(gid, "gridType"))
        if grid_type != "regular_ll":
            raise ValueError(f"Expected regular_ll GRIB2 gridType, got {grid_type!r}")
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
        lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
        di = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
        dj = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
        j_scans_pos = int(eccodes.codes_get(gid, "jScansPositively"))
        i_scans_neg = int(eccodes.codes_get(gid, "iScansNegatively"))
        steps = grib_step_metadata(gid)
        units = str(eccodes.codes_get(gid, "units"))
        n_missing = int(eccodes.codes_get(gid, "numberOfMissing"))
        miss_val = float(eccodes.codes_get(gid, "missingValue"))

        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
        if n_missing > 0 and math.isfinite(miss_val):
            vals = np.where(vals == miss_val, np.nan, vals)

        sampled = bilinear_sample_regular_ll(
            vals,
            ni=ni,
            nj=nj,
            lat1=lat1,
            lon1=lon1,
            di=di,
            dj=dj,
            j_scans_pos=j_scans_pos,
            lats=lats,
            lons=lons,
            i_scans_neg=i_scans_neg,
        )
        meta = {
            "grid_type": grid_type,
            "ni": ni,
            "nj": nj,
            "lat1": lat1,
            "lon1": lon1,
            "di": di,
            "dj": dj,
            "j_scans_pos": j_scans_pos,
            "i_scans_neg": i_scans_neg,
            "short_name": steps["shortName"],
            "type_of_level": steps["typeOfLevel"],
            **steps,
            "step_range": steps["stepRange"],
            "units": units,
            "number_of_missing": n_missing,
        }
        return sampled, meta
    finally:
        eccodes.codes_release(gid)


def normalize_cloud_pct(values: np.ndarray, *, input_unit: str = "%") -> np.ndarray:
    """Convert explicitly fractional cloud cover to percent, then bound it to [0, 100]."""
    arr = np.asarray(values, dtype=np.float64)
    if str(input_unit).strip().lower() in {"fraction", "0-1", "(0 - 1)", "proportion", "1"}:
        arr = arr * 100.0
    return np.clip(arr, 0.0, 100.0)


__all__ = [
    "AVAILABILITY_TIERS",
    "DEFAULT_USER_AGENT",
    "HttpResponseRecord",
    "IPv4HTTPAdapter",
    "MAX_HTTP_THREADS",
    "RETRYABLE_STATUS_CODES",
    "WALLCLOCK_VERIFIED_WINDOW_S",
    "bilinear_sample_regular_ll",
    "build_http_session",
    "classify_availability_tier",
    "decode_regular_ll_grib2_message",
    "haversine_km",
    "normalize_cloud_pct",
    "parse_http_last_modified",
    "request_with_retry",
    "split_grib2_messages",
    "utc_now",
    "validate_single_grib2_message",
]
