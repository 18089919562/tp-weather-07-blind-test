"""Standalone HTTP/IPv4 utilities, retry/timestamp helpers, and universal GRIB2 regular-LL bilinear sampler.

Designed for Milestone M4 (`tp07_eval.official_pp`) and reused by Milestone M5 (`path_clite_v2`).
Does NOT mutate global `urllib3` state; forces `socket.AF_INET` strictly on sessions constructed with
`ipv4_only=True` to avoid IPv6 TLS handshake timeouts against Open-Meteo endpoints.
"""

from __future__ import annotations

import datetime as dt
import email.utils
import http.client
import inspect
import math
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Final, Sequence

import eccodes
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import (
    ConnectTimeoutError,
    HTTPError as Urllib3HTTPError,
    LocationParseError,
    NameResolutionError,
    NewConnectionError,
    ReadTimeoutError,
    TimeoutError as Urllib3TimeoutError,
)

from tp07_eval.common.config import to_utc_ns

DEFAULT_USER_AGENT: Final[str] = "tp07-eval-official-pp/1.0 (+public-research; contact=connectpointerror@gmail.com)"
MAX_HTTP_THREADS: Final[int] = 4
MIN_DEADLINE_BUDGET_S: Final[float] = 0.001
_ORIG_TIME_SLEEP: Final[Any] = time.sleep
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
    attempted_http: bool = True


def _supports_stream(session: Any) -> bool:
    if isinstance(session, requests.Session):
        return True
    try:
        ps = inspect.signature(session.request).parameters
        return "stream" in ps or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ps.values())
    except (TypeError, ValueError):
        return False


def _response_sockets(resp: Any) -> tuple[Any, ...]:
    raw = getattr(resp, "raw", None)
    if raw is None:
        return ()
    out: list[Any] = []
    for sock in (
        getattr(getattr(raw, "_connection", None), "sock", None),
        getattr(getattr(getattr(getattr(raw, "_fp", None), "fp", None), "raw", None), "_sock", None),
    ):
        if sock is not None and sock not in out:
            out.append(sock)
    return tuple(out)


def _set_response_socket_timeout(resp: Any, timeout_s: float) -> None:
    if timeout_s <= 0.0:
        return
    eff = max(float(timeout_s), 1e-4)
    for sock in _response_sockets(resp):
        if hasattr(sock, "settimeout"):
            try:
                sock.settimeout(eff)
                return
            except OSError:
                pass


def _abort_response_sockets(resp: Any) -> None:
    """Cross-thread safe socket abort ONLY (never calls resp.close() from a foreign thread)."""
    for sock in _response_sockets(resp):
        for mname, args in (("shutdown", (socket.SHUT_RDWR,)), ("close", ())):
            fn = getattr(sock, mname, None)
            if callable(fn):
                try:
                    fn(*args)
                except Exception:
                    pass


def _spawn_socket_abort(resps: Sequence[Any]) -> None:
    """Offload socket aborts to a daemon thread with bounded 5ms join so blocking doubles never stall callers."""
    if not resps:
        return
    snap = tuple(resps)

    def _run() -> None:
        for r in snap:
            _abort_response_sockets(r)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=0.005)


def _close_response_quietly(resp: Any, *, abort_sockets: bool = False) -> None:
    """Worker-owned response cleanup (called strictly by the worker thread that owns `resp`)."""
    if abort_sockets:
        _abort_response_sockets(resp)
    fn = getattr(resp, "close", None)
    if callable(fn):
        try:
            fn()
        except Exception:
            pass


def _is_timeout_exception(exc: BaseException) -> bool:
    """Detect direct or wrapped timeout exceptions (e.g. requests ConnectionError wrapping urllib3 ReadTimeoutError)."""
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        if isinstance(
            cur,
            (
                TimeoutError,
                socket.timeout,
                requests.exceptions.Timeout,
                Urllib3TimeoutError,
                ReadTimeoutError,
                ConnectTimeoutError,
            ),
        ):
            return True
        if "timeout" in type(cur).__name__.lower() or "timed out" in str(cur).lower():
            return True
        for nxt in (getattr(cur, "__cause__", None), getattr(cur, "__context__", None)):
            if isinstance(nxt, BaseException):
                stack.append(nxt)
        for arg in getattr(cur, "args", ()):
            if isinstance(arg, BaseException):
                stack.append(arg)
    return False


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
    deadline_utc: pd.Timestamp | dt.datetime | None = None,
    cancel_event: threading.Event | None = None,
    active_resps: list[Any] | None = None,
    active_lock: threading.Lock | None = None,
    http_entered_event: threading.Event | None = None,
    _in_cancellable_worker: bool = False,
) -> HttpResponseRecord:
    """Execute HTTP request with exponential backoff on `429/500/502/503/504`/network/TLS errors.

    NEVER retries `400`, `403`, or `404` responses. When `deadline_utc` is supplied, enforces a
    cancellable absolute deadline across connect, headers, unbuffered body reads, and retry backoffs
    without rounding sub-millisecond budgets upward, and rejects any response arriving after expiry.
    """
    attempts = max(1, int(max_attempts))
    last_record: HttpResponseRecord | None = None
    deadline_ts: pd.Timestamp | None = None
    if deadline_utc is not None:
        dl = pd.Timestamp(deadline_utc)
        if dl.tzinfo is None:
            dl = dl.tz_localize("UTC")
        else:
            dl = dl.tz_convert("UTC")
        deadline_ts = dl.as_unit("ns")

    def _remaining_s() -> float | None:
        if deadline_ts is None:
            return None
        return float((deadline_ts - utc_now()).total_seconds())

    local_cancel = threading.Event()
    resp_list = active_resps if active_resps is not None else []
    resp_lock = active_lock if active_lock is not None else threading.Lock()

    def _cancelled() -> bool:
        return local_cancel.is_set() or (cancel_event is not None and cancel_event.is_set())

    def _timeout_record(detail: str, *, attempted_http: bool = True) -> HttpResponseRecord:
        return HttpResponseRecord(
            status_code=None,
            content=b"",
            headers={},
            url=url,
            wall_clock_seen_utc=utc_now(),
            error_reason="timeout",
            error_detail=detail,
            attempted_http=attempted_http,
        )

    def _effective_timeout(rem: float | None) -> tuple[float, float] | float:
        if rem is None:
            return timeout
        if isinstance(timeout, tuple):
            return (min(float(timeout[0]), rem), min(float(timeout[1]), rem))
        return min(float(timeout), rem)

    def _sleep_within_deadline(sleep_s: float) -> bool:
        if _cancelled():
            return False
        rem = _remaining_s()
        if rem is None:
            if cancel_event is not None and time.sleep is _ORIG_TIME_SLEEP:
                return not cancel_event.wait(sleep_s)
            time.sleep(sleep_s)
            return not _cancelled()
        if rem < MIN_DEADLINE_BUDGET_S or sleep_s >= rem - MIN_DEADLINE_BUDGET_S:
            return False
        if cancel_event is not None and time.sleep is _ORIG_TIME_SLEEP:
            if cancel_event.wait(sleep_s):
                return False
        else:
            time.sleep(sleep_s)
        if _cancelled():
            return False
        rem_after = _remaining_s()
        return rem_after is None or rem_after >= MIN_DEADLINE_BUDGET_S

    method_u = method.upper()
    use_stream = (deadline_ts is not None) and (method_u != "HEAD") and _supports_stream(session)
    caller_read_to = float(timeout[1]) if isinstance(timeout, tuple) else float(timeout)

    def _cap_read_to(rem_val: float) -> float:
        return min(caller_read_to, max(float(rem_val), 1e-4))

    def _register_resp(r: Any) -> None:
        with resp_lock:
            resp_list.append(r)

    def _unregister_resp(r: Any) -> None:
        with resp_lock:
            try:
                resp_list.remove(r)
            except ValueError:
                pass

    def _read_body_streaming(resp: Any) -> tuple[bytes | None, HttpResponseRecord | None]:
        raw = getattr(resp, "raw", None)
        _eof_known = lambda: getattr(raw, "length_remaining", None) == 0 and getattr(raw, "_decoder", None) is None
        _past_dl = lambda: _cancelled() or (deadline_ts is not None and utc_now() > deadline_ts)
        rem_body = _remaining_s()
        if _past_dl():
            return None, _timeout_record("request_deadline_exceeded_before_body")
        if rem_body is not None:
            if rem_body <= 0.0:
                if _eof_known():
                    return b"", None
                return None, _timeout_record("request_deadline_exceeded_before_body")
            _set_response_socket_timeout(resp, _cap_read_to(rem_body))

        is_chunked = bool(getattr(raw, "chunked", False) and callable(getattr(raw, "supports_chunked_reads", None)) and raw.supports_chunked_reads())
        chunks: list[bytes] = []
        if raw is not None and callable(getattr(raw, "read1", None)) and not getattr(resp, "_content_consumed", False) and not is_chunked:
            while True:
                if _past_dl():
                    return None, _timeout_record("request_deadline_exceeded_mid_stream")
                rem_next = _remaining_s()
                if rem_next is not None:
                    if rem_next <= 0.0:
                        if _eof_known():
                            break
                        return None, _timeout_record("request_deadline_exceeded_mid_stream")
                    _set_response_socket_timeout(resp, _cap_read_to(rem_next))
                chunk = raw.read1(65536, decode_content=True)
                if _past_dl():
                    return None, _timeout_record("request_deadline_exceeded_mid_stream")
                if not chunk:
                    break
                chunks.append(chunk)
                if _eof_known():
                    break
            return b"".join(chunks), None

        for chunk in resp.iter_content(chunk_size=4096 if is_chunked else 65536):
            if _past_dl():
                return None, _timeout_record("request_deadline_exceeded_mid_stream")
            if chunk:
                chunks.append(chunk)
            rem_next = _remaining_s()
            if rem_next is not None:
                if rem_next < 0.0:
                    return None, _timeout_record("request_deadline_exceeded_mid_stream")
                if rem_next > 0.0:
                    _set_response_socket_timeout(resp, _cap_read_to(rem_next))
        return b"".join(chunks), None

    def _run_attempt_once(rem: float | None) -> tuple[HttpResponseRecord | None, bool, int | None, dict[str, str]]:
        """Run one HTTP attempt. Returns `(record, should_retry, status_code, headers)`."""
        try:
            req_kw: dict[str, Any] = {"stream": True} if use_stream else {}
            if http_entered_event is not None:
                http_entered_event.set()
            resp = session.request(
                method=method_u,
                url=url,
                headers=headers,
                params=params,
                timeout=_effective_timeout(rem),
                **req_kw,
            )
            _register_resp(resp)
            aborted = False
            try:
                if _cancelled() or (deadline_ts is not None and utc_now() > deadline_ts):
                    aborted = True
                    return _timeout_record("request_deadline_exceeded_after_headers"), False, None, {}
                status = int(resp.status_code)
                hdrs = {str(k): str(v) for k, v in resp.headers.items()}
                final_url = str(resp.url or url)
                if method_u == "HEAD":
                    body = b""
                elif use_stream and (
                    callable(getattr(resp, "iter_content", None))
                    or callable(getattr(getattr(resp, "raw", None), "read1", None))
                ):
                    body_opt, to_rec = _read_body_streaming(resp)
                    if to_rec is not None:
                        aborted = True
                        return to_rec, False, None, {}
                    assert body_opt is not None
                    body = body_opt
                else:
                    body = resp.content
            except BaseException:
                aborted = True
                raise
            finally:
                _unregister_resp(resp)
                if use_stream or aborted or _cancelled():
                    _close_response_quietly(resp, abort_sockets=aborted or _cancelled())

            seen = utc_now()
            if _cancelled() or (deadline_ts is not None and seen > deadline_ts):
                return _timeout_record("request_deadline_exceeded_post_response"), False, None, {}

            if status in (200, 206):
                return HttpResponseRecord(status, body, hdrs, final_url, seen, "ok", None), False, status, hdrs
            fixed_map = {
                404: ("http_404_not_published", f"HTTP 404 for {final_url}"),
                403: ("http_403_forbidden", f"HTTP 403 for {final_url}"),
                400: ("http_400_bad_request", body[:240].decode("utf-8", errors="replace")),
            }
            if status in fixed_map:
                rsn, dtl = fixed_map[status]
                return HttpResponseRecord(status, body, hdrs, final_url, seen, rsn, dtl), False, status, hdrs
            rsn = "http_429_rate_limited" if status == 429 else "network_error"
            dtl = f"HTTP {status}: {body[:160].decode('utf-8', errors='replace')}"
            return HttpResponseRecord(status, body, hdrs, final_url, seen, rsn, dtl), status in RETRYABLE_STATUS_CODES, status, hdrs
        except (requests.exceptions.RequestException, Urllib3HTTPError, http.client.HTTPException, OSError) as exc:
            seen = utc_now()
            late = _cancelled() or (deadline_ts is not None and seen > deadline_ts)
            is_to = isinstance(exc, requests.exceptions.Timeout) or _is_timeout_exception(exc) or late
            return (
                HttpResponseRecord(None, b"", {}, url, seen, "timeout" if is_to else "network_error", f"{type(exc).__name__}: {exc}"),
                not late,
                None,
                {},
            )
        except (AttributeError, ValueError) as exc:
            if _cancelled() or (deadline_ts is not None and utc_now() > deadline_ts):
                return _timeout_record(f"request_cancelled_mid_read: {type(exc).__name__}: {exc}"), False, None, {}
            raise

    def _run_attempt_bounded(rem: float | None) -> tuple[HttpResponseRecord | None, bool, int | None, dict[str, str]]:
        if deadline_ts is None or _in_cancellable_worker:
            return _run_attempt_once(rem)
        done_evt = threading.Event()
        box: dict[str, Any] = {}

        def _worker() -> None:
            try:
                box["out"] = _run_attempt_once(rem)
            except BaseException as exc:
                box["exc"] = exc
            finally:
                done_evt.set()

        thr = threading.Thread(target=_worker, daemon=True)
        thr.start()
        wait_cap = max(0.0, float(rem or 0.0))
        mono_dl = time.monotonic() + wait_cap
        if cancel_event is None:
            done_evt.wait(timeout=wait_cap)
        else:
            while not done_evt.is_set() and not cancel_event.is_set():
                left = mono_dl - time.monotonic()
                if left <= 0.0:
                    break
                done_evt.wait(timeout=min(0.02, left))
        if not done_evt.is_set():
            local_cancel.set()
            with resp_lock:
                snap = list(resp_list)
            _spawn_socket_abort(snap)
            return _timeout_record("request_deadline_exceeded"), False, None, {}
        if "exc" in box:
            raise box["exc"]
        return box["out"]

    for attempt in range(attempts):
        rem = _remaining_s()
        if _cancelled() or (rem is not None and rem < MIN_DEADLINE_BUDGET_S):
            if last_record is not None:
                return last_record
            return _timeout_record(
                "request_cancelled" if _cancelled() else "request_deadline_exceeded",
                attempted_http=False,
            )
        rec, retryable, status, hdrs = _run_attempt_bounded(rem)
        assert rec is not None
        last_record = rec
        if not retryable or attempt + 1 >= attempts:
            return last_record
        sleep_s = min(backoff_max_s, backoff_base_s * (2.0**attempt))
        if status is not None:
            retry_after = hdrs.get("Retry-After") or hdrs.get("retry-after")
            if retry_after is not None:
                try:
                    ra_val = float(retry_after)
                    if ra_val > 60.0 and status == 429:
                        return last_record
                    sleep_s = max(sleep_s, min(ra_val, backoff_max_s))
                except ValueError:
                    pass
        if _sleep_within_deadline(sleep_s):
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
    if msg_len < 20 or msg_len != len(buf) or buf[msg_len - 4 : msg_len] != b"7777":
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
        "derivedForecast", "typeOfProcessedData", "numberOfForecastsInEnsemble",
        "units", "dataDate", "dataTime",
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
    *,
    expected_derived_forecast: int | None = None,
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
        if expected_derived_forecast is not None:
            df_code = steps.get("derivedForecast")
            if (
                not isinstance(df_code, Integral)
                or isinstance(df_code, bool)
                or int(df_code) != int(expected_derived_forecast)
            ):
                raise ValueError(
                    f"Expected GRIB2 derivedForecast={expected_derived_forecast}, got {df_code!r}"
                )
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
