"""Path C-Lite v2.2.1 Tier 1 Stateless UTC Slot Coordinator & Atomic CAS Lease Manager.

STRICT STDLIB-ONLY MODULE:
- Uses ONLY Python 3.12 standard library modules (ZERO third-party imports such as
  `numpy`, `pandas`, `pyarrow`, `requests`, or `eccodes`) so GitHub Actions coordinator
  runs and worker pre-setup CAS checks complete in ~15-20s without `pip install`.
- Manages atomic fast-forward Compare-And-Swap (CAS) slot leases exclusively on the
  isolated orphan branch `blind-test-leases` (NEVER writes to `blind-test-ledger` or
  `main`, NEVER uses `--force` or `--force-with-lease`).
- Evaluates all 17 daily UTC slots strictly against real wall-clock UTC (`now_utc`),
  immune to GitHub Actions `on: schedule` multi-hour queue delays.
- Preserves L7 empty-snapshot protections and arrival-time cutoffs without weakening.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Final, Iterable, Mapping, Sequence

LEASE_SCHEMA_VERSION: Final[str] = "path_clite_v221_slot_lease_v1"
LEASE_BRANCH: Final[str] = "blind-test-leases"
FORBIDDEN_LEASE_BRANCHES: Final[frozenset[str]] = frozenset({"main", "master", "blind-test-ledger"})
LEASE_RETENTION_DAYS: Final[int] = 14

FAST_CUTOFF_SECONDS: Final[int] = 5 * 3600 + 45 * 60   # +05:45:00
FULL_CUTOFF_SECONDS: Final[int] = 10 * 3600            # +10:00:00
HARVEST_CUTOFF_BUFFER_SECONDS: Final[int] = 120        # cutoff - 120s
SEAL_OPEN_BEFORE_CUTOFF_SECONDS: Final[int] = 90       # cutoff - 90s (05:43:30Z / 09:58:30Z)
SEAL_VERIFY_BEFORE_CUTOFF_SECONDS: Final[int] = 120    # matches cli._seal_wait_seconds
SEAL_CLOSE_AFTER_CUTOFF_SECONDS: Final[int] = 6 * 3600 # cutoff + 6h

DEFAULT_GITHUB_REPO: Final[str] = "18089919562/tp-weather-07-blind-test"
DEFAULT_WORKER_WORKFLOW: Final[str] = "path_clite_v2_blind_test.yml"
DEFAULT_WORKER_REF: Final[str] = "main"

VALID_TRIGGER_TIERS: Final[tuple[str, ...]] = ("manual", "tier1_coordinator", "tier2_external")
TERMINAL_LEASE_STATUSES: Final[frozenset[str]] = frozenset(
    {"completed", "failed_l7", "missed_cutoff_post_lease"}
)
RETRYABLE_LEASE_STATUSES: Final[frozenset[str]] = frozenset({"dispatch_failed", "failed_transient"})
ALLOWED_COMPLETION_STATUSES: Final[frozenset[str]] = frozenset(
    {"completed", "failed_l7", "failed_transient", "missed_cutoff_post_lease"}
)

_SLOT_KEY_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^(\d{8})_(\d{2})Z_([a-z0-9-]+)\.json$")
_COMPACT_CYCLE_RE: Final[re.Pattern[str]] = re.compile(r"^(\d{4})(\d{2})(\d{2})_(\d{2})Z$")


@dataclasses.dataclass(frozen=True)
class CoordinatorSlotSpec:
    """Static definition of one daily recurring Path C-Lite v2 slot."""

    wave: str
    cycle_hour: int
    open_day_offset: int
    open_hour: int
    open_minute: int
    open_second: int
    cutoff_channel: str  # "fast", "full", or "obs"
    lease_ttl_minutes: int
    close_mode: str      # "cutoff_minus_120s", "cutoff_plus_6h", or "daily_2355z"


# Canonical 17 daily slots across 00Z / 12Z + daily 00Z collect-obs (Survey 1 §2.2-§2.3).
COORDINATOR_SLOTS: Final[tuple[CoordinatorSlotSpec, ...]] = (
    # harvest-mosmix (00Z opens prev day 22:20Z, 12Z opens 10:20Z; TTL 25m)
    CoordinatorSlotSpec("harvest-mosmix", 0, -1, 22, 20, 0, "fast", 25, "cutoff_minus_120s"),
    CoordinatorSlotSpec("harvest-mosmix", 12, 0, 10, 20, 0, "fast", 25, "cutoff_minus_120s"),
    # harvest-wave1 (00Z 03:15Z, 12Z 15:15Z; TTL 55m)
    CoordinatorSlotSpec("harvest-wave1", 0, 0, 3, 15, 0, "fast", 55, "cutoff_minus_120s"),
    CoordinatorSlotSpec("harvest-wave1", 12, 0, 15, 15, 0, "fast", 55, "cutoff_minus_120s"),
    # harvest-pre-fast (00Z 04:10Z, 12Z 16:10Z; TTL 110m)
    CoordinatorSlotSpec("harvest-pre-fast", 0, 0, 4, 10, 0, "fast", 110, "cutoff_minus_120s"),
    CoordinatorSlotSpec("harvest-pre-fast", 12, 0, 16, 10, 0, "fast", 110, "cutoff_minus_120s"),
    # seal-fast (00Z 05:43:30Z, 12Z 17:43:30Z = cutoff - 90s; close cutoff + 6h; TTL 15m)
    CoordinatorSlotSpec("seal-fast", 0, 0, 5, 43, 30, "fast", 15, "cutoff_plus_6h"),
    CoordinatorSlotSpec("seal-fast", 12, 0, 17, 43, 30, "fast", 15, "cutoff_plus_6h"),
    # harvest-wave3a (00Z 06:45Z, 12Z 18:45Z; TTL 35m)
    CoordinatorSlotSpec("harvest-wave3a", 0, 0, 6, 45, 0, "full", 35, "cutoff_minus_120s"),
    CoordinatorSlotSpec("harvest-wave3a", 12, 0, 18, 45, 0, "full", 35, "cutoff_minus_120s"),
    # harvest-wave3b (00Z 07:35Z, 12Z 19:35Z; TTL 30m)
    CoordinatorSlotSpec("harvest-wave3b", 0, 0, 7, 35, 0, "full", 30, "cutoff_minus_120s"),
    CoordinatorSlotSpec("harvest-wave3b", 12, 0, 19, 35, 0, "full", 30, "cutoff_minus_120s"),
    # harvest-wave4 (00Z 08:25Z, 12Z 20:25Z; TTL 90m)
    CoordinatorSlotSpec("harvest-wave4", 0, 0, 8, 25, 0, "full", 90, "cutoff_minus_120s"),
    CoordinatorSlotSpec("harvest-wave4", 12, 0, 20, 25, 0, "full", 90, "cutoff_minus_120s"),
    # seal-full (00Z 09:58:30Z, 12Z 21:58:30Z = cutoff - 90s; close cutoff + 6h; TTL 20m)
    CoordinatorSlotSpec("seal-full", 0, 0, 9, 58, 30, "full", 20, "cutoff_plus_6h"),
    CoordinatorSlotSpec("seal-full", 12, 0, 21, 58, 30, "full", 20, "cutoff_plus_6h"),
    # collect-obs (daily 00Z, open 01:15Z, close 23:55Z; TTL 15m)
    CoordinatorSlotSpec("collect-obs", 0, 0, 1, 15, 0, "obs", 15, "daily_2355z"),
)

# Per-wave metadata including manual/Tier-2 compatibility waves (harvest-wave1b, harvest-wave2).
WAVE_METADATA: Final[dict[str, tuple[str, int]]] = {
    **{spec.wave: (spec.cutoff_channel, spec.lease_ttl_minutes) for spec in COORDINATOR_SLOTS},
    "harvest-wave1b": ("fast", 60),
    "harvest-wave2": ("fast", 55),
}

_SLOT_SPEC_BY_WAVE_HOUR: Final[dict[tuple[str, int], CoordinatorSlotSpec]] = {
    (spec.wave, spec.cycle_hour): spec for spec in COORDINATOR_SLOTS
}

VALID_VERIFY_MODES: Final[tuple[str, ...]] = ("pre_exec", "publish_fence")

_ALLOWED_CAS_PUSH_ARGS: Final[tuple[str, ...]] = ("push", "origin", f"HEAD:refs/heads/{LEASE_BRANCH}")
_ALLOWED_NON_PUSH_GIT_SUBCOMMANDS: Final[frozenset[str]] = frozenset({
    "add", "clean", "commit", "config", "for-each-ref", "ls-remote", "remote", "rev-parse", "rm", "status",
})
_ORPHAN_INIT_BRANCH_RE: Final[re.Pattern[str]] = re.compile(r"_orphan_init_[0-9a-f]{8}", re.ASCII)
_LEASE_REPO_SENTINEL_NAME: Final[str] = "tp_weather_lease_repo"
_PROTECTED_HISTORICAL_RO_ROOTS: Final[tuple[Path, ...]] = (
    Path("/home/antigravity/tp_weather_d4_d8"), Path("/home/antigravity/tp_weather_07"),
    Path("/home/antigravity/tp_weather_07_eval"), Path("/home/antigravity/tp_weather_08"),
    Path("/home/antigravity/tp_weather_09_colab"), Path("/home/antigravity/tp_weather_path_clite_v21"),
)
_CAS_CONTENTION_PATTERNS: Final[tuple[str, ...]] = (
    "non-fast-forward", "fetch first", "cannot lock ref", "reference already exists",
    "failed to lock", "stale info", "atomic push failed",
)
_INFRA_ERROR_PATTERNS: Final[tuple[str, ...]] = (
    "permission denied", "denied to ", "authentication failed", "could not read username",
    "could not read password", "the requested url returned error", "http basic: access denied",
    "write access to repository not granted", "protected branch hook declined", "pre-receive hook declined",
    "hook declined", "repository rule violations", "push declined", "gh006:", "gh007:", "gh013:",
    "repository not found", "could not resolve host", "failed to connect", "connection timed out",
    "connection refused", "ssl certificate", "gnutls", "tls", "internal server error", "bad gateway",
    "service unavailable", "gateway timeout", "remote hung up unexpectedly", "early eof",
    "unable to access", "fatal: repository", "forbidden", "unauthorized",
)
_INFRA_HTTP_STATUS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\bhttp(?:/\d(?:\.\d)?)?\s+|returned error:\s*|status(?:\s+code)?[:=\s]+)(?:401|403|404|407|408|429|5\d{2})\b"
)


class MissingGitHubTokenError(RuntimeError):
    """Raised ONLY locally before sending any HTTP request when GITHUB_TOKEN/GH_TOKEN is absent."""


class GitHubDispatchHTTPError(RuntimeError):
    """Structured HTTP error returned by GitHub Actions workflow_dispatch API."""

    def __init__(self, status_code: int, detail: str = "") -> None:
        self.status_code = int(status_code)
        self.detail = str(detail)
        msg = (
            f"GitHub dispatch HTTP {self.status_code}: {self.detail}"
            if self.detail
            else f"Unexpected GitHub dispatch HTTP status: {self.status_code}"
        )
        super().__init__(msg)


@dataclasses.dataclass(frozen=True)
class EvaluatedSlot:
    """Concrete slot instance for a specific UTC synoptic cycle."""

    slot_key: str
    nominal_init_utc: dt.datetime
    wave: str
    cutoff_channel: str
    cutoff_utc: dt.datetime | None
    open_utc: dt.datetime
    close_utc: dt.datetime
    lease_ttl_minutes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_key": self.slot_key,
            "nominal_init_utc": format_utc(self.nominal_init_utc),
            "wave": self.wave,
            "cutoff_channel": self.cutoff_channel,
            "cutoff_utc": format_utc(self.cutoff_utc) if self.cutoff_utc is not None else None,
            "open_utc": format_utc(self.open_utc),
            "close_utc": format_utc(self.close_utc),
            "lease_ttl_minutes": self.lease_ttl_minutes,
        }


def utc_now() -> dt.datetime:
    """Return current real UTC wall-clock datetime (timezone-aware)."""
    return dt.datetime.now(dt.timezone.utc)


def parse_utc(value: dt.datetime | str) -> dt.datetime:
    """Parse an ISO-8601 UTC timestamp string or timezone-aware datetime into UTC datetime."""
    if isinstance(value, dt.datetime):
        if value.tzinfo is None:
            raise ValueError(f"Expected timezone-aware UTC datetime, got naive {value!r}")
        try:
            return value.astimezone(dt.timezone.utc)
        except OverflowError as exc:
            raise ValueError(f"UTC datetime out of range: {value!r}") from exc
    s = str(value).strip()
    if not s:
        raise ValueError("Empty UTC timestamp string")
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(s)
    if parsed.tzinfo is None:
        raise ValueError(f"Expected timezone-aware UTC timestamp, got naive {value!r}")
    try:
        return parsed.astimezone(dt.timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"UTC timestamp out of range: {value!r}") from exc


def format_utc(value: dt.datetime | None) -> str | None:
    """Format a UTC datetime as canonical ISO-8601 `YYYY-MM-DDTHH:MM:SSZ`."""
    if value is None:
        return None
    val = parse_utc(value).replace(microsecond=0)
    return val.strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_cutoff_utc_stdlib(nominal_init_utc: dt.datetime | str, cutoff_channel: str) -> dt.datetime | None:
    """Pure-stdlib cutoff computation matching `path_clite_v2.cutoff.compute_cutoff_utc`."""
    init_dt = parse_utc(nominal_init_utc)
    ch = str(cutoff_channel).strip().lower()
    if ch == "fast":
        return init_dt + dt.timedelta(seconds=FAST_CUTOFF_SECONDS)
    if ch == "full":
        return init_dt + dt.timedelta(seconds=FULL_CUTOFF_SECONDS)
    if ch == "obs":
        return None
    raise ValueError(f"Unknown cutoff_channel={cutoff_channel!r}")


def resolve_cycle_utc_stdlib(
    cycle_arg: str,
    *,
    wave: str | None = None,
    now_utc: dt.datetime | str | None = None,
) -> dt.datetime:
    """Pure-stdlib cycle resolver matching `cutoff.resolve_cycle_utc` plus daily `collect-obs` pinning.

    - `'auto'`: most recent `00Z` or `12Z` synoptic cycle at `now_utc`.
    - `'next'`: next upcoming `00Z` or `12Z` synoptic cycle after `now_utc` (used for pre-init MOSMIX).
    - `YYYYMMDD_CCZ` or ISO-8601 UTC timestamp with hour in `{0, 12}` and minute/second == 0.
    - For `wave == 'collect-obs'`, canonicalizes the daily slot cycle to `YYYY-MM-DDT00:00:00Z` so
      Tier 1 (`00Z` daily key) and Tier 2/manual (`auto`) always share the identical lease key.
    """
    now = utc_now() if now_utc is None else parse_utc(now_utc)
    arg = str(cycle_arg).strip()
    low = arg.lower()

    if wave == "collect-obs" and low in ("auto", "next"):
        return now.replace(hour=0, minute=0, second=0, microsecond=0)

    if low == "auto":
        day_00 = now.replace(hour=0, minute=0, second=0, microsecond=0)
        day_12 = day_00 + dt.timedelta(hours=12)
        resolved = day_12 if now >= day_12 else day_00
    elif low == "next":
        day_00 = now.replace(hour=0, minute=0, second=0, microsecond=0)
        day_12 = day_00 + dt.timedelta(hours=12)
        resolved = day_12 if now < day_12 else (day_00 + dt.timedelta(days=1))
    else:
        m = _COMPACT_CYCLE_RE.match(arg.upper())
        if m:
            y, mo, d, h = (int(m.group(i)) for i in range(1, 5))
            resolved = dt.datetime(y, mo, d, h, 0, 0, tzinfo=dt.timezone.utc)
        else:
            resolved = parse_utc(arg)
        if resolved.minute != 0 or resolved.second != 0 or resolved.microsecond != 0 or resolved.hour not in (0, 12):
            raise ValueError(
                f"Path C-Lite v2 supports 00Z and 12Z synoptic cycles; got {format_utc(resolved)}"
            )

    if wave == "collect-obs":
        return resolved.replace(hour=0, minute=0, second=0, microsecond=0)
    return resolved


resolve_cycle_utc = resolve_cycle_utc_stdlib


def build_slot_key(nominal_init_utc: dt.datetime | str, wave: str) -> str:
    """Build canonical lease slot key `<YYYYMMDD>_<CC>Z_<wave>`."""
    init_dt = parse_utc(nominal_init_utc)
    w = str(wave).strip()
    if w not in WAVE_METADATA:
        raise ValueError(f"Unsupported wave={wave!r}; expected one of {sorted(WAVE_METADATA)}")
    if w == "collect-obs":
        init_dt = init_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    elif init_dt.hour not in (0, 12) or init_dt.minute != 0 or init_dt.second != 0:
        raise ValueError(f"Expected 00Z/12Z synoptic cycle for wave={w!r}, got {format_utc(init_dt)}")
    return f"{init_dt.strftime('%Y%m%d')}_{init_dt.strftime('%H')}Z_{w}"


def lease_relpath(slot_key: str) -> str:
    """Relative path of a slot lease JSON file inside `blind-test-leases`."""
    return f"leases/{slot_key}.json"


def build_prospective_snapshot_id(nominal_init_utc: dt.datetime | str, cutoff_channel: str) -> str:
    """Canonical prospective_strict snapshot_id matching `path_clite_v2.ledger.build_snapshot_id`."""
    init_dt = parse_utc(nominal_init_utc)
    ch = str(cutoff_channel).strip().lower()
    return f"{init_dt.strftime('%Y%m%d')}_{init_dt.strftime('%H')}Z_{ch}_prospective_strict"


def read_sealed_prospective_ids(ledger_chain_path: Path | str | None) -> set[str]:
    """Read-only JSONL scan of `ledger_chain.jsonl` returning all `prospective_strict` sealed snapshot IDs."""
    if ledger_chain_path is None:
        return set()
    p = Path(ledger_chain_path)
    if not p.is_file():
        return set()
    sealed: set[str] = set()
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            entry = json.loads(raw)
            if str(entry.get("cutoff_mode", "")).strip().lower() != "prospective_strict":
                continue
            sid = entry.get("snapshot_id")
            if isinstance(sid, str) and sid:
                sealed.add(sid)
            cyc = entry.get("cycle_utc")
            ch = entry.get("cutoff_channel")
            if isinstance(cyc, str) and isinstance(ch, str) and cyc and ch:
                try:
                    sealed.add(build_prospective_snapshot_id(cyc, ch))
                except ValueError:
                    pass
    return sealed


def _instantiate_slot(cycle_day: dt.date, spec: CoordinatorSlotSpec) -> EvaluatedSlot:
    init_dt = dt.datetime(
        cycle_day.year, cycle_day.month, cycle_day.day, spec.cycle_hour, 0, 0, tzinfo=dt.timezone.utc
    )
    open_day = cycle_day + dt.timedelta(days=spec.open_day_offset)
    open_dt = dt.datetime(
        open_day.year, open_day.month, open_day.day,
        spec.open_hour, spec.open_minute, spec.open_second,
        tzinfo=dt.timezone.utc,
    )
    cutoff_dt = compute_cutoff_utc_stdlib(init_dt, spec.cutoff_channel)
    if spec.close_mode == "cutoff_minus_120s":
        assert cutoff_dt is not None
        close_dt = cutoff_dt - dt.timedelta(seconds=HARVEST_CUTOFF_BUFFER_SECONDS)
    elif spec.close_mode == "cutoff_plus_6h":
        assert cutoff_dt is not None
        close_dt = cutoff_dt + dt.timedelta(seconds=SEAL_CLOSE_AFTER_CUTOFF_SECONDS)
    elif spec.close_mode == "daily_2355z":
        close_dt = dt.datetime(cycle_day.year, cycle_day.month, cycle_day.day, 23, 55, 0, tzinfo=dt.timezone.utc)
    else:
        raise ValueError(f"Unknown close_mode={spec.close_mode!r}")
    return EvaluatedSlot(
        slot_key=build_slot_key(init_dt, spec.wave),
        nominal_init_utc=init_dt,
        wave=spec.wave,
        cutoff_channel=spec.cutoff_channel,
        cutoff_utc=cutoff_dt,
        open_utc=open_dt,
        close_utc=close_dt,
        lease_ttl_minutes=spec.lease_ttl_minutes,
    )


def _normalize_sealed_ids(ledger_sealed_ids: Iterable[Any] | None) -> set[str]:
    out: set[str] = set()
    if ledger_sealed_ids is None:
        return out
    for item in ledger_sealed_ids:
        if isinstance(item, str):
            out.add(item)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            out.add(build_prospective_snapshot_id(item[0], str(item[1])))
    return out


def evaluate_open_slots(
    now_utc: dt.datetime | str | None = None,
    *,
    ledger_sealed_ids: Iterable[Any] | None = None,
    ledger_chain_path: Path | str | None = None,
) -> list[EvaluatedSlot]:
    """Evaluate all open Path C-Lite v2 slots strictly from real wall-clock `now_utc`.

    Scans yesterday, today, and tomorrow UTC cycle dates across all 17 `COORDINATOR_SLOTS`
    (capturing cross-day windows such as 22:20Z prev-day `harvest-mosmix` and 21:58:30Z..04:00Z+1
    `seal-full`). For `seal-fast`/`seal-full`, skips cycles/channels already sealed in
    `prospective_strict` according to `ledger_sealed_ids` / `ledger_chain_path` (read-only).
    """
    now = utc_now() if now_utc is None else parse_utc(now_utc)
    sealed = _normalize_sealed_ids(ledger_sealed_ids)
    if ledger_chain_path is not None:
        sealed |= read_sealed_prospective_ids(ledger_chain_path)

    base_day = now.date()
    open_slots: list[EvaluatedSlot] = []
    seen_keys: set[str] = set()
    for day_delta in (-1, 0, 1):
        cday = base_day + dt.timedelta(days=day_delta)
        for spec in COORDINATOR_SLOTS:
            slot = _instantiate_slot(cday, spec)
            if slot.slot_key in seen_keys:
                continue
            if not (slot.open_utc <= now < slot.close_utc):
                continue
            if slot.wave in ("seal-fast", "seal-full"):
                snap_id = build_prospective_snapshot_id(slot.nominal_init_utc, slot.cutoff_channel)
                if snap_id in sealed:
                    continue
            seen_keys.add(slot.slot_key)
            open_slots.append(slot)

    open_slots.sort(key=lambda s: (s.open_utc, s.nominal_init_utc, s.wave))
    return open_slots


def check_cutoff_window(
    nominal_init_utc: dt.datetime | str,
    wave: str,
    *,
    now_utc: dt.datetime | str | None = None,
    phase: str = "post_lease",
) -> tuple[bool, str, dt.datetime | None]:
    """Check whether `now_utc` is legally inside the wave's execution window.

    Returns `(allowed, reason, cutoff_utc)`:
    - `harvest-*`: requires `now_utc < cutoff_utc - 120s`.
    - `seal-*`: requires `cutoff_utc - 120s <= now_utc < cutoff_utc + 6h` (matching `cli._seal_wait_seconds`).
    - `collect-obs`: allows execution during the slot's UTC day (`00:00:00Z <= now_utc < next_day 00:00:00Z`).
    """
    if wave not in WAVE_METADATA:
        raise ValueError(f"Unsupported wave={wave!r}")
    now = utc_now() if now_utc is None else parse_utc(now_utc)
    init_dt = parse_utc(nominal_init_utc)
    channel, _ = WAVE_METADATA[wave]
    cutoff_dt = compute_cutoff_utc_stdlib(init_dt, channel)

    if wave.startswith("harvest-"):
        assert cutoff_dt is not None
        spec = _SLOT_SPEC_BY_WAVE_HOUR.get((wave, init_dt.hour))
        earliest = _instantiate_slot(init_dt.date(), spec).open_utc if spec is not None else init_dt
        if now < earliest:
            return False, "before_harvest_window", cutoff_dt
        deadline = cutoff_dt - dt.timedelta(seconds=HARVEST_CUTOFF_BUFFER_SECONDS)
        if now >= deadline:
            reason = "missed_cutoff_post_lease" if phase == "post_lease" else "missed_cutoff_pre_lease"
            return False, reason, cutoff_dt
        return True, "ok", cutoff_dt

    if wave.startswith("seal-"):
        assert cutoff_dt is not None
        earliest = cutoff_dt - dt.timedelta(seconds=SEAL_VERIFY_BEFORE_CUTOFF_SECONDS)
        latest = cutoff_dt + dt.timedelta(seconds=SEAL_CLOSE_AFTER_CUTOFF_SECONDS)
        if now < earliest:
            return False, "before_seal_window", cutoff_dt
        if now >= latest:
            reason = "missed_cutoff_post_lease" if phase == "post_lease" else "missed_cutoff_pre_lease"
            return False, reason, cutoff_dt
        return True, "ok", cutoff_dt

    if wave == "collect-obs":
        day_start = init_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + dt.timedelta(days=1)
        if not (day_start <= now < day_end):
            reason = "missed_cutoff_post_lease" if phase == "post_lease" else "missed_cutoff_pre_lease"
            return False, reason, None
        return True, "ok", None

    raise ValueError(f"Unhandled wave={wave!r}")


# ---------------------------------------------------------------------------
# Isolated Git Helpers (Strictly `blind-test-leases`, ZERO `--force`)
# ---------------------------------------------------------------------------

def _validate_lease_branch(branch: str) -> str:
    if not isinstance(branch, str) or branch in FORBIDDEN_LEASE_BRANCHES or branch != LEASE_BRANCH:
        raise ValueError(
            f"Refusing lease operation on disallowed branch {branch!r}; only {LEASE_BRANCH!r} is permitted."
        )
    return branch


def _clean_git_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
        env.pop(key, None)
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    if extra:
        env.update(extra)
    return env


def _sanitize_error_text(text: str) -> str:
    cleaned = re.sub(r"(https?://)[^/\s@]+@", r"\1***@", text or "")
    cleaned = re.sub(r"(?i)(authorization:\s*(?:bearer|basic|token)\s+)\S+", r"\1***", cleaned)
    cleaned = re.sub(r"(?:ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]+", "***", cleaned)
    return cleaned.strip()


def _is_cas_ref_contention(err_text: str) -> bool:
    """Return True ONLY for specific competing ref-update CAS contention (never hooks/auth/HTTP/generic summaries)."""
    raw = err_text or ""
    low = raw.lower()
    if not low.strip():
        return False
    if _INFRA_HTTP_STATUS_RE.search(raw):
        return False
    if any(pat in low for pat in _INFRA_ERROR_PATTERNS):
        return False
    return any(pat in low for pat in _CAS_CONTENTION_PATTERNS)


def _run_git(args: Sequence[str], *, cwd: Path, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    argv = tuple(str(a) for a in args)
    if not argv:
        raise RuntimeError("Empty git invocation is disallowed")
    cmd = argv[0]
    if cmd == "push":
        if argv != _ALLOWED_CAS_PUSH_ARGS:
            raise RuntimeError(
                f"Force-push is strictly forbidden on blind-test-leases; disallowed push args {list(argv)!r}"
            )
    elif cmd.startswith("-"):
        raise RuntimeError(
            f"Force-push is strictly forbidden on blind-test-leases; disallowed git global options {list(argv)!r}"
        )
    elif cmd == "branch":
        if argv != ("branch", "-D", LEASE_BRANCH):
            raise RuntimeError(f"Disallowed git branch invocation in lease manager: {list(argv)!r}")
    elif cmd == "symbolic-ref":
        if argv != ("symbolic-ref", "HEAD", f"refs/heads/{LEASE_BRANCH}"):
            raise RuntimeError(f"Disallowed git symbolic-ref invocation in lease manager: {list(argv)!r}")
    elif cmd == "reset":
        if argv != ("reset", "--hard", f"refs/remotes/origin/{LEASE_BRANCH}"):
            raise RuntimeError(f"Disallowed git reset invocation in lease manager: {list(argv)!r}")
    elif cmd == "fetch":
        if argv != ("fetch", "--no-tags", "origin", f"refs/heads/{LEASE_BRANCH}:refs/remotes/origin/{LEASE_BRANCH}"):
            raise RuntimeError(f"Disallowed git fetch invocation in lease manager: {list(argv)!r}")
    elif cmd == "checkout":
        allowed_checkout = (
            argv == ("checkout", "-B", LEASE_BRANCH, f"refs/remotes/origin/{LEASE_BRANCH}")
            or argv == ("checkout", "--orphan", LEASE_BRANCH)
            or (len(argv) == 3 and argv[1] == "--orphan" and _ORPHAN_INIT_BRANCH_RE.fullmatch(argv[2]) is not None)
        )
        if not allowed_checkout:
            raise RuntimeError(f"Disallowed git checkout invocation in lease manager: {list(argv)!r}")
    elif cmd == "init":
        if argv != ("init", "-b", LEASE_BRANCH):
            raise RuntimeError(f"Disallowed git init invocation in lease manager: {list(argv)!r}")
    elif cmd not in _ALLOWED_NON_PUSH_GIT_SUBCOMMANDS:
        raise RuntimeError(f"Disallowed git subcommand in lease manager: {cmd!r}")
    return subprocess.run(
        ["git", *argv],
        cwd=str(cwd),
        env=_clean_git_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _git_checked(args: Sequence[str], *, cwd: Path, timeout: int = 60) -> str:
    res = _run_git(args, cwd=cwd, timeout=timeout)
    if res.returncode != 0:
        detail = _sanitize_error_text(res.stderr or res.stdout)
        raise RuntimeError(f"git {' '.join(args[:2])} failed (rc={res.returncode}): {detail}")
    return res.stdout


def _copy_origin_auth_config(auth_source_repo: Path, leases_dir: Path) -> None:
    """Copy `http.*.extraheader` entries from an actions/checkout workspace into the isolated lease repo."""
    res = _run_git(["config", "--get-regexp", r"^http\..*\.extraheader$"], cwd=auth_source_repo)
    if res.returncode != 0 or not res.stdout.strip():
        return
    # Clear any prior extraheaders in leases_dir before copying cleanly.
    existing = _run_git(["config", "--local", "--name-only", "--get-regexp", r"^http\..*\.extraheader$"], cwd=leases_dir)
    if existing.returncode == 0:
        for key in dict.fromkeys(line.strip() for line in existing.stdout.splitlines() if line.strip()):
            _run_git(["config", "--local", "--unset-all", key], cwd=leases_dir)
    for line in res.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split(" ", 1)
        if len(parts) == 2:
            _git_checked(["config", "--local", "--add", parts[0], parts[1]], cwd=leases_dir)


def _validate_safe_lease_dir(
    leases_dir: Path | str,
    *,
    auth_source_repo: Path | str | None = None,
    require_initialized: bool = False,
) -> Path:
    """Reject symlinks, protected/auth overlaps, nonempty uninitialized dirs, and unrelated git repos."""
    raw_path = Path(leases_dir)
    if raw_path.is_symlink():
        raise ValueError(f"Refusing symlink leases_dir: {raw_path}")
    raw_abs = raw_path.absolute()
    ro_roots = tuple(p.resolve() for p in _PROTECTED_HISTORICAL_RO_ROOTS)
    for comp in (*reversed(raw_abs.parents), raw_abs):
        comp_r = comp.resolve()
        for ro in ro_roots:
            if comp_r.is_relative_to(ro):
                raise ValueError(f"Refusing leases_dir traversing protected read-only path {ro}: {raw_path}")
    ldir = raw_path.resolve()
    if ldir == ldir.parent:
        raise ValueError(f"Refusing filesystem root as leases_dir: {ldir}")

    protected_roots: list[Path] = [Path(__file__).resolve().parents[2], *ro_roots]
    if auth_source_repo is not None:
        protected_roots.append(Path(auth_source_repo).resolve())
    for root in protected_roots:
        if ldir == root or ldir.is_relative_to(root) or root.is_relative_to(ldir):
            raise ValueError(f"Refusing leases_dir overlapping protected/source path {root}: {ldir}")

    if ldir.exists() and not ldir.is_dir():
        raise ValueError(f"Refusing non-directory leases_dir: {ldir}")

    git_entry = ldir / ".git"
    sentinel = git_entry / _LEASE_REPO_SENTINEL_NAME
    if git_entry.exists() or git_entry.is_symlink():
        if git_entry.is_symlink() or not git_entry.is_dir():
            raise ValueError(f"Refusing lease repo with non-directory or symlink .git: {ldir}")
        if not sentinel.is_file() or sentinel.is_symlink():
            raise ValueError(
                f"Refusing unrelated or unverified git repository as leases_dir (missing sentinel): {ldir}"
            )
        try:
            marker = json.loads(sentinel.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt lease repository sentinel in {ldir}: {exc}") from None
        if (
            not isinstance(marker, dict)
            or marker.get("schema_version") != LEASE_SCHEMA_VERSION
            or marker.get("branch") != LEASE_BRANCH
        ):
            raise ValueError(f"Invalid lease repository sentinel metadata in {ldir}")
        branches_res = _run_git(["for-each-ref", "--format=%(refname:short)", "refs/heads"], cwd=ldir)
        if branches_res.returncode != 0:
            raise ValueError(f"Unable to inspect branches in leases_dir {ldir}")
        local_branches = [ln.strip() for ln in branches_res.stdout.splitlines() if ln.strip()]
        bad_branches = [br for br in local_branches if br in FORBIDDEN_LEASE_BRANCHES or br != LEASE_BRANCH]
        if bad_branches:
            raise ValueError(
                f"Refusing lease repo with unexpected local branches {bad_branches!r}: {ldir}"
            )
    else:
        if require_initialized:
            raise ValueError(f"Refusing destructive sync on uninitialized leases_dir: {ldir}")
        if ldir.exists() and any(ldir.iterdir()):
            raise ValueError(f"Refusing to initialize lease repo in nonempty uninitialized directory: {ldir}")
    return ldir


def _write_lease_repo_sentinel(ldir: Path) -> None:
    sentinel = ldir / ".git" / _LEASE_REPO_SENTINEL_NAME
    payload = {"schema_version": LEASE_SCHEMA_VERSION, "branch": LEASE_BRANCH}
    sentinel.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def init_isolated_lease_repo(
    leases_dir: Path | str,
    *,
    remote_url: str | None = None,
    auth_source_repo: Path | str | None = None,
    branch: str = LEASE_BRANCH,
) -> Path:
    """Initialize a standalone isolated git repository dedicated solely to `blind-test-leases`."""
    _validate_lease_branch(branch)
    src_repo = Path(auth_source_repo).resolve() if auth_source_repo is not None else None
    ldir = _validate_safe_lease_dir(leases_dir, auth_source_repo=src_repo, require_initialized=False)
    ldir.mkdir(parents=True, exist_ok=True)

    if remote_url is None and src_repo is not None:
        remote_url = _git_checked(["remote", "get-url", "origin"], cwd=src_repo).strip()

    if not (ldir / ".git").exists():
        _git_checked(["init", "-b", branch], cwd=ldir)
        _write_lease_repo_sentinel(ldir)
    _git_checked(["config", "--local", "user.name", "github-actions[bot]"], cwd=ldir)
    _git_checked(
        ["config", "--local", "user.email", "41898282+github-actions[bot]@users.noreply.github.com"],
        cwd=ldir,
    )
    if remote_url is not None:
        rem = _run_git(["remote", "get-url", "origin"], cwd=ldir)
        if rem.returncode == 0:
            if rem.stdout.strip() != remote_url:
                _git_checked(["remote", "set-url", "origin", remote_url], cwd=ldir)
        else:
            _git_checked(["remote", "add", "origin", remote_url], cwd=ldir)
    if src_repo is not None:
        _copy_origin_auth_config(src_repo, ldir)
    return ldir


def _remote_branch_exists(leases_dir: Path, branch: str) -> bool:
    out = _git_checked(["ls-remote", "--heads", "origin", f"refs/heads/{branch}"], cwd=leases_dir)
    return bool(out.strip())


def sync_lease_repo(
    leases_dir: Path | str,
    *,
    remote_url: str | None = None,
    auth_source_repo: Path | str | None = None,
    branch: str = LEASE_BRANCH,
) -> bool:
    """Sync isolated `leases_dir` strictly to `origin/blind-test-leases` (or clean orphan if absent).

    Returns `True` if `origin/blind-test-leases` already exists on remote, `False` if starting fresh orphan.
    """
    b = _validate_lease_branch(branch)
    ldir = init_isolated_lease_repo(
        leases_dir, remote_url=remote_url, auth_source_repo=auth_source_repo, branch=b
    )
    # Positively verify dedicated lease-repo identity before any destructive reset/clean/deletion.
    _validate_safe_lease_dir(leases_dir, auth_source_repo=auth_source_repo, require_initialized=True)
    if _remote_branch_exists(ldir, b):
        _git_checked(
            ["fetch", "--no-tags", "origin", f"refs/heads/{b}:refs/remotes/origin/{b}"],
            cwd=ldir,
        )
        _git_checked(["checkout", "-B", b, f"refs/remotes/origin/{b}"], cwd=ldir)
        _git_checked(["reset", "--hard", f"refs/remotes/origin/{b}"], cwd=ldir)
        _git_checked(["clean", "-fd"], cwd=ldir)
        _validate_lease_tree_path(ldir)
        return True

    # Remote orphan branch does not exist yet: ensure clean unborn branch with no residual commits/files.
    head_check = _run_git(["rev-parse", "--verify", "HEAD"], cwd=ldir)
    if head_check.returncode == 0:
        tmp_orphan = f"_orphan_init_{secrets.token_hex(4)}"
        _git_checked(["checkout", "--orphan", tmp_orphan], cwd=ldir)
        _run_git(["rm", "-rf", "--ignore-unmatch", "."], cwd=ldir)
        _run_git(["branch", "-D", b], cwd=ldir)
        _git_checked(["checkout", "--orphan", b], cwd=ldir)
    else:
        _git_checked(["symbolic-ref", "HEAD", f"refs/heads/{b}"], cwd=ldir)
        _run_git(["rm", "-rf", "--cached", "--ignore-unmatch", "."], cwd=ldir)
    # Remove any leftover working-tree files outside .git
    for child in list(ldir.iterdir()):
        if child.name == ".git":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    _validate_lease_tree_path(ldir)
    return False


def _validate_lease_tree_path(leases_dir: Path, target: Path | None = None) -> Path:
    """Verify `leases_dir/leases` and optional target are non-symlink real paths strictly inside `leases_dir` and outside Historical RO roots."""
    raw_root = Path(leases_dir)
    if raw_root.is_symlink():
        raise ValueError(f"Refusing symlink leases_dir: {raw_root}")
    root_r = raw_root.resolve()
    ro_roots = tuple(p.resolve() for p in _PROTECTED_HISTORICAL_RO_ROOTS)

    def _chk_ro(p_res: Path) -> None:
        for ro in ro_roots:
            if p_res == ro or p_res.is_relative_to(ro) or ro.is_relative_to(p_res):
                raise ValueError(f"Lease tree path overlaps protected read-only root {ro}: {p_res}")

    _chk_ro(root_r)
    leases_sub = raw_root / "leases"
    if leases_sub.is_symlink():
        raise ValueError(f"Refusing symlink checked-out leases directory: {leases_sub}")
    if leases_sub.exists():
        if not leases_sub.is_dir():
            raise ValueError(f"Refusing non-directory leases path: {leases_sub}")
        sub_r = leases_sub.resolve()
        if sub_r == root_r or not sub_r.is_relative_to(root_r):
            raise ValueError(f"Checked-out leases directory escapes lease repo {root_r}: {sub_r}")
        _chk_ro(sub_r)
        if target is None:
            for ent in leases_sub.iterdir():
                if ent.is_symlink():
                    raise ValueError(f"Refusing symlink inside checked-out leases directory: {ent}")
                er = ent.resolve()
                if not er.is_relative_to(sub_r):
                    raise ValueError(f"Checked-out lease entry escapes leases dir {sub_r}: {er}")
                _chk_ro(er)
    if target is not None:
        raw_t = Path(target)
        cur = raw_t
        while True:
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink lease tree path: {cur}")
            cur_r = cur.resolve()
            if cur != raw_root and (cur_r == root_r or not cur_r.is_relative_to(root_r)):
                raise ValueError(f"Lease tree path escapes lease repo {root_r}: {cur_r}")
            _chk_ro(cur_r)
            if cur == raw_root or cur == cur.parent:
                break
            cur = cur.parent
        return raw_t.resolve()
    return leases_sub.resolve()


class _LeaseDecodeError(ValueError):
    """Malformed or non-object lease JSON."""


def _is_valid_pos_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _read_lease_file(leases_dir: Path, slot_key: str) -> dict[str, Any] | None:
    if "/" in slot_key or "\\" in slot_key or ".." in slot_key:
        raise ValueError(f"Unsafe slot_key: {slot_key!r}")
    p = leases_dir / lease_relpath(slot_key)
    _validate_lease_tree_path(leases_dir, p)
    if not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise _LeaseDecodeError(f"Invalid lease JSON for {slot_key!r}: {exc}") from exc
    if not isinstance(obj, dict):
        raise _LeaseDecodeError(f"Invalid lease JSON object for {slot_key!r}: got {type(obj).__name__}")
    return obj


def _write_lease_file_atomic(leases_dir: Path, slot_key: str, payload: Mapping[str, Any]) -> Path:
    if "/" in slot_key or "\\" in slot_key or ".." in slot_key:
        raise ValueError(f"Unsafe slot_key: {slot_key!r}")
    p = leases_dir / lease_relpath(slot_key)
    safe_p = _validate_lease_tree_path(leases_dir, p)
    safe_p.parent.mkdir(parents=True, exist_ok=True)
    _validate_lease_tree_path(leases_dir, p)
    raw = json.dumps(dict(payload), indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".lease_", suffix=".tmp", dir=str(safe_p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
        os.replace(tmp_name, safe_p)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return safe_p


def prune_old_leases(
    leases_dir: Path,
    *,
    now_utc: dt.datetime,
    retention_days: int = LEASE_RETENTION_DAYS,
    keep_slot_key: str | None = None,
) -> list[str]:
    """Delete lease JSON files older than `retention_days` from the isolated lease worktree."""
    ldir = _validate_lease_tree_path(leases_dir)
    if not ldir.is_dir():
        return []
    cutoff = now_utc - dt.timedelta(days=int(retention_days))
    pruned: list[str] = []
    for path in sorted(ldir.glob("*.json")):
        if keep_slot_key and path.name == f"{keep_slot_key}.json":
            continue
        safe_path = _validate_lease_tree_path(leases_dir, path)
        file_ts: dt.datetime | None = None
        try:
            data = json.loads(safe_path.read_text(encoding="utf-8"))
            ts_str = (data.get("completed_utc") or data.get("claimed_utc")) if isinstance(data, dict) else None
            if isinstance(ts_str, str) and ts_str:
                file_ts = parse_utc(ts_str)
        except Exception:
            file_ts = None
        if file_ts is None:
            m = _SLOT_KEY_DATE_RE.match(safe_path.name)
            if m:
                ymd, hh = m.group(1), m.group(2)
                file_ts = dt.datetime(
                    int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]), int(hh), 0, 0, tzinfo=dt.timezone.utc
                )
        if file_ts is not None and file_ts < cutoff:
            safe_path.unlink()
            pruned.append(f"leases/{safe_path.name}")
    return pruned


def _commit_and_cas_push(
    leases_dir: Path,
    *,
    message: str,
    branch: str = LEASE_BRANCH,
) -> tuple[bool, str]:
    """Commit lease changes and push strictly fast-forward to `refs/heads/blind-test-leases`."""
    b = _validate_lease_branch(branch)
    _git_checked(["add", "-A", "leases"], cwd=leases_dir)
    st = _git_checked(["status", "--porcelain"], cwd=leases_dir)
    if st.strip():
        _git_checked(["commit", "-m", message], cwd=leases_dir)
    push = _run_git(["push", "origin", f"HEAD:refs/heads/{b}"], cwd=leases_dir)
    if push.returncode == 0:
        return True, ""
    return False, _sanitize_error_text(push.stderr or push.stdout)


def _build_lease_record(
    *,
    slot_key: str,
    nominal_init_utc: dt.datetime,
    wave: str,
    cutoff_channel: str,
    cutoff_utc: dt.datetime | None,
    status: str,
    trigger_tier: str,
    lease_token: str,
    coordinator_run_id: int | None,
    worker_run_id: int | None,
    claimed_utc: dt.datetime,
    lease_expires_utc: dt.datetime,
    completed_utc: dt.datetime | None = None,
    outcome: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": LEASE_SCHEMA_VERSION,
        "slot_key": slot_key,
        "nominal_init_utc": format_utc(nominal_init_utc),
        "wave": wave,
        "cutoff_channel": cutoff_channel,
        "cutoff_utc": format_utc(cutoff_utc) if cutoff_utc is not None else None,
        "status": status,
        "trigger_tier": trigger_tier,
        "lease_token": lease_token,
        "coordinator_run_id": int(coordinator_run_id) if coordinator_run_id is not None else None,
        "worker_run_id": int(worker_run_id) if worker_run_id is not None else None,
        "claimed_utc": format_utc(claimed_utc),
        "lease_expires_utc": format_utc(lease_expires_utc),
        "completed_utc": format_utc(completed_utc) if completed_utc is not None else None,
        "outcome": outcome,
    }


def _jitter_sleep(attempt: int, base_s: float) -> None:
    if base_s <= 0:
        return
    delay = base_s * (attempt + 1) * random.uniform(0.5, 1.5)
    time.sleep(delay)


def acquire_slot_lease(
    leases_dir: Path | str,
    *,
    nominal_init_utc: dt.datetime | str,
    wave: str,
    trigger_tier: str = "tier1_coordinator",
    coordinator_run_id: int | None = None,
    worker_run_id: int | None = None,
    remote_url: str | None = None,
    auth_source_repo: Path | str | None = None,
    now_fn: Callable[[], dt.datetime] = utc_now,
    max_retries: int = 3,
    retry_sleep_s: float = 0.25,
    prune_retention_days: int = LEASE_RETENTION_DAYS,
    branch: str = LEASE_BRANCH,
    _before_push_hook: Callable[[int, Path], None] | None = None,
) -> dict[str, Any]:
    """Atomically claim `(nominal_init_utc, wave)` via fast-forward CAS on `blind-test-leases`.

    Handles:
    - Initial orphan branch creation and concurrent bootstrap races.
    - Unexpired `claimed` lease or terminal status (`completed`, `failed_l7`, `missed_cutoff_post_lease`) -> clean skip (`acquired=False`).
    - Stale lease TTL recovery (`status == "claimed"` and `now_utc > lease_expires_utc`) -> CAS steal with fresh `lease_token`.
    - Retryable prior failure (`dispatch_failed`, `failed_transient`) -> CAS re-claim with fresh `lease_token`.
    - Automatic 14-day lease JSON pruning.
    """
    b = _validate_lease_branch(branch)
    if trigger_tier not in VALID_TRIGGER_TIERS:
        raise ValueError(f"Invalid trigger_tier={trigger_tier!r}; expected one of {VALID_TRIGGER_TIERS}")
    if wave not in WAVE_METADATA:
        raise ValueError(f"Unsupported wave={wave!r}")

    channel, ttl_min = WAVE_METADATA[wave]
    init_dt = parse_utc(nominal_init_utc)
    if wave == "collect-obs":
        init_dt = init_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    slot_key = build_slot_key(init_dt, wave)
    ldir = _validate_safe_lease_dir(leases_dir, auth_source_repo=auth_source_repo, require_initialized=False)

    latest_existing: dict[str, Any] | None = None
    last_push_err = ""
    last_attempted_token: str | None = None
    _ar = lambda acq, act, rsn, att, lse, *, inf=False, tok="", **ex: {
        "acquired": acq, "action": act, "reason": rsn, "infra_error": inf,
        "slot_key": slot_key, "lease_token": tok, "attempts": att, "lease": lse, **ex,
    }

    for attempt in range(int(max_retries) + 1):
        pre_now = parse_utc(now_fn())
        pre_ok, pre_reason, _ = check_cutoff_window(init_dt, wave, now_utc=pre_now, phase="pre_lease")
        if not pre_ok:
            return _ar(False, "skip", pre_reason, attempt + 1, latest_existing)

        try:
            sync_lease_repo(leases_dir, remote_url=remote_url, auth_source_repo=auth_source_repo, branch=b)
        except Exception as exc:
            return _ar(False, "error", "infra_error", attempt + 1, latest_existing, inf=True, push_error=_sanitize_error_text(str(exc)))

        # Sample UTC wall clock AFTER Git synchronization so sync latency cannot authorize a past-cutoff claim.
        now = parse_utc(now_fn())
        allowed, win_reason, cutoff_dt = check_cutoff_window(init_dt, wave, now_utc=now, phase="pre_lease")
        if not allowed:
            return _ar(False, "skip", win_reason, attempt + 1, latest_existing)

        try:
            existing = _read_lease_file(ldir, slot_key)
        except _LeaseDecodeError as exc:
            return _ar(False, "error", "infra_error", attempt + 1, latest_existing, inf=True, push_error=_sanitize_error_text(str(exc)))
        latest_existing = existing

        claim_reason = "claimed"
        if existing is not None:
            ex_status = str(existing.get("status", ""))
            if ex_status in TERMINAL_LEASE_STATUSES:
                return _ar(False, "skip", f"already_{ex_status}", attempt + 1, existing)
            if ex_status == "claimed":
                exp_raw, tok_raw = existing.get("lease_expires_utc"), existing.get("lease_token")
                if isinstance(tok_raw, str) and tok_raw.strip() and isinstance(exp_raw, str) and exp_raw.strip():
                    try:
                        exp_dt = parse_utc(exp_raw)
                    except (ValueError, OverflowError, TypeError):
                        exp_dt = None
                    if exp_dt is not None and now <= exp_dt:
                        return _ar(False, "skip", "already_claimed", attempt + 1, existing)
                claim_reason = "stolen_expired_lease"
            elif ex_status in RETRYABLE_LEASE_STATUSES:
                claim_reason = f"reclaimed_after_{ex_status}"

        token = secrets.token_hex(16)
        last_attempted_token = token
        new_lease = _build_lease_record(
            slot_key=slot_key, nominal_init_utc=init_dt, wave=wave, cutoff_channel=channel, cutoff_utc=cutoff_dt,
            status="claimed", trigger_tier=trigger_tier, lease_token=token, coordinator_run_id=coordinator_run_id,
            worker_run_id=worker_run_id, claimed_utc=now, lease_expires_utc=now + dt.timedelta(minutes=ttl_min),
            completed_utc=None, outcome=None,
        )
        _write_lease_file_atomic(ldir, slot_key, new_lease)
        pruned = prune_old_leases(ldir, now_utc=now, retention_days=prune_retention_days, keep_slot_key=slot_key)
        if _before_push_hook is not None:
            _before_push_hook(attempt, ldir)

        ok, err = _commit_and_cas_push(ldir, message=f"lease({slot_key}): {claim_reason} ({trigger_tier})", branch=b)
        if ok:
            return _ar(True, "claimed", claim_reason, attempt + 1, new_lease, tok=token, pruned_files=pruned)
        last_push_err = err
        if not _is_cas_ref_contention(err):
            return _ar(False, "error", "infra_error", attempt + 1, latest_existing, inf=True, push_error=err)
        if attempt < int(max_retries):
            _jitter_sleep(attempt, retry_sleep_s)

    # Final fresh sync after retry exhaustion: ONLY return clean skip if a legitimate
    # competing unexpired claim or terminal record is positively proven on remote; else infra_error=True!
    try:
        sync_lease_repo(leases_dir, remote_url=remote_url, auth_source_repo=auth_source_repo, branch=b)
    except Exception as exc:
        return _ar(False, "error", "infra_error", int(max_retries) + 1, latest_existing, inf=True, push_error=_sanitize_error_text(str(exc)))
    now_final = parse_utc(now_fn())
    try:
        final_existing = _read_lease_file(ldir, slot_key)
    except Exception:
        final_existing = None
    clean_skip, skip_reason = _classify_post_exhaustion_lease(final_existing, now=now_final, own_token=last_attempted_token)
    if clean_skip:
        return _ar(False, "skip", skip_reason, int(max_retries) + 1, final_existing, push_error=last_push_err)
    return _ar(False, "error", "cas_contention_exhausted", int(max_retries) + 1, final_existing, inf=True, push_error=last_push_err)


def _classify_post_exhaustion_lease(
    final_rec: Any,
    *,
    now: dt.datetime,
    own_token: str | None = None,
) -> tuple[bool, str]:
    """Shared A-R4 P1-01 post-CAS-exhaustion classifier for acquire and verify.

    Clears `infra_error=True` ONLY when fresh sync positively proves EITHER:
      (a) a terminal record (`status in TERMINAL_LEASE_STATUSES`), OR
      (b) a valid, unexpired competing claim (`status == "claimed"`, non-empty `lease_token`
          distinct from `own_token`, and `lease_expires_utc > now` / `now <= exp_dt`).
    Missing, empty/malformed, retryable, expired, or same-token records ALWAYS preserve `infra_error=True`.
    """
    if not isinstance(final_rec, dict) or not final_rec:
        return False, "cas_contention_exhausted"
    st = final_rec.get("status")
    if isinstance(st, str) and st in TERMINAL_LEASE_STATUSES:
        return True, f"already_{st}"
    if st == "claimed":
        rec_token_raw = final_rec.get("lease_token")
        exp_raw = final_rec.get("lease_expires_utc")
        rec_token = rec_token_raw.strip() if isinstance(rec_token_raw, str) else ""
        if rec_token and isinstance(exp_raw, str) and exp_raw.strip():
            try:
                exp_dt = parse_utc(exp_raw)
            except (ValueError, OverflowError, TypeError):
                return False, "cas_contention_exhausted"
            own_norm = None if own_token is None else str(own_token).strip()
            is_competing = (own_norm is None) or (rec_token != own_norm)
            if is_competing and now <= exp_dt:
                return True, "already_claimed"
    return False, "cas_contention_exhausted"


def _update_lease_cas(
    leases_dir: Path | str,
    *,
    slot_key: str,
    expected_token: str,
    mutator: Callable[[dict[str, Any], dt.datetime], tuple[bool, str, dict[str, Any]]],
    commit_label: str,
    remote_url: str | None = None,
    auth_source_repo: Path | str | None = None,
    now_fn: Callable[[], dt.datetime] = utc_now,
    max_retries: int = 3,
    retry_sleep_s: float = 0.25,
    branch: str = LEASE_BRANCH,
) -> dict[str, Any]:
    b = _validate_lease_branch(branch)
    ldir = _validate_safe_lease_dir(leases_dir, auth_source_repo=auth_source_repo, require_initialized=False)
    last_err = ""

    for attempt in range(int(max_retries) + 1):
        try:
            sync_lease_repo(leases_dir, remote_url=remote_url, auth_source_repo=auth_source_repo, branch=b)
        except Exception as exc:
            return {
                "updated": False,
                "reason": "infra_error",
                "infra_error": True,
                "slot_key": slot_key,
                "push_error": _sanitize_error_text(str(exc)),
                "lease": None,
            }
        # Sample UTC wall clock AFTER Git synchronization so sync latency cannot bypass expiry/cutoff checks.
        now = parse_utc(now_fn())
        try:
            existing = _read_lease_file(ldir, slot_key)
        except _LeaseDecodeError as exc:
            return {"updated": False, "reason": "infra_error", "infra_error": True, "slot_key": slot_key, "push_error": _sanitize_error_text(str(exc)), "lease": None}
        if existing is None:
            return {"updated": False, "reason": "lease_not_found", "infra_error": False, "slot_key": slot_key, "lease": None}
        if str(existing.get("lease_token", "")) != str(expected_token):
            return {
                "updated": False,
                "reason": "lease_token_mismatch",
                "infra_error": False,
                "slot_key": slot_key,
                "lease": existing,
            }
        should_write, reason, updated = mutator(dict(existing), now)
        if not should_write:
            return {"updated": False, "reason": reason, "infra_error": False, "slot_key": slot_key, "lease": updated}
        _write_lease_file_atomic(ldir, slot_key, updated)
        ok, err = _commit_and_cas_push(ldir, message=f"lease({slot_key}): {commit_label}", branch=b)
        if ok:
            return {"updated": True, "reason": reason, "infra_error": False, "slot_key": slot_key, "lease": updated}
        last_err = err
        if not _is_cas_ref_contention(err):
            return {
                "updated": False,
                "reason": "infra_error",
                "infra_error": True,
                "slot_key": slot_key,
                "push_error": err,
                "lease": existing,
            }
        if attempt < int(max_retries):
            _jitter_sleep(attempt, retry_sleep_s)

    try:
        sync_lease_repo(leases_dir, remote_url=remote_url, auth_source_repo=auth_source_repo, branch=b)
    except Exception as exc:
        return {
            "updated": False,
            "reason": "infra_error",
            "infra_error": True,
            "slot_key": slot_key,
            "push_error": _sanitize_error_text(str(exc)),
            "lease": None,
        }
    now_final = parse_utc(now_fn())
    try:
        final_lease = _read_lease_file(ldir, slot_key)
    except Exception:
        final_lease = None
    return {
        "updated": False,
        "reason": "cas_contention_exhausted",
        "infra_error": True,
        "slot_key": slot_key,
        "push_error": last_err,
        "final_now_utc": now_final.isoformat().replace("+00:00", "Z"),
        "lease": final_lease,
    }


def verify_slot_lease(
    leases_dir: Path | str,
    *,
    nominal_init_utc: dt.datetime | str,
    wave: str,
    lease_token: str,
    worker_run_id: int | None = None,
    mode: str = "pre_exec",
    remote_url: str | None = None,
    auth_source_repo: Path | str | None = None,
    now_fn: Callable[[], dt.datetime] = utc_now,
    max_retries: int = 3,
    retry_sleep_s: float = 0.25,
    branch: str = LEASE_BRANCH,
) -> dict[str, Any]:
    """Post-setup lease verification (`pre_exec`) OR pre-publication ownership fence (`publish_fence`).

    - `pre_exec`:
      * Rejects non-`claimed` status, token mismatch, `worker_run_id` conflict, and expired leases
        (`now > lease_expires_utc`, `status="lease_expired"`).
      * Re-checks the cutoff window AFTER Git sync & runner setup (`missed_cutoff_post_lease`).
      * On `proceed=True`, binds `worker_run_id` and renews `lease_expires_utc = now + ttl` via CAS.
    - `publish_fence`:
      * Re-verifies active `status == "claimed"`, matching `lease_token`, matching `worker_run_id`,
        and unexpired `now <= lease_expires_utc` WITHOUT re-rejecting a harvest that legally finished
        right before cutoff and is now publishing to `blind-test-ledger`.
    """
    b = _validate_lease_branch(branch)
    if mode not in VALID_VERIFY_MODES:
        raise ValueError(f"Unsupported verify mode={mode!r}; expected one of {VALID_VERIFY_MODES}")
    if wave not in WAVE_METADATA:
        raise ValueError(f"Unsupported wave={wave!r}")
    _, ttl_min = WAVE_METADATA[wave]
    init_dt = parse_utc(nominal_init_utc)
    if wave == "collect-obs":
        init_dt = init_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    slot_key = build_slot_key(init_dt, wave)
    _validate_safe_lease_dir(leases_dir, auth_source_repo=auth_source_repo, require_initialized=False)

    if not lease_token:
        return {
            "proceed": False,
            "status": "missing_lease_token",
            "infra_error": False,
            "slot_key": slot_key,
            "mode": mode,
            "lease": None,
        }

    verdict: dict[str, Any] = {}

    def _mutate(rec: dict[str, Any], now: dt.datetime) -> tuple[bool, str, dict[str, Any]]:
        st = str(rec.get("status", ""))
        if st != "claimed":
            verdict["proceed"] = False
            verdict["status"] = f"lease_not_claimed:{st}"
            return False, verdict["status"], rec

        existing_worker = rec.get("worker_run_id")
        if (worker_run_id is not None and not _is_valid_pos_int(worker_run_id)) or (existing_worker is not None and not _is_valid_pos_int(existing_worker)):
            verdict["proceed"], verdict["status"] = False, "worker_run_id_invalid"
            return False, "worker_run_id_invalid", rec
        if existing_worker is not None and (worker_run_id is None or existing_worker != worker_run_id):
            st_err = "worker_run_id_required" if (mode == "publish_fence" and worker_run_id is None) else "worker_run_id_conflict"
            verdict["proceed"], verdict["status"] = False, st_err
            return False, st_err, rec

        exp_raw = rec.get("lease_expires_utc")
        if not isinstance(exp_raw, str) or not exp_raw.strip():
            verdict["proceed"] = False
            verdict["status"] = "lease_expired"
            return False, "lease_expired", rec
        try:
            exp_dt = parse_utc(exp_raw)
        except (ValueError, OverflowError, TypeError):
            verdict["proceed"] = False
            verdict["status"] = "lease_expired"
            return False, "lease_expired", rec
        if now > exp_dt:
            verdict["proceed"] = False
            verdict["status"] = "lease_expired"
            return False, "lease_expired", rec

        if mode == "publish_fence":
            if worker_run_id is None:
                verdict["proceed"] = False
                verdict["status"] = "worker_run_id_required"
                return False, "worker_run_id_required", rec
            if existing_worker is None:
                verdict["proceed"] = False
                verdict["status"] = "worker_not_bound"
                return False, "worker_not_bound", rec
            if existing_worker != worker_run_id:
                verdict["proceed"] = False
                verdict["status"] = "worker_run_id_conflict"
                return False, "worker_run_id_conflict", rec
            verdict["proceed"] = True
            verdict["status"] = "publish_fence_ok"
            return False, "publish_fence_ok", rec

        allowed, win_reason, _ = check_cutoff_window(init_dt, wave, now_utc=now, phase="post_lease")
        if not allowed:
            verdict["proceed"] = False
            verdict["status"] = win_reason
            if win_reason == "missed_cutoff_post_lease":
                rec["status"] = "missed_cutoff_post_lease"
                if worker_run_id is not None:
                    rec["worker_run_id"] = int(worker_run_id)
                rec["completed_utc"] = format_utc(now)
                rec["outcome"] = "missed_cutoff_post_lease"
                return True, "missed_cutoff_post_lease", rec
            return False, win_reason, rec

        verdict["proceed"] = True
        verdict["status"] = "verified"
        changed = False
        if worker_run_id is not None and rec.get("worker_run_id") != int(worker_run_id):
            rec["worker_run_id"] = int(worker_run_id)
            changed = True
        new_exp = format_utc(now + dt.timedelta(minutes=ttl_min))
        if new_exp != rec.get("lease_expires_utc"):
            rec["lease_expires_utc"] = new_exp
            changed = True
        if changed:
            return True, "worker_bound_and_renewed", rec
        return False, "verified", rec

    res = _update_lease_cas(
        leases_dir, slot_key=slot_key, expected_token=lease_token, mutator=_mutate,
        commit_label=f"verify:{mode}", remote_url=remote_url, auth_source_repo=auth_source_repo,
        now_fn=now_fn, max_retries=max_retries, retry_sleep_s=retry_sleep_s, branch=b,
    )
    _vr = lambda pr, st, lse, *, inf=False, **ex: {"proceed": pr, "status": st, "infra_error": inf, "slot_key": slot_key, "mode": mode, "lease": lse, **ex}
    if res["reason"] == "cas_contention_exhausted":
        final_rec = res.get("lease")
        final_now = parse_utc(res["final_now_utc"]) if res.get("final_now_utc") else parse_utc(now_fn())
        clean_skip, skip_reason = _classify_post_exhaustion_lease(final_rec, now=final_now, own_token=lease_token)
        if clean_skip:
            return _vr(False, skip_reason, final_rec)
        return _vr(False, "cas_contention_exhausted", final_rec, inf=True, push_error=res.get("push_error", ""))
    if res.get("infra_error") or res["reason"] == "infra_error":
        return _vr(False, "infra_error", res.get("lease"), inf=True, push_error=res.get("push_error", ""))
    if res["reason"] in ("lease_not_found", "lease_token_mismatch"):
        return _vr(False, res["reason"], res.get("lease"))
    return _vr(bool(verdict.get("proceed", False)), str(verdict.get("status", res["reason"])), res.get("lease"), lease_updated=bool(res["updated"]))


def complete_slot_lease(
    leases_dir: Path | str,
    *,
    nominal_init_utc: dt.datetime | str,
    wave: str,
    lease_token: str,
    status: str,
    worker_run_id: int | None = None,
    outcome: str | None = None,
    remote_url: str | None = None,
    auth_source_repo: Path | str | None = None,
    now_fn: Callable[[], dt.datetime] = utc_now,
    max_retries: int = 3,
    retry_sleep_s: float = 0.25,
    branch: str = LEASE_BRANCH,
) -> dict[str, Any]:
    """Mark a held slot lease with its completion outcome while enforcing exclusive worker identity."""
    allowed = ALLOWED_COMPLETION_STATUSES | {"dispatch_failed"}
    if status not in allowed:
        raise ValueError(f"Unsupported completion status={status!r}; expected one of {sorted(allowed)}")
    init_dt = parse_utc(nominal_init_utc)
    if wave == "collect-obs":
        init_dt = init_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    slot_key = build_slot_key(init_dt, wave)
    _validate_safe_lease_dir(leases_dir, auth_source_repo=auth_source_repo, require_initialized=False)

    def _mutate(rec: dict[str, Any], now: dt.datetime) -> tuple[bool, str, dict[str, Any]]:
        cur_status = str(rec.get("status", ""))
        existing_worker = rec.get("worker_run_id")

        if status == "dispatch_failed":
            if cur_status in TERMINAL_LEASE_STATUSES:
                return False, "terminal_state_immutable", rec
            if existing_worker is not None:
                return False, "worker_already_bound", rec
            if worker_run_id is not None:
                return False, "dispatch_failed_coordinator_only", rec
            if cur_status != "claimed":
                return False, f"lease_not_claimed:{cur_status}", rec
            rec["status"] = status
            rec["completed_utc"] = format_utc(now)
            rec["outcome"] = outcome if outcome is not None else status
            return True, status, rec

        if worker_run_id is not None and not _is_valid_pos_int(worker_run_id):
            return False, "worker_run_id_invalid", rec
        if existing_worker is not None:
            if not _is_valid_pos_int(existing_worker):
                return False, "worker_run_id_invalid", rec
            if worker_run_id is None:
                return False, "worker_run_id_required", rec
            if existing_worker != worker_run_id:
                return False, "worker_run_id_conflict", rec

        if cur_status in TERMINAL_LEASE_STATUSES:
            if cur_status == status:
                return False, "already_terminal_same", rec
            return False, "terminal_state_immutable", rec

        if cur_status != "claimed":
            return False, f"lease_not_claimed:{cur_status}", rec

        rec["status"] = status
        if worker_run_id is not None and rec.get("worker_run_id") is None:
            rec["worker_run_id"] = int(worker_run_id)
        rec["completed_utc"] = format_utc(now)
        rec["outcome"] = outcome if outcome is not None else status
        return True, status, rec

    res = _update_lease_cas(
        leases_dir,
        slot_key=slot_key,
        expected_token=lease_token,
        mutator=_mutate,
        commit_label=f"complete:{status}",
        remote_url=remote_url,
        auth_source_repo=auth_source_repo,
        now_fn=now_fn,
        max_retries=max_retries,
        retry_sleep_s=retry_sleep_s,
        branch=branch,
    )
    if res["reason"] == "cas_contention_exhausted":
        final_rec = res.get("lease")
        if (
            isinstance(final_rec, dict)
            and str(final_rec.get("lease_token", "")) == str(lease_token)
            and str(final_rec.get("status", "")) == status
            and status in TERMINAL_LEASE_STATUSES
            and (
                final_rec.get("worker_run_id") is None
                or (_is_valid_pos_int(final_rec.get("worker_run_id")) and _is_valid_pos_int(worker_run_id) and final_rec["worker_run_id"] == worker_run_id)
            )
        ):
            return {
                "updated": False,
                "reason": "already_terminal_same",
                "infra_error": False,
                "slot_key": slot_key,
                "lease": final_rec,
            }
    return res


def dispatch_github_workflow(
    *,
    repo: str,
    workflow: str,
    ref: str,
    action: str,
    cycle_utc: str,
    lease_token: str,
    trigger_tier: str = "tier1_coordinator",
    cutoff_mode: str = "prospective_strict",
    dry_run: bool = False,
    token: str | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Trigger GitHub Actions `workflow_dispatch` using stdlib `urllib.request` (zero secrets logged)."""
    auth_token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not auth_token:
        raise MissingGitHubTokenError("Missing GITHUB_TOKEN / GH_TOKEN for workflow_dispatch")

    url = f"https://api.github.com/repos/{repo}/actions/workflows/{workflow}/dispatches"
    payload = {
        "ref": ref,
        "inputs": {
            "action": action,
            "cycle_utc": cycle_utc,
            "cutoff_mode": cutoff_mode,
            "dry_run": "true" if dry_run else "false",
            "lease_token": lease_token,
            "trigger_tier": trigger_tier,
        },
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {auth_token}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "path-clite-v221-coordinator/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status_code = int(resp.getcode())
    except urllib.error.HTTPError as exc:
        detail = _sanitize_error_text(exc.read().decode("utf-8", errors="replace")[:300])
        raise GitHubDispatchHTTPError(int(exc.code), detail) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"GitHub dispatch network error: {_sanitize_error_text(str(exc.reason))}") from None

    if status_code not in (200, 201, 202, 204):
        raise GitHubDispatchHTTPError(status_code) from None
    return {"dispatched": True, "http_status": status_code, "workflow": workflow, "action": action, "cycle_utc": cycle_utc}


def _is_uncertain_dispatch_error(exc: Exception, err_msg: str = "") -> bool:
    """Return True for ambiguous delivery outcomes (5xx, 408, timeout, transport, unclassified).

    Return False ONLY for local `MissingGitHubTokenError` or structured HTTP 4xx (excluding 408)
    on `GitHubDispatchHTTPError` / `urllib.error.HTTPError`. Free-text detail NEVER overrides.
    """
    if isinstance(exc, MissingGitHubTokenError):
        return False
    if isinstance(exc, GitHubDispatchHTTPError):
        return not (400 <= exc.status_code < 500 and exc.status_code != 408)
    if isinstance(exc, urllib.error.HTTPError):
        try:
            code = int(exc.code)
        except (TypeError, ValueError):
            return True
        return not (400 <= code < 500 and code != 408)
    return True


def run_coordinator_tick(
    leases_dir: Path | str,
    *,
    ledger_chain_path: Path | str | None = None,
    remote_url: str | None = None,
    auth_source_repo: Path | str | None = None,
    now_fn: Callable[[], dt.datetime] = utc_now,
    coordinator_run_id: int | None = None,
    dry_run: bool = False,
    dispatch_github: bool = False,
    github_repo: str = DEFAULT_GITHUB_REPO,
    worker_workflow: str = DEFAULT_WORKER_WORKFLOW,
    worker_ref: str = DEFAULT_WORKER_REF,
    dispatcher: Callable[..., dict[str, Any]] | None = None,
    max_retries: int = 3,
    retry_sleep_s: float = 0.25,
    prune_retention_days: int = LEASE_RETENTION_DAYS,
    branch: str = LEASE_BRANCH,
) -> dict[str, Any]:
    """Execute one stateless Tier 1 coordinator reconciliation tick."""
    b = _validate_lease_branch(branch)
    now = parse_utc(now_fn())
    sealed_ids = read_sealed_prospective_ids(ledger_chain_path)
    open_slots = evaluate_open_slots(now, ledger_sealed_ids=sealed_ids)

    ldir = _validate_safe_lease_dir(leases_dir, auth_source_repo=auth_source_repo, require_initialized=False)
    if dry_run:
        # Read-only inspection if remote is available; NEVER commits or pushes.
        existing_map: dict[str, Any] = {}
        sync_error: str | None = None
        try:
            synced = remote_url is not None or auth_source_repo is not None or (ldir / ".git").exists()
            if synced:
                sync_lease_repo(leases_dir, remote_url=remote_url, auth_source_repo=auth_source_repo, branch=b)
            if synced or (ldir / "leases").exists():
                for slot in open_slots:
                    existing_map[slot.slot_key] = _read_lease_file(ldir, slot.slot_key)
        except Exception as exc:
            sync_error = _sanitize_error_text(str(exc)) or type(exc).__name__
        return {
            "schema_version": LEASE_SCHEMA_VERSION, "tick_utc": format_utc(now), "dry_run": True,
            "sealed_prospective_count": len(sealed_ids), "open_slots": [s.to_dict() for s in open_slots],
            "actions": [
                {"slot_key": s.slot_key, "wave": s.wave, "nominal_init_utc": format_utc(s.nominal_init_utc),
                 "existing_status": (existing_map.get(s.slot_key) or {}).get("status"), "action": "dry_run_evaluate"}
                for s in open_slots
            ],
            "claimed_count": 0, "dispatched_count": 0, "skipped_count": 0,
            "dispatch_failed_count": 0, "dispatch_recovery_failed_count": 0,
            "dispatch_delivery_uncertain_count": 0, "infra_error_count": 1 if sync_error is not None else 0,
            "sync_error": sync_error,
        }

    dispatch_fn = dispatcher or dispatch_github_workflow
    actions: list[dict[str, Any]] = []
    claimed_count = dispatched_count = skipped_count = dispatch_failed_count = 0
    dispatch_recovery_failed_count = dispatch_delivery_uncertain_count = infra_error_count = 0

    for slot in open_slots:
        claim_res = acquire_slot_lease(
            leases_dir, nominal_init_utc=slot.nominal_init_utc, wave=slot.wave, trigger_tier="tier1_coordinator",
            coordinator_run_id=coordinator_run_id, remote_url=remote_url, auth_source_repo=auth_source_repo,
            now_fn=now_fn, max_retries=max_retries, retry_sleep_s=retry_sleep_s,
            prune_retention_days=prune_retention_days, branch=b,
        )
        entry: dict[str, Any] = {
            "slot_key": slot.slot_key, "wave": slot.wave, "nominal_init_utc": format_utc(slot.nominal_init_utc),
            "acquired": bool(claim_res["acquired"]), "reason": claim_res["reason"], "dispatched": False,
        }
        if claim_res.get("infra_error") or claim_res.get("reason") == "infra_error":
            infra_error_count += 1
            entry["infra_error"] = True
            if claim_res.get("push_error"):
                entry["push_error"] = claim_res["push_error"]
            actions.append(entry)
            continue
        if not claim_res["acquired"]:
            skipped_count += 1
            actions.append(entry)
            continue

        claimed_count += 1
        token = str(claim_res["lease_token"])
        entry["lease_token_prefix"] = token[:8]
        if dispatch_github:
            try:
                disp = dispatch_fn(
                    repo=github_repo, workflow=worker_workflow, ref=worker_ref, action=slot.wave,
                    cycle_utc=format_utc(slot.nominal_init_utc), lease_token=token,
                    trigger_tier="tier1_coordinator", cutoff_mode="prospective_strict", dry_run=False,
                )
                entry["dispatched"], entry["dispatch_http_status"] = True, disp.get("http_status")
                dispatched_count += 1
            except Exception as exc:
                err_msg = _sanitize_error_text(str(exc))
                uncertain = _is_uncertain_dispatch_error(exc, err_msg)
                entry["dispatched"], entry["dispatch_error"], entry["dispatch_delivery_uncertain"] = False, err_msg, uncertain
                dispatch_failed_count += 1
                if uncertain:
                    # Transport timeout / network error: GitHub may have already queued the run.
                    # Preserve the active lease until worker bind/completion or TTL expiry to avoid double-dispatch.
                    dispatch_delivery_uncertain_count += 1
                else:
                    # Confirmed dispatch rejection: immediately mark retryable and VERIFY the recovery CAS result.
                    try:
                        rec_res = complete_slot_lease(
                            leases_dir, nominal_init_utc=slot.nominal_init_utc, wave=slot.wave, lease_token=token,
                            status="dispatch_failed", outcome=f"dispatch_failed: {err_msg[:180]}",
                            remote_url=remote_url, auth_source_repo=auth_source_repo, now_fn=now_fn,
                            max_retries=max_retries, retry_sleep_s=retry_sleep_s, branch=b,
                        )
                        entry["dispatch_recovery_updated"] = bool(rec_res.get("updated"))
                        entry["dispatch_recovery_reason"] = rec_res.get("reason")
                        if not rec_res.get("updated") and rec_res.get("reason") != "already_terminal_same":
                            dispatch_recovery_failed_count += 1
                            if rec_res.get("infra_error") or rec_res.get("reason") == "infra_error":
                                infra_error_count += 1
                    except Exception as rec_exc:
                        dispatch_recovery_failed_count += 1
                        infra_error_count += 1
                        entry["dispatch_recovery_updated"] = False
                        entry["dispatch_recovery_error"] = _sanitize_error_text(str(rec_exc))
        actions.append(entry)

    return {
        "schema_version": LEASE_SCHEMA_VERSION, "tick_utc": format_utc(now), "dry_run": False,
        "sealed_prospective_count": len(sealed_ids), "open_slots": [s.to_dict() for s in open_slots],
        "actions": actions, "claimed_count": claimed_count, "dispatched_count": dispatched_count,
        "skipped_count": skipped_count, "dispatch_failed_count": dispatch_failed_count,
        "dispatch_recovery_failed_count": dispatch_recovery_failed_count,
        "dispatch_delivery_uncertain_count": dispatch_delivery_uncertain_count,
        "infra_error_count": infra_error_count,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib CLI Entrypoint (`python -B -m path_clite_v2.coordinator`)
# ---------------------------------------------------------------------------

def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw.isdigit() else None


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def register_subcommands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register coordinator & lease subcommands onto an argparse subparser collection."""
    def _add_common(p: argparse.ArgumentParser, *, slot: bool = True) -> None:
        if slot:
            p.add_argument("--leases-dir", required=True)
            p.add_argument("--cycle-utc", required=True, help="Explicit ISO UTC, YYYYMMDD_CCZ, auto, or next")
            p.add_argument("--wave", required=True)
            p.add_argument("--worker-run-id", type=int, default=None)
            p.add_argument("--remote-url", default=None)
            p.add_argument("--auth-source-repo", default=None)
            p.add_argument("--now-utc", default=None)
        p.add_argument("--max-retries", type=int, default=3)

    p_tick = sub.add_parser("coordinator-tick", help="Scan open UTC slots, claim atomic CAS leases on blind-test-leases, and optionally dispatch workers")
    p_tick.add_argument("--leases-dir", required=True, help="Isolated git directory for blind-test-leases")
    p_tick.add_argument("--ledger-chain", default=None, help="Read-only path to ledger_chain.jsonl")
    p_tick.add_argument("--remote-url", default=None, help="Git remote URL for blind-test-leases")
    p_tick.add_argument("--auth-source-repo", default=None, help="Checkout repo to copy origin URL & auth extraheader")
    p_tick.add_argument("--now-utc", default=None, help="Override UTC wall clock (testing only)")
    p_tick.add_argument("--coordinator-run-id", type=int, default=None)
    p_tick.add_argument("--dry-run", action="store_true")
    p_tick.add_argument("--dispatch-github", action="store_true")
    p_tick.add_argument("--github-repo", default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_GITHUB_REPO))
    p_tick.add_argument("--worker-workflow", default=DEFAULT_WORKER_WORKFLOW)
    p_tick.add_argument("--worker-ref", default=DEFAULT_WORKER_REF)
    _add_common(p_tick, slot=False); p_tick.set_defaults(func=_cmd_coordinator_tick)

    p_claim = sub.add_parser("claim-slot", help="Atomically claim a slot lease on blind-test-leases (used by Tier 2 / manual worker runs)")
    _add_common(p_claim)
    p_claim.add_argument("--trigger-tier", default="manual", choices=list(VALID_TRIGGER_TIERS))
    p_claim.add_argument("--coordinator-run-id", type=int, default=None)
    p_claim.set_defaults(func=_cmd_claim_slot)

    p_ver = sub.add_parser("verify-slot-lease", help="Verify held lease token and run post-lease double cutoff re-check or publish fence")
    _add_common(p_ver)
    p_ver.add_argument("--lease-token", required=True)
    p_ver.add_argument("--mode", default="pre_exec", choices=list(VALID_VERIFY_MODES))
    p_ver.set_defaults(func=_cmd_verify_slot_lease)

    p_comp = sub.add_parser("complete-slot", help="Record terminal/transient completion status for a held slot lease on blind-test-leases")
    _add_common(p_comp)
    p_comp.add_argument("--lease-token", required=True)
    p_comp.add_argument("--status", required=True, choices=sorted(ALLOWED_COMPLETION_STATUSES | {"dispatch_failed"}))
    p_comp.add_argument("--outcome", default=None)
    p_comp.set_defaults(func=_cmd_complete_slot)


def _make_now_fn(now_utc: str | None) -> Callable[[], dt.datetime]:
    if now_utc is None:
        return utc_now
    fixed = parse_utc(now_utc)
    return lambda: fixed


def _cmd_coordinator_tick(args: argparse.Namespace) -> int:
    run_id = args.coordinator_run_id if args.coordinator_run_id is not None else _env_int("GITHUB_RUN_ID")
    res = run_coordinator_tick(
        args.leases_dir, ledger_chain_path=args.ledger_chain, remote_url=args.remote_url,
        auth_source_repo=args.auth_source_repo, now_fn=_make_now_fn(args.now_utc),
        coordinator_run_id=run_id, dry_run=bool(args.dry_run), dispatch_github=bool(args.dispatch_github),
        github_repo=args.github_repo, worker_workflow=args.worker_workflow, worker_ref=args.worker_ref,
        max_retries=int(args.max_retries),
    )
    _print_json(res)
    failed = int(res.get("dispatch_failed_count", 0)) > 0 or int(res.get("dispatch_recovery_failed_count", 0)) > 0 or int(res.get("infra_error_count", 0)) > 0
    return 1 if failed else 0


def _cmd_claim_slot(args: argparse.Namespace) -> int:
    now_fn = _make_now_fn(args.now_utc)
    cycle_dt = resolve_cycle_utc_stdlib(args.cycle_utc, wave=args.wave, now_utc=now_fn())
    worker_id = args.worker_run_id if args.worker_run_id is not None else _env_int("GITHUB_RUN_ID")
    res = acquire_slot_lease(
        args.leases_dir, nominal_init_utc=cycle_dt, wave=args.wave, trigger_tier=args.trigger_tier,
        coordinator_run_id=args.coordinator_run_id, worker_run_id=worker_id, remote_url=args.remote_url,
        auth_source_repo=args.auth_source_repo, now_fn=now_fn, max_retries=int(args.max_retries),
    )
    res["resolved_cycle_utc"] = format_utc(cycle_dt)
    _print_json(res)
    return 1 if (res.get("infra_error") or res.get("reason") == "infra_error") else 0


def _cmd_verify_slot_lease(args: argparse.Namespace) -> int:
    now_fn = _make_now_fn(args.now_utc)
    cycle_dt = resolve_cycle_utc_stdlib(args.cycle_utc, wave=args.wave, now_utc=now_fn())
    worker_id = args.worker_run_id if args.worker_run_id is not None else _env_int("GITHUB_RUN_ID")
    res = verify_slot_lease(
        args.leases_dir, nominal_init_utc=cycle_dt, wave=args.wave, lease_token=args.lease_token,
        worker_run_id=worker_id, mode=args.mode, remote_url=args.remote_url,
        auth_source_repo=args.auth_source_repo, now_fn=now_fn, max_retries=int(args.max_retries),
    )
    _print_json(res)
    return 1 if (res.get("infra_error") or res.get("status") == "infra_error") else 0


def _cmd_complete_slot(args: argparse.Namespace) -> int:
    now_fn = _make_now_fn(args.now_utc)
    cycle_dt = resolve_cycle_utc_stdlib(args.cycle_utc, wave=args.wave, now_utc=now_fn())
    worker_id = args.worker_run_id if args.worker_run_id is not None else _env_int("GITHUB_RUN_ID")
    res = complete_slot_lease(
        args.leases_dir, nominal_init_utc=cycle_dt, wave=args.wave, lease_token=args.lease_token,
        status=args.status, worker_run_id=worker_id, outcome=args.outcome, remote_url=args.remote_url,
        auth_source_repo=args.auth_source_repo, now_fn=now_fn, max_retries=int(args.max_retries),
    )
    _print_json(res)
    if res.get("infra_error"):
        return 1
    return 0 if (res.get("updated") or res.get("reason") == "already_terminal_same") else 1


def _cmd_resolve_cycle(args: argparse.Namespace) -> int:
    now_fn = _make_now_fn(args.now_utc)
    cycle_dt = resolve_cycle_utc_stdlib(args.cycle_utc, wave=args.wave, now_utc=now_fn())
    print(format_utc(cycle_dt))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="path_clite_v2.coordinator",
        description="Path C-Lite v2.2.1 Stdlib-Only Stateless Slot Coordinator & CAS Lease CLI",
    )
    sub = p.add_subparsers(dest="command", required=True)
    register_subcommands(sub)

    p_rc = sub.add_parser("resolve-cycle", help="Resolve auto/next/ISO cycle_utc using pure stdlib")
    p_rc.add_argument("--cycle-utc", required=True)
    p_rc.add_argument("--wave", default=None)
    p_rc.add_argument("--now-utc", default=None)
    p_rc.set_defaults(func=_cmd_resolve_cycle)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
