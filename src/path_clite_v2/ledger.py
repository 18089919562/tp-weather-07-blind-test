"""Feature F12: Immutable Per-Cutoff Snapshot Writer & Cryptographic SHA-256 Hash-Chain Ledger.

Guarantees:
1. Immutable snapshots at `snapshots/<YYYYMMDD>_<CC>Z_<channel>_<mode>.parquet`:
   - Atomic fail-if-exists creation (`os.link`) with deterministic PK sorting & zstd Parquet.
   - Supports schema-valid 0-row snapshot when 100% of models are `cutoff_exceeded`.
   - Re-writing byte-identical content -> idempotent no-op (`already_existed=True`).
   - Any attempt to overwrite with differing bytes -> raises `SnapshotImmutabilityError` leaving original intact!
2. Append-only cryptographic ledger `ledger_chain.jsonl`:
   - Genesis `prev_chain_sha256 = "0"*64`, canonical JSON (`sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False`).
   - Enforces `verify_ledger_chain()` before appending, `issued_utc >= cutoff_utc`, monotonic non-decreasing
     `issued_utc >= prev.issued_utc`, and zero conflicting duplicates on `(cycle_utc, cutoff_channel, cutoff_mode)`.
3. Standalone tamper detector `verify_ledger_chain(...)`:
   - Detects ANY 1-byte edit to `ledger_chain.jsonl`, ANY 1-byte tamper / row edit on ANY snapshot Parquet,
     entry deletion (first, middle, or tail via `expected_head_sha256`), entry reordering, backdated `issued_utc`,
     path traversal, or cutoff/wind violation inside `prospective_strict` Parquet contents!
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from path_clite_v2.cutoff import compute_cutoff_utc
from path_clite_v2.schemas import (
    CUTOFF_CHANNELS,
    CUTOFF_MODES,
    SHADOW_FORECASTS_V2_PK,
    SHADOW_FORECASTS_V2_SCHEMA,
    LedgerIntegrityError,
    SnapshotImmutabilityError,
    assert_safe_v2_output_path,
    compute_file_sha256,
    dataframe_to_strict_arrow_table,
    format_utc_iso,
    json_sanitize,
    normalize_shadow_forecasts_v2_df,
    to_utc_ns,
    validate_parquet_contract,
)

GENESIS_PREV_SHA256: Final[str] = "0" * 64
LEDGER_V1: Final[str] = "path_clite_v2_ledger_v1"
LEDGER_V2: Final[str] = "path_clite_v2_ledger_v2"
LEDGER_SCHEMA_VERSION: Final[str] = LEDGER_V1
DEFAULT_V2_START_SEQ: Final[int] = 21
BASELINE_ANCHOR_SEQ: Final[int] = 19
BASELINE_ANCHOR_ENTRY_SHA256: Final[str] = (
    "dba76ef27a8799a1e65a7f09a8321579e96f8da5a8e451dd33f6867deb1393fd"
)
SEQ20_LIVE_ANCHOR_SEQ: Final[int] = 20
SEQ20_LIVE_ANCHOR_ENTRY_SHA256: Final[str] = (
    "7b473df1090b68bdb1785b0c9c396e9e43b5b769a67b38707aa6e4b2aa704191"
)
PRODUCTION_FLOOR_ANCHORS: Final[tuple[tuple[int, str], ...]] = (
    (BASELINE_ANCHOR_SEQ, BASELINE_ANCHOR_ENTRY_SHA256),
    (SEQ20_LIVE_ANCHOR_SEQ, SEQ20_LIVE_ANCHOR_ENTRY_SHA256),
)
TRUSTED_CHECKPOINT_SCHEMA_VERSION: Final[str] = "path_clite_v22_trusted_ledger_checkpoint_v1"

REQUIRED_LEDGER_FIELDS: Final[tuple[str, ...]] = (
    "schema_version",
    "seq",
    "prev_chain_sha256",
    "snapshot_id",
    "snapshot_relpath",
    "snapshot_sha256",
    "snapshot_bytes",
    "snapshot_rows",
    "cycle_utc",
    "cutoff_channel",
    "cutoff_utc",
    "issued_utc",
    "cutoff_mode",
    "models_included",
    "models_excluded_cutoff",
    "models_missing_other",
    "target_vars",
    "leads_hours",
    "tp07_bundle_sha256",
    "tp07_dual_head_bundle_sha256",
    "tp07_ext_t2m_bundle_sha256",
    "entry_sha256",
)
V1_LEGACY_22_KEYS: Final[frozenset[str]] = frozenset(REQUIRED_LEDGER_FIELDS)
V1_KEYS: Final[frozenset[str]] = V1_LEGACY_22_KEYS | frozenset({"models_partially_excluded_cutoff"})
V2_KEYS: Final[frozenset[str]] = V1_KEYS | frozenset({"registered_model_bundles_sha256"})
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_COUPLED_EXTREMA_PAIR_TAGS: Final[dict[str, str]] = {
    "tp08_tmax_official": "tp08_extrema_official",
    "tp08_tmin_official": "tp08_extrema_official",
    "tp085_tmax_official": "tp085_extrema_official",
    "tp085_tmin_official": "tp085_extrema_official",
}
_INPROC_LOCK_GUARD = threading.Lock()
_INPROC_RLOCKS: dict[Path, threading.RLock] = {}
_THREAD_HELD_LOCKS = threading.local()


@contextmanager
def ledger_write_lock(ledger_path: Path | str):
    """Serialize concurrent thread and process ledger/seal writers via `.ledger_chain.lock`."""
    lp = assert_safe_v2_output_path(ledger_path)
    raw_parent = Path(ledger_path).absolute().parent
    raw_lock = raw_parent / ".ledger_chain.lock"
    if raw_parent.is_symlink() or raw_lock.is_symlink():
        raise LedgerIntegrityError(f"Refusing symlink in ledger lock path: {raw_lock}")
    lock_path = assert_safe_v2_output_path(lp.parent / ".ledger_chain.lock")
    lp.parent.mkdir(parents=True, exist_ok=True)
    with _INPROC_LOCK_GUARD:
        rlock = _INPROC_RLOCKS.setdefault(lock_path, threading.RLock())
    held: dict[Path, int] | None = getattr(_THREAD_HELD_LOCKS, "counts", None)
    if held is None:
        held = {}
        _THREAD_HELD_LOCKS.counts = held
    rlock.acquire()
    try:
        depth = held.get(lock_path, 0)
        if depth > 0:
            held[lock_path] = depth + 1
            try:
                yield lock_path
            finally:
                held[lock_path] = depth
            return
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            held[lock_path] = 1
            try:
                yield lock_path
            finally:
                held.pop(lock_path, None)
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
    finally:
        rlock.release()


def _no_duplicate_keys_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        result[k] = v
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def _strict_json_loads(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_no_duplicate_keys_pairs_hook, parse_constant=_reject_json_constant)


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _validate_registered_model_bundles(
    val: Any, *, tp07_dual_sha: str | None = None, tp07_ext_sha: str | None = None,
) -> list[str]:
    field_name = "registered_model_bundles_sha256"
    if not isinstance(val, dict) or not val:
        return [f"{field_name} must be a non-empty dict"]
    errors = []
    for tag, sha in val.items():
        if not isinstance(tag, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,95}", tag):
            errors.append(f"{field_name} invalid model tag {tag!r}")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha) or sha == GENESIS_PREV_SHA256:
            errors.append(f"{field_name} invalid SHA-256 for {tag!r}")
    for tag, expected in (("tp07_round1", tp07_dual_sha), ("tp07_ext_t2m", tp07_ext_sha)):
        if expected and val.get(tag) != expected:
            errors.append(f"{field_name} mismatch with TP-0.7 bundle for {tag!r}")
    return errors


def _validate_partial_excluded_map(
    val: Any, *, included_set: set[str], excluded_set: set[str], line_no: int,
) -> list[str]:
    prefix = f"Line {line_no}: models_partially_excluded_cutoff"
    if not isinstance(val, dict):
        return [f"{prefix} must be a dict"]
    errors = []
    for tag, leads in val.items():
        if not isinstance(tag, str) or tag not in included_set or tag in excluded_set:
            errors.append(f"{prefix} model {tag!r} must be included and cannot be cutoff-excluded")
        if (
            not isinstance(leads, list)
            or not leads
            or not all(_is_strict_int(h) and h > 0 for h in leads)
            or leads != sorted(set(leads))
        ):
            errors.append(f"{prefix} invalid leads for {tag!r}: {leads!r}")
    return errors


def _assert_no_symlink_in_relpath(root: Path, rel: str) -> str | None:
    cur = root
    for part in Path(rel).parts:
        cur = cur / part
        if cur.is_symlink():
            return f"symlink forbidden in snapshot path: {cur}"
    return None


def canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    """Serialize mapping into canonical deterministic UTF-8 JSON bytes (strict RFC 8259, no NaN)."""
    clean = json_sanitize(dict(obj))
    return json.dumps(
        clean,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def compute_entry_sha256(entry_without_hash: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hash over all ledger entry fields excluding `entry_sha256`."""
    payload = {k: v for k, v in entry_without_hash.items() if k != "entry_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _passthrough_row_sha(model_tag: str, target_var: str) -> str:
    spec = {"adapter": "passthrough_v2", "model_tag": model_tag, "target_var": target_var}
    return hashlib.sha256(canonical_json_bytes(spec)).hexdigest()


def build_snapshot_id(
    cycle_utc: pd.Timestamp | str,
    cutoff_channel: str,
    cutoff_mode: str,
) -> str:
    """Build canonical `<YYYYMMDD>_<CC>Z_<channel>_<mode>` snapshot identifier."""
    ts = to_utc_ns(cycle_utc)
    if pd.isna(ts):
        raise ValueError(f"Invalid cycle_utc={cycle_utc!r}")
    ch = str(cutoff_channel).strip().lower()
    mode = str(cutoff_mode).strip().lower()
    if ch not in CUTOFF_CHANNELS:
        raise ValueError(f"Invalid cutoff_channel={cutoff_channel!r}")
    if mode not in CUTOFF_MODES:
        raise ValueError(f"Invalid cutoff_mode={cutoff_mode!r}")
    return f"{ts.strftime('%Y%m%d')}_{ts.strftime('%H')}Z_{ch}_{mode}"


@dataclass(frozen=True)
class SnapshotWriteResult:
    snapshot_id: str
    path: Path
    relpath: str
    sha256: str
    n_bytes: int
    n_rows: int
    already_existed: bool

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize(asdict(self))


def _validate_prospective_rows(
    df: pd.DataFrame, cutoff: pd.Timestamp, *, strict_post_issued: bool = False,
) -> str | None:
    """Return the first violation, preserving the legacy valid-time diagnostic."""
    valid = to_utc_ns(df["forecast_valid_time_utc"])
    if valid.isna().any() or (valid <= cutoff).any():
        return "prospective_strict has missing valid time or forecast_valid_time_utc <= cutoff_utc"
    upstream = to_utc_ns(df["upstream_last_modified_utc"])
    seen = to_utc_ns(df["wall_clock_first_seen_utc"])
    effective = to_utc_ns(df["effective_avail_utc"])
    max_input = to_utc_ns(df["max_input_effective_avail_utc"])
    for ts in (upstream, seen, effective, max_input):
        if ts.isna().any():
            return f"prospective_strict rows have NaT {ts.name}"
        if (ts > cutoff).any():
            return f"prospective_strict {ts.name} > cutoff_utc"
    seen_ns = seen.astype("int64").to_numpy()
    up_ns = upstream.astype("int64").to_numpy()
    delta_ns = seen_ns - up_ns
    # A sign reversal also rejects int64 wraparound for extreme timestamp pairs.
    if np.any((delta_ns < -120_000_000_000) | (delta_ns > 3_600_000_000_000)
              | ((delta_ns < 0) != (seen_ns < up_ns))):
        return "prospective_strict arrival window requires -120s <= seen - upstream <= 3600s"
    if (effective != max_input).any():
        return "prospective_strict effective_avail_utc != max_input_effective_avail_utc"
    if (effective != upstream.where(upstream >= seen, seen)).any():
        return "prospective_strict effective_avail_utc must equal max of both arrival components"
    tiers = df["availability_tier"]
    if tiers.isna().any() or (tiers != "live_wallclock_verified").any():
        return "prospective_strict requires availability_tier == live_wallclock_verified"
    if strict_post_issued:
        issued = to_utc_ns(df["shadow_forecast_issued_utc"])
        if issued.isna().any() or (issued <= cutoff).any():
            return "prospective_strict requires shadow_forecast_issued_utc > cutoff_utc"
        if (valid <= issued).any():
            return "prospective_strict requires forecast_valid_time_utc > shadow_forecast_issued_utc"
    return None


def write_immutable_snapshot(
    df: pd.DataFrame,
    snapshots_dir: Path | str,
    *,
    cycle_utc: pd.Timestamp | str,
    cutoff_channel: str,
    cutoff_mode: str,
) -> SnapshotWriteResult:
    """Write an immutable per-cutoff Parquet snapshot (`snapshots/<YYYYMMDD>_<CC>Z_<channel>_<mode>.parquet`).

    Enforces:
    - Exact `SHADOW_FORECASTS_V2_SCHEMA` & zero duplicate 6-tuple `SHADOW_FORECASTS_V2_PK`.
    - Single constant `(cycle_utc, cutoff_channel, cutoff_mode)` across all rows (0 rows allowed).
    - For `prospective_strict`: `max_input_effective_avail_utc <= cutoff_utc` on every finite row.
    - For `wind10m_ms`: `pred_value >= 0.0` on every row.
    - Atomic fail-if-exists creation via `os.link`:
      - If file already exists with identical SHA-256 -> idempotent no-op (`already_existed=True`).
      - If file already exists with differing SHA-256 -> raises `SnapshotImmutabilityError`!
    """
    ts_cycle = to_utc_ns(cycle_utc)
    t_cut = compute_cutoff_utc(ts_cycle, cutoff_channel)
    snap_id = build_snapshot_id(ts_cycle, cutoff_channel, cutoff_mode)
    if Path(snapshots_dir).is_symlink() or (Path(snapshots_dir) / f"{snap_id}.parquet").is_symlink():
        raise SnapshotImmutabilityError(f"Refusing symlink in snapshot path for {snap_id}")
    sdir = assert_safe_v2_output_path(snapshots_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    target_path = assert_safe_v2_output_path(sdir / f"{snap_id}.parquet")
    relpath = f"snapshots/{snap_id}.parquet"

    work = normalize_shadow_forecasts_v2_df(df)
    if len(work) > 0:
        # Validate PK uniqueness and single constant (cycle, channel, mode)
        dup_n = int(work.duplicated(subset=list(SHADOW_FORECASTS_V2_PK)).sum())
        if dup_n > 0:
            raise ValueError(f"Snapshot {snap_id}: {dup_n} duplicate rows on 6-tuple PK")

        uniq_inits = to_utc_ns(work["forecast_init_time_utc"]).unique()
        if len(uniq_inits) != 1 or pd.isna(uniq_inits[0]) or to_utc_ns(uniq_inits[0]) != ts_cycle:
            raise ValueError(f"Snapshot {snap_id}: inconsistent forecast_init_time_utc {uniq_inits}")
        uniq_ch = set(work["cutoff_channel"].astype(str).unique())
        if uniq_ch != {str(cutoff_channel).lower()}:
            raise ValueError(f"Snapshot {snap_id}: inconsistent cutoff_channel {uniq_ch}")
        uniq_mode = set(work["cutoff_mode"].astype(str).unique())
        if uniq_mode != {str(cutoff_mode).lower()}:
            raise ValueError(f"Snapshot {snap_id}: inconsistent cutoff_mode {uniq_mode}")
        uniq_cut = to_utc_ns(work["cutoff_utc"]).unique()
        if len(uniq_cut) != 1 or pd.isna(uniq_cut[0]) or to_utc_ns(uniq_cut[0]) != t_cut:
            raise ValueError(f"Snapshot {snap_id}: inconsistent cutoff_utc {uniq_cut} != {format_utc_iso(t_cut)}")
        uniq_sid = set(work["snapshot_id"].astype(str).unique())
        if uniq_sid != {snap_id}:
            raise ValueError(f"Snapshot {snap_id}: inconsistent snapshot_id {uniq_sid} != {{{snap_id!r}}}")

        # Universal finite pred_value + wind non-negativity hard assertion
        all_preds = pd.to_numeric(work["pred_value"], errors="coerce").to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(all_preds)):
            raise ValueError(
                f"Snapshot {snap_id}: {int(np.sum(~np.isfinite(all_preds)))} non-finite pred_value rows (NaN/+inf/-inf)"
            )
        w_mask = work["target_var"].astype(str) == "wind10m_ms"
        if bool(w_mask.any()):
            w_vals = pd.to_numeric(work.loc[w_mask, "pred_value"], errors="coerce").to_numpy(dtype=np.float64)
            if np.any(~np.isfinite(w_vals)) or np.any(w_vals < 0.0):
                raise ValueError(
                    f"Snapshot {snap_id}: invalid/negative wind10m_ms prediction (min={float(np.nanmin(w_vals))})"
                )

        # Strict cutoff, arrival-time & post-valid checks inside prospective_strict snapshot Parquet
        if str(cutoff_mode).lower() == "prospective_strict":
            violation = _validate_prospective_rows(work, t_cut)
            if violation:
                raise ValueError(violation)

        work = work.sort_values(list(SHADOW_FORECASTS_V2_PK), kind="mergesort").reset_index(drop=True)

    table = dataframe_to_strict_arrow_table(work, SHADOW_FORECASTS_V2_SCHEMA)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=sdir,
            prefix=f".{snap_id}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        pq.write_table(
            table,
            tmp_path,
            compression="zstd",
            compression_level=3,
            use_dictionary=True,
            write_statistics=True,
        )
        with tmp_path.open("rb") as fh_sync:
            os.fsync(fh_sync.fileno())
        cand_sha = compute_file_sha256(tmp_path)
        cand_bytes = int(tmp_path.stat().st_size)

        if target_path.exists():
            existing_sha = compute_file_sha256(target_path)
            if existing_sha == cand_sha:
                return SnapshotWriteResult(
                    snapshot_id=snap_id,
                    path=target_path,
                    relpath=relpath,
                    sha256=existing_sha,
                    n_bytes=int(target_path.stat().st_size),
                    n_rows=int(table.num_rows),
                    already_existed=True,
                )
            raise SnapshotImmutabilityError(
                f"Refusing to overwrite immutable snapshot {target_path}: "
                f"existing_sha256={existing_sha} != candidate_sha256={cand_sha}"
            )

        try:
            os.link(tmp_path, target_path)
        except FileExistsError:
            existing_sha = compute_file_sha256(target_path)
            if existing_sha == cand_sha:
                return SnapshotWriteResult(
                    snapshot_id=snap_id,
                    path=target_path,
                    relpath=relpath,
                    sha256=existing_sha,
                    n_bytes=int(target_path.stat().st_size),
                    n_rows=int(table.num_rows),
                    already_existed=True,
                )
            raise SnapshotImmutabilityError(
                f"Concurrent immutable snapshot conflict at {target_path}: "
                f"existing_sha256={existing_sha} != candidate_sha256={cand_sha}"
            )
        os.chmod(target_path, 0o644)
        return SnapshotWriteResult(
            snapshot_id=snap_id,
            path=target_path,
            relpath=relpath,
            sha256=cand_sha,
            n_bytes=cand_bytes,
            n_rows=int(table.num_rows),
            already_existed=False,
        )
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@dataclass
class LedgerVerificationResult:
    valid: bool
    ledger_path: str
    n_entries: int
    head_sha256: str | None
    violations: list[str] = field(default_factory=list)
    entries: list[dict[str, Any]] = field(default_factory=list)
    first_v2_seq: int | None = None
    v1_count: int = 0
    v2_count: int = 0

    def to_dict(self, *, include_entries: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "valid": bool(self.valid),
            "ledger_path": self.ledger_path,
            "n_entries": int(self.n_entries),
            "head_sha256": self.head_sha256,
            "first_v2_seq": self.first_v2_seq,
            "v1_count": self.v1_count,
            "v2_count": self.v2_count,
            "violations": list(self.violations),
        }
        if include_entries:
            d["entries"] = list(self.entries)
        return json_sanitize(d)


def _validate_entry_metadata(
    obj: Mapping[str, Any],
    idx: int,
    cutoff: pd.Timestamp,
    issued: pd.Timestamp,
    expected_registered_bundles: Mapping[str, str] | None = None,
) -> list[str]:
    """Apply the same model, lead and L7 rules to new entries and replayed JSON."""
    errors: list[str] = []
    is_v2 = obj["schema_version"] == LEDGER_V2
    mode = obj["cutoff_mode"]
    if issued < cutoff:
        errors.append(f"Line {idx}: backdated issued_utc < cutoff_utc")
    if is_v2 and mode == "prospective_strict" and issued <= cutoff:
        errors.append(f"Line {idx}: v2 prospective_strict requires issued_utc > cutoff_utc")

    for name in ("snapshot_bytes", "snapshot_rows"):
        if not _is_strict_int(obj[name]) or obj[name] < 0:
            errors.append(f"Line {idx}: {name} must be a non-negative integer")
    leads = obj["leads_hours"]
    if not isinstance(leads, list) or not all(_is_strict_int(h) for h in leads):
        errors.append(f"Line {idx}: leads_hours must be a list of integers")
    for name in ("target_vars", "models_included", "models_excluded_cutoff", "models_missing_other"):
        if not isinstance(obj[name], list) or not all(isinstance(s, str) and s.strip() for s in obj[name]):
            errors.append(f"Line {idx}: {name} must be a list of non-empty strings")

    for name in ("tp07_bundle_sha256", "tp07_dual_head_bundle_sha256"):
        sha_val = obj.get(name)
        if not isinstance(sha_val, str) or not _SHA256_RE.fullmatch(sha_val) or sha_val == GENESIS_PREV_SHA256:
            errors.append(f"Line {idx}: {name} must be a non-zero 64-char lowercase hex SHA-256")
    ext_sha = obj.get("tp07_ext_t2m_bundle_sha256")
    if ext_sha is not None and (
        not isinstance(ext_sha, str) or not _SHA256_RE.fullmatch(ext_sha) or ext_sha == GENESIS_PREV_SHA256
    ):
        errors.append(f"Line {idx}: tp07_ext_t2m_bundle_sha256 must be null or a non-zero 64-char lowercase hex SHA-256")

    if is_v2:
        reg_map = obj.get("registered_model_bundles_sha256")
        bundle_errors = _validate_registered_model_bundles(
            reg_map,
            tp07_dual_sha=obj["tp07_dual_head_bundle_sha256"],
            tp07_ext_sha=obj["tp07_ext_t2m_bundle_sha256"],
        )
        errors.extend(f"Line {idx}: {err}" for err in bundle_errors)
        if expected_registered_bundles is not None and isinstance(reg_map, dict):
            exp_map = dict(expected_registered_bundles)
            if reg_map != exp_map:
                for tag in sorted(set(exp_map) - set(reg_map)):
                    errors.append(
                        f"Line {idx}: registered_model_bundles_sha256 missing required tag {tag!r} (differs from registry)"
                    )
                for tag in sorted(set(reg_map) - set(exp_map)):
                    errors.append(
                        f"Line {idx}: registered_model_bundles_sha256 has unexpected extra tag {tag!r} (differs from registry)"
                    )
                for tag in sorted(set(reg_map) & set(exp_map)):
                    if reg_map[tag] != exp_map[tag]:
                        errors.append(f"Line {idx}: registered_model_bundles_sha256 differs from registry for {tag!r}")

    included, excluded = obj["models_included"], obj["models_excluded_cutoff"]
    if not isinstance(included, list) or not isinstance(excluded, list):
        return errors
    inc = {s for s in included if isinstance(s, str) and s.strip()}
    exc = {s for s in excluded if isinstance(s, str) and s.strip()}
    overlap = {s.strip().lower() for s in inc} & {s.strip().lower() for s in exc}
    if overlap:
        errors.append(
            f"Line {idx}: contradictory models in BOTH models_included and models_excluded_cutoff: {sorted(overlap)}"
        )
    if "models_partially_excluded_cutoff" in obj:
        errors.extend(_validate_partial_excluded_map(
            obj["models_partially_excluded_cutoff"], included_set=inc, excluded_set=exc, line_no=idx,
        ))

    _v2_spread_only = {"noaa_gefs_spr", "naefs_bc_gespr"}
    if is_v2:
        for field_name in ("models_included", "models_excluded_cutoff", "models_missing_other"):
            raw_list = obj.get(field_name)
            if isinstance(raw_list, list):
                bad_spread = sorted(
                    {s.strip().lower() for s in raw_list if isinstance(s, str)} & _v2_spread_only
                )
                if bad_spread:
                    errors.append(
                        f"Line {idx}: L7 violation: diagnostic-only spread model(s) {bad_spread} "
                        f"must not appear in v2 {field_name}"
                    )

    rows = obj["snapshot_rows"]
    if is_v2 and rows == 0 and obj.get("models_missing_other") != []:
        errors.append(f"Line {idx}: L7 violation: non-cutoff missing leads in an empty snapshot")
    if not inc or (_is_strict_int(rows) and rows <= 0):
        l7_ok = (
            mode == "prospective_strict" and rows == 0 and included == [] and bool(exc)
            and issued > cutoff
        )
        if is_v2:
            l7_ok = (
                l7_ok and obj["target_vars"] == [] and leads == []
                and obj.get("models_partially_excluded_cutoff") == {}
            )
        if not l7_ok:
            errors.append(
                f"Line {idx}: Spec Ruling L7 violation: expected a 0-row post-cutoff prospective_strict "
                "entry with no included models, at least one cutoff exclusion, and empty v2 target/lead/missing metadata"
            )
    return errors


def _check_v2_rows(sdf: pd.DataFrame, obj: Mapping[str, Any]) -> None:
    if sorted(set(sdf["target_var"].astype(str))) != sorted(obj["target_vars"]):
        raise ValueError("Parquet target_vars mismatch")
    if sorted(int(h) for h in sdf["forecast_lead_hours"].unique()) != sorted(obj["leads_hours"]):
        raise ValueError("Parquet leads_hours mismatch")

    # Only the engine's direct adapters may use a per-target digest instead of a bundle hash.
    from path_clite_v2.shadow_engine_v2 import LIVE_MODEL_TO_SHADOW_TAG

    passthrough_tags = {spec[0] for spec in LIVE_MODEL_TO_SHADOW_TAG.values()}
    passthrough_tags.add("eqw_big3_wind")
    reg_map = obj["registered_model_bundles_sha256"]
    artifacts = sdf[["model_tag", "target_var", "model_artifact_sha256"]].drop_duplicates()
    for tag, target, sha in artifacts.itertuples(index=False, name=None):
        if tag not in reg_map:
            raise ValueError(f"unregistered model_tag {tag!r} in Parquet")
        if sha != reg_map[tag] and not (tag in passthrough_tags and sha == _passthrough_row_sha(tag, target)):
            raise ValueError(f"model_artifact_sha256 mismatch for {tag!r}, {target!r}")


def _check_parquet(
    path: Path, obj: Mapping[str, Any], cycle: pd.Timestamp, cutoff: pd.Timestamp, issued: pd.Timestamp,
) -> None:
    # The Arrow contract also checks PK uniqueness, finite pred_value and nonnegative wind.
    info = validate_parquet_contract(path, SHADOW_FORECASTS_V2_SCHEMA, primary_key=SHADOW_FORECASTS_V2_PK)
    if info["rows"] != obj["snapshot_rows"]:
        raise ValueError(f"snapshot_rows mismatch: actual={info['rows']} != ledger={obj['snapshot_rows']}")
    if not info["rows"]:
        return
    sdf = pd.read_parquet(path, columns=[
        *SHADOW_FORECASTS_V2_PK, "forecast_valid_time_utc", "cutoff_mode", "cutoff_utc",
        "shadow_forecast_issued_utc", "snapshot_id", "max_input_effective_avail_utc",
        "effective_avail_utc", "upstream_last_modified_utc", "wall_clock_first_seen_utc",
        "availability_tier", "pred_value", "model_artifact_sha256",
    ])
    for key in ("cutoff_channel", "cutoff_mode", "snapshot_id"):
        if not sdf[key].eq(obj[key]).all():
            raise ValueError(f"Parquet {key} mismatch with ledger")
    init = to_utc_ns(sdf["forecast_init_time_utc"])
    if not init.eq(cycle).all():
        raise ValueError("Parquet forecast_init_time_utc mismatch")
    if not to_utc_ns(sdf["cutoff_utc"]).eq(cutoff).all():
        raise ValueError("Parquet cutoff_utc mismatch")
    is_v2 = obj["schema_version"] == LEDGER_V2
    if obj["cutoff_mode"] == "prospective_strict":
        violation = _validate_prospective_rows(sdf, cutoff, strict_post_issued=is_v2)
        if violation:
            raise ValueError(violation)
    row_issued = to_utc_ns(sdf["shadow_forecast_issued_utc"])
    issued_mismatch = (row_issued != issued).any() if is_v2 else (row_issued.dt.floor("s") != issued.floor("s")).any()
    if row_issued.isna().any() or (row_issued < cutoff).any() or issued_mismatch:
        raise ValueError("invalid shadow_forecast_issued_utc or mismatch with issued_utc")

    expected_valid = init + pd.to_timedelta(sdf["forecast_lead_hours"], unit="h")
    if not to_utc_ns(sdf["forecast_valid_time_utc"]).eq(expected_valid).all():
        raise ValueError("forecast_valid_time_utc != forecast_init_time_utc + forecast_lead_hours")

    extrema = sdf.loc[sdf["target_var"].isin(("tmax_24h_c", "tmin_24h_c"))]
    if not extrema.empty:
        ext_pair = extrema.assign(
            _pair_tag=extrema["model_tag"].astype(str).replace(_COUPLED_EXTREMA_PAIR_TAGS)
        )
        pair_index = [("_pair_tag" if col == "model_tag" else col) for col in SHADOW_FORECASTS_V2_PK]
        if ext_pair.duplicated(subset=pair_index).any():
            raise ValueError("duplicate coupled extrema target_var for same pairing key")
        paired = ext_pair.set_index(pair_index)["pred_value"].unstack("target_var")
        if {"tmax_24h_c", "tmin_24h_c"} <= set(paired) and (paired["tmax_24h_c"] < paired["tmin_24h_c"]).any():
            raise ValueError("paired tmax_24h_c < tmin_24h_c")
    if is_v2:
        _check_v2_rows(sdf, obj)


def _check_snapshot(
    root: Path, obj: Mapping[str, Any], cycle: pd.Timestamp, cutoff: pd.Timestamp,
    issued: pd.Timestamp, *, verify_parquet_contents: bool,
) -> None:
    snap_id = build_snapshot_id(cycle, obj["cutoff_channel"], obj["cutoff_mode"])
    if obj["snapshot_id"] != snap_id:
        raise ValueError(f"snapshot_id mismatch, expected {snap_id!r}")
    rel = obj["snapshot_relpath"]
    if rel != f"snapshots/{snap_id}.parquet":
        raise ValueError(f"unsafe or noncanonical snapshot_relpath={rel!r}")
    violation = _assert_no_symlink_in_relpath(root, rel)
    if violation:
        raise ValueError(violation)
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"snapshot path escapes ledger root: {path}")
    if not path.is_file():
        raise ValueError(f"missing snapshot file {path}")
    if path.stat().st_size != obj["snapshot_bytes"]:
        raise ValueError(f"snapshot_bytes mismatch for {rel}")
    if compute_file_sha256(path) != obj["snapshot_sha256"]:
        raise ValueError(f"snapshot_sha256 mismatch for {rel}")
    if verify_parquet_contents:
        _check_parquet(path, obj, cycle, cutoff, issued)


def load_trusted_checkpoint(source: Mapping[str, Any] | Path | str) -> dict[str, Any]:
    if isinstance(source, Mapping):
        cp = dict(source)
    else:
        p = Path(source)
        if p.is_symlink():
            raise ValueError(f"symlink forbidden for trusted checkpoint: {p}")
        cp = _strict_json_loads(p.read_text(encoding="utf-8"))
    required = {"ledger_commit", "n_entries", "head_sha256", "registry_sha256", "issued_utc"}
    optional = {"floor_anchors", "v2_start_seq", "schema_version"}
    if not isinstance(cp, Mapping) or not required <= set(cp) or not set(cp) <= (required | optional):
        raise ValueError(f"expected checkpoint keys {sorted(required)} (optional: {sorted(optional)})")
    n = cp["n_entries"]
    if not _is_strict_int(n) or n <= 0:
        raise ValueError("n_entries must be a positive integer")
    for key in ("head_sha256", "registry_sha256"):
        val = cp[key]
        if not isinstance(val, str) or not _SHA256_RE.fullmatch(val) or val == GENESIS_PREV_SHA256:
            raise ValueError(f"invalid {key} in trusted checkpoint")
    if not isinstance(cp["ledger_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", cp["ledger_commit"]):
        raise ValueError("invalid ledger_commit in trusted checkpoint")
    if not isinstance(cp["issued_utc"], str) or pd.isna(to_utc_ns(cp["issued_utc"])):
        raise ValueError("invalid issued_utc in trusted checkpoint")
    if "schema_version" in cp and cp["schema_version"] != TRUSTED_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"unsupported checkpoint schema_version={cp['schema_version']!r}")
    if "v2_start_seq" in cp:
        v2s = cp["v2_start_seq"]
        if not _is_strict_int(v2s) or not 0 <= v2s <= n:
            raise ValueError("v2_start_seq in trusted checkpoint must be between 0 and n_entries")
    if "floor_anchors" in cp:
        anchors = cp["floor_anchors"]
        if not isinstance(anchors, list) or not anchors:
            raise ValueError("floor_anchors in trusted checkpoint must be a non-empty list")
        seen_seqs: set[int] = set()
        for item in anchors:
            if not isinstance(item, Mapping) or set(item) != {"seq", "entry_sha256"}:
                raise ValueError("each floor_anchors item must have exact keys {'seq', 'entry_sha256'}")
            aseq, asha = item["seq"], item["entry_sha256"]
            if not _is_strict_int(aseq) or not 0 <= aseq < n or aseq in seen_seqs:
                raise ValueError(f"invalid or duplicate floor_anchor seq={aseq!r}")
            if not isinstance(asha, str) or not _SHA256_RE.fullmatch(asha) or asha == GENESIS_PREV_SHA256:
                raise ValueError(f"invalid floor_anchor entry_sha256 at seq={aseq}")
            seen_seqs.add(aseq)
    return dict(cp)


def verify_ledger_git_ancestry(
    base_dir: Path | str, trusted_checkpoint: Mapping[str, Any] | Path | str | None,
    *, input_commit: str | None = None, require_git: bool = False,
) -> str | None:
    """Bind the input to the checked-out revision. An export can only attest equality."""
    if trusted_checkpoint is None and require_git:
        raise ValueError("Git ancestry requires a trusted checkpoint")
    trusted = load_trusted_checkpoint(trusted_checkpoint)["ledger_commit"] if trusted_checkpoint is not None else None
    root = Path(base_dir).resolve()
    if not (root / ".git").exists():
        if require_git or (input_commit is not None and input_commit != trusted):
            raise ValueError("Cannot prove checkpoint ledger ancestry without a Git worktree")
        return None

    head = _ledger_git(root, "rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    if input_commit is not None and head != input_commit:
        raise ValueError("input_commit does not match ledger worktree HEAD")
    if trusted is not None:
        _ledger_git(root, "cat-file", "-e", f"{trusted}^{{commit}}")
        _ledger_git(root, "merge-base", "--is-ancestor", trusted, head)
    return head


_FORECAST_FILE = "live_forecasts_v2.parquet"
_INPUT_FIELDS = {"input_commit", "input_live_forecasts_sha256"}


def _ledger_git(root: Path, *args: str) -> bytes:
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_SHALLOW_FILE", "GIT_GRAFT_FILE"):
        env.pop(key, None)
    env["GIT_NO_REPLACE_OBJECTS"] = "1"

    try:
        return subprocess.run(["git", "-C", str(root), *args], env=env, capture_output=True,
                              timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Cannot prove checkpoint ledger ancestry or forecast binding ({args[0]})") from exc


def _forecast_digest(root: Path, commit: str) -> str:
    return hashlib.sha256(_ledger_git(root, "show", f"{commit}:{_FORECAST_FILE}")).hexdigest()


def read_committed_forecasts(root: Path, head: str, expected: str | None = None) -> tuple[bytes, str]:
    """Return exactly the verified bytes, never reopen the file to decode it."""
    path = root / _FORECAST_FILE
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe {_FORECAST_FILE}")
    digest = _forecast_digest(root, head)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest or (expected is not None and expected != digest):
        raise ValueError(f"{_FORECAST_FILE} SHA-256 mismatch against committed HEAD")
    return raw, digest


def _verify_forecast_inputs(root, entries, cp, head, *, require_file=False):
    """Check current checkout and each historical input independently of snapshot replay."""
    digests = {}
    if head and (require_file or (root / _FORECAST_FILE).exists()
                 or _ledger_git(root, "ls-tree", head, "--", _FORECAST_FILE)):
        digests[head] = read_committed_forecasts(root, head)[1]
    previous = None
    for entry in entries:
        if entry["schema_version"] != LEDGER_V2:
            continue
        sid = entry["snapshot_id"]
        if sid != build_snapshot_id(entry["cycle_utc"], entry["cutoff_channel"], entry["cutoff_mode"]):
            raise ValueError("Invalid snapshot_id for audit sidecar")
        rel = f"snapshots/{sid}.audit.json"
        if _assert_no_symlink_in_relpath(root, rel):
            raise ValueError(f"Unsafe audit sidecar {rel}")
        path = root / rel
        bound = bool(_INPUT_FIELDS & entry.keys())
        required = cp is not None and entry["cutoff_mode"] == "prospective_strict"
        if not path.exists() and not (bound or required):
            continue
        audit = _strict_json_loads(path.read_text(encoding="utf-8"))
        if not isinstance(audit, dict):
            raise ValueError(f"Invalid audit sidecar {rel}")
        if not (bound or required or any(audit.get(k) is not None for k in _INPUT_FIELDS)):
            continue
        if not bound and required:
            raise ValueError(f"Missing ledger input binding for {sid}")
        if bound and any(k not in entry or audit.get(k) != entry[k] for k in
                         (*_INPUT_FIELDS, "snapshot_id", "snapshot_sha256", "issued_utc")):
            raise ValueError(f"Audit sidecar differs from ledger input binding for {sid}")
        commit, digest = audit.get("input_commit"), audit.get("input_live_forecasts_sha256")
        if not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError(f"Invalid input_commit for {sid}")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise ValueError(f"Invalid input_live_forecasts_sha256 for {sid}")
        if not head:
            raise ValueError("Cannot verify recorded forecast input without a Git worktree")
        _ledger_git(root, "cat-file", "-e", f"{commit}^{{commit}}")
        _ledger_git(root, "merge-base", "--is-ancestor", commit, head)
        if cp and entry["seq"] >= cp["n_entries"]:
            _ledger_git(root, "merge-base", "--is-ancestor", cp["ledger_commit"], commit)
        if previous:
            _ledger_git(root, "merge-base", "--is-ancestor", previous, commit)
        previous = commit
        if commit not in digests:
            digests[commit] = _forecast_digest(root, commit)
        if digests[commit] != digest:
            raise ValueError(f"input_live_forecasts_sha256 differs from committed blob for {sid}")


CHECKPOINT_BINDINGS = ("n_entries", "head_sha256", "v2_start_seq", "issued_utc", "floor_anchors", "registry_sha256")


def _check_checkpoint(
    cp: Mapping[str, Any],
    entries: list[dict[str, Any]],
    *,
    expected_registry_sha256: str | None = None,
) -> None:
    n = cp["n_entries"]
    if len(entries) < n:
        raise ValueError(f"ledger truncated: {len(entries)} entries < checkpoint n_entries={n}")
    if entries[n - 1]["entry_sha256"] != cp["head_sha256"]:
        raise ValueError(f"head_sha256 mismatch at seq={n - 1}")
    tip = entries[n - 1]
    if tip.get("issued_utc") != cp["issued_utc"]:
        raise ValueError(f"checkpoint issued_utc mismatch at seq={n - 1}")
    if "registry_sha256" in tip and tip["registry_sha256"] != cp["registry_sha256"]:
        raise ValueError(f"checkpoint registry_sha256 mismatch at seq={n - 1}")
    for item in cp.get("floor_anchors", ()):
        aseq, asha = item["seq"], item["entry_sha256"]
        if entries[aseq]["entry_sha256"] != asha:
            raise ValueError(f"floor anchor entry_sha256 mismatch at seq={aseq}")
    if expected_registry_sha256 is not None and cp["registry_sha256"] != expected_registry_sha256:
        raise ValueError(
            f"checkpoint registry_sha256 mismatch: {cp['registry_sha256']} != {expected_registry_sha256}"
        )


def verify_checkpoint_history(
    checkpoints: Sequence[Mapping[str, Any]], entries: list[dict[str, Any]], *, v2_start_seq: int,
    expected_registry_sha256: str | None = None,
    floor_anchors: Sequence[tuple[int, str]] | None = None,
) -> None:
    """Check all deployed prefixes in deployment order against the verified live chain."""
    if not checkpoints and v2_start_seq != len(entries):
        raise ValueError("Missing deployed checkpoint history for v2 ledger")
    if floor_anchors is None and len(entries) > SEQ20_LIVE_ANCHOR_SEQ:
        floor_anchors = PRODUCTION_FLOOR_ANCHORS
    previous_n = 0
    by_commit = {}
    for source in checkpoints:
        checkpoint = load_trusted_checkpoint(source)
        if checkpoint["n_entries"] < previous_n:
            raise ValueError("Deployed checkpoint history rolls back n_entries")
        _check_checkpoint(checkpoint, entries, expected_registry_sha256=expected_registry_sha256)
        if checkpoint.get("v2_start_seq") != v2_start_seq:
            raise ValueError("Cannot move the deployed v2_start_seq boundary")
        anchors = checkpoint.get("floor_anchors")
        if floor_anchors is not None and anchors != [
            {"seq": seq, "entry_sha256": sha} for seq, sha in sorted(floor_anchors)
        ]:
            raise ValueError("Inconsistent deployed floor anchors")
        prior = by_commit.setdefault(checkpoint["ledger_commit"], checkpoint)
        if any(prior.get(k) != checkpoint.get(k) for k in CHECKPOINT_BINDINGS):
            raise ValueError("Inconsistent ledger metadata for identical checkpoint commit")
        previous_n = checkpoint["n_entries"]


def verify_ledger_chain(
    ledger_path: Path | str,
    base_dir: Path | str | None = None,
    *,
    verify_parquet_contents: bool = True,
    expected_head_sha256: str | None = None,
    raise_on_error: bool = False,
    require_nonempty: bool = False,
    v2_start_seq: int | None = None,
    strict_v1_23_keys: bool = False,
    trusted_anchor: tuple[int, str] | None = None,
    trusted_checkpoint: Mapping[str, Any] | Path | str | None = None,
    input_commit: str | None = None,
    require_git_ancestry: bool = False,
    expected_min_entries: int | None = None,
    expected_registered_bundles: Mapping[str, str] | None = None,
    expected_registry_sha256: str | None = None,
) -> LedgerVerificationResult:
    """Verify a canonical ledger, its snapshots and any independently trusted prefix.

    By default the first v2 entry establishes the transition. Supply v2_start_seq
    to pin that boundary even when checking a prefix that contains only v1.
    """
    lp = Path(ledger_path)
    root = Path(base_dir).resolve() if base_dir is not None else lp.parent.resolve()
    violations: list[str] = []
    entries: list[dict[str, Any]] = []
    if v2_start_seq is not None and (not _is_strict_int(v2_start_seq) or v2_start_seq < 0):
        violations.append("v2_start_seq must be a non-negative integer")
        v2_start_seq = None

    parsed_cp: dict[str, Any] | None = None
    if require_git_ancestry and trusted_checkpoint is None:
        violations.append("Git ancestry requires a trusted checkpoint")
    if trusted_checkpoint is not None:
        try:
            parsed_cp = load_trusted_checkpoint(trusted_checkpoint)
            if "v2_start_seq" in parsed_cp:
                cp_v2 = parsed_cp["v2_start_seq"]
                if v2_start_seq is None:
                    v2_start_seq = cp_v2
                elif v2_start_seq != cp_v2:
                    violations.append(
                        f"v2_start_seq={v2_start_seq} conflicts with trusted checkpoint v2_start_seq={cp_v2}"
                    )
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            violations.append(f"Invalid trusted checkpoint: {exc}")

    raw_bytes = lp.read_bytes() if lp.is_file() else None
    lines: list[str] = []
    if not raw_bytes:
        if require_nonempty or expected_head_sha256 is not None:
            state = "missing" if raw_bytes is None else "empty"
            violations.append(f"Ledger {state} at {lp}, expected a nonempty chain")
    else:
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            violations.append("Ledger contains forbidden UTF-8 BOM")
        if b"\r" in raw_bytes:
            violations.append("Ledger contains forbidden CR (\\r / CRLF) bytes; strict LF-only canonical JSONL required")
        if not raw_bytes.endswith(b"\n"):
            violations.append("Ledger missing mandatory trailing LF (\\n) byte (possible 1-byte truncation)")
        try:
            lines = raw_bytes.decode("utf-8").removesuffix("\n").split("\n")
        except UnicodeDecodeError as exc:
            violations.append(f"Ledger UTF-8 decode failure: {exc}")

    prev_hash = GENESIS_PREV_SHA256
    prev_issued_ts: pd.Timestamp | None = None
    seen_triple: set[tuple[str, str, str]] = set()
    seen_relpaths: set[str] = set()
    first_v2_seq: int | None = None
    v1_count = v2_count = 0

    for idx, line in enumerate(lines):
        if not line.strip():
            violations.append(f"Line {idx}: blank line forbidden in canonical JSONL ledger")
            continue
        try:
            obj = _strict_json_loads(line)
        except (ValueError, RecursionError) as exc:
            violations.append(f"Line {idx}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            violations.append(f"Line {idx}: entry is not a JSON object")
            continue

        ver_str = obj.get("schema_version")
        if ver_str not in (LEDGER_V1, LEDGER_V2):
            violations.append(f"Line {idx}: invalid schema_version={ver_str!r}")
            continue
        if not _is_strict_int(obj.get("seq")) or obj["seq"] != idx:
            violations.append(f"Line {idx}: seq={obj.get('seq')!r} must be integer {idx}")
        if v2_start_seq is not None:
            expected = LEDGER_V1 if idx < v2_start_seq else LEDGER_V2
            if ver_str != expected:
                violations.append(f"Line {idx}: expected schema_version={expected} for v2_start_seq={v2_start_seq}")
        if ver_str == LEDGER_V2:
            if first_v2_seq is None:
                first_v2_seq = idx
            v2_count += 1
            required, allowed = V2_KEYS, V2_KEYS | {"registry_sha256"} | _INPUT_FIELDS
            # Pre-digest v2 entries bind only the enabled bundle map.
            if "registry_sha256" in obj:
                digest = obj["registry_sha256"]
                if (not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest)
                        or digest == GENESIS_PREV_SHA256
                        or (expected_registry_sha256 is not None and digest != expected_registry_sha256)):
                    violations.append(f"Line {idx}: invalid registry_sha256 or differs from registry")
        else:
            if first_v2_seq is not None:
                violations.append(f"Line {idx}: v2 -> v1 version downgrade forbidden")
            v1_count += 1
            required, allowed = V1_LEGACY_22_KEYS, V1_KEYS
            if strict_v1_23_keys and "models_partially_excluded_cutoff" not in obj:
                violations.append(f"Line {idx}: strict v1 requires 23 keys including models_partially_excluded_cutoff")

        extra = obj.keys() - allowed
        if extra:
            violations.append(f"Line {idx}: unexpected keys for {ver_str}: {sorted(extra)}")
        missing = required - obj.keys()
        if missing:
            violations.append(f"Line {idx}: missing required fields {sorted(missing)}")
            continue
        if obj["prev_chain_sha256"] != prev_hash:
            violations.append(f"Line {idx}: prev_chain_sha256={obj['prev_chain_sha256']} != expected {prev_hash}")
        try:
            if obj["entry_sha256"] != compute_entry_sha256(obj):
                violations.append(f"Line {idx}: entry_sha256 mismatch")
            if line != canonical_json_bytes(obj).decode("ascii"):
                violations.append(f"Line {idx}: non-canonical JSON formatting detected")
        except (ValueError, RecursionError) as exc:
            violations.append(f"Line {idx}: invalid canonical JSON ({exc})")
            continue
        prev_hash = str(obj["entry_sha256"])
        entries.append(obj)

        ch = str(obj["cutoff_channel"])
        mode = str(obj["cutoff_mode"])
        if ch not in CUTOFF_CHANNELS:
            violations.append(f"Line {idx}: invalid cutoff_channel={ch!r}")
        if mode not in CUTOFF_MODES:
            violations.append(f"Line {idx}: invalid cutoff_mode={mode!r}")
        triple = (str(obj["cycle_utc"]), ch, mode)
        if triple in seen_triple:
            violations.append(f"Line {idx}: duplicate (cycle_utc, cutoff_channel, cutoff_mode)={triple}")
        seen_triple.add(triple)
        rel = str(obj["snapshot_relpath"])
        if rel in seen_relpaths:
            violations.append(f"Line {idx}: duplicate snapshot_relpath={rel!r}")
        seen_relpaths.add(rel)

        try:
            cycle_ts, cutoff_ts, issued_ts = (
                to_utc_ns(obj[k]) if isinstance(obj[k], str) else pd.NaT
                for k in ("cycle_utc", "cutoff_utc", "issued_utc")
            )
            if pd.isna(cycle_ts) or pd.isna(cutoff_ts) or pd.isna(issued_ts):
                raise ValueError("invalid timestamp(s)")
            if ch in CUTOFF_CHANNELS and cutoff_ts != compute_cutoff_utc(cycle_ts, ch):
                violations.append(f"Line {idx}: cutoff_utc mismatch for {ch!r}")
        except (ValueError, OverflowError) as exc:
            violations.append(f"Line {idx}: invalid timestamp(s): {exc}")
            continue
        if prev_issued_ts is not None and issued_ts < prev_issued_ts:
            violations.append(f"Line {idx}: non-monotonic issued_utc ({issued_ts}) < prev ({prev_issued_ts})")
        prev_issued_ts = issued_ts

        violations.extend(_validate_entry_metadata(obj, idx, cutoff_ts, issued_ts, expected_registered_bundles))
        try:
            _check_snapshot(root, obj, cycle_ts, cutoff_ts, issued_ts, verify_parquet_contents=verify_parquet_contents)
        except Exception as exc:
            violations.append(f"Line {idx}: snapshot validation failed for {rel}: {exc}")

    head_sha = entries[-1]["entry_sha256"] if entries else None
    if expected_head_sha256 is not None and head_sha != expected_head_sha256:
        violations.append(f"Ledger head_sha256 mismatch: actual={head_sha} != expected={expected_head_sha256}")
    if expected_min_entries is not None:
        if not _is_strict_int(expected_min_entries) or expected_min_entries < 0 or len(entries) < expected_min_entries:
            violations.append(f"Ledger has {len(entries)} entries, expected_min_entries={expected_min_entries!r}")
    if trusted_anchor is not None:
        anc_seq, anc_sha = trusted_anchor
        if not _is_strict_int(anc_seq) or not 0 <= anc_seq < len(entries):
            violations.append(f"Ledger missing trusted anchor at seq={anc_seq!r}")
        elif entries[anc_seq]["entry_sha256"] != anc_sha:
            violations.append(f"Ledger trusted anchor entry_sha256 mismatch at seq={anc_seq}")
    if parsed_cp is not None:
        try:
            _check_checkpoint(parsed_cp, entries, expected_registry_sha256=expected_registry_sha256)
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            violations.append(f"Invalid trusted checkpoint: {exc}")

    try:
        # A low-level genesis append can precede the first Git commit.
        head = None
        if entries or parsed_cp or input_commit is not None or require_git_ancestry or (root / _FORECAST_FILE).exists():
            head = verify_ledger_git_ancestry(root, parsed_cp, input_commit=input_commit, require_git=require_git_ancestry)
        _verify_forecast_inputs(root, entries, parsed_cp, head, require_file=require_git_ancestry)
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        violations.append(f"Invalid ledger input provenance: {exc}")

    res = LedgerVerificationResult(
        valid=not violations,
        ledger_path=str(lp),
        n_entries=len(entries),
        head_sha256=head_sha,
        violations=violations,
        entries=entries,
        first_v2_seq=first_v2_seq,
        v1_count=v1_count,
        v2_count=v2_count,
    )
    if raise_on_error and not res.valid:
        raise LedgerIntegrityError("; ".join(violations))
    return res


def is_cutoff_already_sealed(
    ledger_path: Path | str,
    *,
    cycle_utc: pd.Timestamp | str,
    cutoff_channel: str,
    cutoff_mode: str,
    base_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return existing verified ledger entry if `(cycle_utc, cutoff_channel, cutoff_mode)` is already sealed."""
    lp = Path(ledger_path)
    if not lp.is_file():
        return None
    ver = verify_ledger_chain(lp, base_dir=base_dir, verify_parquet_contents=False, raise_on_error=True)
    c_iso = format_utc_iso(cycle_utc)
    ch = str(cutoff_channel).lower()
    mode = str(cutoff_mode).lower()
    for ent in ver.entries:
        if ent["cycle_utc"] == c_iso and ent["cutoff_channel"] == ch and ent["cutoff_mode"] == mode:
            return ent
    return None


def append_ledger_entry(
    ledger_path: Path | str,
    *,
    snapshot_result: SnapshotWriteResult,
    cycle_utc: pd.Timestamp | str,
    cutoff_channel: str,
    cutoff_mode: str,
    issued_utc: pd.Timestamp | str,
    models_included: Sequence[str],
    models_excluded_cutoff: Sequence[str],
    models_missing_other: Sequence[str],
    target_vars: Sequence[str],
    leads_hours: Sequence[int],
    tp07_bundle_sha256: str,
    tp07_dual_head_bundle_sha256: str,
    tp07_ext_t2m_bundle_sha256: str | None = None,
    models_partially_excluded_cutoff: Mapping[str, Sequence[int]] | None = None,
    base_dir: Path | str | None = None,
    registered_model_bundles_sha256: Mapping[str, str] | None = None,
    expected_registered_bundles: Mapping[str, str] | None = None,
    expected_registry_sha256: str | None = None,
    ledger_schema_version: str | None = None,
    v2_start_seq: int | None = None,
    trusted_checkpoint: Mapping[str, Any] | Path | str | None = None,
    input_live_forecasts_sha256: str | None = None,
    input_commit: str | None = None,
    require_git_ancestry: bool = False,
    trusted_anchor: tuple[int, str] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Append a verified entry, returning (existing, False) for a matching retry."""
    lp = assert_safe_v2_output_path(ledger_path)
    root = Path(base_dir).resolve() if base_dir is not None else lp.parent.resolve()
    eff_v2_start_seq = v2_start_seq
    if trusted_checkpoint is not None:
        try:
            parsed_cp = load_trusted_checkpoint(trusted_checkpoint)
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            raise LedgerIntegrityError(f"Invalid trusted checkpoint: {exc}") from exc
        if "v2_start_seq" in parsed_cp:
            cp_v2 = parsed_cp["v2_start_seq"]
            if eff_v2_start_seq is None:
                eff_v2_start_seq = cp_v2
            elif eff_v2_start_seq != cp_v2:
                raise LedgerIntegrityError(
                    f"v2_start_seq={eff_v2_start_seq} conflicts with trusted checkpoint v2_start_seq={cp_v2}"
                )

    with ledger_write_lock(lp):
        ver = verify_ledger_chain(
            lp, base_dir=root, verify_parquet_contents=False, raise_on_error=True,
            input_commit=input_commit, require_git_ancestry=require_git_ancestry,
            v2_start_seq=eff_v2_start_seq, trusted_checkpoint=trusted_checkpoint, trusted_anchor=trusted_anchor,
            expected_registered_bundles=expected_registered_bundles,
            expected_registry_sha256=expected_registry_sha256,
        )
        seq = ver.n_entries
        requires_v2 = ver.v2_count > 0 or (eff_v2_start_seq is not None and seq >= eff_v2_start_seq)
        target_ver = ledger_schema_version
        if target_ver is None:
            target_ver = LEDGER_V2 if requires_v2 or registered_model_bundles_sha256 is not None else LEDGER_V1
        if target_ver not in (LEDGER_V1, LEDGER_V2):
            raise LedgerIntegrityError(f"Unknown ledger_schema_version={target_ver!r}")
        if target_ver == LEDGER_V1:
            if requires_v2:
                raise LedgerIntegrityError(f"v2 -> v1 version downgrade forbidden at seq={seq}")
            if registered_model_bundles_sha256 is not None:
                raise LedgerIntegrityError("v1 cannot contain registered_model_bundles_sha256")
        else:
            if eff_v2_start_seq is not None and seq < eff_v2_start_seq:
                raise LedgerIntegrityError(f"v2 entry at seq={seq} precedes v2_start_seq={eff_v2_start_seq}")
            if not isinstance(registered_model_bundles_sha256, Mapping):
                raise LedgerIntegrityError("v2 requires non-empty registered_model_bundles_sha256")

        c_ts = to_utc_ns(cycle_utc)
        cut_ts = compute_cutoff_utc(c_ts, cutoff_channel)
        iss_ts = to_utc_ns(issued_utc)
        if pd.isna(iss_ts):
            raise ValueError(f"Invalid issued_utc={issued_utc!r}")
        c_iso = format_utc_iso(c_ts)
        ch = str(cutoff_channel).strip().lower()
        mode = str(cutoff_mode).strip().lower()

        if models_partially_excluded_cutoff is None:
            partial = {}
        elif isinstance(models_partially_excluded_cutoff, Mapping):
            partial = dict(models_partially_excluded_cutoff)
        else:
            raise LedgerIntegrityError("models_partially_excluded_cutoff must be a mapping")
        if not all(_is_strict_int(h) for h in leads_hours):
            raise LedgerIntegrityError("leads_hours must contain only integers")

        entry_body: dict[str, Any] = {
            "schema_version": target_ver,
            "seq": seq,
            "prev_chain_sha256": ver.head_sha256 or GENESIS_PREV_SHA256,
            "snapshot_id": snapshot_result.snapshot_id,
            "snapshot_relpath": snapshot_result.relpath,
            "snapshot_sha256": snapshot_result.sha256,
            "snapshot_bytes": snapshot_result.n_bytes,
            "snapshot_rows": snapshot_result.n_rows,
            "cycle_utc": c_iso,
            "cutoff_channel": ch,
            "cutoff_utc": format_utc_iso(cut_ts),
            # Preserve a v2 issue time even when it is only 1 ns after cutoff.
            "issued_utc": iss_ts.isoformat().replace("+00:00", "Z") if target_ver == LEDGER_V2 else format_utc_iso(iss_ts),
            "cutoff_mode": mode,
            "models_included": sorted({str(x).strip() for x in models_included if str(x).strip()}),
            "models_excluded_cutoff": sorted({str(x).strip() for x in models_excluded_cutoff if str(x).strip()}),
            "models_partially_excluded_cutoff": partial,
            "models_missing_other": sorted(str(x) for x in set(models_missing_other)),
            "target_vars": sorted(str(x) for x in set(target_vars)),
            "leads_hours": sorted(set(leads_hours)),
            "tp07_bundle_sha256": str(tp07_bundle_sha256),
            "tp07_dual_head_bundle_sha256": str(tp07_dual_head_bundle_sha256),
            "tp07_ext_t2m_bundle_sha256": str(tp07_ext_t2m_bundle_sha256) if tp07_ext_t2m_bundle_sha256 else None,
        }
        if target_ver == LEDGER_V2:
            entry_body["registered_model_bundles_sha256"] = dict(registered_model_bundles_sha256)
            if input_commit is not None or input_live_forecasts_sha256 is not None or (
                trusted_checkpoint is not None and mode == "prospective_strict"
            ):
                entry_body.update(input_commit=input_commit, input_live_forecasts_sha256=input_live_forecasts_sha256)
                try:
                    head = verify_ledger_git_ancestry(root, trusted_checkpoint, input_commit=input_commit)
                    _verify_forecast_inputs(root, [entry_body], parsed_cp if trusted_checkpoint is not None else None,
                                            head, require_file=True)
                except (OSError, ValueError, TypeError, RecursionError) as exc:
                    raise LedgerIntegrityError(f"Invalid new ledger input: {exc}") from exc
            if expected_registry_sha256 is not None:
                if not _SHA256_RE.fullmatch(expected_registry_sha256) or expected_registry_sha256 == GENESIS_PREV_SHA256:
                    raise LedgerIntegrityError("invalid registry_sha256")
                entry_body["registry_sha256"] = expected_registry_sha256
        errors = _validate_entry_metadata(entry_body, seq, cut_ts, iss_ts, expected_registered_bundles)
        if errors:
            raise LedgerIntegrityError("; ".join(errors))

        # Compare normalized seal metadata before monotonicity so historical retries are safe.
        for ent in ver.entries:
            if ent["cycle_utc"] == c_iso and ent["cutoff_channel"] == ch and ent["cutoff_mode"] == mode:
                keys = (
                    "input_commit", "input_live_forecasts_sha256",
                    "schema_version", "snapshot_id", "snapshot_relpath", "snapshot_sha256", "snapshot_bytes",
                    "snapshot_rows", "models_included", "models_excluded_cutoff", "models_partially_excluded_cutoff",
                    "models_missing_other",
                    "target_vars", "leads_hours", "tp07_bundle_sha256", "tp07_dual_head_bundle_sha256",
                    "tp07_ext_t2m_bundle_sha256", "registered_model_bundles_sha256", "registry_sha256",
                )
                # Original 22-key entries predate partial exclusions.
                existing = {"models_partially_excluded_cutoff": {}, **ent}
                changed = [key for key in keys if existing.get(key) != entry_body.get(key)]
                if changed:
                    raise LedgerIntegrityError(f"Conflicting duplicate ledger entry for ({c_iso}, {ch}, {mode}): {changed}")
                return ent, False

        if ver.entries and iss_ts < to_utc_ns(ver.entries[-1]["issued_utc"]):
            raise LedgerIntegrityError(f"Refusing non-monotonic issued_utc ({iss_ts})")
        if any(ent["snapshot_relpath"] == snapshot_result.relpath for ent in ver.entries):
            raise LedgerIntegrityError(f"Duplicate snapshot_relpath={snapshot_result.relpath!r}")
        try:
            _check_snapshot(root, entry_body, c_ts, cut_ts, iss_ts, verify_parquet_contents=target_ver == LEDGER_V2)
        except Exception as exc:
            raise LedgerIntegrityError(f"Refusing invalid snapshot: {exc}") from exc

        lp.parent.mkdir(parents=True, exist_ok=True)
        entry_body["entry_sha256"] = compute_entry_sha256(entry_body)
        new_line = canonical_json_bytes(entry_body) + b"\n"

        existing_bytes = lp.read_bytes() if lp.is_file() else b""
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=lp.parent,
                prefix=f".{lp.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(existing_bytes)
                fh.write(new_line)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, lp)
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        return entry_body, True
