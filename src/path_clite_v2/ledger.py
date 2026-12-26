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

import hashlib
import json
import os
import tempfile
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
LEDGER_SCHEMA_VERSION: Final[str] = "path_clite_v2_ledger_v1"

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


def _validate_prospective_rows(df: pd.DataFrame, cutoff: pd.Timestamp) -> None:
    """Apply identical prospective checks before sealing and on every Parquet audit."""
    upstream = to_utc_ns(df["upstream_last_modified_utc"])
    seen = to_utc_ns(df["wall_clock_first_seen_utc"])
    effective = to_utc_ns(df["effective_avail_utc"])
    max_input = to_utc_ns(df["max_input_effective_avail_utc"])
    for ts in (upstream, seen, effective, max_input):
        if ts.isna().any():
            raise ValueError(f"prospective_strict rows have NaT {ts.name}")
        if (ts > cutoff).any():
            raise ValueError(f"prospective_strict {ts.name} > cutoff_utc")
    if (effective != max_input).any():
        raise ValueError("prospective_strict effective_avail_utc != max_input_effective_avail_utc")
    if (effective != upstream.where(upstream >= seen, seen)).any():
        raise ValueError("prospective_strict effective_avail_utc must equal max of both arrival components")
    tiers = df["availability_tier"]
    if tiers.isna().any() or (tiers != "live_wallclock_verified").any():
        raise ValueError("prospective_strict requires availability_tier == live_wallclock_verified")
    valid = to_utc_ns(df["forecast_valid_time_utc"])
    if valid.isna().any() or (valid <= cutoff).any():
        raise ValueError("prospective_strict has missing valid time or forecast_valid_time_utc <= cutoff_utc")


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
            _validate_prospective_rows(work, t_cut)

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

    def to_dict(self, *, include_entries: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "valid": bool(self.valid),
            "ledger_path": self.ledger_path,
            "n_entries": int(self.n_entries),
            "head_sha256": self.head_sha256,
            "violations": list(self.violations),
        }
        if include_entries:
            d["entries"] = list(self.entries)
        return json_sanitize(d)


def _is_safe_relpath(rel: str) -> bool:
    if not rel or rel.startswith("/") or rel.startswith("\\"):
        return False
    parts = Path(rel).parts
    return ".." not in parts and len(parts) >= 1


def verify_ledger_chain(
    ledger_path: Path | str,
    base_dir: Path | str | None = None,
    *,
    verify_parquet_contents: bool = True,
    expected_head_sha256: str | None = None,
    raise_on_error: bool = False,
    require_nonempty: bool = False,
) -> LedgerVerificationResult:
    """Cryptographically verify the entire `ledger_chain.jsonl` hash chain and every referenced snapshot."""
    lp = Path(ledger_path)
    root = Path(base_dir).resolve() if base_dir is not None else lp.parent.resolve()
    violations: list[str] = []
    entries: list[dict[str, Any]] = []

    raw_bytes = lp.read_bytes() if lp.is_file() else None
    if not raw_bytes:
        if require_nonempty or expected_head_sha256 is not None:
            state = "missing" if raw_bytes is None else "empty"
            violations.append(f"Ledger {state} at {lp}, expected a nonempty chain")
        if raise_on_error and violations:
            raise LedgerIntegrityError("; ".join(violations))
        return LedgerVerificationResult(not violations, str(lp), 0, None, violations, [])

    # Strict LF-only canonical byte validation (catches CRLF insertion and missing trailing LF truncation!)
    if b"\r" in raw_bytes:
        violations.append("Ledger contains forbidden CR (\\r / CRLF) bytes; strict LF-only canonical JSONL required")
    if not raw_bytes.endswith(b"\n"):
        violations.append("Ledger missing mandatory trailing LF (\\n) byte (possible 1-byte truncation)")

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        violations.append(f"Ledger UTF-8 decode failure: {exc}")
        res = LedgerVerificationResult(False, str(lp), 0, None, violations, [])
        if raise_on_error:
            raise LedgerIntegrityError("; ".join(violations))
        return res

    lines = raw_text[:-1].split("\n") if raw_text.endswith("\n") else raw_text.split("\n")
    prev_hash = GENESIS_PREV_SHA256
    prev_issued_ts: pd.Timestamp | None = None
    seen_triple: set[tuple[str, str, str]] = set()
    seen_relpaths: set[str] = set()

    for idx, line in enumerate(lines):
        if not line.strip():
            violations.append(f"Line {idx}: blank line forbidden in canonical JSONL ledger")
            continue
        try:
            obj = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant {c}")))
        except Exception as exc:
            violations.append(f"Line {idx}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            violations.append(f"Line {idx}: entry is not a JSON object")
            continue

        missing_f = [k for k in REQUIRED_LEDGER_FIELDS if k not in obj]
        if missing_f:
            violations.append(f"Line {idx}: missing required fields {missing_f}")
            continue

        if obj["schema_version"] != LEDGER_SCHEMA_VERSION:
            violations.append(f"Line {idx}: schema_version={obj['schema_version']!r} != {LEDGER_SCHEMA_VERSION!r}")

        if obj["seq"] != idx:
            violations.append(f"Line {idx}: seq={obj['seq']!r} != expected {idx}")

        if obj["prev_chain_sha256"] != prev_hash:
            violations.append(
                f"Line {idx}: prev_chain_sha256={obj['prev_chain_sha256']} != expected {prev_hash}"
            )

        recomputed_entry_sha = compute_entry_sha256(obj)
        if obj["entry_sha256"] != recomputed_entry_sha:
            violations.append(
                f"Line {idx}: entry_sha256 mismatch (stored={obj['entry_sha256']} != recomputed={recomputed_entry_sha})"
            )

        # Verify canonical serialization byte-exactness
        canonical_line = canonical_json_bytes(obj).decode("ascii")
        if line != canonical_line:
            violations.append(f"Line {idx}: non-canonical JSON formatting detected")

        # Validate cycle, cutoff_channel, cutoff_mode, cutoff_utc, issued_utc monotonicity
        ch = str(obj["cutoff_channel"])
        mode = str(obj["cutoff_mode"])
        if ch not in CUTOFF_CHANNELS:
            violations.append(f"Line {idx}: invalid cutoff_channel={ch!r}")
        if mode not in CUTOFF_MODES:
            violations.append(f"Line {idx}: invalid cutoff_mode={mode!r}")

        cycle_ts = to_utc_ns(obj["cycle_utc"])
        cutoff_ts = to_utc_ns(obj["cutoff_utc"])
        issued_ts = to_utc_ns(obj["issued_utc"])
        if pd.isna(cycle_ts) or pd.isna(cutoff_ts) or pd.isna(issued_ts):
            violations.append(f"Line {idx}: invalid timestamp(s)")
        else:
            if ch in CUTOFF_CHANNELS:
                exp_cut = compute_cutoff_utc(cycle_ts, ch)
                if cutoff_ts != exp_cut:
                    violations.append(
                        f"Line {idx}: cutoff_utc={format_utc_iso(cutoff_ts)} != expected {format_utc_iso(exp_cut)}"
                    )
            if issued_ts < cutoff_ts:
                violations.append(
                    f"Line {idx}: backdated issued_utc ({format_utc_iso(issued_ts)}) < cutoff_utc ({format_utc_iso(cutoff_ts)})"
                )
            if prev_issued_ts is not None and issued_ts < prev_issued_ts:
                violations.append(
                    f"Line {idx}: non-monotonic issued_utc ({format_utc_iso(issued_ts)}) < prev ({format_utc_iso(prev_issued_ts)})"
                )
            prev_issued_ts = issued_ts

        # Enforce strict disjointness (models_included ∩ models_excluded_cutoff == ∅),
        # validate models_partially_excluded_cutoff (if present), and enforce Spec Ruling L7
        inc_raw = obj.get("models_included")
        exc_raw = obj.get("models_excluded_cutoff")
        if not isinstance(inc_raw, list) or not isinstance(exc_raw, list):
            violations.append(f"Line {idx}: models_included and models_excluded_cutoff must be lists")
        else:
            inc_low = {str(m).strip().lower() for m in inc_raw if str(m).strip()}
            exc_low = {str(m).strip().lower() for m in exc_raw if str(m).strip()}
            ov_models = sorted(inc_low & exc_low)
            if ov_models:
                violations.append(
                    f"Line {idx}: contradictory models in BOTH models_included and models_excluded_cutoff: {ov_models}"
                )
            if "models_partially_excluded_cutoff" in obj and obj["models_partially_excluded_cutoff"] is not None:
                part_raw = obj["models_partially_excluded_cutoff"]
                if not isinstance(part_raw, dict):
                    violations.append(f"Line {idx}: models_partially_excluded_cutoff must be a dict")
                else:
                    for pk_m, pk_leads in part_raw.items():
                        pk_low = str(pk_m).strip().lower()
                        if pk_low not in inc_low:
                            violations.append(
                                f"Line {idx}: partially excluded model {pk_m!r} missing from models_included"
                            )
                        if pk_low in exc_low:
                            violations.append(
                                f"Line {idx}: partially excluded model {pk_m!r} must not also be in models_excluded_cutoff"
                            )
                        if (
                            not isinstance(pk_leads, list)
                            or len(pk_leads) == 0
                            or not all(isinstance(h, int) and not isinstance(h, bool) for h in pk_leads)
                            or pk_leads != sorted(set(pk_leads))
                        ):
                            violations.append(
                                f"Line {idx}: invalid partial-exclusion leads for {pk_m!r}: {pk_leads!r}"
                            )
            # Spec Ruling L7: fail-closed when models_included is empty OR snapshot_rows <= 0
            snap_rows_ent = int(obj["snapshot_rows"])
            if len(inc_low) == 0 or snap_rows_ent <= 0:
                l7_ok = (
                    mode == "prospective_strict"
                    and snap_rows_ent == 0
                    and len(inc_low) == 0
                    and len(exc_low) >= 1
                    and pd.notna(issued_ts)
                    and pd.notna(cutoff_ts)
                    and issued_ts > cutoff_ts
                )
                if not l7_ok:
                    violations.append(
                        f"Line {idx}: Spec Ruling L7 violation: 0-row or empty-models_included entry permitted ONLY for "
                        f"0-row post-cutoff prospective_strict with models_included==[] and >=1 cutoff-excluded model "
                        f"(mode={mode!r}, snapshot_rows={snap_rows_ent}, n_included={len(inc_low)}, n_excluded={len(exc_low)}, "
                        f"issued_gt_cutoff={bool(pd.notna(issued_ts) and pd.notna(cutoff_ts) and issued_ts > cutoff_ts)})"
                    )

        triple = (str(obj["cycle_utc"]), ch, mode)
        if triple in seen_triple:
            violations.append(f"Line {idx}: duplicate (cycle_utc, cutoff_channel, cutoff_mode)={triple}")
        seen_triple.add(triple)

        rel = str(obj["snapshot_relpath"])
        if not _is_safe_relpath(rel):
            violations.append(f"Line {idx}: unsafe snapshot_relpath={rel!r}")
        elif rel in seen_relpaths:
            violations.append(f"Line {idx}: duplicate snapshot_relpath={rel!r}")
        else:
            seen_relpaths.add(rel)
            snap_path = (root / rel).resolve()
            if not snap_path.is_relative_to(root):
                violations.append(f"Line {idx}: snapshot path escapes ledger root: {snap_path}")
            elif not snap_path.is_file():
                violations.append(f"Line {idx}: missing snapshot file {snap_path}")
            else:
                act_bytes = int(snap_path.stat().st_size)
                if act_bytes != int(obj["snapshot_bytes"]):
                    violations.append(
                        f"Line {idx}: snapshot_bytes mismatch for {rel}: actual={act_bytes} != ledger={obj['snapshot_bytes']}"
                    )
                act_sha = compute_file_sha256(snap_path)
                if act_sha != str(obj["snapshot_sha256"]):
                    violations.append(
                        f"Line {idx}: snapshot_sha256 mismatch for {rel}: actual={act_sha} != ledger={obj['snapshot_sha256']}"
                    )
                if verify_parquet_contents:
                    try:
                        info = validate_parquet_contract(
                            snap_path,
                            SHADOW_FORECASTS_V2_SCHEMA,
                            primary_key=SHADOW_FORECASTS_V2_PK,
                        )
                        if info["rows"] != int(obj["snapshot_rows"]):
                            violations.append(
                                f"Line {idx}: snapshot_rows mismatch for {rel}: actual={info['rows']} != ledger={obj['snapshot_rows']}"
                            )
                        if info["rows"] > 0:
                            sdf = pd.read_parquet(
                                snap_path,
                                columns=[
                                    "forecast_init_time_utc",
                                    "forecast_valid_time_utc",
                                    "cutoff_channel",
                                    "cutoff_mode",
                                    "cutoff_utc",
                                    "shadow_forecast_issued_utc",
                                    "snapshot_id",
                                    "max_input_effective_avail_utc",
                                    "effective_avail_utc",
                                    "upstream_last_modified_utc",
                                    "wall_clock_first_seen_utc",
                                    "availability_tier",
                                    "target_var",
                                    "pred_value",
                                ],
                            )
                            # Always cross-check Parquet metadata columns against ledger entry fields
                            if pd.notna(cycle_ts):
                                init_u = to_utc_ns(sdf["forecast_init_time_utc"]).unique()
                                if len(init_u) != 1 or pd.isna(init_u[0]) or to_utc_ns(init_u[0]) != cycle_ts:
                                    violations.append(
                                        f"Line {idx}: Parquet forecast_init_time_utc mismatch inside {rel}"
                                    )
                            ch_u = set(sdf["cutoff_channel"].astype(str).unique())
                            if ch_u != {ch}:
                                violations.append(
                                    f"Line {idx}: Parquet cutoff_channel={sorted(ch_u)} != ledger {ch!r} inside {rel}"
                                )
                            mode_u = set(sdf["cutoff_mode"].astype(str).unique())
                            if mode_u != {mode}:
                                violations.append(
                                    f"Line {idx}: Parquet cutoff_mode={sorted(mode_u)} != ledger {mode!r} inside {rel}"
                                )
                            if pd.notna(cutoff_ts):
                                cut_u = to_utc_ns(sdf["cutoff_utc"]).unique()
                                if len(cut_u) != 1 or pd.isna(cut_u[0]) or to_utc_ns(cut_u[0]) != cutoff_ts:
                                    violations.append(
                                        f"Line {idx}: Parquet cutoff_utc mismatch inside {rel}"
                                    )
                            sid_u = set(sdf["snapshot_id"].astype(str).unique())
                            if sid_u != {str(obj["snapshot_id"])}:
                                violations.append(
                                    f"Line {idx}: Parquet snapshot_id={sorted(sid_u)} != ledger {obj['snapshot_id']!r} inside {rel}"
                                )

                            # Universal finite pred_value + wind >= 0.0 check
                            p_vals = pd.to_numeric(sdf["pred_value"], errors="coerce").to_numpy(dtype=np.float64)
                            if np.any(~np.isfinite(p_vals)):
                                violations.append(
                                    f"Line {idx}: {int(np.sum(~np.isfinite(p_vals)))} non-finite pred_value rows inside {rel}"
                                )
                            w_m = sdf["target_var"].astype(str) == "wind10m_ms"
                            if bool(w_m.any()):
                                wv = p_vals[w_m.to_numpy()]
                                if np.any(~np.isfinite(wv)) or np.any(wv < 0.0):
                                    violations.append(
                                        f"Line {idx}: invalid/negative wind10m_ms prediction inside {rel}"
                                    )

                            issued = to_utc_ns(sdf["shadow_forecast_issued_utc"])
                            if (
                                issued.isna().any()
                                or (issued < cutoff_ts).any()
                                or (issued.dt.floor("s") != issued_ts.floor("s")).any()
                            ):
                                violations.append(
                                    f"Line {idx}: invalid shadow_forecast_issued_utc or mismatch with issued_utc inside {rel}"
                                )
                            if mode == "prospective_strict" and pd.notna(cutoff_ts):
                                _validate_prospective_rows(sdf, cutoff_ts)
                    except Exception as exc:
                        violations.append(f"Line {idx}: snapshot Parquet validation failed for {rel}: {exc}")

        prev_hash = str(obj["entry_sha256"])
        entries.append(obj)

    head_sha = entries[-1]["entry_sha256"] if entries else None
    if expected_head_sha256 is not None and head_sha != expected_head_sha256:
        violations.append(f"Ledger head_sha256 mismatch: actual={head_sha} != expected={expected_head_sha256}")

    res = LedgerVerificationResult(
        valid=(len(violations) == 0),
        ledger_path=str(lp),
        n_entries=len(entries),
        head_sha256=head_sha,
        violations=violations,
        entries=entries,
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
) -> tuple[dict[str, Any], bool]:
    """Verify existing chain and atomically append a canonical hash-linked entry to `ledger_chain.jsonl`.

    Returns `(entry_dict, appended_bool)`. If exact `(cycle_utc, cutoff_channel, cutoff_mode)` already
    exists with identical `snapshot_sha256`, returns `(existing_entry, False)` as an idempotent no-op.
    If it exists with differing `snapshot_sha256`, raises `LedgerIntegrityError`.
    """
    lp = assert_safe_v2_output_path(ledger_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    root = Path(base_dir).resolve() if base_dir is not None else lp.parent.resolve()

    # 1. Verify existing chain + SHA-256 of EVERY historical snapshot file strictly BEFORE appending!
    ver = verify_ledger_chain(lp, base_dir=root, verify_parquet_contents=False, raise_on_error=True)

    c_ts = to_utc_ns(cycle_utc)
    cut_ts = compute_cutoff_utc(c_ts, cutoff_channel)
    iss_ts = to_utc_ns(issued_utc)
    if pd.isna(iss_ts):
        raise ValueError(f"Invalid issued_utc={issued_utc!r}")
    if iss_ts < cut_ts:
        raise LedgerIntegrityError(
            f"Refusing backdated ledger entry: issued_utc ({format_utc_iso(iss_ts)}) < cutoff_utc ({format_utc_iso(cut_ts)})"
        )

    c_iso = format_utc_iso(c_ts)
    ch = str(cutoff_channel).lower()
    mode = str(cutoff_mode).lower()

    # 1b. Enforce strict disjointness, partial-exclusion consistency, and Spec Ruling L7 before writing!
    inc_norm = sorted(str(x).strip() for x in set(models_included) if str(x).strip())
    exc_norm = sorted(str(x).strip() for x in set(models_excluded_cutoff) if str(x).strip())
    inc_low = {m.lower() for m in inc_norm}
    exc_low = {m.lower() for m in exc_norm}
    overlap = sorted(inc_low & exc_low)
    if overlap:
        raise LedgerIntegrityError(
            f"Refusing contradictory ledger entry: models in BOTH models_included and "
            f"models_excluded_cutoff: {overlap}"
        )

    partial_norm: dict[str, list[int]] = {}
    if models_partially_excluded_cutoff is not None:
        if not isinstance(models_partially_excluded_cutoff, Mapping):
            raise LedgerIntegrityError(
                f"Invalid models_partially_excluded_cutoff: expected mapping, got {type(models_partially_excluded_cutoff).__name__}"
            )
        for mk, mleads in sorted(models_partially_excluded_cutoff.items(), key=lambda kv: str(kv[0])):
            m_str = str(mk).strip()
            if isinstance(mleads, (str, bytes)) or not isinstance(mleads, (Sequence, set, frozenset)):
                raise LedgerIntegrityError(
                    f"Invalid models_partially_excluded_cutoff entry for {mk!r}: {mleads!r}"
                )
            raw_leads = list(mleads)
            if not raw_leads or any(
                isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) for h in raw_leads
            ):
                raise LedgerIntegrityError(
                    f"Invalid models_partially_excluded_cutoff leads for {mk!r}: {mleads!r}"
                )
            leads_sorted = sorted({int(h) for h in raw_leads})
            if not m_str or not leads_sorted:
                raise LedgerIntegrityError(
                    f"Invalid models_partially_excluded_cutoff entry for {mk!r}: {mleads!r}"
                )
            if m_str.lower() not in inc_low:
                raise LedgerIntegrityError(
                    f"Refusing models_partially_excluded_cutoff model {m_str!r} not in models_included"
                )
            if m_str.lower() in exc_low:
                raise LedgerIntegrityError(
                    f"Refusing models_partially_excluded_cutoff model {m_str!r} also in models_excluded_cutoff"
                )
            partial_norm[m_str] = leads_sorted

    snap_rows = int(snapshot_result.n_rows)
    if len(inc_norm) == 0 or snap_rows <= 0:
        l7_ok = (
            mode == "prospective_strict"
            and snap_rows == 0
            and len(inc_norm) == 0
            and len(exc_norm) >= 1
            and iss_ts > cut_ts
        )
        if not l7_ok:
            raise LedgerIntegrityError(
                f"Spec Ruling L7 violation: refusing 0-row or empty-models_included entry "
                f"(mode={mode!r}, snapshot_rows={snap_rows}, n_included={len(inc_norm)}, n_excluded={len(exc_norm)}, "
                f"issued_utc={format_utc_iso(iss_ts)}, cutoff_utc={format_utc_iso(cut_ts)})"
            )

    # 2. Check duplicate (cycle_utc, cutoff_channel, cutoff_mode)
    for ent in ver.entries:
        if ent["cycle_utc"] == c_iso and ent["cutoff_channel"] == ch and ent["cutoff_mode"] == mode:
            if ent["snapshot_sha256"] == snapshot_result.sha256:
                return ent, False
            raise LedgerIntegrityError(
                f"Conflicting duplicate ledger entry for ({c_iso}, {ch}, {mode}): "
                f"existing snapshot_sha256={ent['snapshot_sha256']} != {snapshot_result.sha256}"
            )

    # 3. Enforce monotonic non-decreasing issued_utc
    if ver.entries:
        prev_iss = to_utc_ns(ver.entries[-1]["issued_utc"])
        if iss_ts < prev_iss:
            raise LedgerIntegrityError(
                f"Refusing non-monotonic issued_utc ({format_utc_iso(iss_ts)}) < prev ({format_utc_iso(prev_iss)})"
            )

    prev_sha = ver.head_sha256 if ver.head_sha256 is not None else GENESIS_PREV_SHA256
    seq = ver.n_entries

    entry_body: dict[str, Any] = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "seq": int(seq),
        "prev_chain_sha256": prev_sha,
        "snapshot_id": snapshot_result.snapshot_id,
        "snapshot_relpath": snapshot_result.relpath,
        "snapshot_sha256": snapshot_result.sha256,
        "snapshot_bytes": int(snapshot_result.n_bytes),
        "snapshot_rows": int(snapshot_result.n_rows),
        "cycle_utc": c_iso,
        "cutoff_channel": ch,
        "cutoff_utc": format_utc_iso(cut_ts),
        "issued_utc": format_utc_iso(iss_ts),
        "cutoff_mode": mode,
        "models_included": inc_norm,
        "models_excluded_cutoff": exc_norm,
        "models_partially_excluded_cutoff": partial_norm,
        "models_missing_other": sorted(str(x) for x in set(models_missing_other)),
        "target_vars": sorted(str(x) for x in set(target_vars)),
        "leads_hours": sorted(int(x) for x in set(leads_hours)),
        "tp07_bundle_sha256": str(tp07_bundle_sha256),
        "tp07_dual_head_bundle_sha256": str(tp07_dual_head_bundle_sha256),
        "tp07_ext_t2m_bundle_sha256": str(tp07_ext_t2m_bundle_sha256) if tp07_ext_t2m_bundle_sha256 else None,
    }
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
