"""Ledger security cases L01–L27. All destructive operations use pytest's tmp_path."""

import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pandas as pd
import pyarrow.parquet as pq
import pytest

from path_clite_v2.cutoff import compute_cutoff_utc
from path_clite_v2.ledger import (
    BASELINE_ANCHOR_ENTRY_SHA256,
    DEFAULT_V2_START_SEQ,
    LEDGER_V1,
    LEDGER_V2,
    append_ledger_entry,
    build_snapshot_id,
    verify_ledger_chain,
    write_immutable_snapshot,
)
from path_clite_v2.schemas import (
    FROZEN_TP07_DIR_BUNDLE_SHA256,
    FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
    FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    SHADOW_FORECASTS_V2_SCHEMA,
    LedgerIntegrityError,
)


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "artifacts/path_clite_v2/ledger_chain.jsonl"
REGISTRY = ROOT / "bundle/registry/model_registry.json"
ANCHOR = (19, BASELINE_ANCHOR_ENTRY_SHA256)
BUNDLES = "registered_model_bundles_sha256"
PARTIAL = "models_partially_excluded_cutoff"
STRICT = "prospective_strict"
AUDIT = "retroactive_catchup_audit"
OTHER_SHA = hashlib.sha256(b"replacement model bundle").hexdigest()


def _bundles():
    models = json.loads(REGISTRY.read_bytes())["models"]
    return {m["model_tag"]: m["bundle_sha256"] for m in models if m["enabled"]}


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()


def _signed_line(entry, **changes):
    """Rebuild the digest independently of the ledger's serializer and hash function."""
    body = {**entry, **changes}
    body.pop("entry_sha256", None)
    body["entry_sha256"] = hashlib.sha256(_canonical(body)).hexdigest()
    return _canonical(body) + b"\n"


def _valid(path, **checks):
    result = verify_ledger_chain(path, require_nonempty=True, **checks)
    assert result.valid, result.violations
    assert not result.violations
    assert result.n_entries == len(result.entries) > 0
    assert result.head_sha256 == result.entries[-1]["entry_sha256"]
    assert path.read_bytes() == b"".join(_signed_line(e) for e in result.entries)
    return result


def _rejected(path, *reasons, **checks):
    result = verify_ledger_chain(path, **checks)
    assert not result.valid, f"Accepted invalid ledger, expected {reasons}"
    for reason in reasons:
        assert any(reason in error for error in result.violations), result.violations
    return result.violations


def _append(path, args, **checks):
    entry, appended = append_ledger_entry(path, **args, **checks)
    assert appended is True
    assert path.read_bytes().endswith(_signed_line(entry))
    return entry


def _refused(path, args, reason):
    before = path.read_bytes() if path.exists() else None
    with pytest.raises(LedgerIntegrityError) as exc:
        append_ledger_entry(path, **args)
    assert reason in str(exc.value)
    assert (path.read_bytes() if path.exists() else None) == before


def _candidate(path, *, version=LEDGER_V2, day=0, channel="fast", mode=STRICT, empty=False, **row_changes):
    """Make a real immutable Parquet and the corresponding public append arguments."""
    cycle = pd.Timestamp("2026-12-26T00:00:00Z") + pd.Timedelta(days=day)
    cutoff = compute_cutoff_utc(cycle, channel)
    issued = cutoff + pd.Timedelta(seconds=1)
    seen = cutoff - pd.Timedelta(minutes=2)
    row = {
        "station_id": "WMO_56187",
        "model_tag": "tp07_round1",
        "forecast_init_time_utc": cycle,
        "forecast_lead_hours": 24,
        "forecast_valid_time_utc": cycle + pd.Timedelta(hours=24),
        "cutoff_channel": channel,
        "cutoff_mode": mode,
        "cutoff_utc": cutoff,
        "shadow_forecast_issued_utc": issued,
        "target_var": "t2m_c",
        "pred_value": 7.25,
        "wind_clamped": False,
        "is_official_agency": False,
        "provenance_class": "tp07_frozen_dual_head",
        "station_regime": "existing",
        "model_artifact_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        "models_used_csv": "GFS",
        "n_models_used": 1,
        "upstream_last_modified_utc": seen - pd.Timedelta(seconds=30),
        "wall_clock_first_seen_utc": seen,
        "effective_avail_utc": seen,
        "max_input_effective_avail_utc": seen,
        "availability_tier": "live_wallclock_verified",
        "snapshot_id": build_snapshot_id(cycle, channel, mode),
        **row_changes,
    }
    key = dict(cycle_utc=cycle, cutoff_channel=channel, cutoff_mode=mode)
    snapshot = write_immutable_snapshot(
        pd.DataFrame([] if empty else [row]), path.parent / "snapshots", **key
    )
    assert snapshot.n_rows == (0 if empty else 1)
    assert snapshot.sha256 == hashlib.sha256(snapshot.path.read_bytes()).hexdigest()
    args = {
        **key,
        "ledger_schema_version": version,
        "snapshot_result": snapshot,
        "issued_utc": issued,
        "models_included": [] if empty else ["noaa_gfs"],
        "models_excluded_cutoff": ["ecmwf_ifs_hres"],
        "models_missing_other": [],
        PARTIAL: {},
        "target_vars": [] if empty else ["t2m_c"],
        "leads_hours": [] if empty else [24],
        "tp07_bundle_sha256": FROZEN_TP07_DIR_BUNDLE_SHA256,
        "tp07_dual_head_bundle_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        "tp07_ext_t2m_bundle_sha256": FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    }
    if version == LEDGER_V2:
        args[BUNDLES] = _bundles()
    return args


@pytest.fixture
def ledger(tmp_path):
    # Keep even the target of a ../ traversal within this test's private directory.
    return tmp_path / "store" / HISTORY.name


@pytest.fixture
def historical(ledger):
    shutil.copytree(HISTORY.parent / "snapshots", ledger.parent / "snapshots")
    shutil.copyfile(HISTORY, ledger)
    return ledger


@pytest.fixture
def sealed(ledger):
    args = _candidate(ledger)
    entry = _append(ledger, args)
    assert _valid(ledger, expected_registered_bundles=_bundles()).entries == [entry]
    return args, entry


@pytest.fixture
def checkpoint():
    # Pin the original deployment independently of the ledger under test.
    return {
        "ledger_commit": "0982ccb0d33ddf761b794fcd4b4d427c49e1167b",
        "n_entries": 20,
        "head_sha256": "dba76ef27a8799a1e65a7f09a8321579e96f8da5a8e451dd33f6867deb1393fd",
        "registry_sha256": hashlib.sha256(REGISTRY.read_bytes()).hexdigest(),
        "issued_utc": "2026-12-26T00:24:41Z",
    }


def test_l01_historical_20_entry_v1_chain_and_anchor(checkpoint):
    result = _valid(
        HISTORY, verify_parquet_contents=True, strict_v1_23_keys=True, trusted_anchor=ANCHOR,
        trusted_checkpoint=checkpoint,
    )
    assert (result.n_entries, result.v1_count, result.v2_count, result.first_v2_seq) == (20, 20, 0, None)
    assert all(len(entry) == 23 and entry["schema_version"] == LEDGER_V1 for entry in result.entries)
    assert result.entries[19]["entry_sha256"] == BASELINE_ANCHOR_ENTRY_SHA256 == checkpoint["head_sha256"]


@pytest.mark.parametrize("start", [20, 21], ids=["direct-transition", "F15"])
def test_l02_mixed_chain_preserves_historical_bytes_and_transition(historical, start):
    assert DEFAULT_V2_START_SEQ == 21
    original = HISTORY.read_bytes()
    assert historical.read_bytes() == original
    checks = dict(trusted_anchor=ANCHOR, v2_start_seq=start)
    previous = BASELINE_ANCHOR_ENTRY_SHA256
    if start == 21:
        bridge = _append(historical, _candidate(historical, version=LEDGER_V1), **checks)
        assert (bridge["seq"], bridge["schema_version"], bridge["prev_chain_sha256"]) == (20, LEDGER_V1, previous)
        assert BUNDLES not in bridge
        previous = bridge["entry_sha256"]

    entry = _append(historical, _candidate(historical, channel="full"), **checks)
    assert (entry["seq"], entry["schema_version"], entry["prev_chain_sha256"]) == (start, LEDGER_V2, previous)
    assert entry[BUNDLES] == _bundles() and entry["snapshot_rows"] == 1
    assert b"".join(historical.read_bytes().splitlines(keepends=True)[:20]) == original
    result = _valid(
        historical, strict_v1_23_keys=True, verify_parquet_contents=True, expected_registered_bundles=_bundles(),
        **checks,
    )
    assert (result.first_v2_seq, result.v1_count, result.v2_count) == (start, start, 1)
    assert result.entries[start] == entry
    wrong_start = 21 if start == 20 else 20
    _rejected(historical, "v2_start_seq", v2_start_seq=wrong_start, verify_parquet_contents=False)


def test_l03_v1_rejects_registered_model_bundles(ledger):
    args = _candidate(ledger, version=LEDGER_V1)
    _refused(ledger, {**args, BUNDLES: _bundles()}, BUNDLES)
    entry = _append(ledger, args)
    ledger.write_bytes(_signed_line(entry, **{BUNDLES: _bundles()}))
    _rejected(ledger, "unexpected keys", BUNDLES)


@pytest.mark.parametrize(
    "bad_map,reason",
    [
        (None, "missing required fields"),
        ({}, "non-empty dict"),
        ({"tp08_wind10m": ""}, "invalid SHA-256"),
        ({"tp08_wind10m": "z" * 64}, "invalid SHA-256"),
        ({"tp08_wind10m": "0" * 64}, "invalid SHA-256"),
    ],
    ids=["missing", "empty-map", "empty-digest", "non-hex", "zero-digest"],
)
def test_l04_v2_requires_nonempty_valid_bundle_map(ledger, sealed, bad_map, reason):
    args, entry = sealed
    if bad_map is None:
        del args[BUNDLES], entry[BUNDLES]
    else:
        args[BUNDLES] = entry[BUNDLES] = bad_map
    _refused(ledger.with_name("new.jsonl"), args, BUNDLES)
    ledger.write_bytes(_signed_line(entry))
    _rejected(ledger, reason, BUNDLES, verify_parquet_contents=False)


@pytest.mark.parametrize("unknown", ["path_clite_v2_ledger_v3", "path_clite_v2_ledger_v1_extra"])
def test_l05_unknown_schema_version_rejected(ledger, sealed, unknown):
    args, entry = sealed
    _refused(ledger.with_name("new.jsonl"), {**args, "ledger_schema_version": unknown}, "ledger_schema_version")
    ledger.write_bytes(_signed_line(entry, schema_version=unknown))
    _rejected(ledger, "invalid schema_version", unknown)


def _attempt_second_entry(path, first, args, reason):
    """Try the API and then splice a separately valid candidate onto the correct head."""
    _refused(path, args, reason)
    standalone = path.with_name("standalone.jsonl")
    second = _append(standalone, args)
    assert _valid(standalone).entries == [second]
    path.write_bytes(path.read_bytes() + _signed_line(second, seq=1, prev_chain_sha256=first["entry_sha256"]))
    errors = _rejected(path, reason)
    assert len(errors) == 1, errors


def test_l06_v2_to_v1_downgrade_rejected_on_append_and_replay(ledger, sealed):
    _, first = sealed
    args = _candidate(ledger, version=LEDGER_V1, channel="full")
    _attempt_second_entry(ledger, first, args, "downgrade")


@pytest.mark.parametrize("version", [LEDGER_V1, LEDGER_V2])
def test_l07_resigned_unrecognized_key_rejected(ledger, version):
    entry = _append(ledger, _candidate(ledger, version=version))
    ledger.write_bytes(_signed_line(entry, unrecognized_field="extra"))
    _rejected(ledger, "unexpected keys", "unrecognized_field")


@pytest.mark.parametrize("nested", [False, True], ids=["entry", "bundle-map"])
def test_l08_duplicate_json_key_with_valid_last_value_digest_rejected(ledger, sealed, nested):
    _, entry = sealed
    line = _signed_line(entry, models_missing_other=["dwd_icon_global"])
    key, malicious = (b'"tp07_round1":', _canonical(OTHER_SHA)) if nested else (b'"seq":', b"999")
    assert line.count(key) == 1
    forged = line.replace(key, key + malicious + b"," + key, 1)
    assert _signed_line(json.loads(forged)) == line
    ledger.write_bytes(forged)
    _rejected(ledger, "Duplicate JSON key")


@pytest.mark.parametrize(
    "field,value", [("seq", True), ("seq", 0.0), ("snapshot_rows", True), ("snapshot_bytes", False)]
)
def test_l09_bool_and_float_rejected_for_integer_fields(ledger, sealed, field, value):
    _, entry = sealed
    prefix = b""
    if field == "seq" and value is True:
        # True == 1 and 0.0 == 0. A numeric equality check alone would accept both.
        prefix = ledger.read_bytes()
        entry = _append(ledger, _candidate(ledger, channel="full"))
    if field != "snapshot_bytes":
        assert entry[field] == value and type(entry[field]) is int
    ledger.write_bytes(prefix + _signed_line(entry, **{field: value}))
    _rejected(ledger, field, "integer")


@pytest.mark.parametrize(
    "prefix,ending,reason",
    [
        (b"\xef\xbb\xbf", b"\n", "UTF-8 BOM"),
        (b"", b"\r\n", "CRLF"),
        (b"", b"\n\n", "blank line"),
        (b"", b"", "trailing LF"),
    ],
    ids=["bom", "crlf", "blank-line", "missing-lf"],
)
def test_l10_noncanonical_jsonl_framing_rejected(ledger, sealed, prefix, ending, reason):
    ledger.write_bytes(prefix + ledger.read_bytes()[:-1] + ending)
    _rejected(ledger, reason)


@pytest.mark.parametrize("field", ["tp07_bundle_sha256", "entry_sha256"])
def test_l11_one_byte_historical_edit_breaks_chain(historical, field):
    original = historical.read_bytes()
    lines = original.splitlines(keepends=True)
    digest = json.loads(lines[5])[field].encode()
    changed = (b"0" if digest[0:1] != b"0" else b"1") + digest[1:]
    lines[5] = lines[5].replace(digest, changed, 1)
    forged = b"".join(lines)
    assert sum(a != b for a, b in zip(original, forged, strict=True)) == 1
    historical.write_bytes(forged)
    errors = _rejected(historical, "Line 5: entry_sha256 mismatch", verify_parquet_contents=False)
    if field == "entry_sha256":
        assert any("Line 6: prev_chain_sha256" in error for error in errors)


def test_l12_valid_same_size_historical_parquet_replacement_fails_sha256(historical):
    entry = json.loads(historical.read_bytes().splitlines()[5])
    snapshot = historical.parent / entry["snapshot_relpath"]
    original = snapshot.read_bytes()
    assert hashlib.sha256(original).hexdigest() == entry["snapshot_sha256"]
    table = pq.read_table(snapshot)
    # Change only the writer identification in the Parquet footer. Size, schema,
    # data pages and row count still match, so only a byte digest can catch it.
    writer = pq.read_metadata(snapshot).created_by.encode()
    assert original.count(writer) == 1
    replacement = original.replace(writer, b"x" * len(writer))
    snapshot.write_bytes(replacement)
    assert snapshot.stat().st_size == entry["snapshot_bytes"]
    assert hashlib.sha256(replacement).hexdigest() != entry["snapshot_sha256"]
    assert pq.read_table(snapshot).equals(table, check_metadata=True)
    _rejected(historical, "snapshot_sha256 mismatch", verify_parquet_contents=False)


@pytest.mark.parametrize("removed", [0, 5], ids=["genesis", "middle"])
def test_l13_deletion_breaks_sequence_and_previous_hash(historical, removed):
    lines = historical.read_bytes().splitlines(keepends=True)
    del lines[removed]
    historical.write_bytes(b"".join(lines))
    _rejected(
        historical, f"Line {removed}: seq={removed + 1}", f"Line {removed}: prev_chain_sha256",
        verify_parquet_contents=False,
    )


def test_l14_tail_rollback_rejected_by_checkpoint_and_minimum_independently(historical, checkpoint):
    _valid(historical, trusted_checkpoint=checkpoint, expected_min_entries=20, verify_parquet_contents=False)
    lines = historical.read_bytes().splitlines(keepends=True)
    historical.write_bytes(b"".join(lines[:-1]))
    assert _valid(historical, verify_parquet_contents=False).n_entries == 19
    _rejected(historical, "ledger truncated", trusted_checkpoint=checkpoint, verify_parquet_contents=False)
    _rejected(historical, "expected_min_entries=20", expected_min_entries=20, verify_parquet_contents=False)


def test_l15_valid_synthetic_replacement_fails_independent_anchor_and_checkpoint(historical, checkpoint):
    replacement = historical.with_name("replacement.jsonl")
    for day in range(20):
        _append(replacement, _candidate(replacement, version=LEDGER_V1, day=day))
    replacement.replace(historical)
    chain = _valid(historical, strict_v1_23_keys=True, expected_min_entries=20, verify_parquet_contents=True)
    assert chain.n_entries == chain.v1_count == 20
    assert chain.head_sha256 != checkpoint["head_sha256"]
    _rejected(
        historical, "trusted anchor entry_sha256 mismatch", trusted_anchor=ANCHOR,
        verify_parquet_contents=False,
    )
    _rejected(
        historical, "checkpoint", "head_sha256 mismatch", trusted_checkpoint=checkpoint,
        verify_parquet_contents=False,
    )


@pytest.mark.parametrize("tag", ["tp08_wind10m", "tp07_round1", "tp07_ext_t2m"])
def test_l16_bundle_substitution_rejected_by_registry_and_tp07_cross_check(ledger, sealed, tag):
    _, entry = sealed
    trusted = _bundles()
    assert entry[BUNDLES][tag] == trusted[tag] != OTHER_SHA
    forged = {**entry[BUNDLES], tag: OTHER_SHA}
    ledger.write_bytes(_signed_line(entry, **{BUNDLES: forged}))
    # Isolate the registry and TP-0.7 pins from row-level artifact validation.
    if tag == "tp08_wind10m":
        _valid(ledger)
    else:
        _rejected(ledger, "mismatch with TP-0.7 bundle", tag, verify_parquet_contents=False)
    _rejected(
        ledger, "differs from registry", tag, expected_registered_bundles=trusted,
        verify_parquet_contents=False,
    )


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"model_artifact_sha256": OTHER_SHA}, "model_artifact_sha256 mismatch"),
        ({"model_tag": "unregistered_weather_model"}, "unregistered model_tag"),
    ],
    ids=["wrong-digest", "unknown-tag"],
)
def test_l17_resigned_parquet_row_must_match_registered_model(ledger, sealed, changes, reason):
    _, entry = sealed
    altered = ledger.parent / "altered" / ledger.name
    args = _candidate(altered, **changes)
    snapshot = args["snapshot_result"]
    assert snapshot.sha256 != entry["snapshot_sha256"]
    _refused(altered, args, reason)
    altered.write_bytes(_signed_line(entry, snapshot_sha256=snapshot.sha256, snapshot_bytes=snapshot.n_bytes))
    _valid(altered, expected_registered_bundles=_bundles(), verify_parquet_contents=False)
    _rejected(altered, reason, expected_registered_bundles=_bundles(), verify_parquet_contents=True)


@pytest.mark.parametrize("attack", ["traversal", "wrong-name", "file-symlink", "directory-symlink"])
def test_l18_noncanonical_or_symlink_snapshot_path_rejected(ledger, sealed, attack):
    args, entry = sealed
    snapshot = args["snapshot_result"].path
    if attack in ("traversal", "wrong-name"):
        rel = "../evil.parquet" if attack == "traversal" else entry["snapshot_relpath"].replace("_fast_", "_full_")
        shutil.copyfile(snapshot, ledger.parent / rel)
        ledger.write_bytes(_signed_line(entry, snapshot_relpath=rel))
        reason = "noncanonical snapshot_relpath"
    else:
        link = snapshot if attack == "file-symlink" else snapshot.parent
        target = link.rename(link.with_name("original-" + link.name))
        link.symlink_to(target, target_is_directory=target.is_dir())
        assert link.is_symlink()
        rel = entry["snapshot_relpath"]
        reason = "symlink forbidden"
    # Every redirected file exists and hashes correctly, even through the link.
    assert hashlib.sha256((ledger.parent / rel).read_bytes()).hexdigest() == entry["snapshot_sha256"]
    _rejected(ledger, reason)


def test_l19_non_monotonic_issue_time_rejected_even_after_own_cutoff(ledger):
    first = _append(ledger, _candidate(ledger, channel="full"))
    earlier = _candidate(ledger, channel="fast")
    cutoff = compute_cutoff_utc(earlier["cycle_utc"], "fast")
    assert cutoff < earlier["issued_utc"] < pd.Timestamp(first["issued_utc"])
    _attempt_second_entry(ledger, first, earlier, "non-monotonic issued_utc")


@pytest.mark.parametrize("conflict", ["snapshot_sha256", "models_excluded_cutoff", PARTIAL])
def test_l20_conflicting_seal_cannot_replace_bytes_or_metadata(ledger, sealed, conflict):
    args, original = sealed
    if conflict == "snapshot_sha256":
        alternative = ledger.parent / "other-writer" / ledger.name
        retry = _candidate(alternative, pred_value=8.5)
        assert retry["snapshot_result"].relpath == original["snapshot_relpath"]
        assert retry["snapshot_result"].sha256 != original["snapshot_sha256"]
        # The competing bytes and metadata would be valid as a fresh seal.
        _append(alternative, retry)
        _valid(alternative)
    elif conflict == PARTIAL:
        retry = {**args, PARTIAL: {"noaa_gfs": [48]}}
    else:
        retry = {**args, "models_excluded_cutoff": ["dwd_icon_global"]}
    _refused(ledger, retry, f"Conflicting duplicate ledger entry")
    assert _valid(ledger).entries == [original]


def test_l21_identical_retry_is_idempotent_and_preserves_original_issued_utc(ledger, sealed):
    args, original = sealed
    before = ledger.read_bytes()
    retry = _candidate(ledger)
    assert retry["snapshot_result"].already_existed
    assert retry["snapshot_result"].sha256 == original["snapshot_sha256"]
    for issued in (args["issued_utc"], args["issued_utc"] + pd.Timedelta(minutes=1)):
        entry, appended = append_ledger_entry(ledger, **{**retry, "issued_utc": issued})
        assert appended is False
        assert entry == original
        assert pd.Timestamp(entry["issued_utc"]) == args["issued_utc"]
        assert ledger.read_bytes() == before
    assert _valid(ledger).n_entries == 1


@pytest.fixture
def legal_empty(ledger):
    args = _candidate(ledger, empty=True)
    entry = _append(ledger, args)
    table = pq.read_table(args["snapshot_result"].path)
    assert table.schema == SHADOW_FORECASTS_V2_SCHEMA
    assert table.num_rows == entry["snapshot_rows"] == 0
    assert entry["schema_version"] == LEDGER_V2 and entry["cutoff_mode"] == STRICT
    assert pd.Timestamp(entry["issued_utc"]) > pd.Timestamp(entry["cutoff_utc"])
    assert entry["models_included"] == entry["target_vars"] == entry["leads_hours"] == []
    assert entry["models_excluded_cutoff"] and entry[PARTIAL] == {}
    assert _valid(ledger, verify_parquet_contents=True).entries == [entry]
    return args, entry


def _reject_metadata(ledger, seal, changes, reason):
    """Attempt a new seal, then bypass the append API and test independent replay."""
    args, entry = seal
    _refused(ledger.with_name("new.jsonl"), {**args, **changes}, reason)
    ledger.write_bytes(_signed_line(entry, **changes))
    _rejected(ledger, reason, verify_parquet_contents=True)


def test_l22_zero_rows_with_included_model_violates_l7(ledger, legal_empty):
    _reject_metadata(ledger, legal_empty, {"models_included": ["noaa_gfs"]}, "L7 violation")


def test_l23_zero_rows_without_cutoff_exclusions_violates_l7(ledger, legal_empty):
    _reject_metadata(ledger, legal_empty, {"models_excluded_cutoff": []}, "L7 violation")


@pytest.mark.parametrize(
    "field,value",
    [
        ("cutoff_mode", AUDIT),
        ("issued_utc", None),
        ("target_vars", ["t2m_c"]),
        ("leads_hours", [24]),
        (PARTIAL, {"noaa_gfs": [24]}),
    ],
    ids=["retroactive", "at-cutoff", "nonempty-targets", "nonempty-leads", "partial"],
)
def test_l24_legal_v2_l7_empty_passes_but_each_illegal_variant_fails(ledger, legal_empty, field, value):
    args, entry = legal_empty
    if field == "issued_utc":
        value = entry["cutoff_utc"]
    if field == "cutoff_mode":
        # Keep the path canonical for the altered mode to isolate the L7 rule.
        args = _candidate(ledger, empty=True, mode=AUDIT)
        snapshot = args["snapshot_result"]
        assert snapshot.sha256 == entry["snapshot_sha256"]
        entry = {**entry, "snapshot_id": snapshot.snapshot_id, "snapshot_relpath": snapshot.relpath}
    _reject_metadata(ledger, (args, entry), {field: value}, "L7 violation")


@pytest.mark.parametrize(
    "partial,reason",
    [
        ({"noaa_gfs": [24, 24]}, "invalid leads"),
        ({"noaa_gfs": [48, 24]}, "invalid leads"),
        ({"noaa_gfs": [True]}, "invalid leads"),
        ({"dwd_icon_global": [24]}, "must be included"),
    ],
    ids=["duplicate", "unsorted", "bool", "not-included"],
)
def test_l25_invalid_partial_exclusions_rejected(ledger, partial, reason):
    args = _candidate(ledger)
    args[PARTIAL] = {"noaa_gfs": [48, 72]}
    entry = _append(ledger, args)
    assert _valid(ledger).entries[0][PARTIAL] == args[PARTIAL]
    _reject_metadata(ledger, (args, entry), {PARTIAL: partial}, reason)


def test_l26_competing_writers_cannot_fork_or_overwrite_and_loser_reappends_cleanly(tmp_path):
    branch = "blind-test-ledger"
    remote = tmp_path / "ledger.git"

    def git(repo, *args, check=True):
        return subprocess.run(
            ["git", "-c", "user.name=Ledger Test", "-c", "user.email=ledger@example.invalid", *args],
            cwd=repo, check=check, capture_output=True, text=True,
            env={"PATH": os.environ["PATH"], "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1",
                 "GIT_CONFIG_GLOBAL": os.devnull},
        )

    def commit(path, message):
        git(path.parent, "add", path.name, "snapshots")
        git(path.parent, "commit", "-m", message)
        return git(path.parent, "rev-parse", "HEAD").stdout.strip()

    seed = tmp_path / "seed" / HISTORY.name
    git(tmp_path, "init", "-b", branch, seed.parent)
    genesis = _append(seed, _candidate(seed))
    assert genesis["seq"] == 0
    base = commit(seed, "Genesis")
    git(tmp_path, "clone", "--bare", seed.parent, remote)
    first, second = (tmp_path / name / HISTORY.name for name in ("writer1", "writer2"))
    for path in (first, second):
        git(tmp_path, "clone", "--no-local", remote, path.parent)

    # Both writers read genesis before either can publish. Order the pushes
    # deterministically so the later full cutoff must retry against fast.
    ready = Barrier(2, timeout=30)

    def publish(path, channel, after=None):
        assert git(path.parent, "rev-parse", "HEAD").stdout.strip() == base
        assert _valid(path, verify_parquet_contents=True).entries == [genesis]
        ready.wait()
        if after is not None:
            after.result()
        args = _candidate(path, day=1, channel=channel)
        entry = _append(path, args)
        assert (entry["seq"], entry["prev_chain_sha256"]) == (1, genesis["entry_sha256"])
        assert entry["cutoff_channel"] == channel
        tip = commit(path, channel)
        push = git(path.parent, "push", "--porcelain", "origin", branch, check=after is None)
        return entry, args, tip, push

    with ThreadPoolExecutor(max_workers=2) as pool:
        winner = pool.submit(publish, first, "fast")
        loser = pool.submit(publish, second, "full", winner)
        fast, _, fast_tip, _ = winner.result()
        stale, full_args, stale_tip, rejected = loser.result()

    assert rejected.returncode != 0
    assert "[rejected] (fetch first)" in rejected.stdout or "[rejected] (non-fast-forward)" in rejected.stdout
    assert git(remote, "rev-parse", branch).stdout.strip() == fast_tip

    git(second.parent, "fetch", "origin", branch)
    git(second.parent, "reset", "--hard", f"origin/{branch}")
    assert _valid(second, verify_parquet_contents=True).entries == [genesis, fast]
    # Recover only the immutable snapshot from the rejected commit.
    git(second.parent, "restore", f"--source={stale_tip}", "--", stale["snapshot_relpath"])
    full = _append(second, full_args)
    assert _signed_line(full) == _signed_line(stale, seq=2, prev_chain_sha256=fast["entry_sha256"])
    commit(second, "Re-append full after fast")
    git(second.parent, "push", "origin", branch)

    audit = tmp_path / "audit" / HISTORY.name
    git(tmp_path, "clone", "--no-local", remote, audit.parent)
    final = _valid(audit, verify_parquet_contents=True)
    assert final.entries == [genesis, fast, full]
    assert audit.read_bytes() == first.read_bytes() + _signed_line(full)


@pytest.mark.parametrize(
    "field,column,forged",
    [("target_vars", "target_var", ["wind10m_ms"]), ("leads_hours", "forecast_lead_hours", [48])],
    ids=["target_vars", "leads_hours"],
)
def test_l27_valid_digest_but_parquet_business_metadata_mismatch_rejected(ledger, sealed, field, column, forged):
    args, original = sealed
    assert original["schema_version"] == LEDGER_V2
    snapshot = args["snapshot_result"].path
    actual = pq.read_table(snapshot, columns=[column])[column].to_pylist()
    assert actual == original[field] != forged

    ledger.write_bytes(_signed_line(original, **{field: forged}))
    entry = json.loads(ledger.read_bytes())
    assert entry["entry_sha256"] != original["entry_sha256"]
    assert entry["snapshot_sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert _valid(ledger, verify_parquet_contents=False).entries == [entry]
    errors = _rejected(ledger, f"Parquet {field} mismatch", verify_parquet_contents=True)
    assert len(errors) == 1, errors


@pytest.mark.parametrize(
    "tx_tag,tn_tag",
    [
        ("tp08_tmax_official", "tp08_tmin_official"),
        ("tp085_tmax_official", "tp085_tmin_official"),
    ],
)
def test_l28_cross_tag_tp08_and_tp085_extrema_inversion_rejected(tmp_path, tx_tag, tn_tag):
    lp = tmp_path / "ledger_chain.jsonl"
    bundles = _bundles()
    bundles[tx_tag] = bundles.get(tx_tag, OTHER_SHA)
    bundles[tn_tag] = bundles.get(tn_tag, OTHER_SHA)
    cycle = pd.Timestamp("2026-12-27T00:00:00Z")
    cut = compute_cutoff_utc(cycle, "fast")
    issued = cut + pd.Timedelta(seconds=10)
    seen = cut - pd.Timedelta(minutes=5)
    snap_id = build_snapshot_id(cycle, "fast", STRICT)
    rows = [
        {
            "station_id": "WMO_55591", "model_tag": tx_tag, "forecast_init_time_utc": cycle,
            "forecast_lead_hours": 24, "cutoff_channel": "fast", "target_var": "tmax_24h_c",
            "cutoff_mode": STRICT, "forecast_valid_time_utc": cycle + pd.Timedelta(hours=24),
            "cutoff_utc": cut, "shadow_forecast_issued_utc": issued,
            "pred_value": -40.0, "pred_raw_unclamped": float("nan"), "wind_clamped": False,
            "extrema_method": "official_utc_day_joint_projected", "is_official_agency": False,
            "provenance_class": "tp08_frozen_extrema_official", "station_regime": "existing",
            "model_artifact_sha256": bundles[tx_tag], "routed_model": tx_tag,
            "n_models_used": 1, "n_hist_unique_days": 1, "models_used_csv": "GFS",
            "max_input_effective_avail_utc": seen, "effective_avail_utc": seen,
            "upstream_last_modified_utc": seen, "wall_clock_first_seen_utc": seen,
            "availability_tier": "live_wallclock_verified", "snapshot_id": snap_id, "domain_note": "test",
        },
        {
            "station_id": "WMO_55591", "model_tag": tn_tag, "forecast_init_time_utc": cycle,
            "forecast_lead_hours": 24, "cutoff_channel": "fast", "target_var": "tmin_24h_c",
            "cutoff_mode": STRICT, "forecast_valid_time_utc": cycle + pd.Timedelta(hours=24),
            "cutoff_utc": cut, "shadow_forecast_issued_utc": issued,
            "pred_value": 40.0, "pred_raw_unclamped": float("nan"), "wind_clamped": False,
            "extrema_method": "official_utc_day_joint_projected", "is_official_agency": False,
            "provenance_class": "tp08_frozen_extrema_official", "station_regime": "existing",
            "model_artifact_sha256": bundles[tn_tag], "routed_model": tn_tag,
            "n_models_used": 1, "n_hist_unique_days": 1, "models_used_csv": "GFS",
            "max_input_effective_avail_utc": seen, "effective_avail_utc": seen,
            "upstream_last_modified_utc": seen, "wall_clock_first_seen_utc": seen,
            "availability_tier": "live_wallclock_verified", "snapshot_id": snap_id, "domain_note": "test",
        },
    ]
    snap = write_immutable_snapshot(
        pd.DataFrame(rows), tmp_path / "snapshots", cycle_utc=cycle, cutoff_channel="fast", cutoff_mode=STRICT,
    )
    entry = {
        "schema_version": LEDGER_V2, "seq": 0, "prev_chain_sha256": "0" * 64,
        "snapshot_id": snap.snapshot_id, "snapshot_relpath": snap.relpath,
        "snapshot_sha256": snap.sha256, "snapshot_bytes": snap.n_bytes, "snapshot_rows": snap.n_rows,
        "cycle_utc": "2026-12-27T00:00:00Z", "cutoff_channel": "fast", "cutoff_utc": "2026-12-27T05:45:00Z",
        "issued_utc": "2026-12-27T05:45:10Z", "cutoff_mode": STRICT,
        "models_included": ["noaa_gfs"], "models_excluded_cutoff": [], "models_partially_excluded_cutoff": {},
        "models_missing_other": [], "target_vars": ["tmax_24h_c", "tmin_24h_c"], "leads_hours": [24],
        "tp07_bundle_sha256": FROZEN_TP07_DIR_BUNDLE_SHA256,
        "tp07_dual_head_bundle_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        "tp07_ext_t2m_bundle_sha256": FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
        BUNDLES: bundles,
    }
    lp.write_bytes(_signed_line(entry))
    _rejected(lp, "paired tmax_24h_c < tmin_24h_c", verify_parquet_contents=True)


def test_l29_expected_registered_bundles_exact_equality_and_tp07_hex_format(ledger, sealed):
    args, original = sealed
    # (a) Dropping an enabled model from registered_model_bundles_sha256 rejected when expected_registered_bundles given
    dropped_wind = {k: v for k, v in original[BUNDLES].items() if k != "tp08_wind10m"}
    ledger.write_bytes(_signed_line(original, **{BUNDLES: dropped_wind}))
    _rejected(
        ledger, "missing required tag 'tp08_wind10m'",
        verify_parquet_contents=False, expected_registered_bundles=_bundles(),
    )

    # (b) Dropping tp07_round1 from registered_model_bundles_sha256 rejected even without expected_registered_bundles
    dropped_tp07 = {k: v for k, v in original[BUNDLES].items() if k != "tp07_round1"}
    ledger.write_bytes(_signed_line(original, **{BUNDLES: dropped_tp07}))
    _rejected(ledger, "mismatch with TP-0.7 bundle for 'tp07_round1'", verify_parquet_contents=False)

    # (c) Non-64-hex / zero-hash tp07_*_bundle_sha256 rejected on BOTH append and verify
    for field, bad_val in (
        ("tp07_bundle_sha256", "NOT_A_64_HEX_SHA256"),
        ("tp07_dual_head_bundle_sha256", "0" * 64),
        ("tp07_ext_t2m_bundle_sha256", "bad"),
    ):
        ledger.write_bytes(_signed_line(original, **{field: bad_val}))
        _rejected(ledger, field, verify_parquet_contents=False)
        lp2 = ledger.parent / f"bad_{field}.jsonl"
        bad_args = {**args, field: bad_val}
        with pytest.raises(LedgerIntegrityError, match=field):
            append_ledger_entry(lp2, **bad_args)


def test_l30_v2_l7_rejects_nonempty_models_missing_other_subsecond_issued_and_retry_conflict(tmp_path):
    # (a) v2 L7 empty snapshot with models_missing_other != [] rejected
    lp = tmp_path / "l30.jsonl"
    cycle = pd.Timestamp("2026-12-27T00:00:00Z")
    cut = compute_cutoff_utc(cycle, "fast")
    empty_snap = write_immutable_snapshot(
        pd.DataFrame(columns=SHADOW_FORECASTS_V2_SCHEMA.names),
        tmp_path / "snapshots", cycle_utc=cycle, cutoff_channel="fast", cutoff_mode=STRICT,
    )
    with pytest.raises(LedgerIntegrityError, match="L7 violation"):
        append_ledger_entry(
            lp, snapshot_result=empty_snap, cycle_utc=cycle, cutoff_channel="fast", cutoff_mode=STRICT,
            issued_utc=cut + pd.Timedelta(seconds=5),
            models_included=[], models_excluded_cutoff=["noaa_gfs"],
            models_missing_other=["dwd_icon_global"], target_vars=[], leads_hours=[],
            tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
            tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            tp07_ext_t2m_bundle_sha256=FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
            registered_model_bundles_sha256=_bundles(),
        )

    # (b) v2 subsecond shadow_forecast_issued_utc mismatch (+1ns) rejected on replay
    lp2 = tmp_path / "l30b" / "ledger_chain.jsonl"
    lp2.parent.mkdir()
    cand = _candidate(lp2)
    entry = _append(lp2, cand)
    snap_path = lp2.parent / entry["snapshot_relpath"]
    from path_clite_v2.schemas import atomic_write_parquet

    df = pd.read_parquet(snap_path)
    df["shadow_forecast_issued_utc"] = pd.to_datetime(df["shadow_forecast_issued_utc"], utc=True) + pd.Timedelta(1, unit="ns")
    atomic_write_parquet(df, snap_path, SHADOW_FORECASTS_V2_SCHEMA)
    new_sha = hashlib.sha256(snap_path.read_bytes()).hexdigest()
    lp2.write_bytes(_signed_line(entry, snapshot_sha256=new_sha, snapshot_bytes=snap_path.stat().st_size))
    _rejected(lp2, "shadow_forecast_issued_utc", verify_parquet_contents=True)

    # (c) Idempotent retry with altered models_missing_other raises Conflicting duplicate
    lp3 = tmp_path / "l30c" / "ledger_chain.jsonl"
    lp3.parent.mkdir()
    cand3 = _candidate(lp3)
    _append(lp3, cand3)
    with pytest.raises(LedgerIntegrityError, match="Conflicting duplicate ledger entry.*models_missing_other"):
        append_ledger_entry(lp3, **{**cand3, "models_missing_other": ["dwd_icon_global"]})


def test_l31_concurrent_multiprocess_ledger_appends_serialized_by_flock(tmp_path):
    import sys

    lp = tmp_path / "ledger_chain.jsonl"
    ready_dir = tmp_path / "ready"
    ready_dir.mkdir()
    worker_code = """
import sys, time
from pathlib import Path
import pandas as pd
from path_clite_v2.cutoff import compute_cutoff_utc
from path_clite_v2.ledger import append_ledger_entry, build_snapshot_id, write_immutable_snapshot
from path_clite_v2.schemas import (
    FROZEN_TP07_DIR_BUNDLE_SHA256, FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
    FROZEN_TP07_EXT_T2M_BUNDLE_SHA256, SHADOW_FORECASTS_V2_SCHEMA,
)

lp = Path(sys.argv[1])
day = int(sys.argv[2])
ready_dir = Path(sys.argv[3])
cycle = pd.Timestamp(f"2026-12-{27 + day:02d}T00:00:00Z")
cut = compute_cutoff_utc(cycle, "fast")
issued = pd.Timestamp("2026-12-30T06:00:00Z")
snap = write_immutable_snapshot(
    pd.DataFrame(columns=SHADOW_FORECASTS_V2_SCHEMA.names),
    lp.parent / "snapshots", cycle_utc=cycle, cutoff_channel="fast", cutoff_mode="prospective_strict",
)
(ready_dir / f"w{day}").write_text("ready")
deadline = time.monotonic() + 15.0
while len(list(ready_dir.iterdir())) < 2 and time.monotonic() < deadline:
    time.sleep(0.01)
append_ledger_entry(
    lp, snapshot_result=snap, cycle_utc=cycle, cutoff_channel="fast", cutoff_mode="prospective_strict",
    issued_utc=issued, models_included=[], models_excluded_cutoff=["noaa_gfs"],
    models_missing_other=[], target_vars=[], leads_hours=[],
    tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
    tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
    tp07_ext_t2m_bundle_sha256=FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    registered_model_bundles_sha256={
        "tp07_round1": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        "tp07_ext_t2m": FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    },
)
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
    }
    procs = [
        subprocess.Popen([sys.executable, "-B", "-c", worker_code, str(lp), str(d), str(ready_dir)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for d in (0, 1)
    ]
    for p in procs:
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, f"Worker failed rc={p.returncode}: {err}\n{out}"
    ver = _valid(lp, verify_parquet_contents=True)
    assert ver.n_entries == 2
    assert [e["seq"] for e in ver.entries] == [0, 1]
    assert {e["cycle_utc"] for e in ver.entries} == {"2026-12-27T00:00:00Z", "2026-12-28T00:00:00Z"}

