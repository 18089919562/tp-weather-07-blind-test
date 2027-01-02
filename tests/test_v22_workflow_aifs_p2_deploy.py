"""Offline regression tests for publication evidence, sealing, and verification."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import textwrap
from copy import copy
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from path_clite_v2 import cli, collectors_v2 as poll, cutoff, deploy_repo, extrema, ledger
from path_clite_v2 import live_verification as verification, schemas, shadow_engine_v2 as shadow
from path_clite_v2.artifact_store import FrozenArtifactStore
from path_clite_v2.registry import REQUIRED_V21_MODELS, ShadowModelRegistry
from tp07_eval.official_pp import collectors as official
from tp07_eval.official_pp.http_utils import HttpResponseRecord


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "bundle"
WORKFLOW = ROOT / ".github/workflows/path_clite_v2_blind_test.yml"
INIT = pd.Timestamp("2026-12-26T12:00:00Z").as_unit("ns")
FAST = pd.Timestamp("2026-12-26T17:45:00Z").as_unit("ns")
SEEN = pd.Timestamp("2026-12-26T17:30:00Z").as_unit("ns")
NS = pd.Timedelta(1, unit="ns")
STRICT = "prospective_strict"
VERIFIED = "live_wallclock_verified"
LATE = "live_late_catchup"
UNPUBLISHED = "http_404_not_published"
AIFS = "ecmwf_aifs_single"
LEADS = (6, 12, 24, 48, 72, 120, 168)
STATION = "WMO_56187"


@pytest.fixture
def paths(tmp_path):
    return schemas.resolve_paths(artifacts_dir=tmp_path, bundle_dir=BUNDLE, seed_dir=BUNDLE / "seed")


def _stations(count=1):
    return pd.DataFrame({
        "station_id": [STATION] + [f"WMO_{51000 + i}" for i in range(1, count)],
        "latitude": 30.5, "longitude": 104.0, "station_elev_m": 545.64,
    })


def _live(leads=(12,), *, model=AIFS, lm=SEEN, seen=SEEN, stations=None):
    ids = [STATION] if stations is None else stations["station_id"]
    return pd.DataFrame([
        dict(station_id=sid, model_name=model, forecast_init_time_utc=INIT,
             forecast_valid_time_utc=INIT + pd.Timedelta(hours=h), forecast_lead_hours=h,
             upstream_last_modified_utc=lm, wall_clock_first_seen_utc=seen,
             collector_fetch_done_utc=seen, missing_reason="ok", forecast_t2m_c=8.5 + h / 10,
             is_official_agency=True)
        for sid in ids for h in leads
    ])


def _gate(frame, channel="fast"):
    return cutoff.apply_cutoff_gate(frame, INIT, channel, STRICT)


def _check_lag(lag, expected):
    lm = SEEN - lag
    assert schemas.classify_availability_tier_scalar(lm, SEEN, "ok") == expected
    assert official.classify_payload_tier(lm, SEEN) == expected
    frame = _live(lm=lm)
    normalized = schemas.normalize_live_forecasts_v2_df(frame)
    assert normalized.at[0, "availability_tier"] == expected
    assert normalized.at[0, "t2m_availability_tier"] == expected
    # Even a pre-labelled row must be reclassified from the timestamps.
    result = _gate(frame.assign(availability_tier=VERIFIED))
    assert result.audit_df.at[0, "availability_tier"] == expected
    assert result.audit_df.at[0, "effective_avail_utc"] == max(lm, SEEN) < FAST
    if expected == VERIFIED:
        assert result.admitted_df["station_id"].tolist() == [STATION]
        assert result.models_included == [AIFS]
    else:
        assert result.admitted_df.empty
        assert result.models_excluded_cutoff == [AIFS]
        assert result.audit_df.at[0, "missing_reason"] == "cutoff_exceeded"
        assert pd.isna(result.audit_df.at[0, "forecast_t2m_c"])


def test_w01_exact_one_hour_lag_is_verified():
    _check_lag(pd.Timedelta(hours=1), VERIFIED)


def test_w02_one_hour_plus_one_ns_is_late():
    _check_lag(pd.Timedelta(hours=1) + NS, LATE)


def test_w03_exact_negative_120_seconds_is_verified():
    _check_lag(-pd.Timedelta(seconds=120), VERIFIED)


def test_w04_negative_120_seconds_minus_one_ns_is_late():
    _check_lag(-pd.Timedelta(seconds=120) - NS, LATE)


@pytest.mark.parametrize("latest", ["lm", "seen"])
def test_w05_effective_availability_at_cutoff_is_admitted(latest):
    times = dict(lm=FAST - pd.Timedelta(seconds=30), seen=FAST - pd.Timedelta(seconds=30))
    times[latest] = FAST
    result = _gate(_live(**times))
    assert result.cutoff_utc == FAST
    assert result.admitted_df["effective_avail_utc"].tolist() == [FAST]
    assert result.admitted_df.at[0, "availability_tier"] == VERIFIED


@pytest.mark.parametrize("latest", ["lm", "seen"])
def test_w06_effective_availability_one_ns_after_cutoff_is_excluded(latest):
    times = dict(lm=FAST, seen=FAST)
    times[latest] += NS
    result = _gate(_live(**times).assign(effective_avail_utc=FAST))
    assert result.admitted_df.empty
    row = result.audit_df.iloc[0]
    assert row.availability_tier == VERIFIED
    assert row.effective_avail_utc == FAST + NS
    assert row.missing_reason == "cutoff_exceeded"
    assert pd.isna(row.forecast_t2m_c)


@pytest.fixture(scope="module")
def _loaded_engine(tmp_path_factory):
    # The direct IFS adapter needs no history. Keep real registry and ledger v2 validation.
    paths = schemas.resolve_paths(artifacts_dir=tmp_path_factory.mktemp("models"), bundle_dir=BUNDLE,
                                  seed_dir=BUNDLE / "seed")
    return shadow.ShadowEngineV2(paths=paths, enable_legacy_comparators=False, enable_tp08=False)


@pytest.fixture
def engine(_loaded_engine, paths):
    instance = copy(_loaded_engine)
    instance.paths = paths
    instance._passthrough_sha_cache = {}
    return instance


def _seal(engine, leads=(12,), *, channel="fast", issued=None, value=None):
    live = _live(leads, model="ecmwf_ifs_0p1_hres")
    if value is not None:
        live["forecast_t2m_c"] = value
    return engine.seal_cutoff(
        schemas.normalize_live_forecasts_v2_df(live), None,
        cycle_utc=INIT, cutoff_channel=channel, cutoff_mode=STRICT, issued_utc=issued,
        target_leads=leads, extrema_leads=(), require_live_input_for_prospective=True,
    )


def _check_invalid_replay(paths, sealed, replacements, error):
    """Keep checksums and ledger metadata consistent so only row semantics can fail."""
    entry = dict(sealed["ledger_entry"])
    assert entry["schema_version"] == ledger.LEDGER_V2
    assert ledger.verify_ledger_chain(paths.ledger_path, require_nonempty=True).valid
    path = paths.artifacts_dir / entry["snapshot_relpath"]
    table = pq.read_table(path)
    assert table.num_rows == 1
    assert table["availability_tier"].to_pylist() == [VERIFIED]
    for name, value in replacements.items():
        field = table.schema.field(name)
        table = table.set_column(table.schema.get_field_index(name), field, pa.array([value], field.type))
    pq.write_table(table, path)
    entry["leads_hours"] = table["forecast_lead_hours"].to_pylist()
    entry["snapshot_bytes"] = path.stat().st_size
    entry["snapshot_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    entry["entry_sha256"] = ledger.compute_entry_sha256(entry)
    paths.ledger_path.write_bytes(ledger.canonical_json_bytes(entry) + b"\n")
    assert ledger.verify_ledger_chain(paths.ledger_path, verify_parquet_contents=False).valid
    replay = ledger.verify_ledger_chain(paths.ledger_path, verify_parquet_contents=True)
    assert not replay.valid
    assert len(replay.violations) == 1 and error in replay.violations[0], replay.violations


def test_w07_forged_verified_row_with_nat_seen_rejected_at_gate_and_replay(engine, paths):
    frame = schemas.normalize_live_forecasts_v2_df(_live())
    frame["wall_clock_first_seen_utc"] = pd.NaT
    assert frame.at[0, "availability_tier"] == VERIFIED
    result = _gate(frame)
    assert result.admitted_df.empty
    assert result.audit_df.at[0, "availability_tier"] == LATE
    assert result.audit_df.at[0, "missing_reason"] == "cutoff_exceeded"
    assert pd.isna(result.audit_df.at[0, "effective_avail_utc"])
    _check_invalid_replay(paths, _seal(engine, issued=FAST + pd.Timedelta(minutes=1)),
                          {"wall_clock_first_seen_utc": None}, "NaT wall_clock_first_seen_utc")


class _Clock:
    def __init__(self):
        self.now = SEEN
        self.sleeps = []

    def sleep(self, seconds):
        assert seconds > 0 and len(self.sleeps) < 5, "unbounded poll loop"
        self.sleeps.append(seconds)
        self.now += pd.Timedelta(seconds=seconds)


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(poll, "utc_now", lambda: clock.now)
    monkeypatch.setattr(official, "utc_now", lambda: clock.now)
    monkeypatch.setattr(poll, "time", clock)
    return clock


def _poll(paths, *, leads=(6, 12), models=(AIFS,), stations=None):
    return poll.collect_cycle_forecasts_v2(
        INIT, paths=paths, stations_df=_stations() if stations is None else stations,
        leads=leads, extrema_leads=(), models=models, max_workers=1,
        poll_until_utc=FAST, max_poll_s=6000, poll_interval_s=90,
    )


def _check_poll_cap(paths, clock, monkeypatch, capsys, minutes, expected):
    clock.now = start = pd.Timestamp("2026-12-26T16:10:00Z")
    calls = []

    def unpublished(stations, init, leads, **kwargs):
        calls.append((clock.now, list(leads)))
        return _live(leads, lm=pd.NaT, seen=clock.now).assign(
            missing_reason=UNPUBLISHED, forecast_t2m_c=np.nan,
        )

    monkeypatch.setattr(poll, "fetch_raw_nwp_comparators", unpublished)
    monkeypatch.setattr(poll, "load_v2_stations", lambda cfg: _stations())
    # Deliberately overshoot both deadlines with a single requested sleep.
    args = cli.build_parser().parse_args([
        "--artifacts-dir", str(paths.artifacts_dir), "--bundle-dir", str(BUNDLE),
        "collect-forecasts", "--cycle-utc", INIT.isoformat(), "--cutoff-channel", "fast",
        "--models", AIFS, "--leads", "12", "--extrema-leads", "",
        "--max-poll-minutes", str(minutes), "--poll-until-utc", "fast", "--poll-interval-s", "7200",
    ])
    assert args.func(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert calls == [(start, [12])]
    assert clock.sleeps == [(expected - start).total_seconds()]
    assert clock.now == pd.Timestamp(report["poll_deadline_utc"]) == expected
    assert report["stopped_reason"] == "deadline_reached"
    assert report["poll_attempts"] == 1
    assert pd.Timestamp(report["last_valid_poll_utc"]) == start
    assert report["last_successful_fetch_utc"] is None


def test_w08_eighty_minute_cap_stops_at_1728(paths, clock, monkeypatch, capsys):
    _check_poll_cap(paths, clock, monkeypatch, capsys, 80, pd.Timestamp("2026-12-26T17:28Z"))


def _workflow_scripts():
    """Extract literal run blocks only from the blind-test job, excluding YAML and shell comments."""
    raw = WORKFLOW.read_text(encoding="utf-8")
    job = re.search(r"(?ms)^jobs:\n  blind-test:\n.*?^    steps:\n(.*?)(?=^  \S|\Z)", raw)
    assert job
    scripts = {}
    for step in re.split(r"(?m)^      - name: ", job[1])[1:]:
        name, _, body = step.partition("\n")
        block = re.search(r"(?m)^        run: \|\n((?:          [^\n]*\n|\n)+)", body)
        if block:
            script = textwrap.dedent(block[1]).replace("\\\n", " ")
            scripts[name] = "\n".join(
                line.strip() for line in script.splitlines() if line.strip() and not line.lstrip().startswith("#")
            )
    return scripts


def _script(prefix):
    (script,) = [value for name, value in _workflow_scripts().items() if name.startswith(prefix)]
    return script


def _action_arm(name):
    script = _script("Execute Path C-Lite")
    assert 'case "$ACTION" in' in script
    block = re.search(rf"(?ms)^{re.escape(name)}\)\n(.*?)^;;$", script)
    assert block, f"Missing workflow case arm {name}"
    return block[1]


def test_w09_hundred_minute_cap_stops_at_1743_and_matches_workflow(paths, clock, monkeypatch, capsys):
    argv = shlex.split(_action_arm("harvest-pre-fast"))
    assert argv[:4] == ["python", "-m", "path_clite_v2.cli", "collect-forecasts"]
    assert argv.count("--max-poll-minutes") == 1
    assert argv[argv.index("--max-poll-minutes") + 1] == "100"
    assert argv[argv.index("--poll-until-utc") + 1] == "fast"
    assert AIFS in argv[argv.index("--models") + 1].split(",")
    _check_poll_cap(paths, clock, monkeypatch, capsys, 100, pd.Timestamp("2026-12-26T17:43Z"))


@pytest.mark.parametrize("offset", [pd.Timedelta(0), NS, pd.Timedelta(seconds=45)])
def test_w10_no_batch_at_or_inside_two_minute_buffer(paths, clock, monkeypatch, offset):
    clock.now = FAST - pd.Timedelta(minutes=2) + offset
    monkeypatch.setattr(poll, "fetch_raw_nwp_comparators", lambda *a, **k: pytest.fail("late request"))
    rows, report = _poll(paths)
    assert rows.empty and not paths.live_forecasts_path.exists()
    assert report["stopped_reason"] == "deadline_reached"
    assert report["poll_attempts"] == 0 and not clock.sleeps
    assert report["last_valid_poll_utc"] is report["last_successful_fetch_utc"] is None


@pytest.mark.parametrize("finish", ["17:42:59", "17:43:01"])
def test_w11_partial_fetch_is_durable_even_when_batch_crosses_stop(paths, clock, monkeypatch, finish):
    clock.now = start = pd.Timestamp("2026-12-26T17:42:50Z")
    end = pd.Timestamp(f"2026-12-26T{finish}Z")
    calls = []

    def fetch(stations, init, leads, *, models, **kwargs):
        calls.append((models, list(leads)))
        clock.now = end
        frame = _live(leads, seen=end)
        frame.loc[1, ["missing_reason", "forecast_t2m_c"]] = [UNPUBLISHED, np.nan]
        return frame

    monkeypatch.setattr(poll, "fetch_raw_nwp_comparators", fetch)
    models = (AIFS,) if finish == "17:42:59" else (AIFS, "ecmwf_ifs_hres")
    rows, report = _poll(paths, models=models)
    assert calls == [((AIFS,), [6, 12])]
    assert report["stopped_reason"] == "deadline_reached" and report["poll_attempts"] == 1
    assert pd.Timestamp(report["last_valid_poll_utc"]) == start
    assert pd.Timestamp(report["last_successful_fetch_utc"]) == end
    assert paths.live_forecasts_path.name == "live_forecasts_v2.parquet"
    saved = pd.read_parquet(paths.live_forecasts_path)
    pd.testing.assert_frame_equal(rows, saved)
    assert saved["missing_reason"].tolist() == ["ok", UNPUBLISHED]
    assert saved.at[0, "forecast_t2m_c"] == pytest.approx(9.1)
    assert saved.at[0, "wall_clock_first_seen_utc"] == end


def test_w12_ten_of_120_stations_do_not_complete_a_lead(paths, clock, monkeypatch):
    stations = _stations(120)
    seed = _live((6, 12), stations=stations)
    missing = seed.forecast_lead_hours.eq(12) & ~seed.station_id.isin(stations.station_id[:10])
    seed.loc[missing, ["missing_reason", "forecast_t2m_c"]] = [UNPUBLISHED, np.nan]
    schemas.upsert_live_forecasts_v2(seed, paths.live_forecasts_path)
    calls = []

    def fetch(stns, init, leads, **kwargs):
        calls.append(list(leads))
        return _live(leads, stations=stns, seen=clock.now).assign(forecast_t2m_c=22.0)

    clock.now += pd.Timedelta(seconds=30)
    monkeypatch.setattr(poll, "fetch_raw_nwp_comparators", fetch)
    rows, report = _poll(paths, stations=stations)
    assert calls == [[12]] and report["stopped_reason"] == "all_complete"
    assert len(rows) == 240 and rows.missing_reason.eq("ok").all()
    repaired = rows.loc[rows.forecast_lead_hours.eq(12)].set_index("station_id")
    assert set(repaired.index) == set(stations.station_id)
    assert repaired.loc[stations.station_id[:10], "wall_clock_first_seen_utc"].eq(SEEN).all()
    assert repaired.loc[stations.station_id[10:], "forecast_t2m_c"].eq(22.0).all()


def _ordered_lines(script, *patterns):
    """Match complete commands in sequence, including the enclosing control flow."""
    for pattern in patterns:
        match = re.search(rf"(?m)^{pattern}$", script)
        assert match, f"Missing or out of order: {pattern}\nRemaining script:\n{script}"
        script = script[match.end():]


def test_w13_seals_refresh_and_recheck_input_versions_before_retry():
    seal = _action_arm("seal-fast|seal-full")
    git = r'git -C "\$PATH_CLITE_V2_ARTIFACTS_DIR"'
    _ordered_lines(
        seal,
        r"""cat > "\$RUNNER_TEMP/seal\.sh" <<'SEAL'""",
        "set -euo pipefail",
        git + " fetch origin blind-test-ledger",
        git + " merge --ff-only origin/blind-test-ledger",
        rf'INPUT_LEDGER_COMMIT="\$\({git} rev-parse HEAD\)"',
        r'INPUT_LIVE_FC_SHA256="\$\(sha256sum "\$PATH_CLITE_V2_ARTIFACTS_DIR/live_forecasts_v2\.parquet" \| cut .* -f1\)"',
        r"""printf 'INPUT_LEDGER_COMMIT=%s\\nINPUT_LIVE_FC_SHA256=%s\\n' "\$INPUT_LEDGER_COMMIT" "\$INPUT_LIVE_FC_SHA256" > "\$GITHUB_WORKSPACE/\.seal_input_state" """.strip(),
        r"python -m path_clite_v2\.cli seal-cutoff .*",
        "SEAL",
        r'bash "\$RUNNER_TEMP/seal\.sh"',
    )
    (command,) = [line for line in seal.splitlines() if " seal-cutoff " in line]
    argv = shlex.split(command)
    for flag, value in {
        "--cycle-utc": "$CYCLE", "--cutoff-channel": "${ACTION#seal-}",
        "--input-commit": "$INPUT_LEDGER_COMMIT",
        "--input-live-forecasts-sha256": "$INPUT_LIVE_FC_SHA256",
    }.items():
        assert argv.count(flag) == 1 and argv[argv.index(flag) + 1] == value
    assert "--require-live-input-for-prospective" in argv

    push = _script("Commit & Fast-Forward Push")
    _ordered_lines(
        push,
        r"for attempt in .*; do",
        "if git push origin blind-test-ledger; then",
        "exit 0",
        "fi",
        "reseal=false",
        "if ! git pull --rebase origin blind-test-ledger; then",
        "git rebase --abort",
        "reseal=true",
        "fi",
        r'if \[\[ "\$ACTION" == seal-\* \]\]; then',
        r'source "\$GITHUB_WORKSPACE/\.seal_input_state"',
        r'remote_sha="\$\(git show origin/blind-test-ledger:live_forecasts_v2\.parquet \| sha256sum \| cut .* -f1\)"',
        r'if \[\[ "\$remote_sha" != "\$INPUT_LIVE_FC_SHA256" \]\] \|\| ! git diff --quiet '
        r'"\$INPUT_LEDGER_COMMIT" origin/blind-test-ledger -- ledger_chain\.jsonl live_obs_v2\.parquet; then',
        "reseal=true",
        "fi",
        r'if \[\[ "\$reseal" == true \]\]; then',
        "git reset --hard origin/blind-test-ledger",
        r'bash "\$RUNNER_TEMP/seal\.sh"',
        "fi",
        r"python -m path_clite_v2\.cli verify-ledger --require-nonempty .*",
        r'if \[\[ "\$reseal" == true \]\]; then',
        "commit_ledger_changes",
        "done",
    )
    assert push.count("git push ") == 1


def test_w14_issue_after_prediction_drops_exactly_expired_lead_before_sealing(engine, paths, monkeypatch):
    issued = pd.Timestamp("2026-12-26T18:00:00Z")
    before = FAST + pd.Timedelta(seconds=1)
    original = engine._generate_v21_rows
    predictions = {}

    def record_inference(*args, **kwargs):
        rows, wide = original(*args, **kwargs)
        predictions.update({r["forecast_lead_hours"]: r["pred_value"] for r in rows})
        return rows, wide

    monkeypatch.setattr(engine, "_generate_v21_rows", record_inference)
    monkeypatch.setattr(shadow, "utc_now", lambda: issued if predictions else before)
    result = _seal(engine, LEADS)
    assert result["status"] == "sealed" and set(predictions) == set(LEADS)
    diag, entry = result["diagnostics"], result["ledger_entry"]
    assert pd.Timestamp(diag["issued_utc"]) == pd.Timestamp(entry["issued_utc"]) == issued
    assert diag["post_issued_expired_rows_dropped"] == 1
    assert diag["post_issued_expired_leads"] == [6]
    assert diag["leads_hours"] == entry["leads_hours"] == list(LEADS[1:])
    for path in (paths.artifacts_dir / entry["snapshot_relpath"], paths.shadow_forecasts_path):
        frame = pd.read_parquet(path)
        assert frame.forecast_valid_time_utc.gt(issued).all()
        assert frame.shadow_forecast_issued_utc.eq(issued).all()
        assert frame.forecast_lead_hours.tolist() == list(LEADS[1:])
        assert frame.pred_value.tolist() == [predictions[h] for h in LEADS[1:]]
    assert ledger.verify_ledger_chain(paths.ledger_path, require_nonempty=True).valid


def test_w15_full_channel_rejects_six_hour_lead_at_gate_and_replay(engine, paths):
    full = pd.Timestamp("2026-12-26T22:00:00Z")
    result = _gate(_live((6, 12)), "full")
    assert result.cutoff_utc == full
    assert result.admitted_df.forecast_lead_hours.tolist() == [12]
    assert result.audit_df.at[0, "missing_reason"] == "lead_unsupported"
    assert pd.isna(result.audit_df.at[0, "forecast_t2m_c"])
    sealed = _seal(engine, channel="full", issued=full + pd.Timedelta(seconds=1))
    _check_invalid_replay(
        paths, sealed, {"forecast_lead_hours": 6, "forecast_valid_time_utc": INIT + pd.Timedelta(hours=6)},
        "forecast_valid_time_utc <= cutoff_utc",
    )


def test_w16_no_live_input_cannot_forge_l7(engine, paths):
    with pytest.raises(RuntimeError, match=r"L7.*live_forecasts_df.*empty"):
        engine.seal_cutoff(
            schemas.empty_df_for_schema(schemas.LIVE_FORECASTS_V2_SCHEMA), None,
            cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
            issued_utc=FAST + pd.Timedelta(minutes=1), require_live_input_for_prospective=True,
        )
    assert not paths.ledger_path.exists() and not paths.shadow_forecasts_path.exists()
    assert not list(paths.snapshots_dir.glob("*"))


def test_w17_late_rerun_preserves_original_snapshot_and_issue_time(engine, paths):
    issued = FAST + pd.Timedelta(seconds=1)
    first = _seal(engine, LEADS, issued=issued)
    assert first["status"] == "sealed"
    entry = first["ledger_entry"]
    snapshot = paths.artifacts_dir / entry["snapshot_relpath"]
    originals = {p: p.read_bytes() for p in (
        snapshot, paths.ledger_path, paths.shadow_forecasts_path, snapshot.with_suffix(".audit.json"),
    )}
    retry = _seal(engine, LEADS, issued=issued + pd.Timedelta(days=8), value=99.0)
    assert retry["status"] == "already_sealed_immutable"
    assert retry["ledger_entry"] == entry
    assert retry["snapshot_sha256"] == hashlib.sha256(originals[snapshot]).hexdigest()
    assert pd.Timestamp(retry["ledger_entry"]["issued_utc"]) == issued
    assert pd.read_parquet(snapshot).shadow_forecast_issued_utc.eq(issued).all()
    for path, data in originals.items():
        assert path.read_bytes() == data


@pytest.mark.parametrize("boundary", [INIT, INIT + pd.Timedelta(hours=12)], ids=["noon", "midnight"])
def test_w18_locked_cycle_survives_auto_rollover(boundary):
    locked = cutoff.resolve_cycle_utc("auto", now_utc=boundary - NS)
    assert locked == boundary - pd.Timedelta(hours=12)
    assert cutoff.resolve_cycle_utc("auto", now_utc=boundary) == boundary
    assert cutoff.resolve_cycle_utc(locked.isoformat(), now_utc=boundary) == locked
    _ordered_lines(
        _script("Resolve scheduled"),
        r'if \[\[ "\$ACTION" == seal-\* \]\]; then',
        r'CYCLE=".*resolve_cycle_utc\(sys\.argv\[1\]\)\.isoformat\(\).*"\$CYCLE"\)"',
        r'echo "cycle=\$CYCLE" >> "\$GITHUB_OUTPUT"',
    )


# Offline publication fixtures. Keep the real index parsers, range selection,
# mirror failover and (except for non-finite samples) ecCodes decoder.
AWS = "ECMWF_AWS_S3"
GCS = "ECMWF_GCS"
DATA_INT = "ECMWF_DATA_INT"


@pytest.fixture(scope="module")
def grib_fields():
    import eccodes

    messages = []
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        size = eccodes.codes_get_size(gid, "values")
        for kelvin, kind in zip((282.0, 288.0, 268.0), ("instant", "max", "min")):
            eccodes.codes_set(gid, "shortName", {"instant": "2t", "max": "mx2t3", "min": "mn2t3"}[kind])
            if kind != "instant":
                eccodes.codes_set(gid, "stepType", kind)
                eccodes.codes_set(gid, "stepRange", "21-24")
            eccodes.codes_set_values(gid, np.full(size, kelvin))
            messages.append(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)
    assert len(set(messages)) == 3
    return messages


def _receipt(url, content, seen, lm, status=200):
    return HttpResponseRecord(status, content, {"Last-Modified": lm.isoformat()}, url, seen, "ok")


def _byte_range(payload, headers):
    start, end = headers["Range"].removeprefix("bytes=").split("-")
    return payload[int(start):int(end) + 1 if end else None]


@pytest.fixture
def mirrors(monkeypatch, clock, grib_fields):
    """Serve actual index and payload requests independently, recording every attempt."""
    http = SimpleNamespace(calls=[], status={}, lm={}, range_only=False)
    monkeypatch.setattr(official, "_ECMWF_STICKY_MIRROR_IDX", 0)

    def request(session, method, url, *, headers=None, **kwargs):
        assert method == "GET"
        source = next(tag for tag, base in official.ECMWF_MIRRORS if url.startswith(base + "/"))
        lead = int(re.search(r"-(\d+)h-", url)[1])
        kind = url.rsplit(".", 1)[1]
        assert kind in ("index", "grib2")
        http.calls.append((lead, kind, source))
        status = http.status.get((lead, source), 200)
        if http.range_only and kind == "index":
            status = 200
        if status != 200:
            reason = {404: UNPUBLISHED, 503: "network_error"}[status]
            return HttpResponseRecord(status, b"", {}, url, clock.now, reason)

        params = ("2t", "mx2t3", "mn2t3") if "/ifs/" in url else ("2t",)
        messages = grib_fields[:len(params)]
        member = "pf" if "-pf." in url else "cf" if "-cf." in url else "fc"
        if member in ("pf", "cf"):
            codes = official.eccodes
            gid = codes.codes_new_from_message(messages[0])
            try:
                codes.codes_set(gid, "productDefinitionTemplateNumber", 1)
                codes.codes_set(gid, "dataType", member)
                codes.codes_set(gid, "perturbationNumber", int(member == "pf"))
                messages = [codes.codes_get_message(gid)]
            finally:
                codes.codes_release(gid)
        if kind == "index":
            entries = []
            offset = 0
            for param, message in zip(params, messages):
                entries.append(json.dumps(dict(
                    param=param, levtype="sfc", type=member,
                    number=int(member == "pf"), _offset=offset, _length=len(message),
                )))
                offset += len(message)
            # The index has its own timestamp, never evidence for a decoded value.
            return _receipt(url, "\n".join(entries).encode(), clock.now, INIT)
        payload = b"".join(messages)
        body = _byte_range(payload, headers)
        return _receipt(url, body, clock.now, http.lm.get(source, clock.now),
                        status=200 if body == payload else 206)

    monkeypatch.setattr(official, "request_with_retry", request)
    return http


def _extrema_rows(monkeypatch, grib_fields, tmax, tmin):
    """Send all three fields, even when a station sample is missing."""
    steps = ("24 hour fcst", "18-24 hour max fcst", "18-24 hour min fcst")
    index = "".join(
        f"{i+1}:{sum(map(len, grib_fields[:i]))}:d=2026122612:{var}:2 m above ground:{steps[i]}:\n"
        for i, var in enumerate(("TMP", "TMAX", "TMIN"))
    ).encode()
    payload = b"".join(grib_fields)

    def gfs_request(session, method, url, **kwargs):
        if url.endswith(".idx"):
            return _receipt(url, index, SEEN, INIT)
        return _receipt(url, _byte_range(payload, kwargs["headers"]), SEEN, SEEN, 206)

    temperatures = dict(zip(grib_fields, (282.0, tmax, tmin)))
    decoded = []

    def decode(message, lats, lons):
        decoded.append(message)
        return np.array([temperatures[message]]), {}

    monkeypatch.setattr(extrema, "request_with_retry", gfs_request)
    monkeypatch.setattr(extrema, "decode_regular_ll_grib2_message", decode)
    monkeypatch.setattr(official, "decode_regular_ll_grib2_message", decode)
    args = (_stations(), INIT, [24])
    options = dict(session=object(), max_workers=1)
    gfs = extrema.fetch_gfs_extrema_blocks(*args, **options)
    assert set(decoded) == set(grib_fields)
    decoded.clear()
    ifs = official.fetch_ecmwf_ifs_0p1(*args, include_ens=False, fetch_orography=False, **options)
    assert set(decoded) == set(grib_fields)

    def naefs_decode(body, *, stat, **kwargs):
        assert stat == "geavg" and body == payload
        return {key: np.array([value - 273.15])
                for key, value in zip(("2t", "tmax", "tmin"), (282.0, tmax, tmin))}

    monkeypatch.setattr(official, "request_with_retry",
                        lambda session, method, url, **kw: _receipt(url, payload, SEEN, SEEN))
    monkeypatch.setattr(official, "decode_naefs_grib2_bytes", naefs_decode)
    naefs = official.fetch_naefs_bc(*args, stats=["geavg"], **options)
    for frame, model in ((gfs, "noaa_gfs"), (ifs, "ecmwf_ifs_0p1_hres"), (naefs, "naefs_bc_geavg")):
        assert frame.model_name.tolist() == [model]
        assert frame.missing_reason.tolist() == ["ok"]
        assert frame.at[0, "forecast_t2m_c"] == pytest.approx(8.85)
    return gfs.iloc[0], ifs.iloc[0], naefs.iloc[0]


@pytest.mark.parametrize("tx,tn", [(np.nan, np.inf), (-np.inf, np.nan)])
def test_p01_gfs_extrema_both_missing_window_is_none(monkeypatch, mirrors, grib_fields, tx, tn):
    gfs, ifs, naefs = _extrema_rows(monkeypatch, grib_fields, tx, tn)
    assert gfs.fc_extrema_window_hours is None
    for row in (gfs, ifs, naefs):
        assert not np.isfinite(row.fc_tmax_c) and not np.isfinite(row.fc_tmin_c)
        assert pd.isna(row.fc_extrema_window_hours)


@pytest.mark.parametrize("tx,tn", [(288.0, np.nan), (np.nan, 268.0)])
def test_p02_gfs_extrema_one_side_finite_window_is_six(monkeypatch, mirrors, grib_fields, tx, tn):
    gfs, ifs, naefs = _extrema_rows(monkeypatch, grib_fields, tx, tn)
    for row, window in ((gfs, 6), (ifs, 3), (naefs, 6)):
        assert row.fc_extrema_window_hours == window
        np.testing.assert_allclose([row.fc_tmax_c, row.fc_tmin_c], np.array([tx, tn]) - 273.15,
                                   equal_nan=True)


@pytest.mark.parametrize("value", [
    Decimal("6.00000000000000000001"), Decimal("5.99999999999999999999"),
    Decimal("9007199254740993.1"), "6.00000000000000000001",
    Decimal("NaN"), Decimal("Infinity"), True, np.bool_(True),
])
def test_p03_exact_extrema_window_rejects_tiny_decimal_non_integers_and_invalid(value):
    assert schemas.exact_extrema_window_hours(value) is None
    with pytest.raises(ValueError, match="fc_extrema_window_hours"):
        schemas.exact_extrema_window_hours(value, strict=True)


def test_p04_exact_extrema_window_preserves_int_above_float64_precision():
    for value, expected in ((Decimal("9007199254740993"), 9007199254740993), (Decimal("6.000"), 6)):
        for strict in (False, True):
            hours = schemas.exact_extrema_window_hours(value, strict=strict)
            assert type(hours) is int and hours == expected


@pytest.mark.parametrize("value", [Decimal("9007199254740993"), 40000, -40000, Decimal("1e100000")])
def test_p05_out_of_int16_range_rejected_in_arrow_and_nulled_in_normalize(tmp_path, value):
    with pytest.raises(ValueError, match="fc_extrema_window_hours"):
        schemas.exact_extrema_window_hours(value, strict=True, int16_bounds=True)

    frame = schemas.normalize_live_forecasts_v2_df(_live((6, 12)))
    frame["fc_extrema_window_hours"] = pd.Series([Decimal("6.000"), value], dtype=object)
    dest = tmp_path / "forecasts.parquet"
    with pytest.raises(ValueError, match="fc_extrema_window_hours"):
        schemas.atomic_write_parquet(frame, dest, schemas.LIVE_FORECASTS_V2_SCHEMA)
    assert not dest.exists()
    normalized = schemas.normalize_live_forecasts_v2_df(frame)
    hours = normalized.fc_extrema_window_hours
    assert hours.dtype == pd.Int16Dtype() and hours.iat[0] == 6 and hours.iat[1] is pd.NA
    schemas.atomic_write_parquet(normalized, dest, schemas.LIVE_FORECASTS_V2_SCHEMA)
    assert pq.read_table(dest)["fc_extrema_window_hours"].to_pylist() == [6, None]


# Deployment boundaries and downstream verification.
_FROZEN_ROOTS = tuple(Path("/home/antigravity") / name for name in (
    "tp_weather_07", "tp_weather_d4_d8", "tp_weather_07_eval", "tp_weather_08",
    "tp_weather_09_colab", "tp_weather_path_clite_v21",
))
_TP08_TAGS = {
    "tp08_t2m_core_00z_24_72", "tp08_t2m_ext_12_168", "tp08_t2m_app_6_18_g1",
    "tp08_tmax_official", "tp08_tmin_official", "tp08_wind10m",
}
_TP085_TAGS = {
    "tp085_t2m_core", "tp085_t2m_ext", "tp085_t2m_app",
    "tp085_tmax_official", "tp085_tmin_official", "tp085_wind10m",
}
_CLASS4_TAGS = {
    "ref_class4_open_meteo_ecmwf_ifs025", "ref_class4_open_meteo_ecmwf_aifs025_single",
    "ref_class4_open_meteo_gfs_global", "ref_class4_open_meteo_ecmwf_ifs",
}


@pytest.mark.parametrize("root", _FROZEN_ROOTS, ids=lambda root: root.name)
def test_d01_write_guard_blocks_all_six_ro_roots_including_v21(root, tmp_path):
    guard = schemas.assert_safe_v2_output_path
    assert guard(tmp_path / "output") == tmp_path / "output"
    for path in (root, root / "artifacts/file.parquet",
                 root.parent / "other" / ".." / root.name / "file",
                 root / ".." / "outside" / "file"):
        with pytest.raises(PermissionError):
            guard(path)


def test_d02_write_guard_blocks_symlinks_into_frozen_dirs(tmp_path):
    link = tmp_path / "frozen"
    link.symlink_to(_FROZEN_ROOTS[-1], target_is_directory=True)
    for path in (link, link / "artifacts/snapshots/file.parquet", link / "../outside/file"):
        with pytest.raises(PermissionError):
            schemas.assert_safe_v2_output_path(path)
    safe = tmp_path / "safe"
    safe.symlink_to(tmp_path, target_is_directory=True)
    assert schemas.assert_safe_v2_output_path(safe / "file") == tmp_path / "file"


def test_d03_standalone_bundle_loads_all_models_without_devbox_paths(tmp_path, monkeypatch):
    bundle = shutil.copytree(BUNDLE, tmp_path / "bundle")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH_CLITE_V2_BUNDLE_DIR", "bundle")
    monkeypatch.delenv("PATH_CLITE_V2_SEED_DIR", raising=False)
    for attr in ("_DEVBOX_LEGACY_TP07", "_DEVBOX_D4_D8", "_DEVBOX_EVAL_ROOT"):
        monkeypatch.setattr(schemas, attr, tmp_path / "absent")
    cfg = schemas.resolve_paths(artifacts_dir=tmp_path / "out")
    assert cfg.mode == "standalone_bundle" and not cfg.devbox_readonly_available
    assert cfg.bundle_dir == bundle
    for path in (cfg.tp07_round1_dir, cfg.tp07_ext_t2m_dir, cfg.tp06_outputs_dir,
                 cfg.tp08_t2m_dir, cfg.tp08_extvars_dir, cfg.seed_dir, cfg.registry_dir):
        assert path.is_relative_to(bundle) and path.is_dir()

    store = FrozenArtifactStore.from_bundle_dir(cfg.bundle_dir)
    registry = ShadowModelRegistry.load(cfg.registry_dir / "model_registry.json", artifact_store=store)
    verified = registry.verify_all()
    assert set(verified) == set(REQUIRED_V21_MODELS) | _TP08_TAGS
    assert {s.model_tag for s in registry.enabled_specs()} == set(verified)
    assert {s.model_tag for s in registry.disabled_specs()} == _TP085_TAGS
    for tag, pins in REQUIRED_V21_MODELS.items():
        if "bundle_sha256" in pins:
            assert verified[tag] == pins["bundle_sha256"]
    model = shadow.ShadowEngineV2(paths=cfg, registry=registry, artifact_store=store, num_threads=1)
    assert model.tp07_adapter.dual_head_bundle_sha256 == verified["tp07_round1"]
    assert model.tp07_ext_adapter.bundle_sha256 == verified["tp07_ext_t2m"]
    assert model.legacy_bundle is not None
    assert model.tp08_adapters.verify_all() == {tag: verified[tag] for tag in _TP08_TAGS}


def test_d04_upgrade_production_forbids_orphan_ledger_creation(tmp_path, engine, monkeypatch):
    import subprocess

    with pytest.raises(RuntimeError, match="orphan.*blind-test-ledger"):
        deploy_repo._create_orphan_ledger_branch(tmp_path, mode="upgrade-production")

    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Offline Tester")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")

    def git(directory, *args):
        return subprocess.check_output(["git", *args], cwd=directory, text=True).strip()

    seed = tmp_path / "seed"
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "-b", "main", str(seed))
    git(seed, "commit", "--allow-empty", "-m", "Original deployment")
    git(seed, "checkout", "-b", "blind-test-ledger")
    engine.paths = schemas.resolve_paths(artifacts_dir=seed, bundle_dir=BUNDLE, seed_dir=BUNDLE / "seed")
    live = schemas.normalize_live_forecasts_v2_df(_live((12,), model="ecmwf_ifs_0p1_hres"))
    live.to_parquet(engine.paths.live_forecasts_path)
    git(seed, "add", "live_forecasts_v2.parquet")
    git(seed, "commit", "-m", "Harvest before sealing")
    entry = engine.seal_cutoff(
        pd.read_parquet(engine.paths.live_forecasts_path), None, cycle_utc=INIT, cutoff_channel="fast",
        cutoff_mode=STRICT, issued_utc=FAST + pd.Timedelta(seconds=1), target_leads=[12], extrema_leads=(),
        require_live_input_for_prospective=True,
    )["ledger_entry"]
    git(seed, "add", "ledger_chain.jsonl", "snapshots")
    git(seed, "commit", "-m", "One verified snapshot")
    # This fixture seals a v2 snapshot. A deployed checkpoint must predate
    # the next upgrade, even for a one-entry test repository.
    checkpoint = dict(
        ledger_commit=git(seed, "rev-parse", "HEAD"), n_entries=1, v2_start_seq=0,
        floor_anchors=[dict(seq=0, entry_sha256=entry["entry_sha256"])],
        head_sha256=entry["entry_sha256"], registry_sha256=engine.registry.registry_sha256(),
        issued_utc=entry["issued_utc"],
    )
    git(seed, "checkout", "main")
    cp = seed / deploy_repo._CHECKPOINT_PATH
    cp.parent.mkdir(parents=True)
    cp.write_text(json.dumps(checkpoint))
    cp.with_name("model_registry.json").write_bytes((BUNDLE / "registry/model_registry.json").read_bytes())
    git(seed, "add", "bundle")
    git(seed, "commit", "-m", "Checkpoint the first v2 deployment")
    git(seed, "checkout", "blind-test-ledger")
    git(tmp_path, "clone", "--bare", str(seed), str(remote))

    def refs():
        return {ref: sha for sha, ref in (line.split() for line in git(remote, "show-ref").splitlines())}

    before = refs()
    main, history = "refs/heads/main", "refs/heads/blind-test-ledger"
    assert set(before) == {main, history} and before[main] != before[history]
    # Skip only the CLI smoke subprocesses. Both ledger checks and all Git operations are real.
    monkeypatch.setattr(deploy_repo, "_smoke_test", lambda *args, **kwargs: {})
    report = deploy_repo.upgrade_production_repo(
        tmp_path / "staging", paths=engine.paths, remote_url=str(remote), push_main=True,
        trusted_anchor_seq=0, trusted_anchor_sha256=entry["entry_sha256"],
    )
    after = refs()
    assert report["remote_pushed"] and after[main] != before[main]
    assert report["deployed_checkpoints_verified"] == 1
    assert git(remote, "rev-parse", "main^") == before[main] == report["main_commit_before"]
    assert after == {**before, main: report["main_commit_after"]}
    assert after[history] == before[history] == report["ledger_commit_before"] == report["ledger_commit_after"]
    assert report["ledger_head_before"] == report["ledger_head_after"] == entry["entry_sha256"]
    assert git(remote, "show", "main:" + WORKFLOW.relative_to(ROOT).as_posix()) == WORKFLOW.read_text().strip()


@pytest.fixture
def benchmark_scores(paths, engine):
    """Score a mixed panel including hypothetical forecasts for the six reserved tags."""
    cycle = INIT.normalize()
    seen = cycle + pd.Timedelta("5h30m")
    issued = cycle + pd.Timedelta("5h46m")
    snapshot_id = ledger.build_snapshot_id(cycle, "fast", STRICT)
    bundles = engine.registry.ledger_bundle_map()
    rows = []
    baseline = "raw_noaa_gfs"
    for tag in sorted(_TP08_TAGS | _TP085_TAGS | _CLASS4_TAGS | {baseline}):
        spec = engine.registry.get_spec(tag)
        # Simulate future releases in this ledger only, without enabling or loading reserved slots.
        if tag in _TP085_TAGS:
            bundles[tag] = hashlib.sha256(f"fixture:{tag}".encode()).hexdigest()
        targets = spec.target_vars if tag == baseline else spec.target_vars[:1]
        for target in targets:
            for lead in ((6, 24) if tag == baseline else (6,) if "t2m_app" in tag else (24,)):
                rows.append(dict(
                    station_id=STATION, model_tag=tag, target_var=target, forecast_init_time_utc=cycle,
                    forecast_lead_hours=lead, forecast_valid_time_utc=cycle + pd.Timedelta(hours=lead),
                    cutoff_channel="fast", cutoff_mode=STRICT, cutoff_utc=cycle + pd.Timedelta("5h45m"),
                    shadow_forecast_issued_utc=issued, pred_value=4.5, wind_clamped=False,
                    is_official_agency=spec.is_official_agency, provenance_class=spec.provenance_class,
                    station_regime="existing", model_artifact_sha256=bundles[tag], snapshot_id=snapshot_id,
                    max_input_effective_avail_utc=seen, upstream_last_modified_utc=seen,
                    wall_clock_first_seen_utc=seen, availability_tier=VERIFIED,
                ))
    panel = pd.DataFrame(rows)
    snapshot = ledger.write_immutable_snapshot(
        panel, paths.snapshots_dir, cycle_utc=cycle, cutoff_channel="fast", cutoff_mode=STRICT,
    )
    ledger.append_ledger_entry(
        paths.ledger_path, snapshot_result=snapshot, cycle_utc=cycle, cutoff_channel="fast",
        cutoff_mode=STRICT, issued_utc=issued, models_included=["noaa_gfs"],
        models_excluded_cutoff=[], models_missing_other=[], target_vars=sorted(set(panel.target_var)),
        leads_hours=[6, 24], registered_model_bundles_sha256=bundles,
        tp07_bundle_sha256=engine.tp07_adapter.dir_bundle_sha256,
        tp07_dual_head_bundle_sha256=bundles["tp07_round1"],
        tp07_ext_t2m_bundle_sha256=bundles["tp07_ext_t2m"],
    )
    times = cycle + pd.to_timedelta([6, 24], unit="h")
    pd.DataFrame(dict(
        station_id=STATION, valid_time_utc=times, obs_first_seen_utc=times,
        obs_t2m_c=4., obs_wind_ms=3., obs_tmax_24h_c=7., obs_tmin_24h_c=1.,
    )).to_parquet(paths.live_obs_path, index=False)
    scores, _ = verification.verify_live_blind_test(paths=paths, obs_cutoff_utc=times[-1])
    return scores


def test_d05_tp08_unofficial_tags_route_to_official_benchmark_section(benchmark_scores, engine):
    tags = _TP08_TAGS | _TP085_TAGS
    for tag in tags:
        spec = engine.registry.get_spec(tag)
        assert spec.is_official_agency is False
        assert verification._is_class4_tag(tag, spec.provenance_class) is False
        assert verification._is_class4_tag(tag, "class4_third_party_dem_ref") is True
    rows = benchmark_scores.loc[benchmark_scores.model_tag.isin(tags)]
    assert set(rows.model_tag) == tags and not rows.is_official_agency.any()
    assert verification.BENCHMARK_SECTION_OFFICIAL == "official_and_tp07"
    assert set(rows.benchmark_section) == {"official_and_tp07"}


def test_d06_class4_strictly_segregated_from_official_section(benchmark_scores):
    for tag in _CLASS4_TAGS:
        assert verification._is_class4_tag(tag, None) is True
    assert verification._is_class4_tag("external", "class4_third_party_dem_ref") is True
    section = verification.BENCHMARK_SECTION_CLASS4
    assert section == "class4_third_party_dem_ref_segregated"
    is_ref = benchmark_scores.model_tag.isin(_CLASS4_TAGS)
    assert set(benchmark_scores.loc[is_ref, "model_tag"]) == _CLASS4_TAGS
    assert benchmark_scores.benchmark_section.eq(section).equals(is_ref)
    assert set(benchmark_scores.loc[is_ref, "baseline_tag"]) == {"raw_noaa_gfs"}


def test_d07_tp08_tags_never_hijack_default_baseline_selection():
    core = "tp08_t2m_core_00z_24_72"
    select = verification._select_baseline_tag
    assert select([core, "raw_ecmwf_aifs_single"]) == "raw_ecmwf_aifs_single"
    assert select([core, "tp085_t2m_core", "adapt_lapse"]) == "adapt_lapse"
    # A lexicographic fallback alone would also pick adapt_lapse.
    assert select([*sorted(_TP08_TAGS | _TP085_TAGS), "v04_legacy"]) == "v04_legacy"


def test_d08_l7_empty_snapshots_excluded_from_nonempty_prospective_days(engine, paths):
    def seal(cycle, *, late):
        cut = cutoff.compute_cutoff_utc(cycle, "fast")
        receipt = cut + pd.Timedelta(seconds=1 if late else -1)
        live = _live(model="ecmwf_ifs_0p1_hres", seen=receipt, lm=receipt).assign(
            forecast_init_time_utc=cycle, forecast_valid_time_utc=cycle + pd.Timedelta(hours=12),
        )
        result = engine.seal_cutoff(
            schemas.normalize_live_forecasts_v2_df(live), None, cycle_utc=cycle, cutoff_channel="fast",
            cutoff_mode=STRICT, issued_utc=cut + pd.Timedelta(seconds=5), target_leads=[12],
            extrema_leads=(), require_live_input_for_prospective=True,
        )
        assert result["status"] == "sealed"
        entry = result["ledger_entry"]
        assert entry["snapshot_rows"] == (0 if late else 1)
        if late:
            assert entry["models_included"] == []
            assert entry["models_excluded_cutoff"] == ["ecmwf_ifs_0p1_hres"]

    def coverage():
        _, summary = verification.verify_live_blind_test(
            paths=paths, obs_cutoff_utc=INIT + pd.Timedelta(days=1),
        )
        return summary["calendar_coverage_audit"]

    seal(INIT - pd.Timedelta(days=1), late=True)
    empty = coverage()
    assert empty["n_prospective_strict_entries"] == 1
    assert empty["n_prospective_nonempty_days"] == 0 and empty["prospective_nonempty_dates"] == []
    seal(INIT.normalize(), late=False)
    seal(INIT, late=False)
    mixed = coverage()
    assert mixed["n_prospective_strict_entries"] == 3 and mixed["n_prospective_all_entry_days"] == 2
    assert mixed["n_prospective_strict_nonempty_entries"] == 2
    assert mixed["n_prospective_nonempty_days"] == 1
    assert mixed["prospective_nonempty_dates"] == ["2026-12-26"]


def test_d09_future_and_late_reconciled_obs_excluded_at_obs_cutoff():
    obs = pd.DataFrame({
        "station_id": ["at_cut", "late_first", "late_match", "future_valid", "undated"],
        "valid_time_utc": [INIT, INIT, INIT, FAST + NS, INIT],
        "obs_first_seen_utc": [FAST, FAST + NS, SEEN, FAST, SEEN],
        "obs_t2m_c": [2., 3., 4., 5., 6.],
        "obs_reconciled_ghcnh_c": [12., 13., 14., 15., 16.],
        "obs_reconciled_source": "ghcnh",
        "obs_reconciled_utc": [FAST, FAST + NS, FAST + NS, FAST + NS, pd.NaT],
    })
    visible = verification._validate_and_filter_obs(obs, FAST).set_index("station_id")
    assert set(visible.index) == {"at_cut", "late_match", "undated"}
    assert visible.at["late_match", "obs_t2m_c"] == 4.
    reconciled = ["obs_reconciled_ghcnh_c", "obs_reconciled_source", "obs_reconciled_utc"]
    assert visible.loc[["late_match", "undated"], reconciled].isna().all().all()
    assert visible.loc["at_cut", reconciled].tolist() == [12., "ghcnh", FAST]
    later = verification._validate_and_filter_obs(obs, FAST + NS).set_index("station_id")
    assert set(later.index) == set(obs.station_id)
    assert later.loc["late_match", reconciled].tolist() == [14., "ghcnh", FAST + NS]


@pytest.mark.parametrize("mutation", ["added", "reordered"])
def test_d10_shadow_schema_29_columns_and_6_pk_frozen(tmp_path, mutation):
    string, ts = pa.string(), pa.timestamp("ns", tz="UTC")
    expected = pa.schema([
        pa.field("station_id", string, nullable=False),
        pa.field("model_tag", string, nullable=False),
        pa.field("forecast_init_time_utc", ts, nullable=False),
        pa.field("forecast_lead_hours", pa.int16(), nullable=False),
        pa.field("cutoff_channel", string, nullable=False),
        pa.field("target_var", string, nullable=False),
        pa.field("cutoff_mode", string, nullable=False),
        pa.field("forecast_valid_time_utc", ts, nullable=False),
        pa.field("cutoff_utc", ts, nullable=False),
        pa.field("shadow_forecast_issued_utc", ts, nullable=False),
        pa.field("pred_value", pa.float64(), nullable=False),
        pa.field("pred_raw_unclamped", pa.float64()),
        pa.field("wind_clamped", pa.bool_(), nullable=False),
        pa.field("extrema_method", string),
        pa.field("is_official_agency", pa.bool_(), nullable=False),
        pa.field("provenance_class", string, nullable=False),
        pa.field("station_regime", string, nullable=False),
        pa.field("model_artifact_sha256", string, nullable=False),
        pa.field("routed_model", string),
        pa.field("n_models_used", pa.int16()),
        pa.field("n_hist_unique_days", pa.int32()),
        pa.field("models_used_csv", string),
        pa.field("max_input_effective_avail_utc", ts),
        pa.field("effective_avail_utc", ts),
        pa.field("upstream_last_modified_utc", ts),
        pa.field("wall_clock_first_seen_utc", ts),
        pa.field("availability_tier", string),
        pa.field("snapshot_id", string, nullable=False),
        pa.field("domain_note", string),
    ])
    pk = ("station_id", "model_tag", "forecast_init_time_utc", "forecast_lead_hours",
          "cutoff_channel", "target_var")
    assert schemas.SHADOW_FORECASTS_V2_PK == pk
    schema = schemas.SHADOW_FORECASTS_V2_SCHEMA
    assert len(schema) == 29 and schema.equals(expected)
    # A valid empty snapshot isolates the schema check from row-level constraints.
    path = tmp_path / "shadow.parquet"
    table = expected.empty_table()
    pq.write_table(table, path)
    assert schemas.validate_parquet_contract(path, schema, primary_key=pk)["columns"] == 29
    if mutation == "added":
        table = table.append_column("extra", pa.array([], type=string))
    else:
        table = table.select(["model_tag", "station_id", *expected.names[2:]])
    pq.write_table(table, path)
    assert pq.read_schema(path).names != expected.names
    with pytest.raises(ValueError):
        schemas.validate_parquet_contract(path, schema, primary_key=pk)


# AIFS mirror failover. Only HTTP and the clock are simulated by the mirrors fixture.
def _fetch_aifs(*leads):
    rows = official.fetch_raw_nwp_comparators(
        _stations(), INIT, leads, models=(AIFS,), max_workers=1, session=object(),
    )
    assert rows.model_name.tolist() == [AIFS] * len(leads)
    assert rows.forecast_lead_hours.tolist() == list(leads)
    return rows.set_index("forecast_lead_hours")


def _check_aifs_receipt(row, source, lm, *, seen=SEEN, tier=VERIFIED):
    assert row.missing_reason == "ok" and row.forecast_t2m_c == pytest.approx(8.85)
    assert row.source == source
    assert row.source_url.startswith(dict(official.ECMWF_MIRRORS)[source] + "/")
    assert row.source_url.endswith(".grib2")
    assert row.wall_clock_first_seen_utc == row.t2m_first_seen_utc == seen
    assert row.availability_tier == row.t2m_availability_tier == tier
    if pd.isna(lm):
        assert pd.isna(row.upstream_last_modified_utc) and pd.isna(row.t2m_upstream_lm_utc)
    else:
        assert row.upstream_last_modified_utc == row.t2m_upstream_lm_utc == lm


def _withhold_aifs_12h(mirrors):
    mirrors.status[12, AWS] = mirrors.status[12, GCS] = 404
    mirrors.lm[DATA_INT] = SEEN + pd.Timedelta(minutes=20)


@pytest.mark.parametrize("range_only", [False, True], ids=["index", "grib2"])
def test_aifs_fix_01_dual_404_never_falls_back_to_data_int_or_latches(mirrors, range_only):
    _withhold_aifs_12h(mirrors)
    mirrors.range_only = range_only
    rows = _fetch_aifs(6, 12)
    _check_aifs_receipt(rows.loc[6], AWS, SEEN)
    missing = rows.loc[12]
    assert missing.missing_reason == UNPUBLISHED and missing.availability_tier == "live_unavailable"
    assert pd.isna(missing.forecast_t2m_c) and pd.isna(missing.upstream_last_modified_utc)
    expected = [(6, "index", AWS), (6, "grib2", AWS), (12, "index", AWS)]
    if range_only:
        expected.extend([(12, "grib2", AWS), (12, "grib2", GCS)])
    else:
        expected.append((12, "index", GCS))
    assert mirrors.calls == expected
    assert official._ECMWF_STICKY_MIRROR_IDX == 0


def test_aifs_fix_02_following_leads_hit_aws_s3_and_pass2_recovers_12h(mirrors, clock):
    _withhold_aifs_12h(mirrors)
    first = _fetch_aifs(6, 12, 18, 24)
    assert first.loc[12, "missing_reason"] == UNPUBLISHED
    for lead in (6, 18, 24):
        _check_aifs_receipt(first.loc[lead], AWS, SEEN)
    assert mirrors.calls == [
        (6, "index", AWS), (6, "grib2", AWS), (12, "index", AWS), (12, "index", GCS),
        (18, "index", AWS), (18, "grib2", AWS), (24, "index", AWS), (24, "grib2", AWS),
    ]
    mirrors.calls.clear()
    clock.now += pd.Timedelta(seconds=20)
    del mirrors.status[12, AWS]
    recovered = _fetch_aifs(12)
    assert mirrors.calls == [(12, "index", AWS), (12, "grib2", AWS)]
    _check_aifs_receipt(recovered.loc[12], AWS, clock.now, seen=clock.now)
    assert official._ECMWF_STICKY_MIRROR_IDX == 0


@pytest.mark.parametrize("range_only", [False, True], ids=["index", "grib2"])
def test_aifs_fix_03_aws_503_latches_sticky_mirror_to_gcs(mirrors, range_only):
    mirrors.range_only = range_only
    mirrors.status[6, AWS] = 503
    mirrors.lm[GCS] = SEEN - pd.Timedelta(minutes=7)
    assert official._ECMWF_STICKY_MIRROR_IDX == 0
    _check_aifs_receipt(_fetch_aifs(6).loc[6], GCS, mirrors.lm[GCS])
    assert mirrors.calls == [
        (6, "index", AWS), (6, "grib2", AWS) if range_only else (6, "index", GCS), (6, "grib2", GCS),
    ]
    assert official._ECMWF_STICKY_MIRROR_IDX == 1
    mirrors.calls.clear()
    # AWS is healthy for the next lead. A fresh AWS-first retry would succeed.
    _check_aifs_receipt(_fetch_aifs(12).loc[12], GCS, mirrors.lm[GCS])
    assert mirrors.calls == [(12, "index", GCS), (12, "grib2", GCS)]
    assert official._ECMWF_STICKY_MIRROR_IDX == 1


@pytest.mark.parametrize("range_only", [False, True], ids=["index", "grib2"])
def test_aifs_fix_04_aws_404_gcs_200_succeeds_without_latching(mirrors, range_only):
    mirrors.range_only = range_only
    mirrors.status[6, AWS] = 404
    mirrors.lm[GCS] = SEEN - pd.Timedelta(minutes=11)
    _check_aifs_receipt(_fetch_aifs(6).loc[6], GCS, mirrors.lm[GCS])
    expected = [(6, "index", AWS)]
    if not range_only:
        expected.append((6, "index", GCS))
    assert mirrors.calls == expected + [(6, "grib2", AWS), (6, "grib2", GCS)]
    assert official._ECMWF_STICKY_MIRROR_IDX == 0
    mirrors.calls.clear()
    _check_aifs_receipt(_fetch_aifs(12).loc[12], AWS, SEEN)
    assert mirrors.calls == [(12, "index", AWS), (12, "grib2", AWS)]


@pytest.mark.parametrize("range_only", [False, True], ids=["index", "grib2"])
def test_aifs_fix_05_dual_503_data_int_sets_nat_lm_and_never_latches(mirrors, range_only):
    assert official.ECMWF_AUTHORITATIVE_LM_MIRRORS == {AWS, GCS}
    mirrors.range_only = range_only
    mirrors.status[12, AWS] = mirrors.status[12, GCS] = 503
    mirrors.lm[DATA_INT] = SEEN + pd.Timedelta(minutes=64)
    row = _fetch_aifs(12).loc[12]
    _check_aifs_receipt(row, DATA_INT, pd.NaT, tier=LATE)
    index_sources = [AWS] if range_only else [AWS, GCS, DATA_INT]
    assert mirrors.calls == (
        [(12, "index", src) for src in index_sources]
        + [(12, "grib2", src) for src in (AWS, GCS, DATA_INT)]
    )
    assert official._ECMWF_STICKY_MIRROR_IDX in {0, 1}


def test_aifs_fix_06_reverse_anti_cheat_late_data_int_blocked_from_prospective(mirrors, clock):
    clock.now = SEEN + pd.Timedelta(minutes=65)
    synthetic = pd.Timestamp("2026-12-26T18:34:00Z")
    assert clock.now - synthetic == pd.Timedelta(seconds=60)
    mirrors.status[12, AWS] = mirrors.status[12, GCS] = 503
    mirrors.lm[DATA_INT] = synthetic
    fallback = _fetch_aifs(12)
    _check_aifs_receipt(fallback.loc[12], DATA_INT, pd.NaT, seen=clock.now, tier=LATE)
    assert [src for _, kind, src in mirrors.calls if kind == "grib2"] == [AWS, GCS, DATA_INT]

    # At the full cutoff both receipt and valid time are eligible. Only the LM evidence differs.
    blocked = _gate(fallback.reset_index(), "full")
    assert clock.now < blocked.cutoff_utc < fallback.loc[12, "forecast_valid_time_utc"]
    assert blocked.admitted_df.empty and blocked.models_excluded_cutoff == [AIFS]
    audit = blocked.audit_df.iloc[0]
    assert audit.missing_reason == "cutoff_exceeded" and audit.availability_tier == LATE
    assert pd.isna(audit.effective_avail_utc) and pd.isna(audit.forecast_t2m_c)

    mirrors.status.clear()
    mirrors.lm[AWS] = synthetic
    control = _fetch_aifs(12)
    _check_aifs_receipt(control.loc[12], AWS, synthetic, seen=clock.now)
    assert _gate(control.reset_index(), "full").admitted_df.model_name.tolist() == [AIFS]


@pytest.mark.parametrize("range_only", [False, True], ids=["index", "grib2"])
@pytest.mark.parametrize("collector", ["aifs-ens", "ifs-0p1", "ifs-extrema"])
def test_aifs_fix_07_all_ecmwf_collectors_share_mirror_trust_protection(mirrors, range_only, collector):
    mirrors.range_only = range_only
    mirrors.status[12, AWS] = mirrors.status[12, GCS] = 404
    mirrors.status[24, AWS] = mirrors.status[24, GCS] = 503
    mirrors.lm[DATA_INT] = SEEN - pd.Timedelta(seconds=60)
    args = (_stations(), INIT, [12, 24])
    options = dict(session=object(), max_workers=1)
    if collector == "aifs-ens":
        rows = official.fetch_ecmwf_aifs_ens(*args, fetch_orography=False, **options)
        models = ["ecmwf_aifs_ens_cf", "ecmwf_aifs_ens_mean"]
    elif collector == "ifs-0p1":
        rows = official.fetch_ecmwf_ifs_0p1(*args, include_ens=False, fetch_orography=False, **options)
        models = ["ecmwf_ifs_0p1_hres"]
    else:
        rows = extrema.fetch_ifs_extrema_steps(*args, **options)
        models = ["ecmwf_ifs_hres"]

    # AIFS-ENS requests both control and perturbed files. Check each attempt at both stages.
    for lead, sources in [(12, [AWS, GCS]), (24, [AWS, GCS, DATA_INT])]:
        indexes = [AWS] if range_only else sources
        ranges = sources if range_only or lead == 24 else []
        calls = [(kind, src) for h, kind, src in mirrors.calls if h == lead]
        assert [src for kind, src in calls if kind == "index"] == indexes * len(models)
        assert [src for kind, src in calls if kind == "grib2"] == ranges * len(models)
    assert official._ECMWF_STICKY_MIRROR_IDX in {0, 1}
    missing = rows.loc[rows.forecast_lead_hours.eq(12)]
    if collector == "ifs-extrema":
        assert missing.empty  # Unpublished native steps are omitted.
    else:
        assert missing.model_name.tolist() == models
        assert missing.missing_reason.eq(UNPUBLISHED).all() and missing.forecast_t2m_c.isna().all()
        assert missing.upstream_last_modified_utc.isna().all()

    decoded = rows.loc[rows.forecast_lead_hours.eq(24)]
    assert decoded.model_name.tolist() == models and decoded.missing_reason.eq("ok").all()
    assert decoded.source_url.str.startswith(dict(official.ECMWF_MIRRORS)[DATA_INT] + "/").all()
    np.testing.assert_allclose(decoded.forecast_t2m_c, 8.85)
    assert decoded.wall_clock_first_seen_utc.eq(SEEN).all()
    assert decoded.upstream_last_modified_utc.isna().all() and decoded.availability_tier.eq(LATE).all()
    assert decoded.t2m_upstream_lm_utc.isna().all() and decoded.t2m_availability_tier.eq(LATE).all()
    if collector == "aifs-ens":
        assert decoded.n_members.tolist() == [1, 2]
    else:
        np.testing.assert_allclose(decoded[["fc_tmax_c", "fc_tmin_c"]], [[14.85, -5.15]])
        assert decoded.extrema_first_seen_utc.eq(SEEN).all()
        assert decoded.extrema_upstream_lm_utc.isna().all() and decoded.extrema_availability_tier.eq(LATE).all()


@pytest.mark.parametrize("extra,expected", [(pd.Timedelta(0), VERIFIED), (NS, LATE)], ids=["120s", "120s+1ns"])
def test_aifs_fix_08_aws_s3_clock_skew_120s_exact_boundary(mirrors, extra, expected):
    lm = SEEN + pd.Timedelta(seconds=120) + extra
    mirrors.lm[AWS] = lm
    rows = _fetch_aifs(12)
    assert mirrors.calls == [(12, "index", AWS), (12, "grib2", AWS)]
    _check_aifs_receipt(rows.loc[12], AWS, lm, tier=expected)
    result = _gate(rows.reset_index())
    assert result.audit_df.at[0, "effective_avail_utc"] == lm < FAST
    assert result.admitted_df.model_name.tolist() == ([AIFS] if expected == VERIFIED else [])


def test_aifs_fix_09_polling_loop_replaces_404_with_aws_ok_and_fast_20s_tail_sleep(
    mirrors, clock, paths, monkeypatch,
):
    _withhold_aifs_12h(mirrors)
    mirrors.lm[AWS] = SEEN - pd.Timedelta(minutes=2)
    snapshots = []
    sleep = clock.sleep

    def publish_during_sleep(seconds):
        snapshots.append(pd.read_parquet(paths.live_forecasts_path).set_index("forecast_lead_hours"))
        sleep(seconds)
        del mirrors.status[12, AWS]
        mirrors.lm[AWS] = clock.now

    monkeypatch.setattr(clock, "sleep", publish_during_sleep)
    rows, report = _poll(paths)
    assert report["poll_attempts"] == 2 and report["stopped_reason"] == "all_complete"
    assert len(clock.sleeps) == 1 and 0 < clock.sleeps[0] <= 20
    assert report["model_logs"][AIFS]["leads_queried"] == [12]
    assert mirrors.calls == [
        (6, "index", AWS), (6, "grib2", AWS), (12, "index", AWS), (12, "index", GCS),
        (12, "index", AWS), (12, "grib2", AWS),
    ]
    first, = snapshots
    assert first.index.tolist() == [6, 12]
    _check_aifs_receipt(first.loc[6], AWS, SEEN - pd.Timedelta(minutes=2))
    assert first.loc[12, "missing_reason"] == UNPUBLISHED and pd.isna(first.loc[12, "forecast_t2m_c"])
    assert first.loc[12, "wall_clock_first_seen_utc"] == SEEN < clock.now

    pd.testing.assert_frame_equal(rows, pd.read_parquet(paths.live_forecasts_path))
    final = rows.set_index("forecast_lead_hours")
    assert final.index.tolist() == [6, 12]
    pd.testing.assert_series_equal(final.loc[6], first.loc[6])
    _check_aifs_receipt(final.loc[12], AWS, clock.now, seen=clock.now)
    assert final.loc[12, "effective_avail_utc"] == final.loc[12, "t2m_effective_avail_utc"] == clock.now


def test_v22_iter2_dynamic_checkpoint_floor_anchors_and_v2_start_seq(tmp_path):
    cp_path = BUNDLE / "registry" / "trusted_ledger_checkpoint.json"
    cp = ledger.load_trusted_checkpoint(cp_path)
    store = FrozenArtifactStore.from_bundle_dir(BUNDLE)
    reg = ShadowModelRegistry.load(BUNDLE / "registry" / "model_registry.json", artifact_store=store)
    assert cp["registry_sha256"] == reg.registry_sha256()
    assert cp["n_entries"] >= 21 and cp["v2_start_seq"] >= 21
    floor = {(a["seq"], a["entry_sha256"]) for a in cp["floor_anchors"]}
    assert set(ledger.PRODUCTION_FLOOR_ANCHORS) <= floor

    # Rolling back a 21-entry ledger to 20 entries MUST be rejected by trusted checkpoint
    hist_20 = ROOT / "artifacts" / "path_clite_v2" / "ledger_chain.jsonl"
    ver = ledger.verify_ledger_chain(
        hist_20,
        base_dir=hist_20.parent,
        verify_parquet_contents=False,
        trusted_checkpoint=cp_path,
        expected_registered_bundles=reg.ledger_bundle_map(),
        expected_registry_sha256=reg.registry_sha256(),
    )
    assert not ver.valid and any("ledger truncated" in v for v in ver.violations)

    # Dynamic refresh test: 22-entry v1 ledger produces n_entries=22, v2_start_seq=22 preserving floor_anchors=[19, 20]
    def _v1_chain(n_entries):
        entries = []
        prev = "0" * 64
        t0 = pd.Timestamp("2026-12-20T00:00:00Z")
        for seq in range(n_entries):
            cyc = t0 + pd.Timedelta(hours=12 * seq)
            cut = cutoff.compute_cutoff_utc(cyc, "fast")
            iss = cut + pd.Timedelta(seconds=10)
            snap = ledger.write_immutable_snapshot(
                pd.DataFrame(columns=schemas.SHADOW_FORECASTS_V2_SCHEMA.names),
                tmp_path / "dyn_led" / "snapshots",
                cycle_utc=cyc, cutoff_channel="fast", cutoff_mode=STRICT,
            )
            body = {
                "schema_version": ledger.LEDGER_V1, "seq": seq, "prev_chain_sha256": prev,
                "snapshot_id": snap.snapshot_id, "snapshot_relpath": snap.relpath,
                "snapshot_sha256": snap.sha256, "snapshot_bytes": snap.n_bytes, "snapshot_rows": 0,
                "cycle_utc": schemas.format_utc_iso(cyc), "cutoff_channel": "fast",
                "cutoff_utc": schemas.format_utc_iso(cut), "issued_utc": schemas.format_utc_iso(iss),
                "cutoff_mode": STRICT, "models_included": [], "models_excluded_cutoff": ["noaa_gfs"],
                "models_partially_excluded_cutoff": {}, "models_missing_other": [],
                "target_vars": [], "leads_hours": [],
                "tp07_bundle_sha256": schemas.FROZEN_TP07_DIR_BUNDLE_SHA256,
                "tp07_dual_head_bundle_sha256": schemas.FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
                "tp07_ext_t2m_bundle_sha256": schemas.FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
            }
            body["entry_sha256"] = ledger.compute_entry_sha256(body)
            prev = body["entry_sha256"]
            entries.append(body)
        return entries

    entries22 = _v1_chain(22)
    lp22 = tmp_path / "dyn_led" / "ledger_chain.jsonl"
    lp22.write_bytes(b"".join(ledger.canonical_json_bytes(e) + b"\n" for e in entries22))
    dyn_cp = {
        "schema_version": ledger.TRUSTED_CHECKPOINT_SCHEMA_VERSION,
        "floor_anchors": [
            {"seq": 19, "entry_sha256": entries22[19]["entry_sha256"]},
            {"seq": 20, "entry_sha256": entries22[20]["entry_sha256"]},
        ],
        "ledger_commit": "a" * 40,
        "n_entries": 22,
        "v2_start_seq": 22,
        "head_sha256": entries22[21]["entry_sha256"],
        "registry_sha256": reg.registry_sha256(),
        "issued_utc": entries22[21]["issued_utc"],
    }
    ver22 = ledger.verify_ledger_chain(
        lp22, base_dir=lp22.parent, trusted_checkpoint=dyn_cp,
        expected_registered_bundles=reg.ledger_bundle_map(), expected_registry_sha256=reg.registry_sha256(),
    )
    assert ver22.valid and ver22.n_entries == 22


def test_v22_iter2_verify_ledger_and_verify_live_verify_registry_rejects_tamper(engine, paths, capsys):
    live = _live(lm=SEEN, seen=SEEN)
    res = engine.seal_cutoff(
        schemas.normalize_live_forecasts_v2_df(live), None, cycle_utc=INIT,
        cutoff_channel="fast", cutoff_mode=STRICT, issued_utc=FAST + pd.Timedelta(seconds=10),
        target_leads=[12], extrema_leads=(),
    )
    assert res["status"] == "sealed"
    orig_entry = res["ledger_entry"]

    # Clean baseline passes --verify-registry
    rc_ok = cli.main(["--artifacts-dir", str(paths.artifacts_dir), "--bundle-dir", str(BUNDLE),
                      "verify-ledger", "--verify-registry"])
    assert rc_ok == 0
    capsys.readouterr()

    # (a) Substituted tp08_wind10m SHA-256 and (b) omitted tp08_wind10m key both return rc == 2 and fail verify_live
    for mut in (
        {**orig_entry["registered_model_bundles_sha256"], "tp08_wind10m": "a" * 64},
        {k: v for k, v in orig_entry["registered_model_bundles_sha256"].items() if k != "tp08_wind10m"},
    ):
        forged = {**orig_entry, "registered_model_bundles_sha256": mut}
        forged.pop("entry_sha256", None)
        forged["entry_sha256"] = ledger.compute_entry_sha256(forged)
        paths.ledger_path.write_bytes(ledger.canonical_json_bytes(forged) + b"\n")

        rc = cli.main(["--artifacts-dir", str(paths.artifacts_dir), "--bundle-dir", str(BUNDLE),
                       "verify-ledger", "--verify-registry", "--skip-parquet"])
        assert rc == 2
        out = json.loads(capsys.readouterr().out)
        assert out["valid"] is False and any("tp08_wind10m" in v for v in out["violations"])

        with pytest.raises(schemas.LedgerIntegrityError, match="tp08_wind10m"):
            verification.verify_live_blind_test(paths=paths, verify_registry=True)


def test_v22_iter2_cli_build_deploy_repo_blocks_offline_push_and_nonzero_exit(tmp_path, monkeypatch):
    # 1. Offline-test --push-github targeting production repo MUST raise without calling deploy_repo_to_github
    called = []
    monkeypatch.setattr(cli, "deploy_repo_to_github", lambda *a, **k: called.append((a, k)))
    with pytest.raises(RuntimeError, match="FORBIDDEN.*upgrade-production"):
        cli.main(["build-deploy-repo", "--push-github"])
    assert called == []

    # 2. Offline-test --push-github targeting non-production repo WITHOUT --allow-create-repo MUST raise
    with pytest.raises(RuntimeError, match="allow-create-repo"):
        cli.main(["build-deploy-repo", "--push-github", "--owner", "sandbox", "--repo-name", "scratch"])
    assert called == []

    # 3. deploy_repo_to_github fail-closed guards: allow_create_repo=False, forbid_existing_repo=True, non-404, failed push_main
    sdir = tmp_path / "stage_guard"
    sdir.mkdir()
    art = tmp_path / "art_guard"
    art.mkdir()
    p_cfg = schemas.resolve_paths(artifacts_dir=art, bundle_dir=BUNDLE, seed_dir=BUNDLE / "seed")
    binfo = {"offline_smoke_passed": True, "main_total_mb": 10.0, "main_max_file_mb": 1.0}

    def _cp(rc, stdout="", stderr=""):
        return SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)

    # (a) allow_create_repo=False on 404 refuses POST user/repos
    cmds_a = []
    def _run_404(cmd, **kw):
        cmds_a.append(cmd)
        if cmd[1:3] == ["auth", "status"]:
            return _cp(0, "Logged in")
        if cmd[1:3] == ["api", "repos/sandbox/newrepo"]:
            return _cp(1, "", "HTTP 404 Not Found")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(deploy_repo, "_run_cmd", _run_404)
    rep_a = deploy_repo.deploy_repo_to_github(
        sdir, binfo, paths=p_cfg, owner="sandbox", repo_name="newrepo", allow_create_repo=False,
    )
    assert rep_a["blocker_reason"] == "repo_creation_not_authorized"
    assert not any("user/repos" in " ".join(c) for c in cmds_a)

    # (b) forbid_existing_repo=True raises RuntimeError when check_repo returns 0
    def _run_exists(cmd, **kw):
        if cmd[1:3] == ["auth", "status"]:
            return _cp(0, "Logged in")
        if cmd[1:3] == ["api", "repos/sandbox/exist"]:
            return _cp(0, '{"id": 1}')
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(deploy_repo, "_run_cmd", _run_exists)
    with pytest.raises(RuntimeError, match="already exists"):
        deploy_repo.deploy_repo_to_github(
            sdir, binfo, paths=p_cfg, owner="sandbox", repo_name="exist", forbid_existing_repo=True,
        )

    # (c) Non-404 check_repo error (HTTP 500) refuses POST user/repos
    cmds_c = []
    def _run_500(cmd, **kw):
        cmds_c.append(cmd)
        if cmd[1:3] == ["auth", "status"]:
            return _cp(0, "Logged in")
        if cmd[1:3] == ["api", "repos/sandbox/err500"]:
            return _cp(1, "", "HTTP 500 Internal Server Error")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(deploy_repo, "_run_cmd", _run_500)
    rep_c = deploy_repo.deploy_repo_to_github(
        sdir, binfo, paths=p_cfg, owner="sandbox", repo_name="err500", allow_create_repo=True,
    )
    assert rep_c["blocker_reason"] == "github_check_repo_failed"
    assert not any("user/repos" in " ".join(c) for c in cmds_c)

    # (d) Failed push_main MUST skip push_ledger
    cmds_d = []
    def _run_fail_main(cmd, **kw):
        cmds_d.append(cmd)
        if cmd[1:3] == ["auth", "status"]:
            return _cp(0, "Logged in")
        if cmd[1:3] == ["api", "repos/sandbox/failmain"]:
            return _cp(0, '{"id": 1}')
        if cmd[:3] == ["git", "push", "-u"] and cmd[-1] == "main":
            return _cp(1, "", "rejected")
        if cmd[:2] == ["git", "remote"]:
            return _cp(0)
        raise AssertionError(f"Unexpected command after failed push_main: {cmd}")

    monkeypatch.setattr(deploy_repo, "_run_cmd", _run_fail_main)
    rep_d = deploy_repo.deploy_repo_to_github(
        sdir, binfo, paths=p_cfg, owner="sandbox", repo_name="failmain", forbid_existing_repo=False,
    )
    assert rep_d["remote_pushed"] is False
    assert not any("blind-test-ledger" in c for c in cmds_d)

    # 4. _cmd_build_deploy_repo returns rc == 2 when upgrade_production_repo reports failed dispatch/conclusion
    for bad_rep in (
        {"remote_pushed": True, "workflow_registered": True, "workflow_dispatch_triggered": False},
        {"remote_pushed": True, "workflow_registered": True, "workflow_dispatch_triggered": True,
         "workflow_run_status": "completed", "workflow_run_conclusion": "failure"},
    ):
        monkeypatch.setattr(deploy_repo, "upgrade_production_repo", lambda *a, _r=bad_rep, **k: _r)
        rc = cli.main(["build-deploy-repo", "--mode", "upgrade-production", "--push-github"])
        assert rc == 2


def test_v22_iter2_cli_seal_cutoff_rejects_prospective_issued_utc(paths, monkeypatch):
    with pytest.raises(ValueError, match="--issued-utc override is forbidden in prospective_strict"):
        cli.main([
            "--artifacts-dir", str(paths.artifacts_dir), "--bundle-dir", str(BUNDLE),
            "seal-cutoff", "--cutoff-channel", "fast", "--cutoff-mode", STRICT,
            "--issued-utc", "2026-12-26T17:46:00Z",
        ])

    # retroactive_catchup_audit still permits --issued-utc
    called = []
    class _FakeEng:
        def __init__(self, **kw): pass
        def seal_cutoff(self, *a, **kw):
            called.append(kw["issued_utc"])
            return {"status": "ok"}

    monkeypatch.setattr(cli, "ShadowEngineV2", _FakeEng)
    rc = cli.main([
        "--artifacts-dir", str(paths.artifacts_dir), "--bundle-dir", str(BUNDLE),
        "seal-cutoff", "--cycle-utc", "2026-12-25T00:00:00Z",
        "--cutoff-channel", "fast", "--cutoff-mode", "retroactive_catchup_audit",
        "--issued-utc", "2026-12-26T17:46:00Z",
    ])
    assert rc == 0 and called == ["2026-12-26T17:46:00Z"]


def test_aifs_fix_10_data_int_fallback_recovers_to_aws_s3_wallclock_verified(mirrors, clock, paths, monkeypatch):
    AWS, GCS, DATA_INT = (name for name, _ in official.ECMWF_MIRRORS)
    # Poll #1: AWS+GCS 503, DATA_INT 200 -> lm=NaT, tier=live_late_catchup, seen=T1
    mirrors.status[12, AWS] = mirrors.status[12, GCS] = 503
    mirrors.lm[AWS] = SEEN - pd.Timedelta(seconds=10)
    t1 = clock.now
    snapshots = []
    sleep = clock.sleep

    def recover_aws_during_sleep(seconds):
        snapshots.append(pd.read_parquet(paths.live_forecasts_path).set_index("forecast_lead_hours"))
        sleep(seconds)
        del mirrors.status[12, AWS]
        mirrors.lm[AWS] = clock.now - pd.Timedelta(seconds=10)

    monkeypatch.setattr(clock, "sleep", recover_aws_during_sleep)
    rows, report = poll.collect_cycle_forecasts_v2(
        INIT, paths=paths, stations_df=_stations(), leads=[12], extrema_leads=[],
        models=[AIFS], poll_until_utc=FAST, poll_interval_s=90.0, max_workers=1, resume=True,
    )
    assert report["poll_attempts"] == 2 and report["stopped_reason"] == "all_complete"
    assert len(snapshots) == 1
    first = snapshots[0].loc[12]
    assert first["source"] == DATA_INT and pd.isna(first["upstream_last_modified_utc"])
    assert first["availability_tier"] == LATE and first["wall_clock_first_seen_utc"] == t1

    t2 = clock.now
    final = rows.set_index("forecast_lead_hours").loc[12]
    assert final["source"] == AWS
    assert final["upstream_last_modified_utc"] == t2 - pd.Timedelta(seconds=10)
    assert final["wall_clock_first_seen_utc"] == t2 and t2 > t1
    assert final["availability_tier"] == VERIFIED
    gated = _gate(rows)
    assert gated.admitted_df.model_name.tolist() == [AIFS]

    # Anti-laundering: existing AWS_S3 live_late_catchup (non-NaT LM) is NEVER overwritten by later fake verified row
    anti_path = paths.artifacts_dir / "anti_launder.parquet"
    late_row = _live(leads=(12,), model=AIFS, lm=SEEN - pd.Timedelta(hours=2), seen=SEEN).assign(source=AWS)
    schemas.upsert_live_forecasts_v2(late_row, anti_path)
    spoof_row = _live(leads=(12,), model=AIFS, lm=SEEN + pd.Timedelta(seconds=30), seen=SEEN + pd.Timedelta(seconds=35)).assign(source=AWS)
    merged, _ = schemas.upsert_live_forecasts_v2(spoof_row, anti_path)
    assert merged.at[0, "availability_tier"] == LATE
    assert merged.at[0, "upstream_last_modified_utc"] == SEEN - pd.Timedelta(hours=2)


def test_v22_iter2_extrema_c13_source_c07_retryable_steps_and_c06_aifs_ens_pf_404(mirrors, clock, paths, monkeypatch):
    AWS, GCS, DATA_INT = (name for name, _ in official.ECMWF_MIRRORS)

    # C-13: fetch_ifs_extrema_steps with AWS index + AWS/GCS 503 + DATA_INT GRIB records source == ECMWF_DATA_INT
    mirrors.status[24, AWS] = mirrors.status[24, GCS] = 503
    mirrors.range_only = True
    ext_df = extrema.fetch_ifs_extrema_steps(_stations(), INIT, [24], session=object(), max_workers=1)
    assert len(ext_df) == 1
    assert ext_df.at[0, "source"] == DATA_INT
    assert ext_df.at[0, "source_url"].startswith(dict(official.ECMWF_MIRRORS)[DATA_INT] + "/")

    # C-06: fetch_ecmwf_aifs_ens with cf=200 and pf=404 -> cf ok (n_members=1), ens_mean 404/NaN/live_unavailable
    mirrors.status.clear()
    mirrors.range_only = False
    mirrors.lm[AWS] = SEEN - pd.Timedelta(seconds=30)
    orig_req = official.request_with_retry

    def _pf_404(session, method, url, **kw):
        if "-pf." in url:
            return HttpResponseRecord(
                status_code=404, content=b"", headers={}, url=url,
                wall_clock_seen_utc=SEEN, error_reason=UNPUBLISHED,
            )
        return orig_req(session, method, url, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(official, "request_with_retry", _pf_404)
        aens = official.fetch_ecmwf_aifs_ens(_stations(), INIT, [12], fetch_orography=False, session=object(), max_workers=1)
    by_m = aens.set_index("model_name")
    assert by_m.loc["ecmwf_aifs_ens_cf", "missing_reason"] == "ok"
    assert int(by_m.loc["ecmwf_aifs_ens_cf", "n_members"]) == 1
    assert by_m.loc["ecmwf_aifs_ens_mean", "missing_reason"] == UNPUBLISHED
    assert pd.isna(by_m.loc["ecmwf_aifs_ens_mean", "forecast_t2m_c"])
    assert by_m.loc["ecmwf_aifs_ens_mean", "availability_tier"] == "live_unavailable"

    # C-07: fetch_gfs_extrema_blocks returning empty with step_errors={24: 'http_404_not_published'} triggers Poll #2 retry
    gfs_calls = {"n": 0}
    def _fake_raw_gfs(stns, init_ts, leads, **kw):
        return _live(leads=leads, model="noaa_gfs", lm=clock.now - pd.Timedelta(seconds=10), seen=clock.now)

    def _fake_gfs_ext(stns, init_ts, steps, **kw):
        gfs_calls["n"] += 1
        if gfs_calls["n"] == 1:
            empty = pd.DataFrame()
            empty.attrs["step_errors"] = {int(s): UNPUBLISHED for s in steps}
            return empty
        df_ok = _live(leads=steps, model="noaa_gfs", lm=clock.now - pd.Timedelta(seconds=10), seen=clock.now).assign(
            fc_tmax_c=15.0, fc_tmin_c=1.0, fc_extrema_window_hours=6,
        )
        df_ok.attrs["step_errors"] = {}
        return df_ok

    with monkeypatch.context() as mp:
        mp.setattr(poll, "fetch_raw_nwp_comparators", _fake_raw_gfs)
        mp.setattr(poll, "fetch_gfs_extrema_blocks", _fake_gfs_ext)
        _, rep_gfs = poll.collect_cycle_forecasts_v2(
            INIT, paths=paths, stations_df=_stations(), leads=[24], extrema_leads=[24],
            models=["noaa_gfs"], poll_until_utc=FAST, poll_interval_s=60.0, max_workers=1, resume=True,
        )
    assert gfs_calls["n"] == 2 and rep_gfs["poll_attempts"] == 2 and rep_gfs["stopped_reason"] == "all_complete"


def test_v22_iter2_workflow_safepath_c05_merge_and_p2_01_symlink_hygiene(tmp_path):
    import os
    import subprocess
    import sys

    wf_text = WORKFLOW.read_text(encoding="utf-8")
    assert 'PYTHONSAFEPATH: "1"' in wf_text
    assert "assert sys.flags.safe_path and sys.flags.dont_write_bytecode" in wf_text
    assert "merge-live-parquet" in wf_text
    assert "--verify-registry" in wf_text
    assert "--trusted-checkpoint" in wf_text
    assert "--expected-min-entries 21" in wf_text

    # Subprocess proof: PYTHONSAFEPATH=1 ignores a poisoned cwd path_clite_v2.py
    poison = tmp_path / "poison_cwd"
    poison.mkdir()
    (poison / "path_clite_v2.py").write_text("raise RuntimeError('POISONED_CWD_IMPORTED')\n", encoding="utf-8")
    env = {
        **os.environ, "PYTHONSAFEPATH": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"), "CUDA_VISIBLE_DEVICES": "",
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-c", "import sys, path_clite_v2; assert sys.flags.safe_path; print(path_clite_v2.__file__)"],
        cwd=poison, env=env, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert str((ROOT / "src" / "path_clite_v2").resolve()) in proc.stdout

    # C-05: merge-live-parquet preserves both remote and local non-overlapping rows & earliest timestamps
    art = tmp_path / "merge_art"
    art.mkdir()
    remote_fc = schemas.normalize_live_forecasts_v2_df(_live(leads=(12,), lm=SEEN - pd.Timedelta(seconds=30), seen=SEEN))
    local_fc = schemas.normalize_live_forecasts_v2_df(_live(leads=(24,), lm=SEEN - pd.Timedelta(seconds=10), seen=SEEN + pd.Timedelta(seconds=5)))
    schemas.upsert_live_forecasts_v2(remote_fc, art / "live_forecasts_v2.parquet")
    inc_fc_p = tmp_path / "inc_fc.parquet"
    local_fc.to_parquet(inc_fc_p, index=False)

    t1 = pd.Timestamp("2026-12-26T00:00:00Z")
    t2 = pd.Timestamp("2026-12-26T06:00:00Z")
    obs_base = pd.DataFrame([{"station_id": STATION, "valid_time_utc": t1, "obs_first_seen_utc": t1, "obs_t2m_c": 1.0, "obs_source_primary": "OGIMET_SYNOP", "obs_quality_flag": "ok"}])
    obs_inc = pd.DataFrame([{"station_id": STATION, "valid_time_utc": t2, "obs_first_seen_utc": t2, "obs_t2m_c": 2.0, "obs_source_primary": "OGIMET_SYNOP", "obs_quality_flag": "ok"}])
    schemas.atomic_write_parquet(obs_base, art / "live_obs_v2.parquet", schemas.LIVE_OBS_V2_SCHEMA, sort_by=schemas.LIVE_OBS_V2_PK)
    inc_obs_p = tmp_path / "inc_obs.parquet"
    obs_inc.to_parquet(inc_obs_p, index=False)

    rc = cli.main([
        "--artifacts-dir", str(art), "merge-live-parquet",
        "--forecasts-parquet", str(inc_fc_p), "--obs-parquet", str(inc_obs_p),
    ])
    assert rc == 0
    merged_fc = pd.read_parquet(art / "live_forecasts_v2.parquet")
    merged_obs = pd.read_parquet(art / "live_obs_v2.parquet")
    assert sorted(merged_fc["forecast_lead_hours"].tolist()) == [12, 24]
    assert len(merged_obs) == 2

    # P2-01: _copy_tree_clean ignores stray hidden dirs, rejects symlinks, and deploy_repo.py has zero hardcoded home paths
    src_tree = tmp_path / "clean_src"
    (src_tree / ".agents").mkdir(parents=True)
    (src_tree / ".agents" / "junk.txt").write_text("x")
    (src_tree / "keep.txt").write_text("ok")
    dst_tree = tmp_path / "clean_dst"
    deploy_repo._copy_tree_clean(src_tree, dst_tree, staging_parent=tmp_path)
    assert (dst_tree / "keep.txt").is_file() and not (dst_tree / ".agents").exists()

    (src_tree / "evil_link").symlink_to(src_tree / "keep.txt")
    with pytest.raises(ValueError, match="symlink"):
        deploy_repo._copy_tree_clean(src_tree, tmp_path / "clean_dst2", staging_parent=tmp_path)
    with pytest.raises(TypeError):
        deploy_repo._copy_tree_clean(src_tree, tmp_path / "clean_dst3")  # type: ignore[call-arg]

    assert "/home/antigravity" not in (ROOT / "src" / "path_clite_v2" / "deploy_repo.py").read_text(encoding="utf-8")


def test_b08_seal_cutoff_orphan_cleanup_and_retry_reconciliation(engine, paths, monkeypatch):
    live = schemas.normalize_live_forecasts_v2_df(_live(lm=SEEN, seen=SEEN))
    snap_id = ledger.build_snapshot_id(INIT, "fast", STRICT)
    snap_path = paths.snapshots_dir / f"{snap_id}.parquet"
    audit_path = paths.snapshots_dir / f"{snap_id}.audit.json"

    # (a) Failure inside append_ledger_entry MUST clean up orphan snapshot Parquet so retry seals cleanly
    with monkeypatch.context() as mp:
        mp.setattr(shadow, "append_ledger_entry", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            engine.seal_cutoff(
                live, None, cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
                issued_utc=FAST + pd.Timedelta(seconds=10), target_leads=[12], extrema_leads=(),
            )
    assert not snap_path.exists()

    first = engine.seal_cutoff(
        live, None, cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
        issued_utc=FAST + pd.Timedelta(seconds=10), target_leads=[12], extrema_leads=(),
    )
    assert first["status"] == "sealed" and snap_path.is_file() and audit_path.is_file()
    snap_bytes = snap_path.read_bytes()
    ledger_bytes = paths.ledger_path.read_bytes()

    # (b) Deleting audit sidecar & consolidated shadow -> idempotent retry reconciles both without touching ledger/snapshot
    audit_path.unlink()
    paths.shadow_forecasts_path.unlink()
    retry = engine.seal_cutoff(
        live, None, cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
        issued_utc=FAST + pd.Timedelta(seconds=10), target_leads=[12], extrema_leads=(),
    )
    assert retry["status"] == "already_sealed_immutable"
    assert retry["reconciled"] == {"audit_sidecar": True, "consolidated_shadow": True}
    assert audit_path.is_file() and paths.shadow_forecasts_path.is_file()
    assert snap_path.read_bytes() == snap_bytes and paths.ledger_path.read_bytes() == ledger_bytes


def test_p202_unbounded_decimal_exponent_rejected_without_int16_bounds():
    assert schemas.exact_extrema_window_hours(Decimal("1e1000000"), strict=False, int16_bounds=False) is None
    with pytest.raises(ValueError, match="exact integer"):
        schemas.exact_extrema_window_hours(Decimal("1e1000000"), strict=True, int16_bounds=False)
    assert schemas.exact_extrema_window_hours(Decimal("0e1000000"), strict=True, int16_bounds=False) == 0


def test_p203_validate_parquet_contract_enforces_arrow_nullability_and_station_regime(tmp_path):
    # (a) Nullable schema mismatch on non-nullable station_id rejected
    bad_fields = [
        pa.field(f.name, f.type, nullable=True) if f.name == "station_id" else f
        for f in schemas.SHADOW_FORECASTS_V2_SCHEMA
    ]
    bad_schema = pa.schema(bad_fields)
    empty_tbl = pa.Table.from_arrays([pa.array([], type=f.type) for f in bad_schema], schema=bad_schema)
    p_null = tmp_path / "bad_nullability.parquet"
    pq.write_table(empty_tbl, p_null)
    with pytest.raises(ValueError, match="nullability mismatch"):
        schemas.validate_parquet_contract(p_null, schemas.SHADOW_FORECASTS_V2_SCHEMA)

    # (b) Invalid station_regime value rejected
    row = pd.DataFrame([{
        "station_id": STATION, "model_tag": "raw_noaa_gfs", "forecast_init_time_utc": INIT,
        "forecast_lead_hours": 12, "cutoff_channel": "fast", "target_var": "t2m_c",
        "cutoff_mode": STRICT, "forecast_valid_time_utc": INIT + pd.Timedelta(hours=12),
        "cutoff_utc": FAST, "shadow_forecast_issued_utc": FAST + pd.Timedelta(seconds=10),
        "pred_value": 5.0, "pred_raw_unclamped": np.nan, "wind_clamped": False,
        "extrema_method": "instantaneous", "is_official_agency": True,
        "provenance_class": "official_raw_nwp", "station_regime": "invalid_regime",
        "model_artifact_sha256": "a" * 64, "routed_model": "raw_noaa_gfs",
        "n_models_used": 1, "n_hist_unique_days": 0, "models_used_csv": "noaa_gfs",
        "max_input_effective_avail_utc": SEEN, "effective_avail_utc": SEEN,
        "upstream_last_modified_utc": SEEN, "wall_clock_first_seen_utc": SEEN,
        "availability_tier": VERIFIED, "snapshot_id": "20261226_12Z_fast_prospective_strict",
        "domain_note": "test",
    }])
    p_reg = tmp_path / "bad_regime.parquet"
    schemas.atomic_write_parquet(row, p_reg, schemas.SHADOW_FORECASTS_V2_SCHEMA)
    with pytest.raises(ValueError, match="unknown station_regime"):
        schemas.validate_parquet_contract(p_reg, schemas.SHADOW_FORECASTS_V2_SCHEMA)


def test_p205_class4_non_tp08_baseline_isolation(paths, engine):
    cycle = INIT.normalize()
    seen = cycle + pd.Timedelta("5h30m")
    issued = cycle + pd.Timedelta("5h46m")
    snap_id = ledger.build_snapshot_id(cycle, "fast", STRICT)
    bundles = engine.registry.ledger_bundle_map()
    rows = []
    for tag, prov in (
        ("tp08_t2m_core_00z_24_72", "tp08_frozen_t2m_dual_head"),
        ("ref_class4_open_meteo_gfs_global", "class4_third_party_dem_ref"),
    ):
        rows.append(dict(
            station_id=STATION, model_tag=tag, target_var="t2m_c", forecast_init_time_utc=cycle,
            forecast_lead_hours=24, forecast_valid_time_utc=cycle + pd.Timedelta(hours=24),
            cutoff_channel="fast", cutoff_mode=STRICT, cutoff_utc=cycle + pd.Timedelta("5h45m"),
            shadow_forecast_issued_utc=issued, pred_value=4.5, wind_clamped=False,
            is_official_agency=False, provenance_class=prov, station_regime="existing",
            model_artifact_sha256=bundles[tag], snapshot_id=snap_id,
            max_input_effective_avail_utc=seen, upstream_last_modified_utc=seen,
            wall_clock_first_seen_utc=seen, availability_tier=VERIFIED,
        ))
    snap = ledger.write_immutable_snapshot(
        pd.DataFrame(rows), paths.snapshots_dir, cycle_utc=cycle, cutoff_channel="fast", cutoff_mode=STRICT,
    )
    ledger.append_ledger_entry(
        paths.ledger_path, snapshot_result=snap, cycle_utc=cycle, cutoff_channel="fast", cutoff_mode=STRICT,
        issued_utc=issued, models_included=["noaa_gfs"], models_excluded_cutoff=[], models_missing_other=[],
        target_vars=["t2m_c"], leads_hours=[24], registered_model_bundles_sha256=bundles,
        tp07_bundle_sha256=engine.tp07_adapter.dir_bundle_sha256,
        tp07_dual_head_bundle_sha256=bundles["tp07_round1"],
        tp07_ext_t2m_bundle_sha256=bundles["tp07_ext_t2m"],
    )
    t_val = cycle + pd.Timedelta(hours=24)
    pd.DataFrame(dict(
        station_id=[STATION], valid_time_utc=[t_val], obs_first_seen_utc=[t_val],
        obs_t2m_c=[4.0], obs_wind_ms=[3.0], obs_tmax_24h_c=[7.0], obs_tmin_24h_c=[1.0],
    )).to_parquet(paths.live_obs_path, index=False)
    scores, _ = verification.verify_live_blind_test(paths=paths, obs_cutoff_utc=t_val, verify_registry=True)
    c4_rows = scores.loc[scores.benchmark_section == verification.BENCHMARK_SECTION_CLASS4]
    assert not c4_rows.empty
    assert not c4_rows["baseline_tag"].str.startswith(("tp08_", "tp085_")).any()

