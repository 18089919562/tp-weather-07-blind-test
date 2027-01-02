"""Rounds 3–6 forensic replays. Git operations use disposable local repositories."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from path_clite_v2 import cli, collectors_v2, cutoff, deploy_repo, extrema, ledger, schemas, tp08_adapters
from path_clite_v2.artifact_store import FrozenArtifactStore
from path_clite_v2.registry import ShadowModelRegistry, TP08_ADAPTER_IDS
from path_clite_v2.shadow_engine_v2 import ShadowEngineV2
from tp07_eval.official_pp import collectors as official

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "bundle"
INIT = pd.Timestamp("2026-12-27T00:00:00Z").as_unit("ns")
CUT = cutoff.compute_cutoff_utc(INIT, "fast")
STRICT = "prospective_strict"
NS = pd.Timedelta(1, unit="ns")
AIFS = "ecmwf_aifs_single"


def _row(seen, lead=12, model=AIFS, **kwargs):
    return dict(station_id="WMO_55591", model_name=model, forecast_init_time_utc=INIT,
                forecast_valid_time_utc=INIT + pd.Timedelta(hours=lead), forecast_lead_hours=lead,
                wall_clock_first_seen_utc=seen, upstream_last_modified_utc=seen - pd.Timedelta(seconds=10),
                collector_fetch_done_utc=seen, is_official_agency=True, missing_reason="ok",
                forecast_t2m_c=4., **kwargs)


def _empty_entry(root, cycle, **kwargs):
    snapshot = ledger.write_immutable_snapshot(
        schemas.empty_df_for_schema(schemas.SHADOW_FORECASTS_V2_SCHEMA), root / "snapshots",
        cycle_utc=cycle, cutoff_channel="fast", cutoff_mode=STRICT,
    )
    return ledger.append_ledger_entry(
        root / "ledger_chain.jsonl", snapshot_result=snapshot, cycle_utc=cycle, cutoff_channel="fast",
        cutoff_mode=STRICT, issued_utc=cutoff.compute_cutoff_utc(cycle, "fast") + pd.Timedelta(seconds=2),
        models_included=[], models_excluded_cutoff=[AIFS], models_missing_other=kwargs.pop("missing", []),
        target_vars=[], leads_hours=[], tp07_bundle_sha256=schemas.FROZEN_TP07_DIR_BUNDLE_SHA256,
        tp07_dual_head_bundle_sha256=schemas.FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        tp07_ext_t2m_bundle_sha256=schemas.FROZEN_TP07_EXT_T2M_BUNDLE_SHA256, **kwargs,
    )[0]


def _git(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, text=True).strip()


@pytest.fixture
def origin(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Offline")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")
    d = tmp_path / "origin"
    _git(tmp_path, "init", "-b", "main", str(d))
    _git(d, "commit", "--allow-empty", "-m", "v1")
    _git(d, "checkout", "-b", "blind-test-ledger")
    entry = _empty_entry(d, INIT)
    _git(d, "add", "ledger_chain.jsonl", "snapshots")
    _git(d, "commit", "-m", "floor")
    return d, dict(remote_url=str(d), push_main=True, trusted_anchor_seq=0,
                   trusted_anchor_sha256=entry["entry_sha256"])


@pytest.mark.parametrize("phase", ["before_staging", "before_cutover"])
def test_p0_concurrent_v1_append_aborts_before_any_push(tmp_path, monkeypatch, origin, phase):
    d, args = origin
    main = _git(d, "rev-parse", "main")
    def append_v1():
        assert _empty_entry(d, INIT + pd.Timedelta(hours=12))["seq"] == 1
        _git(d, "add", "ledger_chain.jsonl", "snapshots")
        _git(d, "commit", "-m", "concurrent old writer")

    verify = deploy_repo.verify_ledger_chain

    def during_verification(*a, **k):
        result = verify(*a, **k)
        if phase == "before_staging":
            append_v1()
        return result

    def during_smoke(*a, **k):
        assert phase == "before_cutover"
        append_v1()
        return {}

    monkeypatch.setattr(deploy_repo, "verify_ledger_chain", during_verification)
    monkeypatch.setattr(deploy_repo, "_smoke_test", during_smoke)
    with pytest.raises(RuntimeError, match=f"changed.*{phase}.*before push"):
        deploy_repo.upgrade_production_repo(tmp_path / "stage", **args)
    assert _git(d, "rev-parse", "main") == main
    assert ledger.verify_ledger_chain(d / "ledger_chain.jsonl", raise_on_error=True).n_entries == 2


@pytest.mark.parametrize("attack", ["shorter", "different_head", "deleted_checkpoint"])
def test_p0_previous_main_checkpoint_overrides_floor(tmp_path, origin, attack):
    d, args = origin
    cp = ledger.load_trusted_checkpoint(BUNDLE / "registry/trusted_ledger_checkpoint.json")
    cp.pop("floor_anchors")
    cp.update(n_entries=2 if attack == "shorter" else 1, v2_start_seq=1, head_sha256="b" * 64)
    _git(d, "checkout", "main")
    path = d / "bundle/registry/trusted_ledger_checkpoint.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(cp))
    path.with_name("model_registry.json").write_bytes((BUNDLE / "registry/model_registry.json").read_bytes())
    _git(d, "add", "bundle")
    _git(d, "commit", "-m", "deployed checkpoint")
    if attack == "deleted_checkpoint":
        _git(d, "rm", str(path))
        _git(d, "commit", "-m", "removed evidence")
    _git(d, "checkout", "blind-test-ledger")
    before = _git(d, "rev-parse", "main")
    with pytest.raises((RuntimeError, ValueError), match="truncated|head_sha256 mismatch|git show failed"):
        deploy_repo.upgrade_production_repo(tmp_path / "stage", **args)
    assert _git(d, "rev-parse", "main") == before


def test_p0_22_to_21_rollback_and_replaced_prefix():
    cp = ledger.load_trusted_checkpoint(BUNDLE / "registry/trusted_ledger_checkpoint.json")
    entries = [{"entry_sha256": str(i) * 64} for i in range(19)]
    entries.extend(cp["floor_anchors"])
    cp.update(n_entries=22, head_sha256="a"*64, v2_start_seq=22)
    with pytest.raises(ValueError, match="truncated"):
        ledger.verify_checkpoint_history([cp], entries, v2_start_seq=22)
    with pytest.raises(ValueError, match="head_sha256 mismatch"):
        ledger.verify_checkpoint_history([cp], entries + [{"entry_sha256": "b"*64}], v2_start_seq=22)
    entries.append({"entry_sha256": "a"*64, "issued_utc": cp["issued_utc"]})
    ledger.verify_checkpoint_history([cp], entries, v2_start_seq=22)
    with pytest.raises(ValueError, match="boundary"):
        ledger.verify_checkpoint_history([cp], entries, v2_start_seq=23)


@pytest.mark.parametrize("locked,status", [(False, "completed"), (True, "queued"), (True, "in_progress"),
                                             (True, "waiting"), (True, "pending")])
def test_p0_production_requires_lock_and_drained_writers(tmp_path, monkeypatch, locked, status):
    replies = [{"lock_branch": {"enabled": locked}}]
    if locked:
        replies.append(dict(id=469268108, path=deploy_repo._WORKFLOW_PATH, state="disabled_manually"))
        replies.append(dict(id=469268109, path=deploy_repo._COORDINATOR_WORKFLOW_PATH, state="disabled_manually"))
    replies.append(
        [{"total_count": 2, "workflow_runs": [{"id": 1, "status": "completed"}]},
         {"total_count": 2, "workflow_runs": [{"id": 2, "status": status}]}]
    )
    answers = iter(replies)
    monkeypatch.setattr(deploy_repo, "_checked", lambda *a, **k: json.dumps(next(answers)))
    with pytest.raises(RuntimeError, match="Lock|drained"):
        deploy_repo._require_writer_fence(tmp_path, "gh", {}, deploy_repo.PRODUCTION_GITHUB_FULL_NAME, [])


@pytest.mark.parametrize("state,status,accepted", [
    ("active", "completed", False),
    ("disabled_inactivity", "completed", False),
    ("disabled_manually", "queued", False),
    ("disabled_manually", "in_progress", False),
    ("disabled_manually", "completed", True),
])
def test_p0_workflow_fence_requires_manual_disable_and_repo_drain(tmp_path, monkeypatch, state, status, accepted):
    repo = deploy_repo.PRODUCTION_GITHUB_FULL_NAME

    def api(cmd, **kwargs):
        assert cmd[:4] == ["gh", "api", "--hostname", "github.com"]
        if cmd[-1].endswith("/protection"):
            return subprocess.CompletedProcess(cmd, 1, "", "gh: Resource not accessible (HTTP 403)")
        if cmd[-1] == f"repos/{repo}/actions/workflows/469268108":
            payload = dict(id=469268108, path=deploy_repo._WORKFLOW_PATH, state=state)
        elif cmd[-1] == f"repos/{repo}/actions/workflows/path_clite_v2_coordinator.yml":
            payload = dict(id=469268109, path=deploy_repo._COORDINATOR_WORKFLOW_PATH, state="disabled_manually")
        else:
            assert cmd[4:] == ["--paginate", "--slurp", f"repos/{repo}/actions/runs?per_page=100"]
            payload = [{"total_count": 2, "workflow_runs": [{"id": 1, "status": "completed"}]},
                       {"total_count": 2, "workflow_runs": [{"id": 2, "workflow_id": 99, "status": status}]}]
        body = json.dumps(payload)
        if "-i" in cmd:
            body = f"HTTP/2.0 200 OK\r\nContent-Type: application/json\r\n\r\n{body}"
        return subprocess.CompletedProcess(cmd, 0, body, "")

    monkeypatch.setattr(deploy_repo, "_run_cmd", api)
    if accepted:
        assert deploy_repo._require_writer_fence(tmp_path, "gh", {}, repo, []) == "workflow_disabled"
    else:
        with pytest.raises(RuntimeError, match="disabled_manually|drained"):
            deploy_repo._require_writer_fence(tmp_path, "gh", {}, repo, [])


def test_p0_drained_branch_lock_is_sufficient_and_cannot_be_swapped(tmp_path, monkeypatch):
    answers = iter([
        {"lock_branch": {"enabled": True}},
        dict(id=469268108, path=deploy_repo._WORKFLOW_PATH, state="disabled_manually"),
        dict(id=469268109, path=deploy_repo._COORDINATOR_WORKFLOW_PATH, state="disabled_manually"),
        [{"total_count": 0, "workflow_runs": []}],
        {"lock_branch": {"enabled": False}},
    ])
    monkeypatch.setattr(deploy_repo, "_checked", lambda *a, **k: json.dumps(next(answers)))
    args = (tmp_path, "gh", {}, deploy_repo.PRODUCTION_GITHUB_FULL_NAME, [])
    assert deploy_repo._require_writer_fence(*args) == "branch_lock"
    with pytest.raises(RuntimeError, match="lost"):
        deploy_repo._require_writer_fence(*args, required="branch_lock")


@pytest.mark.parametrize("bad_field", ["id", "path", "truncated_runs"])
def test_p0_disabled_fence_rejects_wrong_writer_or_incomplete_pages(tmp_path, monkeypatch, bad_field):
    workflow = dict(id=469268108, path=deploy_repo._WORKFLOW_PATH, state="disabled_manually")
    if bad_field != "truncated_runs":
        workflow[bad_field] = 123 if bad_field == "id" else ".github/workflows/other.yml"
    coord_wf = dict(id=469268109, path=deploy_repo._COORDINATOR_WORKFLOW_PATH, state="disabled_manually")
    answers = iter([{"lock_branch": {"enabled": False}}, workflow, coord_wf,
                    [{"total_count": 1, "workflow_runs": []}]])
    monkeypatch.setattr(deploy_repo, "_checked", lambda *a, **k: json.dumps(next(answers)))
    with pytest.raises(RuntimeError, match="disabled_manually|Incomplete"):
        deploy_repo._require_writer_fence(tmp_path, "gh", {}, deploy_repo.PRODUCTION_GITHUB_FULL_NAME, [])


@pytest.mark.parametrize("drift", ["before_staging", "before_cutover", "after_push", "reactivated", None])
def test_p0_disabled_writer_cutover_pins_both_heads_and_rechecks_fence(tmp_path, monkeypatch, origin, drift):
    # Route the production code path exclusively to the fixture's file-only Git origin.
    remote, args = origin
    before = _git(remote, "rev-parse", "main")
    anchor = (args["trusted_anchor_seq"], args["trusted_anchor_sha256"])
    monkeypatch.setattr(deploy_repo, "SEQ20_LIVE_ANCHOR_SEQ", anchor[0])
    monkeypatch.setattr(deploy_repo, "SEQ20_LIVE_ANCHOR_ENTRY_SHA256", anchor[1])
    monkeypatch.setattr(deploy_repo, "PRODUCTION_FLOOR_ANCHORS", [anchor])
    monkeypatch.setattr(deploy_repo, "_smoke_test", lambda *a, **k: {})
    monkeypatch.setattr(deploy_repo, "_resolve_gh_executable", lambda: "offline-gh")
    run = deploy_repo._run_cmd
    events = []
    phases = iter(["before_staging", "before_cutover", "after_push"])

    def local(cmd, **kwargs):
        if cmd[0] == "git":
            if cmd[1] == "clone":
                assert cmd[-2] == f"https://github.com/{deploy_repo.PRODUCTION_GITHUB_FULL_NAME}.git"
                cmd = [*cmd[:-2], str(remote), "."]
            if cmd[1] == "ls-remote":
                phase = next(phases)
                events.append(phase)
                if phase == drift:
                    _git(remote, "commit", "--allow-empty", "-m", "ledger moved")
            if cmd[1] == "push":
                assert cmd[2] == "origin" and cmd[3].endswith(":refs/heads/main")
                events.append("push")
            return run(cmd, **kwargs)
        assert cmd[0] == "offline-gh" and "-X" not in cmd
        if cmd[-1].endswith("/protection"):
            payload = {"lock_branch": {"enabled": False}}
        elif cmd[-1].endswith("/actions/workflows/469268108"):
            events.append("workflow")
            state = "active" if drift == "reactivated" and "push" in events else "disabled_manually"
            payload = dict(id=469268108, path=deploy_repo._WORKFLOW_PATH, state=state)
        elif cmd[-1].endswith("/actions/workflows/path_clite_v2_coordinator.yml"):
            payload = dict(id=469268109, path=deploy_repo._COORDINATOR_WORKFLOW_PATH, state="disabled_manually")
        elif cmd[-1].endswith("/actions/runs?per_page=100"):
            events.append("drain")
            payload = [{"total_count": 0, "workflow_runs": []}]
        else:
            assert cmd[1:] == ["auth", "status"]
            payload = {}
        body = json.dumps(payload)
        if "-i" in cmd:
            body = f"HTTP/2.0 200 OK\r\nContent-Type: application/json\r\n\r\n{body}"
        return subprocess.CompletedProcess(cmd, 0, body, "")

    monkeypatch.setattr(deploy_repo, "_run_cmd", local)
    args.pop("remote_url")
    args.update(allow_production_upgrade=True, trigger_dispatch=True)
    if drift:
        with pytest.raises(RuntimeError, match="disabled_manually" if drift == "reactivated" else f"changed.*{drift}"):
            deploy_repo.upgrade_production_repo(tmp_path / "stage", **args)
        assert ("push" in events) == (drift in {"after_push", "reactivated"})
        if "push" not in events:
            assert _git(remote, "rev-parse", "main") == before
        return
    report = deploy_repo.upgrade_production_repo(tmp_path / "stage", **args)
    assert events == ["workflow", "drain", "before_staging", "workflow", "drain", "before_cutover",
                      "push", "workflow", "drain", "after_push"]
    assert report["ledger_commit_before"] == report["ledger_commit_after"] == _git(remote, "rev-parse", "HEAD")
    assert report["writer_fence_verified"] and report["writer_fence"] == "workflow_disabled"
    assert report["workflow_state"] == "disabled_manually" and not report["workflow_dispatch_triggered"]
    assert cli._deployment_succeeded(report, push_requested=True, dispatch_requested=True)


def test_v221_initial_cutover_404_to_active_staged_coordinator_disable(tmp_path, monkeypatch, origin):
    """End-to-end initial v2.2->v2.2.1 cutover (A-R3 P0-02):
    1) Coordinator absent pre-push (structured HTTP/2.0 404).
    2) Push #1 publishes ONLY an inert, non-scheduled, contents:read coordinator bootstrap.
    3) Bootstrap coordinator is polled, disabled via PUT .../disable, and positively verified
       disabled_manually under _require_writer_fence(allow_missing_coordinator=False).
    4) ONLY AFTER verified dual disablement does Push #2 publish the real scheduled coordinator.
    5) Post-push fence positively confirms BOTH workflows disabled_manually.
    """
    remote, args = origin
    anchor = (args["trusted_anchor_seq"], args["trusted_anchor_sha256"])
    monkeypatch.setattr(deploy_repo, "SEQ20_LIVE_ANCHOR_SEQ", anchor[0])
    monkeypatch.setattr(deploy_repo, "SEQ20_LIVE_ANCHOR_ENTRY_SHA256", anchor[1])
    monkeypatch.setattr(deploy_repo, "PRODUCTION_FLOOR_ANCHORS", [anchor])
    monkeypatch.setattr(deploy_repo, "_smoke_test", lambda *a, **k: {})
    monkeypatch.setattr(deploy_repo, "_resolve_gh_executable", lambda: "offline-gh")
    monkeypatch.setattr(deploy_repo.time, "sleep", lambda _s: None)
    run = deploy_repo._run_cmd
    coord_state = {"status": "missing"}
    events: list[str] = []
    pushed_coord_yamls: list[str] = []

    def _http(code: int, reason: str, body: str) -> str:
        return f"HTTP/2.0 {code} {reason}\r\nContent-Type: application/json\r\n\r\n{body}"

    def local(cmd, **kwargs):
        if cmd[0] == "git":
            if cmd[1] == "clone":
                cmd = [*cmd[:-2], str(remote), "."]
            if cmd[1] == "push":
                assert cmd[2] == "origin" and cmd[3].endswith(":refs/heads/main")
                res = run(cmd, **kwargs)
                pushed_sha = cmd[3].split(":", 1)[0]
                wf_blob = _git(remote, "show", f"{pushed_sha}:{deploy_repo._COORDINATOR_WORKFLOW_PATH}")
                pushed_coord_yamls.append(wf_blob)
                if len(pushed_coord_yamls) == 1:
                    # Push #1 MUST be the inert bootstrap (ZERO schedule, contents: read ONLY!)
                    assert "schedule:" not in wf_blob
                    assert "actions: write" not in wf_blob
                    assert "contents: read" in wf_blob
                    coord_state["status"] = "active"
                    events.append("push_inert_bootstrap")
                else:
                    # Push #2 publishes the real scheduled coordinator under verified dual disablement
                    assert "schedule:" in wf_blob
                    events.append("push_final_main")
                return res
            return run(cmd, **kwargs)
        assert cmd[0] == "offline-gh"
        if cmd[-1].endswith("/protection"):
            return subprocess.CompletedProcess(cmd, 1, "", "gh: Resource not accessible (HTTP 403)")
        if cmd[-1].endswith("/actions/workflows/469268108"):
            payload = dict(id=469268108, path=deploy_repo._WORKFLOW_PATH, state="disabled_manually")
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")
        if cmd[-1].endswith("/actions/workflows/path_clite_v2_coordinator.yml"):
            assert "-i" in cmd
            if coord_state["status"] == "missing":
                events.append("coord_404")
                return subprocess.CompletedProcess(
                    cmd, 1, _http(404, "Not Found", '{"message":"Not Found"}'), "gh: Not Found (HTTP 404)"
                )
            events.append(f"coord_{coord_state['status']}")
            payload = dict(id=469268109, path=deploy_repo._COORDINATOR_WORKFLOW_PATH, state=coord_state["status"])
            return subprocess.CompletedProcess(cmd, 0, _http(200, "OK", json.dumps(payload)), "")
        if cmd[-1].endswith("/actions/workflows/469268109/disable"):
            assert "-X" in cmd and "PUT" in cmd
            coord_state["status"] = "disabled_manually"
            events.append("coord_put_disable")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[-1].endswith("/actions/runs?per_page=100"):
            return subprocess.CompletedProcess(cmd, 0, json.dumps([{"total_count": 0, "workflow_runs": []}]), "")
        assert cmd[1:] == ["auth", "status"]
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(deploy_repo, "_run_cmd", local)
    args.pop("remote_url")
    args.update(allow_production_upgrade=True, trigger_dispatch=True)
    report = deploy_repo.upgrade_production_repo(tmp_path / "stage_404", **args)
    assert events == [
        "coord_404",
        "coord_404",
        "push_inert_bootstrap",
        "coord_active",
        "coord_put_disable",
        "coord_disabled_manually",
        "push_final_main",
        "coord_disabled_manually",
    ]
    assert len(pushed_coord_yamls) == 2
    assert report["coordinator_inert_bootstrap_used"] is True
    assert report["coordinator_bootstrap_commit"] is not None
    assert report["writer_fence_verified"] and report["writer_fence"] == "workflow_disabled"
    assert report["ledger_commit_before"] == report["ledger_commit_after"]
    assert any(c.get("step") == "push_inert_coordinator_bootstrap" and c.get("rc") == 0 for c in report["command_log"])
    assert any(c.get("step") == "disable_newly_indexed_coordinator" and c.get("rc") == 0 for c in report["command_log"])
    indexed = {w["path"]: w for w in report["workflows_indexed"]}
    assert indexed[deploy_repo._WORKFLOW_PATH]["state"] == "disabled_manually"
    assert indexed[deploy_repo._COORDINATOR_WORKFLOW_PATH]["state"] == "disabled_manually"
    assert indexed[deploy_repo._COORDINATOR_WORKFLOW_PATH]["id"] == 469268109
    assert cli._deployment_succeeded(report, push_requested=True, dispatch_requested=True)


@pytest.mark.parametrize("cron,actual,expected", [
    ("0 22 * * *", "01:06:31", "2026-12-26T22:00Z"),
    ("45 5 * * *", "12:10:09", "2026-12-27T05:45Z"),
    ("0 10 * * *", "16:44:26", "2026-12-27T10:00Z"),
    ("45 17 * * *", "21:36:50", "2026-12-27T17:45Z"),
])
def test_p1_01_dec27_late_seals(cron, actual, expected):
    now = pd.Timestamp(f"2026-12-27T{actual}Z")
    slot = cutoff.resolve_schedule_slot(cron, now, now_utc=now)
    assert slot["status"] == "late_schedule_slot"
    assert pd.Timestamp(slot["cutoff_utc"]) == pd.Timestamp(expected) < now
    assert cutoff.compute_cutoff_utc(slot["cycle_utc"], slot["window_type"]) == pd.Timestamp(expected)
    assert slot["action"] == "seal-" + slot["window_type"]


def test_p1_01_all_crons_are_bound_and_queues_distinct():
    workflow = (ROOT / deploy_repo._WORKFLOW_PATH).read_text()
    coord_wf = (ROOT / deploy_repo._COORDINATOR_WORKFLOW_PATH).read_text()
    assert re.findall(r"^\s*- cron: '([^']+)'", workflow, re.M) == []
    coord_crons = re.findall(r"^\s*- cron: '([^']+)'", coord_wf, re.M)
    assert len(coord_crons) == len(set(coord_crons)) == 3
    assert "github.run_id" in workflow.split("concurrency:", 1)[1].split("env:", 1)[0]
    assert "cancel-in-progress: false" in coord_wf
    assert len(cutoff.SCHEDULE_SLOTS) == 17
    for cron in cutoff.SCHEDULE_SLOTS:
        minute, hour = map(int, cron.split()[:2])
        created = INIT + pd.Timedelta(hours=hour, minutes=minute)
        slot = cutoff.resolve_schedule_slot(cron, created, now_utc=created + pd.Timedelta(days=2))
        assert pd.Timestamp(slot["scheduled_utc"]) == created
        if slot["action"].startswith("harvest-"):
            assert slot["status"] == "missed_schedule_slot"
            expected = created.ceil("12h") if slot["action"] == "harvest-mosmix" else created.floor("12h")
            assert pd.Timestamp(slot["cycle_utc"]) == expected
            assert slot["window_type"] == ("full" if hour % 12 in (6, 7, 8) else "fast")
    with pytest.raises(ValueError, match="Unknown schedule"):
        cutoff.resolve_schedule_slot("45 5,17 * * *", INIT)


def test_p1_01_expired_harvest_cli_fails_with_status(tmp_path, monkeypatch, capsys):
    now = CUT - pd.Timedelta(seconds=120)
    monkeypatch.setattr(cutoff, "utc_now", lambda: now)
    monkeypatch.setattr(collectors_v2, "utc_now", lambda: now)
    assert cli.main(["resolve-schedule", "--cron", "10 4 * * *", "--created-at", now.isoformat()]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "missed_schedule_slot"
    assert cli.main(["--artifacts-dir", str(tmp_path), "collect-forecasts", "--models", "wave1",
                     "--cycle-utc", INIT.isoformat(), "--poll-until-utc", "fast"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "missed_schedule_slot" and report["poll_attempts"] == 0


@pytest.mark.parametrize("admitted", [False, True])
def test_p1_02_mixed_lead_timeout_survives_summary_and_l7(tmp_path, admitted):
    rows = [_row(CUT + NS), dict(_row(CUT, 24), missing_reason="timeout")]
    if admitted:
        rows.append(_row(CUT, 48))
    gate = cutoff.apply_cutoff_gate(pd.DataFrame(rows), INIT, "fast", STRICT)
    assert gate.models_missing_other == [AIFS]
    assert gate.per_model_audit[AIFS]["n_rows_other_missing"] == 1
    if admitted:
        assert gate.models_partially_excluded_cutoff == {AIFS: [12]}
    else:
        assert gate.models_excluded_cutoff == [AIFS] and gate.admitted_df.empty
        reg = ShadowModelRegistry.load(BUNDLE / "registry/model_registry.json")
        with pytest.raises(schemas.LedgerIntegrityError, match="L7 violation"):
            _empty_entry(tmp_path, INIT, missing=gate.models_missing_other,
                         registered_model_bundles_sha256=reg.ledger_bundle_map())


@pytest.mark.parametrize("tag", TP08_ADAPTER_IDS)
def test_p1_03_known_but_wrong_adapter_rejected(tag):
    data = json.loads((BUNDLE / "registry/model_registry.json").read_text())
    row = next(item for item in data["models"] if item["model_tag"] == tag)
    row["adapter_id"] = "tp08_wind10m" if tag != "tp08_wind10m" else "tp08_t2m_dual_head"
    with pytest.raises(schemas.ModelIntegrityError, match="adapter_id"):
        ShadowModelRegistry.from_payload(data)


def test_p1_03_engine_rejects_silent_five_suite_loader(tmp_path, monkeypatch):
    store = FrozenArtifactStore.from_bundle_dir(BUNDLE)
    reg = ShadowModelRegistry.load(BUNDLE / "registry/model_registry.json", artifact_store=store)
    suite = tp08_adapters.load_tp08_adapters(reg, store, num_threads=1)
    assert set(suite.verify_all()) == set(TP08_ADAPTER_IDS)
    five = replace(suite, t2m_adapters=tuple(a for a in suite.t2m_adapters if a.model_tag != "tp08_t2m_ext_12_168"))
    monkeypatch.setattr(tp08_adapters, "load_tp08_adapters", lambda *a, **k: five)
    with pytest.raises(schemas.ModelIntegrityError, match="instantiated"):
        ShadowEngineV2(paths=schemas.resolve_paths(bundle_dir=BUNDLE, artifacts_dir=tmp_path),
                       registry=reg, artifact_store=store, num_threads=1)


@pytest.mark.parametrize("failed", ["TMAX", "TMIN"])
def test_p1_04_one_range_timeout_keeps_retryable_step(monkeypatch, failed):
    stations = pd.DataFrame([dict(station_id="WMO_55591", latitude=30., longitude=91., station_elev_m=3620.)])
    index = [dict(var=v, level="2 m above ground", fcst=f"18-24 hour {v[1:].lower()} fcst",
                  start_byte=i, end_byte=i) for i, v in enumerate(("TMAX", "TMIN"))]

    def request(*args, headers=None, **kw):
        bad = headers and index[int(headers["Range"][-1])]["var"] == failed
        return SimpleNamespace(error_reason="timeout" if bad else "ok", content=b"" if bad else b"frame",
                               wall_clock_seen_utc=CUT, headers={"Last-Modified": "Sun, 27 Dec 2026 05:44:50 GMT"})

    monkeypatch.setattr(extrema, "request_with_retry", request)
    monkeypatch.setattr(extrema, "parse_noaa_idx_ranges", lambda _: index)
    monkeypatch.setattr(extrema, "split_grib2_messages", lambda b: [b])
    monkeypatch.setattr(extrema, "validate_single_grib2_message", lambda b: b)
    monkeypatch.setattr(extrema, "decode_regular_ll_grib2_message", lambda *a: (np.array([284.]), {}))
    data = extrema.fetch_gfs_extrema_blocks(stations, INIT, [24], session=object(), max_workers=1)
    assert data.attrs["step_errors"] == {24: "timeout"}
    assert data.loc[0, ["fc_tmax_c", "fc_tmin_c"]].notna().sum() == 1
    assert pd.isna(data.loc[0, "fc_" + failed.lower() + "_c"])


@pytest.mark.parametrize("missing", ["fc_tmax_c", "fc_tmin_c"])
@pytest.mark.parametrize("arrival", [CUT, CUT + NS])
def test_p1_04_backfill_uses_complete_pair_clock(tmp_path, missing, arrival):
    path = tmp_path / "forecasts.parquet"
    pair = dict(fc_tmax_c=15., fc_tmin_c=1., fc_extrema_window_hours=6)
    old = _row(CUT - pd.Timedelta(seconds=60), 24, "noaa_gfs", **pair)
    old[missing] = np.nan
    schemas.upsert_live_forecasts_v2(pd.DataFrame([old]), path)
    new = _row(arrival, 24, "noaa_gfs", **pair)
    new["forecast_t2m_c"] = 20.
    schemas.upsert_live_forecasts_v2(pd.DataFrame([new]), path)
    merged = pd.read_parquet(path)
    assert merged.loc[0, ["fc_tmax_c", "fc_tmin_c", "forecast_t2m_c"]].tolist() == [15., 1., 4.]
    assert merged.extrema_first_seen_utc.item() == arrival
    gated = cutoff.apply_cutoff_gate(merged, INIT, "fast", STRICT)
    assert pd.isna(gated.admitted_df[missing].item()) == (arrival > CUT)


@pytest.mark.parametrize("kwargs", [
    {}, {"owner": "18089919562", "repo_name": "tp-weather-07-blind-test"},
    {"owner": "18089919562", "repo_name": "TP-WEATHER-07-BLIND-TEST",
     "allow_create_repo": True, "forbid_existing_repo": False},
    {"owner": "18089919562", "repo_name": "tp-weather-07-blind-test.git"},
])
def test_p1_05_python_bootstrap_no_production_commands(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(deploy_repo, "_run_cmd", lambda *a, **k: pytest.fail("unexpected remote operation"))
    with pytest.raises(RuntimeError):
        deploy_repo.deploy_repo_to_github(tmp_path, {"mode": "offline-test"}, **kwargs)
    with pytest.raises(RuntimeError, match="opt-in"):
        deploy_repo.upgrade_production_repo(tmp_path, push_main=True)


def test_p1_04_poller_repairs_partial_dated_group_on_second_attempt(tmp_path, monkeypatch):
    cfg = schemas.resolve_paths(bundle_dir=BUNDLE, artifacts_dir=tmp_path)
    now = CUT - pd.Timedelta(minutes=10)
    calls = []

    def advance(seconds):
        nonlocal now
        now += pd.Timedelta(seconds=seconds)

    def fetch(stations, init, steps, **kwargs):
        calls.append(list(steps))
        rows = pd.DataFrame([_row(now, h, "noaa_gfs", fc_tmax_c=15., fc_tmin_c=1.,
                                  fc_extrema_window_hours=6) for h in steps])
        if len(calls) == 1:
            rows.loc[rows.forecast_lead_hours.eq(24), "fc_tmin_c"] = np.nan
            rows.attrs["step_errors"] = {24: "timeout"}
        return rows

    monkeypatch.setattr(collectors_v2, "fetch_gfs_extrema_blocks", fetch)
    monkeypatch.setattr(collectors_v2, "utc_now", lambda: now)
    monkeypatch.setattr(collectors_v2.time, "sleep", advance)
    data, report = collectors_v2.collect_cycle_forecasts_v2(
        INIT, paths=cfg, stations_df=pd.DataFrame({"station_id": ["WMO_55591"]}),
        leads=[], extrema_leads=[24], models=["noaa_gfs"], poll_until_utc=CUT, poll_interval_s=60,
    )
    assert calls == [[6, 12, 18, 24], [24]]
    assert report["extrema_step_errors"] == [{"attempt": 1, "model": "noaa_gfs", "step": 24, "reason": "timeout"}]
    assert report["poll_attempts"] == 2 and report["stopped_reason"] == "all_complete"
    assert data.fc_tmin_c.eq(1.).all()
    assert data.loc[data.forecast_lead_hours.eq(24), "extrema_first_seen_utc"].item() == now


@pytest.mark.parametrize("stat,fault", [
    ("geavg", "tmin"), ("ge50pt", "tmin"), ("ge50pt", "timeout"),
    ("geavg", "tmax"), ("ge50pt", "tmax"),
    *[(stat, fault) for stat in ("geavg", "ge50pt")
      for fault in ("no_point_min", "no_fields", "persistent_no_point", "three_hours", "no_window")],
])
def test_p1_04_wave3a_repairs_each_naefs_product(tmp_path, monkeypatch, stat, fault):
    # WMO_55591, 2026-12-25 00Z archive, rounded to six decimals. Only HTTP
    # and GRIB decoding are simulated on the NAEFS path.
    values = {
        "geavg": [(4.365778, 6.316222, -8.493556), (-1.168, 7.050444, -0.813778),
                  (-3.735556, 0.274222, -5.326222), (-5.885333, -3.215556, -6.817556)],
        "ge50pt": [(4.694667, 5.766444, -7.802222), (-1.073556, 7.002667, -0.886222),
                   (-3.376, -0.148444, -4.563778), (-5.857111, -3.300222, -6.437333)],
    }
    full_cut = cutoff.compute_cutoff_utc(INIT, "full")
    start = full_cut - pd.Timedelta(minutes=10)
    now = start
    calls = []

    def advance(seconds):
        nonlocal now
        now += pd.Timedelta(seconds=seconds)

    def request(session, method, url, **kwargs):
        product = re.search(r"naefs_(\w+)\.", url)[1]
        step = int(url[-3:])
        calls.append((now, product, step))
        bad = (now, product, step) == (start, stat, 30) and fault == "timeout"
        return SimpleNamespace(url=url, error_reason="timeout" if bad else "ok", wall_clock_seen_utc=now,
                               headers={"Last-Modified": now.strftime("%a, %d %b %Y %H:%M:%S GMT")},
                               content=b"GRIB" + bytes(12) + bytes([step]))

    def decode(body, *, stat, **kwargs):
        if stat == "gespr":
            return {"2t": np.array([1.])}
        step = body[-1]
        triple = values[stat][(step - 30) // 6]
        result = {k: np.array([v]) for k, v in zip(("2t", "tmax", "tmin"), triple)}
        if (stat, step) == (failed_product, 30) and (now == start or fault == "persistent_no_point"):
            if fault in ("no_point_min", "no_fields", "persistent_no_point"):
                result.pop("2t")
                result.pop("tmin")
                if fault == "no_fields":
                    result.pop("tmax")
            elif fault in ("three_hours", "no_window"):
                result.update(fc_extrema_window_hours=3 if fault == "three_hours" else pd.NA,
                              tmax=np.array([45.]), tmin=np.array([-50.]))
            else:
                del result[fault]
        elif now != start and fault not in ("timeout", "no_point_min", "no_fields"):
            result["2t"] += 50  # A retry cannot replace the original point measurement.
        return result

    failed_product = stat
    monkeypatch.setattr(official, "request_with_retry", request)
    monkeypatch.setattr(official, "decode_naefs_grib2_bytes", decode)
    monkeypatch.setattr(official, "utc_now", lambda: now)
    monkeypatch.setattr(collectors_v2, "utc_now", lambda: now)
    monkeypatch.setattr(collectors_v2.time, "sleep", advance)
    monkeypatch.setattr(collectors_v2, "fetch_ecmwf_aifs_ens", lambda s, i, steps, **kw: pd.DataFrame(
        [_row(now, h, f"ecmwf_aifs_ens_{kind}", n_members=51 if kind == "mean" else 1,
              fc_u10_ms=3., fc_v10_ms=4., fc_wind_ms=5., wind_first_seen_utc=now,
              wind_upstream_lm_utc=now) for h in steps for kind in ("mean", "cf")]))
    data, report = collectors_v2.collect_cycle_forecasts_v2(
        INIT, paths=schemas.resolve_paths(bundle_dir=BUNDLE, artifacts_dir=tmp_path),
        stations_df=pd.DataFrame([dict(station_id="WMO_55591", latitude=29.67, longitude=91.13)]),
        models="wave3a", leads=[30, 48] if fault == "no_fields" else [48], extrema_leads=[48], max_workers=1, poll_until_utc=full_cut, poll_interval_s=60,
    )
    model = "naefs_bc_" + stat
    if fault == "persistent_no_point":
        assert report["stopped_reason"] == "max_transient_retries_exhausted"
        assert report["poll_attempts"] == 4
        assert report["extrema_step_errors"] == [
            dict(attempt=i, model=model, step=30, reason="decode_error") for i in range(1, 5)
        ]
        return
    reason = {"timeout": "timeout", "no_point_min": "decode_error", "no_fields": "decode_error",
              "three_hours": "invalid_extrema_window", "no_window": "invalid_extrema_window"}
    assert report["extrema_step_errors"] == [dict(attempt=1, model=model, step=30,
                                                   reason=reason.get(fault, "partial_extrema"))]
    assert report["poll_attempts"] == 2 and report["stopped_reason"] == "all_complete"
    assert [(p, h) for t, p, h in calls if t != start and p != "gespr"] == [(stat, 30)]
    repaired = data.loc[data.model_name.eq(model) & data.forecast_lead_hours.eq(30)].iloc[0]
    assert repaired.extrema_first_seen_utc == now == start + pd.Timedelta(minutes=1)
    assert repaired.t2m_first_seen_utc == (now if fault in ("timeout", "no_point_min", "no_fields") else start)
    assert repaired.fc_extrema_window_hours == 6
    assert repaired.forecast_t2m_c == values[stat][0][0]
    admitted = cutoff.apply_cutoff_gate(data, INIT, "full", STRICT).admitted_df
    daily = extrema.aggregate_24h_forecast_extrema(admitted, target_leads=[48]).set_index("model_name")
    for product, triples in values.items():
        row = daily.loc["naefs_bc_" + product]
        assert row.extrema_method == "native_6h_agg_24h"
        assert row.fc_tmax_24h_c == max(v[1] for v in triples)
        assert row.fc_tmin_24h_c == min(v[2] for v in triples)
        assert row.max_input_effective_avail_utc == (now if product == stat else start)


@pytest.mark.parametrize("fault", ["absent", "timeout", "partial", "persistent_timeout"])
def test_p1_04_naefs_point_lead_median_cannot_hide_behind_mean(tmp_path, monkeypatch, fault):
    now = CUT - pd.Timedelta(minutes=10)
    calls = []

    def advance(seconds):
        nonlocal now
        now += pd.Timedelta(seconds=seconds)

    def fetch(stations, init, steps, *, stats, **kwargs):
        calls.append(stats)
        rows = []
        if "geavg" in stats:
            rows.append(_row(now, 120, "naefs_bc_geavg"))
        if "ge50pt" in stats and not (fault == "absent" and len(calls) == 1):
            median = _row(now, 120, "naefs_bc_gemed", fc_tmax_c=7., fc_tmin_c=-8., fc_extrema_window_hours=6)
            if fault == "persistent_timeout" or (fault == "timeout" and len(calls) == 1):
                median = dict(_row(now, 120, "naefs_bc_gemed"), missing_reason="timeout", forecast_t2m_c=np.nan)
            elif fault == "partial" and len(calls) == 1:
                median["fc_tmax_c"] = np.nan
            rows.append(median)
        return pd.DataFrame(rows)

    monkeypatch.setattr(collectors_v2, "fetch_naefs_bc", fetch)
    monkeypatch.setattr(collectors_v2, "utc_now", lambda: now)
    monkeypatch.setattr(collectors_v2.time, "sleep", advance)
    data, report = collectors_v2.collect_cycle_forecasts_v2(
        INIT, paths=schemas.resolve_paths(bundle_dir=BUNDLE, artifacts_dir=tmp_path),
        stations_df=pd.DataFrame({"station_id": ["WMO_55591"]}), models=["naefs_bc"],
        leads=[120], extrema_leads=[], poll_until_utc=CUT, poll_interval_s=60,
    )
    assert calls[0] == ("geavg", "ge50pt") and all(c == ("ge50pt",) for c in calls[1:])
    if fault == "persistent_timeout":
        assert report["poll_attempts"] == 4 and report["stopped_reason"] == "max_transient_retries_exhausted"
    else:
        assert report["poll_attempts"] == 2 and report["stopped_reason"] == "all_complete"
        assert data.loc[data.model_name.eq("naefs_bc_ge50pt"), "fc_tmax_c"].item() == 7.


def test_p1_02_engine_rejects_mixed_empty_before_writing_snapshot(tmp_path):
    cfg = schemas.resolve_paths(bundle_dir=BUNDLE, artifacts_dir=tmp_path)
    engine = ShadowEngineV2(paths=cfg, enable_tp08=False, enable_legacy_comparators=False, num_threads=1)
    rows = pd.DataFrame([_row(CUT + NS), dict(_row(CUT, 24), missing_reason="timeout")])
    with pytest.raises(RuntimeError, match="L7"):
        engine.seal_cutoff(rows, None, cycle_utc=INIT, cutoff_channel="fast", cutoff_mode=STRICT,
                           issued_utc=CUT + pd.Timedelta(seconds=1), require_live_input_for_prospective=True)
    assert not cfg.ledger_path.exists() and not list(cfg.snapshots_dir.glob("*.parquet"))


def _deploy_checkpoint(repo, commit, n=1):
    cp = ledger.load_trusted_checkpoint(BUNDLE / "registry/trusted_ledger_checkpoint.json")
    cp.pop("floor_anchors")
    entry = json.loads((repo / "ledger_chain.jsonl").read_text().splitlines()[n - 1])
    cp.update(ledger_commit=commit, n_entries=n, v2_start_seq=n, head_sha256=entry["entry_sha256"],
              issued_utc=entry["issued_utc"], floor_anchors=[dict(seq=0, entry_sha256=entry["entry_sha256"])])
    _git(repo, "checkout", "main")
    path = repo / deploy_repo._CHECKPOINT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cp))
    path.with_name("model_registry.json").write_bytes((BUNDLE / "registry/model_registry.json").read_bytes())
    _git(repo, "add", "bundle")
    _git(repo, "commit", "-m", "Trust ledger revision")
    _git(repo, "checkout", "blind-test-ledger")
    return cp


@pytest.mark.parametrize("mixed", [False, True], ids=["initial_21_v1", "missing_history_22_mixed"])
def test_r5_p0_checkpoint_boundary(tmp_path, monkeypatch, origin, mixed):
    d, args = origin
    for h in range(1, 21):
        _empty_entry(d, INIT + pd.Timedelta(hours=h * 12))
    if mixed:
        models = json.loads((BUNDLE / "registry/model_registry.json").read_text())["models"]
        _empty_entry(d, INIT + pd.Timedelta(hours=252), v2_start_seq=21,
                     registered_model_bundles_sha256={m["model_tag"]: m["bundle_sha256"]
                                                      for m in models if m["enabled"]})
    _git(d, "add", "ledger_chain.jsonl", "snapshots")
    _git(d, "commit", "-m", "Verified cutover candidate")
    ver = ledger.verify_ledger_chain(d / "ledger_chain.jsonl", raise_on_error=True)
    assert (ver.n_entries, ver.first_v2_seq) == ((22, 21) if mixed else (21, None))
    before = _git(d, "rev-parse", "main")
    monkeypatch.setattr(deploy_repo, "_smoke_test", lambda *a, **k: {})
    if mixed:
        with pytest.raises(ValueError, match="Missing deployed checkpoint"):
            ledger.verify_checkpoint_history([], ver.entries, v2_start_seq=21)
        with pytest.raises(RuntimeError, match="Missing deployed checkpoint"):
            deploy_repo.upgrade_production_repo(tmp_path / "stage", **args)
        assert _git(d, "rev-parse", "main") == before
    else:
        ledger.verify_checkpoint_history([], ver.entries, v2_start_seq=21)
        report = deploy_repo.upgrade_production_repo(tmp_path / "stage", **args)
        assert report["trusted_ledger_checkpoint"]["v2_start_seq"] == 21
        assert report["deployed_checkpoints_verified"] == 0


@pytest.mark.parametrize("scenario", ["rollback", "rewritten", "missing", "prior_rollback", "equal", "forward"])
def test_r5_p0_ledger_git_history(tmp_path, monkeypatch, origin, scenario):
    d, args = origin
    args["push_main"] = False  # offline ancestry checks must run too
    for value in (1., 2.):
        pd.DataFrame({"forecast_t2m_c": [value]}).to_parquet(d / "live_forecasts_v2.parquet")
        _git(d, "add", "live_forecasts_v2.parquet")
        _git(d, "commit", "-m", "Forecast refresh")
    older, trusted = (_git(d, "rev-parse", ref) for ref in ("HEAD^", "HEAD"))
    assert _git(d, "diff", "--name-only", older, trusted) == "live_forecasts_v2.parquet"
    _deploy_checkpoint(d, "b" * 40 if scenario == "missing" else trusted)
    if scenario == "prior_rollback":
        _deploy_checkpoint(d, older)
    if scenario in ("rollback", "rewritten"):
        _git(d, "checkout", "-B", "blind-test-ledger", older)
    if scenario in ("forward", "rewritten"):
        _git(d, "commit", "--allow-empty", "-m", "New ledger revision")
    monkeypatch.setattr(deploy_repo, "_smoke_test", lambda *a, **k: {})
    if scenario in ("forward", "equal"):
        result = deploy_repo.upgrade_production_repo(tmp_path / "stage", **args)
        assert result["deployed_checkpoints_verified"] == 1
        assert result["ledger_commit_before"] == _git(d, "rev-parse", "HEAD")
    else:
        with pytest.raises((RuntimeError, schemas.LedgerIntegrityError), match="checkpoint ledger"):
            deploy_repo.upgrade_production_repo(tmp_path / "stage", **args)


def test_r5_p0_exact_export_rollback_in_incomplete_mirror(origin):
    # The offline export carries the actual tip object and names its parent.
    # An absent parent object must not turn a failed merge-base into approval.
    repo, _ = origin
    cp = ledger.load_trusted_checkpoint(BUNDLE / "registry/trusted_ledger_checkpoint.json")
    older = "59a718bcce26729f53c0b0131225b8c86ced2d56"
    cp["ledger_commit"] = older
    bot = "github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com> 1798421001 +0000"
    header = (f"tree cbdba746b2a27045fdb3bfaba4c740187f3dd1c8\nparent {older}\n"
              f"author {bot}\ncommitter {bot}\n\n"
              "path_clite_v2(harvest-wave4): seal/update ledger at 2026-12-28T01:23:21Z\n")
    tip = subprocess.check_output(["git", "hash-object", "-t", "commit", "-w", "--stdin"],
                                  cwd=repo, input=header, text=True).strip()
    assert tip == "52187804ed888f09b6b6f546b02fa2cc62189d17"
    with pytest.raises(RuntimeError, match="ancestry"):
        deploy_repo._verify_ledger_ancestry(repo, [dict(cp, ledger_commit=tip)], cp)


@pytest.mark.parametrize("field,value", [("n_entries", 2), ("head_sha256", "9" * 64)])
@pytest.mark.parametrize("prior", [True, False])
def test_r5_p0_same_commit_inconsistent_metadata(origin, field, value, prior):
    d, _ = origin
    cp = _deploy_checkpoint(d, _git(d, "rev-parse", "HEAD"))
    changed = {**cp, field: value}
    with pytest.raises(RuntimeError, match="identical checkpoint"):
        deploy_repo._verify_ledger_ancestry(d, [cp, changed] if prior else [cp], changed)


def test_r5_p0_shallow_after_fetch_rejected(tmp_path, origin, monkeypatch):
    _, args = origin
    checked = deploy_repo._checked
    shallow = iter(["false", "true"])

    def probe(cmd, **kwargs):
        return next(shallow) if cmd[-1] == "--is-shallow-repository" else checked(cmd, **kwargs)

    monkeypatch.setattr(deploy_repo, "_checked", probe)
    with pytest.raises(RuntimeError, match="Full ledger history"):
        deploy_repo.upgrade_production_repo(tmp_path / "stage", **args)


def _page(total, *ids):
    return {"total_count": total, "workflow_runs": [{"id": rid, "status": "completed"} for rid in ids]}


@pytest.mark.parametrize("locked", [True, False], ids=["branch_lock", "workflow_disabled"])
@pytest.mark.parametrize("pages", [
    [], {}, [None], [{"workflow_runs": []}], [{"total_count": 0}],
    [{"total_count": 0, "workflow_runs": {}}], [_page(False)], [_page(True, 1)],
    [_page(0.)], [_page("0")], [_page(None)], [_page(-1)],
    [_page(1, 1), _page(2, 2)], [_page(2, 3), _page(2, 3)], [_page(2, 4, 4)],
    [_page(2, 1)], [_page(1, 1, 2)], [_page(1, True)], [_page(1, 0)], [_page(1, -1)],
    [_page(1, "1")], [_page(1, 1.)], [{"total_count": 1, "workflow_runs": [None]}],
    [{"total_count": 1, "workflow_runs": [{"status": "completed"}]}],
    [{"total_count": 1, "workflow_runs": [{"id": 8}]}],
], ids=["empty", "object", "not_page", "no_total", "no_runs", "runs_not_list", "false", "true", "float",
        "string", "null", "negative", "inconsistent", "duplicate_across", "duplicate_within", "short", "extra",
        "bool_id", "zero_id", "negative_id", "str_id", "float_id", "not_run", "missing_id", "missing_status"])
def test_r5_p1_06_incomplete_inventory(tmp_path, monkeypatch, locked, pages):
    replies = [
        {"lock_branch": {"enabled": locked}},
        dict(id=469268108, path=deploy_repo._WORKFLOW_PATH, state="disabled_manually"),
        dict(id=469268109, path=deploy_repo._COORDINATOR_WORKFLOW_PATH, state="disabled_manually"),
        pages,
    ]
    monkeypatch.setattr(deploy_repo, "_checked", lambda *a, **kw: json.dumps(replies.pop(0)))
    with pytest.raises(RuntimeError, match="Actions"):
        deploy_repo._require_writer_fence(tmp_path, "gh", {}, deploy_repo.PRODUCTION_GITHUB_FULL_NAME, [])
    assert not replies


MEDIAN = "naefs_bc_ge50pt"
ALIAS = "naefs_bc_gemed"
MEAN = "naefs_bc_geavg"


@pytest.fixture
def poll_case(tmp_path, monkeypatch):
    cfg = schemas.resolve_paths(bundle_dir=BUNDLE, artifacts_dir=tmp_path)
    clock = SimpleNamespace(now=CUT - pd.Timedelta(minutes=15))
    stations = pd.DataFrame([dict(station_id="WMO_55591", latitude=29.67, longitude=91.13)])

    def advance(seconds):
        clock.now += pd.Timedelta(seconds=seconds)

    monkeypatch.setattr(collectors_v2, "utc_now", lambda: clock.now)
    monkeypatch.setattr(official, "utc_now", lambda: clock.now)
    monkeypatch.setattr(collectors_v2.time, "sleep", advance)

    def poll(models, **kwargs):
        options = dict(paths=cfg, stations_df=stations, leads=[48], extrema_leads=[],
                       max_workers=1, poll_until_utc=CUT, poll_interval_s=60)
        return collectors_v2.collect_cycle_forecasts_v2(INIT, models=models, **{**options, **kwargs})

    return cfg, clock, poll


def _median_rows(model=MEDIAN, value=4.):
    return [dict(_row(CUT, step, model, fc_tmax_c=value + 3, fc_tmin_c=value - 12,
                      fc_extrema_window_hours=6, fc_wind_ms=value + 1), forecast_t2m_c=value)
            for step in (30, 36, 42, 48)]


@pytest.mark.parametrize("both", [True, False])
def test_r5_p1_04_m4_and_parquet_migration_without_refetch(poll_case, monkeypatch, both):
    cfg, clock, poll = poll_case
    rows = _median_rows(ALIAS, 90. if both else 4.) + (_median_rows() if both else [])
    frame = pd.DataFrame(rows + _median_rows(MEAN))
    frame.to_parquet(cfg.live_forecasts_path)
    for name in (ALIAS, MEDIAN):
        subset = collectors_v2.import_m4_cached_forecasts(cfg.live_forecasts_path, models_filter=[name])
        assert len(subset) == 4 and subset.model_name.eq(MEDIAN).all() and subset.forecast_t2m_c.eq(4).all()
    monkeypatch.setattr(collectors_v2, "fetch_naefs_bc", lambda *a, **k: pytest.fail("unnecessary fetch"))
    data, report = poll("naefs_bc", extrema_leads=[48])
    assert report["stopped_reason"] == "all_complete"
    for df in (data, pd.read_parquet(cfg.live_forecasts_path)):
        assert len(df) == 8 and set(df.model_name) == {MEAN, MEDIAN}
        assert not df.duplicated(list(schemas.LIVE_FORECASTS_V2_PK)).any()
        assert df.forecast_t2m_c.eq(4).all()


@pytest.mark.parametrize("variant", ["alias", "alias_first", "canonical_first"])
def test_r5_p1_04_median_passthrough_and_native_days(poll_case, variant):
    cfg, _, _ = poll_case
    engine = ShadowEngineV2(paths=cfg, enable_tp08=False, enable_legacy_comparators=False, num_threads=1)
    conflict = _median_rows(ALIAS, 90.) + _median_rows()
    raw = pd.DataFrame(_median_rows(ALIAS) if variant == "alias" else
                       conflict if variant == "alias_first" else conflict[::-1])
    direct = cutoff.apply_cutoff_gate(raw, INIT, "fast", STRICT)
    assert direct.models_included == [MEDIAN] and len(direct.admitted_df) == 4
    daily = extrema.aggregate_24h_forecast_extrema(schemas.recompute_effective_avail_and_tier(raw), target_leads=[48])
    assert daily.model_name.tolist() == [MEDIAN] and daily.fc_tmax_24h_c.item() == 7.
    data, gate, _ = engine.generate_shadow_frame(raw, None, cycle_utc=INIT, cutoff_channel="fast",
                                                 cutoff_mode=STRICT, issued_utc=CUT + NS,
                                                 target_leads=[48], extrema_leads=[48])
    assert gate.models_included == [MEDIAN] and len(gate.admitted_df) == 4
    median = data.loc[data.model_tag.eq("naefs_bc_p50")]
    assert len(median) == 4
    assert median.set_index("target_var").pred_value.to_dict() == {
        "t2m_c": 4., "tmax_24h_c": 7., "tmin_24h_c": -8., "wind10m_ms": 5.,
    }


@pytest.mark.parametrize("spelling", [ALIAS, MEDIAN])
def test_r5_p1_04_tied_temperature_order(tmp_path, spelling):
    rows = [_median_rows(spelling, 1.)[0], _median_rows(MEDIAN, 5.)[0]]
    def merge(values, path):
        data, _ = schemas.upsert_live_forecasts_v2(pd.DataFrame(values), path)
        assert data.model_name.tolist() == [MEDIAN]
        return data.reset_index(drop=True)
    a = merge(rows, tmp_path / "a.parquet")
    b = merge(rows[::-1], tmp_path / "b.parquet")
    pd.testing.assert_frame_equal(a, b)
    if spelling == ALIAS:
        assert a.forecast_t2m_c.item() == 5.
        cached = tmp_path / "cached.parquet"
        pd.DataFrame(rows[:1]).to_parquet(cached)
        assert merge(rows[1:], cached).forecast_t2m_c.item() == 5.


def _grib_field(number, kind, hours, kelvin, end=30, *, ifs=False):
    codes = official.eccodes
    gid = codes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for key, value in (("centre", "kwbc"), ("typeOfLevel", "heightAboveGround"), ("level", 2),
                           ("stepType", kind), ("parameterCategory", 0), ("parameterNumber", number),
                           ("stepRange", f"{end-hours}-{end}" if hours else str(end))):
            codes.codes_set(gid, key, value)
        if ifs:
            codes.codes_set(gid, "centre", "ecmf")
            param = {"max": f"mx2t{hours}", "min": f"mn2t{hours}", "instant": "2t"}[kind]
            codes.codes_set(gid, "shortName", param)
            codes.codes_set(gid, "stepRange", f"{end-hours}-{end}" if hours else str(end))
        codes.codes_set_values(gid, np.full(codes.codes_get(gid, "numberOfPoints"), kelvin))
        return codes.codes_get_message(gid)
    finally:
        codes.codes_release(gid)


@pytest.mark.parametrize("tx,tn,expected", [(3, 3, None), (6, 6, 6), (3, 6, None)])
def test_r5_p1_04_grib2_real_step_bounds(tx, tn, expected, monkeypatch):
    payload = (_grib_field(0, "instant", 0, 276.) + _grib_field(4, "max", tx, 280.)
               + _grib_field(5, "min", tn, 268.))
    monkeypatch.setattr(official, "request_with_retry", lambda s, method, url, **kw: SimpleNamespace(
        url=url, error_reason="ok", content=payload, headers={}, wall_clock_seen_utc=CUT))
    stns = pd.DataFrame([dict(station_id="WMO_55591", latitude=30., longitude=10.)])
    rows = official.fetch_naefs_bc(stns, INIT, [30], stats=["geavg", "gemed"], session=object(), max_workers=1)
    assert set(rows.model_name) == {MEAN, MEDIAN}
    assert rows.missing_reason.eq("ok").all()
    if expected is None:
        assert rows[["fc_tmax_c", "fc_tmin_c"]].isna().all().all()
        assert rows.fc_extrema_window_hours.isna().all()
    else:
        assert np.allclose(rows.fc_tmin_c, -5.15)
        assert rows.fc_extrema_window_hours.tolist() == [expected, expected]


@pytest.mark.parametrize("model,lead,width", [
    ("noaa_gfs", 48, 6), ("ecmwf_ifs_hres", 48, 3), ("ecmwf_ifs_0p1_hres", 48, 3),
    ("ecmwf_ifs_hres", 168, 6), ("ecmwf_ifs_0p1_hres", 168, 6), (MEDIAN, 48, 6),
])
def test_r5_p1_04_resume_wrong_window_and_retry(poll_case, monkeypatch, model, lead, width):
    cfg, clock, poll = poll_case
    start = clock.now
    steps = extrema.required_extrema_substeps_for_model(model, [lead])
    bad = steps[0]
    wrong = 3 if width == 6 else 6
    def block(m, h, stride):
        return _row(clock.now, h, m, fc_tmax_c=8. if stride == width else 88., fc_tmin_c=-2.,
                    fc_extrema_window_hours=stride)
    cached = [block(model, h, wrong if h == bad else width) for h in steps]
    if model == MEDIAN:
        cached.extend(block(MEAN, h, width) for h in steps)
    schemas.upsert_live_forecasts_v2(pd.DataFrame(cached), cfg.live_forecasts_path)
    calls = []

    def fetch(stations, init, leads, **kwargs):
        calls.append(leads)
        return pd.DataFrame([dict(block(model, h, wrong if len(calls) == 1 else width),
                                  forecast_t2m_c=99.) for h in leads])

    name = "fetch_naefs_bc" if model == MEDIAN else "fetch_gfs_extrema_blocks" if model == "noaa_gfs" else "fetch_ifs_extrema_steps"
    monkeypatch.setattr(collectors_v2, name, fetch)
    group = {MEDIAN: "naefs_bc", "ecmwf_ifs_0p1_hres": "ecmwf_ifs_0p1"}.get(model, model)
    data, report = poll(group, leads=[], extrema_leads=[lead])
    assert calls == [[bad], [bad]]
    assert report["stopped_reason"] == "all_complete"
    assert report["extrema_step_errors"] == [dict(attempt=1, model=model, step=bad, reason="invalid_extrema_window")]
    row = data.loc[data.model_name.eq(model) & data.forecast_lead_hours.eq(bad)].iloc[0]
    assert (row.fc_extrema_window_hours, row.fc_tmax_c, row.fc_tmin_c) == (width, 8., -2.)
    assert row.extrema_first_seen_utc == clock.now > start == row.t2m_first_seen_utc
    assert row.forecast_t2m_c == 4.


def test_r5_p1_07_archived_mosmix_kmz_tmin(poll_case, monkeypatch):
    cfg, clock, poll = poll_case
    station = schemas.load_v2_stations(cfg)
    station = station.loc[station.station_id.eq("WMO_42042")]
    assert len(station) == 1
    cycle = INIT - pd.Timedelta(hours=3)
    calls = []

    def request(session, method, url, **kwargs):
        calls.append(url)
        # Archived WMO_42042 steps 39 and 51 at 2026-12-24 21Z, shifted to the test clock.
        fields = {"TTT": "276.55 273.15", "TX": "277.15 277.75", "TN": "- 272.15" if len(calls) == 1 else "271.85 272.15"}
        times = "".join(f"<dwd:TimeStep>{cycle + pd.Timedelta(hours=h)}</dwd:TimeStep>" for h in (39, 51))
        values = "".join(f'<dwd:Forecast dwd:elementName="{k}"><dwd:value>{v}</dwd:value></dwd:Forecast>'
                         for k, v in fields.items())
        xml = (f'<kml xmlns="{official.DWD_NS["kml"]}" xmlns:dwd="{official.DWD_NS["dwd"]}">'
               f'<dwd:ProductDefinition><dwd:IssueTime>{cycle}</dwd:IssueTime>'
               f'<dwd:ForecastTimeSteps>{times}</dwd:ForecastTimeSteps></dwd:ProductDefinition>'
               f'<Placemark><name>42042</name>{values}</Placemark></kml>')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("forecast.kml", xml)
        return SimpleNamespace(url=url, error_reason="ok", content=buf.getvalue(), wall_clock_seen_utc=clock.now,
                               headers={"Last-Modified": clock.now.strftime("%a, %d %b %Y %H:%M:%S GMT")})

    monkeypatch.setattr(official, "request_with_retry", request)
    data, report = poll("mosmix", stations_df=station, extrema_leads=[48])
    assert len(calls) == 2 and report["poll_attempts"] == 2 and report["stopped_reason"] == "all_complete"
    assert report["extrema_step_errors"] == [dict(attempt=1, model="dwd_mosmix_l", step=39, reason="partial_extrema")]
    gate = cutoff.apply_cutoff_gate(data, INIT, "fast", STRICT)
    daily = extrema.aggregate_24h_forecast_extrema(gate.admitted_df, target_leads=[48])
    assert daily.extrema_method.tolist() == ["native_12h_agg_24h"]
    assert daily.fc_tmax_24h_c.item() == pytest.approx(4.6)
    assert daily.fc_tmin_24h_c.item() == pytest.approx(-1.3)
    assert daily.max_input_effective_avail_utc.item() == clock.now


@pytest.mark.parametrize("fail", ["missing_station", "wrong_window", "timeout", "sentinel", "main_absent"])
def test_r5_p1_07_mosmix_station_and_step_coverage(poll_case, monkeypatch, fail):
    cfg, clock, poll = poll_case
    ids = ["WMO_42042", "WMO_42295"]
    calls = []
    def fetch(stations, *, cycle_utc, valid_times_utc, **kw):
        steps = [int((v - cycle_utc).total_seconds() // 3600) for v in valid_times_utc]
        calls.append(steps)
        if fail == "timeout" and len(calls) == 1:
            raise TimeoutError("MOSMIX")
        rows = []
        for step in steps:
            for sid in ids:
                row = _row(clock.now, step, "dwd_mosmix_l", fc_tmax_c=5., fc_tmin_c=-2., fc_extrema_window_hours=12)
                row.update(station_id=sid, forecast_init_time_utc=cycle_utc,
                           forecast_valid_time_utc=cycle_utc + pd.Timedelta(hours=step))
                if len(calls) == 1 and sid == ids[-1]:
                    if (step == 9 and fail == "main_absent") or (step == 39 and fail == "missing_station"):
                        continue
                    if step == 39 and fail == "wrong_window":
                        row["fc_extrema_window_hours"] = 6
                    if step == 39 and fail == "sentinel":
                        row["missing_reason"] = "upstream_sentinel_missing"
                rows.append(row)
        return pd.DataFrame(rows)
    monkeypatch.setattr(collectors_v2, "fetch_dwd_mosmix", fetch)
    _, report = poll("mosmix", stations_df=pd.DataFrame({"station_id": ids}), leads=[6], extrema_leads=[48])
    assert report["stopped_reason"] == "all_complete" and len(calls) == 2
    assert calls[1] == (calls[0] if fail == "timeout" else [9] if fail == "main_absent" else [39])
    if fail != "main_absent":
        assert report["extrema_step_errors"][0]["step"] == 39
        if fail == "wrong_window":
            assert report["extrema_step_errors"][0]["reason"] == "invalid_extrema_window"


def _ensemble_feed(monkeypatch, clock, fault):
    """Use actual ensemble calculation and receipts, with local index and chunk responses."""
    calls = []
    def index(session, path):
        kind = "pf" if path.endswith(("-pf", "-ef-sfc")) else "cf"
        fields = ("2t", "10u", "10v") if "aifs-ens" in path else ("2t",)
        entries = [dict(param=field, levtype="sfc", type=kind, number=i)
                   for field in fields for i in (range(1, 51) if kind == "pf" else [0])]
        return "AWS", "", SimpleNamespace(url=path, error_reason="ok"), entries

    def chunks(session, *, rel_base, selected_entries, **kw):
        kind = selected_entries[0]["type"]
        calls.append(kind)
        first = calls.count(kind) == 1
        status = "ok"
        pairs = []
        for e in selected_entries:
            if first and kind == "cf" and fault in ("timeout", "network_error", "http_404_not_published", "no_cf"):
                status = "ok" if fault == "no_cf" else fault
                break
            if first and fault == "omit_pf" and e["number"] == 22:
                continue
            value = -9.8 if kind == "cf" else .196
            if first and fault == "nan_pf" and e["number"] == 22:
                value = np.nan
            entry = dict(e, _chunk_lm_utc=clock.now, _chunk_seen_utc=clock.now)
            pairs.append((entry, np.array([273.15 + value])))
        return pairs, clock.now, clock.now, status, rel_base

    monkeypatch.setattr(official, "_fetch_ecmwf_index_with_failover", index)
    monkeypatch.setattr(official, "_fetch_ecmwf_entries_parallel", chunks)
    return calls


@pytest.mark.parametrize("fault", ["timeout", "network_error", "http_404_not_published", "no_cf", "omit_pf", "nan_pf"])
def test_r5_p1_07_ens_requires_complete_control_and_perturbed(poll_case, monkeypatch, fault):
    cfg, clock, poll = poll_case
    calls = _ensemble_feed(monkeypatch, clock, fault)
    first = []
    fetch = official.fetch_ecmwf_aifs_ens
    def capture(*args, **kwargs):
        rows = fetch(*args, **kwargs)
        first.append(rows.set_index("model_name"))
        return rows
    monkeypatch.setattr(collectors_v2, "fetch_ecmwf_aifs_ens", capture)
    data, report = poll("ecmwf_aifs_ens")
    assert calls == ["cf", "pf", "cf", "pf"]
    assert report["stopped_reason"] == "all_complete" and report["poll_attempts"] == 2
    mean = first[0].loc["ecmwf_aifs_ens_mean"]
    reason = {"no_cf": "incomplete_ensemble", "omit_pf": "incomplete_ensemble", "nan_pf": "decode_error"}.get(fault, fault)
    assert mean.missing_reason == reason
    assert pd.isna(mean.upstream_last_modified_utc) and pd.isna(mean.forecast_t2m_c) and pd.isna(mean.fc_wind_ms)
    assert data.missing_reason.eq("ok").all()
    recovered = data.set_index("model_name").loc["ecmwf_aifs_ens_mean"]
    assert recovered.n_members == 51 and recovered.forecast_t2m_c == pytest.approx(0., abs=1e-10)
    assert recovered.t2m_first_seen_utc == clock.now


@pytest.mark.parametrize("biased", [False, True])
def test_r5_p1_07_ens_missing_control_on_resume(poll_case, monkeypatch, biased):
    cfg, clock, poll = poll_case
    old = _row(clock.now - pd.Timedelta(minutes=1), 48, "ecmwf_aifs_ens_mean")
    if biased:
        old.update(n_members=50, forecast_t2m_c=.196)
    schemas.upsert_live_forecasts_v2(pd.DataFrame([old]), cfg.live_forecasts_path)
    calls = _ensemble_feed(monkeypatch, clock, None)
    data, report = poll("ecmwf_aifs_ens")
    assert calls == ["cf", "pf"] and report["stopped_reason"] == "all_complete"
    assert set(data.model_name) == {"ecmwf_aifs_ens_cf", "ecmwf_aifs_ens_mean"}
    row = data.set_index("model_name").loc["ecmwf_aifs_ens_mean"]
    assert row.n_members == 51 and row.forecast_t2m_c == pytest.approx(0., abs=1e-10)
    assert row.t2m_first_seen_utc == row.wall_clock_first_seen_utc == clock.now


@pytest.mark.parametrize("fault", ["omit_pf", "nan_pf"])
def test_r5_p1_07_ifs_incomplete_selected_members(poll_case, monkeypatch, fault):
    _, clock, poll = poll_case
    _ensemble_feed(monkeypatch, clock, fault)
    captured = []
    def fetch(*args, **kwargs):
        rows = official.fetch_ecmwf_ifs_0p1(*args, **kwargs)
        captured.append(rows.set_index("model_name").loc["ecmwf_ifs_0p1_ens_mean"])
        return rows
    monkeypatch.setattr(collectors_v2, "fetch_ecmwf_ifs_0p1", fetch)
    _, report = poll("ecmwf_ifs_0p1", include_ifs_0p1_ens=True)
    assert captured[0].missing_reason == ("decode_error" if fault == "nan_pf" else "incomplete_ensemble")
    assert pd.isna(captured[0].forecast_t2m_c)
    assert report["stopped_reason"] == "all_complete" and report["poll_attempts"] == 2
    assert captured[1].n_members == 50 and captured[1].forecast_t2m_c == pytest.approx(.196)


@pytest.mark.parametrize("provider", ["ifs", "open_meteo"])
@pytest.mark.parametrize("fault", ["timeout", "omitted", "rate_limit"])
def test_r5_p1_07_optional_product_independent_completion(poll_case, monkeypatch, provider, fault):
    _, clock, poll = poll_case
    om = provider == "open_meteo"
    failed = "open_meteo_dem_gfs_global" if om else "ecmwf_ifs_0p1_ens_mean"
    calls = []
    def fetch(stations, init, leads, **kwargs):
        if om:
            models = [f"open_meteo_dem_{m}" for m in kwargs["models"]]
        else:
            assert kwargs["include_ens"]
            models = ["ecmwf_ifs_0p1_hres", failed]
        calls.append((models, leads))
        rows = []
        for m in models:
            for h in leads:
                row = _row(clock.now, h, m, n_members=50 if m == "ecmwf_ifs_0p1_ens_mean" else 1)
                if m == failed and h == 48 and (len(calls) == 1 or fault == "rate_limit"):
                    if fault == "omitted":
                        continue
                    row.update(missing_reason="timeout" if fault == "timeout" else "http_429_rate_limited",
                               forecast_t2m_c=np.nan)
                rows.append(row)
        return pd.DataFrame(rows)

    monkeypatch.setattr(collectors_v2, "fetch_open_meteo_dem_ref" if om else "fetch_ecmwf_ifs_0p1", fetch)
    data, report = poll([] if om else "ecmwf_ifs_0p1", leads=[24, 48], include_open_meteo_class4=om,
                        include_ifs_0p1_ens=not om)
    assert all(steps == [48] for _, steps in calls[1:])
    if om:
        assert len(calls[0][0]) == len(official.OPEN_METEO_DEFAULT_MODELS)
        assert all(names == [failed] for names, _ in calls[1:])
    if fault == "rate_limit":
        assert len(calls) == 4 and report["stopped_reason"] == "max_transient_retries_exhausted"
    else:
        assert len(calls) == 2 and report["stopped_reason"] == "all_complete"
        assert data.missing_reason.eq("ok").all() and len(data) == 2 * len(calls[0][0])


def test_r5_p1_07_open_meteo_exception_bounded(poll_case, monkeypatch):
    _, _, poll = poll_case
    def fail(*args, **kwargs):
        raise TimeoutError("HTTP 429")
    monkeypatch.setattr(collectors_v2, "fetch_open_meteo_dem_ref", fail)
    _, report = poll([], include_open_meteo_class4=True)
    assert report["poll_attempts"] == 4 and report["stopped_reason"] == "max_transient_retries_exhausted"
    assert "429" in report["model_logs"]["open_meteo_dem_ref"]["non_fatal_error"]


@pytest.mark.parametrize("action,cron", [("harvest-mosmix", "35 10 * * *"), ("harvest-wave3a", "45 18 * * *")])
def test_r5_p1_07_12z_day_end_steps(action, cron):
    assert cutoff.SCHEDULE_SLOTS[cron][0] == action
    command = (ROOT / deploy_repo._WORKFLOW_PATH).read_text().split(f"{action})", 1)[1].split(";;", 1)[0]
    assert "--extrema-leads 24,36,48,60,72,84 " in command


@pytest.mark.parametrize("model", [MEAN, MEDIAN])
def test_r5_p1_04_point_only_decode_budget(poll_case, monkeypatch, model):
    _, clock, poll = poll_case
    calls = []

    def fetch(stations, init, steps, *, stats, **kwargs):
        calls.append(stats)
        rows = []
        for stat in stats:
            if stat == "gespr":
                continue
            row = _row(clock.now, 48, f"naefs_bc_{stat}")
            if row["model_name"] == model:
                row.update(missing_reason="decode_error", forecast_t2m_c=np.nan, upstream_last_modified_utc=pd.NaT)
            rows.append(row)
        return pd.DataFrame(rows)

    monkeypatch.setattr(collectors_v2, "fetch_naefs_bc", fetch)
    _, report = poll("naefs_bc")
    assert len(calls) == 4 and report["stopped_reason"] == "max_transient_retries_exhausted"
    assert all(set(stats) - {"gespr"} == {model.removeprefix("naefs_bc_")} for stats in calls[1:])


def test_r5_p1_04_invalid_donor_then_late_window_repair(tmp_path):
    path = tmp_path / "live.parquet"
    old = _row(CUT, 48, MEDIAN, fc_tmax_c=90., fc_tmin_c=-90., fc_extrema_window_hours=3)
    schemas.upsert_live_forecasts_v2(pd.DataFrame([old]), path)
    new = _row(CUT + NS, 48, MEDIAN, fc_tmax_c=7., fc_tmin_c=-8., fc_extrema_window_hours=6)
    for invalid in (dict(new, fc_extrema_window_hours=12), dict(new, extrema_first_seen_utc=pd.NaT)):
        merged, _ = schemas.upsert_live_forecasts_v2(pd.DataFrame([invalid]), path)
        assert merged.fc_extrema_window_hours.item() == 3 and merged.fc_tmax_c.item() == 90.
    merged, _ = schemas.upsert_live_forecasts_v2(pd.DataFrame([new]), path)
    assert merged.fc_extrema_window_hours.item() == 6 and merged.extrema_first_seen_utc.item() == CUT + NS
    gated = cutoff.apply_cutoff_gate(merged, INIT, "fast", STRICT).admitted_df
    assert gated.fc_tmax_c.isna().all() and gated.fc_tmin_c.isna().all() and gated.t2m_first_seen_utc.item() == CUT


# Round 6. Only the Git commit objects are needed to reproduce the two
# production reversals. The checked-out chain and snapshots are local fixtures.
def _export_commits(repo):
    parent = "fbb4c6636cb51182f83b5164d414b6e125ec2c20"
    revisions = []
    for tree, action, when in (
        ("ab548851644789bfc90a1670cce368663c3537d9", "mosmix", "2026-12-27T17:21:54Z"),
        ("cbdba746b2a27045fdb3bfaba4c740187f3dd1c8", "wave4", "2026-12-28T01:23:21Z"),
        ("55a7ba308943c6f12699c2f2bd38fda4859c1c46", "mosmix", "2026-12-28T02:32:22Z"),
    ):
        bot = f"github-actions[bot] <41898282+github-actions[bot]@users.noreply.github.com> {int(pd.Timestamp(when).timestamp())} +0000"
        raw = (f"tree {tree}\nparent {parent}\nauthor {bot}\ncommitter {bot}\n\n"
               f"path_clite_v2(harvest-{action}): seal/update ledger at {when}\n")
        parent = subprocess.check_output(["git", "hash-object", "-t", "commit", "-w", "--stdin"],
                                         cwd=repo, input=raw, text=True).strip()
        revisions.append(parent)
    assert revisions == ["59a718bcce26729f53c0b0131225b8c86ced2d56",
                         "52187804ed888f09b6b6f546b02fa2cc62189d17",
                         "32134841844bd32a9d9e9a33f078c74a4180d07f"]
    return revisions


def _ledger_cli(root, cmd, cp, *args):
    return cli.main(["--artifacts-dir", str(root), "--bundle-dir", str(BUNDLE), cmd,
                     "--trusted-checkpoint", str(cp), *args])


@pytest.mark.parametrize("index", [0, 1], ids=["59a718bcce26", "52187804ed88"])
def test_r6_scheduled_rollback(origin, tmp_path, index, capsys):
    repo, _ = origin
    old, trusted = _export_commits(repo)[index:index + 2]
    cp = _deploy_checkpoint(repo, trusted)
    path = tmp_path / "checkpoint.json"
    path.write_text(json.dumps(cp))
    wt = tmp_path / "ledger"
    _git(repo, "worktree", "add", "--detach", "--no-checkout", str(wt), old)
    shutil.copytree(repo / "snapshots", wt / "snapshots")
    shutil.copyfile(repo / "ledger_chain.jsonl", wt / "ledger_chain.jsonl")
    pd.DataFrame([_row(CUT)]).to_parquet(wt / "live_forecasts_v2.parquet")
    assert _git(wt, "rev-parse", "HEAD") == old
    assert _ledger_cli(wt, "verify-ledger", path) == 2
    assert "checkpoint ledger ancestry" in capsys.readouterr().out
    with pytest.raises(schemas.LedgerIntegrityError, match="checkpoint ledger ancestry"):
        _ledger_cli(wt, "verify-live", path, "--require-git-ancestry")
    # Even an idempotent retry must fail before sidecar reconciliation.
    with pytest.raises(schemas.LedgerIntegrityError, match="checkpoint ledger ancestry"):
        _ledger_cli(wt, "seal-cutoff", path, "--cycle-utc", INIT.isoformat(), "--cutoff-channel", "fast",
                    "--input-commit", old, "--require-live-input-for-prospective", "--require-git-ancestry")
    assert not list((wt / "snapshots").glob("*.audit.json"))
    assert (wt / "ledger_chain.jsonl").read_bytes() == (repo / "ledger_chain.jsonl").read_bytes()


def test_r6_export_requires_provable_ancestry(tmp_path):
    cp = ledger.load_trusted_checkpoint(BUNDLE / "registry/trusted_ledger_checkpoint.json")
    ledger.verify_ledger_git_ancestry(tmp_path, cp, input_commit=cp["ledger_commit"])
    for opts in (dict(input_commit="b" * 40), dict(require_git=True)):
        with pytest.raises(ValueError, match="worktree"):
            ledger.verify_ledger_git_ancestry(tmp_path, cp, **opts)
    with pytest.raises(ValueError, match="trusted checkpoint"):
        ledger.verify_ledger_git_ancestry(tmp_path, None, require_git=True)


def test_r6_checkout_seal_and_precommit_shallow_main(tmp_path, origin, monkeypatch):
    repo, _ = origin
    trusted = _git(repo, "rev-parse", "HEAD")
    cp = _deploy_checkpoint(repo, trusted)
    _git(repo, "commit", "--allow-empty", "-m", "New weather")
    main, wt = tmp_path / "clone", tmp_path / "worktree"
    _git(tmp_path, "clone", "--depth=1", "-b", "main", repo.as_uri(), str(main))
    yaml = (ROOT / deploy_repo._WORKFLOW_PATH).read_text()
    checkout = yaml.split("Checkout durable", 1)[1].split("run: |", 1)[1].split("python -m", 1)[0]
    subprocess.run(["bash", "-ec", checkout], cwd=main, check=True,
                   env={**os.environ, "PATH_CLITE_V2_ARTIFACTS_DIR": str(wt)})
    assert _git(wt, "rev-parse", "--is-shallow-repository") == "true"
    head = _git(wt, "rev-parse", "HEAD")
    assert _git(wt, "rev-parse", "HEAD^") == trusted
    refresh = yaml.split("<<'SEAL'", 1)[1].split("INPUT_LEDGER_COMMIT=", 1)[0]
    def run_refresh():
        return subprocess.run(["bash", "-ec", refresh], cwd=main,
                              env={**os.environ, "PATH_CLITE_V2_ARTIFACTS_DIR": str(wt)}).returncode
    when = INIT + pd.Timedelta(hours=12)
    live = pd.DataFrame(_median_rows())
    live["forecast_init_time_utc"] = when
    live["forecast_valid_time_utc"] += pd.Timedelta(hours=12)
    live.to_parquet(repo / "live_forecasts_v2.parquet")
    _git(repo, "add", "live_forecasts_v2.parquet")
    _git(repo, "commit", "-m", "New forecast before seal")
    assert run_refresh() == 0
    head = _git(repo, "rev-parse", "HEAD")
    assert _git(wt, "rev-parse", "HEAD") == head
    path = main / deploy_repo._CHECKPOINT_PATH
    flag = "--require-git-ancestry"
    assert _ledger_cli(wt, "verify-ledger", path, flag) == 0
    with pytest.raises(ValueError, match="input_commit"):
        ledger.verify_ledger_git_ancestry(wt, cp, input_commit=trusted)
    with monkeypatch.context() as mp:
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
            mp.setenv(key, str(tmp_path / "unrelated"))
        assert ledger.verify_ledger_git_ancestry(wt, cp, input_commit=head) == head
    cp["ledger_commit"] = head
    path.write_text(json.dumps(cp))
    assert pd.read_parquet(wt / "live_forecasts_v2.parquet").equals(live)
    from path_clite_v2 import shadow_engine_v2
    now = cutoff.compute_cutoff_utc(when, "fast") + pd.Timedelta(seconds=2)
    monkeypatch.setattr(cli, "utc_now", lambda: now)
    monkeypatch.setattr(shadow_engine_v2, "utc_now", lambda: now)
    assert _ledger_cli(wt, "seal-cutoff", path, flag, "--cycle-utc", when.isoformat(),
                       "--cutoff-channel", "fast", "--input-commit", head,
                       "--leads", "48", "--extrema-leads", "48", "--require-live-input-for-prospective") == 0
    entries = [json.loads(line) for line in (wt / "ledger_chain.jsonl").read_text().splitlines()]
    assert len(entries) == 2 and entries[-1]["registry_sha256"] == cp["registry_sha256"]
    assert _git(wt, "rev-parse", "HEAD") == head
    assert _ledger_cli(wt, "verify-ledger", path, flag, "--verify-registry") == 0
    _git(wt, "add", "ledger_chain.jsonl", "snapshots")
    _git(wt, "commit", "-m", "Seal")
    assert _ledger_cli(wt, "verify-ledger", path, flag) == 0
    assert _ledger_cli(wt, "verify-live", path, flag, "--bootstrap-draws", "10") == 0
    # Conflict retry resets to the remote tip. A rolled-back remote is
    # refused both during refresh and at the CLI gate after reset.
    _git(repo, "reset", "--hard", trusted)
    assert run_refresh() != 0
    _git(wt, "reset", "--hard", "origin/blind-test-ledger")
    assert _ledger_cli(wt, "verify-ledger", path, flag) == 2
    forged = dict(cp, n_entries=2, head_sha256=entries[-1]["entry_sha256"],
                  issued_utc=entries[-1]["issued_utc"], registry_sha256="b" * 64)
    with pytest.raises(ValueError, match="registry_sha256"):
        ledger.verify_checkpoint_history([forged], entries, v2_start_seq=1)


@pytest.mark.parametrize("case", ["missing", "divergent", "shallow"])
def test_r6_ancestry_unprovable(origin, tmp_path, case):
    repo, _ = origin
    trusted = _git(repo, "rev-parse", "HEAD")
    cp = _deploy_checkpoint(repo, trusted)
    _git(repo, "commit", "--allow-empty", "-m", "Refresh")
    if case == "shallow":
        _git(tmp_path, "clone", "--depth=1", "-b", "blind-test-ledger", repo.as_uri(), "short")
        repo = tmp_path / "short"
    elif case == "divergent":
        _git(repo, "checkout", "-b", "fork", trusted + "^")
        _git(repo, "commit", "--allow-empty", "-m", "Diverged")
    else:
        cp["ledger_commit"] = "1" * 40
    with pytest.raises(ValueError, match="ancestry"):
        ledger.verify_ledger_git_ancestry(repo, cp)


@pytest.mark.parametrize("attack", ["none", "registry_sha256", "issued_utc", "floor_anchors", "v2_start_seq",
                                    "missing_registry", "changed_registry"])
def test_r6_three_checkpoint_history(origin, tmp_path, monkeypatch, attack):
    repo, args = origin
    history = []
    for i in range(3):
        _git(repo, "commit", "--allow-empty", "-m", f"Refresh {i}")
        cp = _deploy_checkpoint(repo, _git(repo, "rev-parse", "HEAD"))
        if i == 1 and attack != "none":
            _git(repo, "checkout", "main")
            path = repo / deploy_repo._CHECKPOINT_PATH
            registry = path.with_name("model_registry.json")
            if attack == "missing_registry":
                registry.unlink()
            elif attack == "changed_registry":
                payload = json.loads(registry.read_bytes())
                payload["models"].reverse()
                registry.write_text(json.dumps(payload))
            else:
                cp[attack] = dict(registry_sha256="a"*64, issued_utc=INIT.isoformat(), v2_start_seq=0,
                                  floor_anchors=[dict(seq=0, entry_sha256="e"*64)])[attack]
                path.write_text(json.dumps(cp))
            _git(repo, "add", "bundle")
            _git(repo, "commit", "--amend", "--no-edit")
            _git(repo, "checkout", "blind-test-ledger")
        history.append(cp)
    entries = ledger.verify_ledger_chain(repo / "ledger_chain.jsonl", raise_on_error=True).entries
    monkeypatch.setattr(deploy_repo, "_smoke_test", lambda *a, **k: {})
    def upgrade():
        return deploy_repo.upgrade_production_repo(tmp_path / "stage", **{**args, "push_main": False})
    def direct():
        ledger.verify_checkpoint_history(history, entries, v2_start_seq=1,
                                         expected_registry_sha256=history[0]["registry_sha256"])
    if attack == "none":
        direct()
        assert upgrade()["deployed_checkpoints_verified"] == 3
    else:
        if attack not in {"missing_registry", "changed_registry"}:
            with pytest.raises(ValueError):
                direct()
        with pytest.raises((ValueError, RuntimeError), match="registry|issued_utc|anchor|boundary|git show"):
            upgrade()


@pytest.mark.parametrize("field,value", [("issued_utc", INIT.isoformat()), ("floor_anchors", []),
                                        ("registry_sha256", "a" * 64), ("v2_start_seq", 0)])
def test_r6_same_git_revision_metadata(origin, field, value):
    repo, _ = origin
    cp = _deploy_checkpoint(repo, _git(repo, "rev-parse", "HEAD"))
    changed = {**cp, field: value}
    for previous in ([cp], [cp, changed]):
        with pytest.raises(RuntimeError, match="identical checkpoint"):
            deploy_repo._verify_ledger_ancestry(repo, previous, changed)


@pytest.mark.parametrize("source,bad_step,bad_width,offset", [
    ("naefs_bc", 30, 6, 6), ("noaa_gfs", 30, 3, 0),
    *[(m, 30, 6, 0) for m in ("ecmwf_ifs_hres", "ecmwf_ifs_0p1")],
    *[(m, 150, 3, 0) for m in ("ecmwf_ifs_hres", "ecmwf_ifs_0p1")],
])
def test_r6_real_grib_poll_recovery(poll_case, monkeypatch, source, bad_step, bad_width, offset):
    _grib_poll_recovery(poll_case, monkeypatch, source, bad_step, bad_width, offset)


@pytest.mark.parametrize("source", ["naefs_bc", "noaa_gfs", "ecmwf_ifs_hres", "ecmwf_ifs_0p1"])
def test_r7_tmax_in_tmin_slot(poll_case, monkeypatch, source):
    _grib_poll_recovery(poll_case, monkeypatch, source, 30, 3 if "ifs" in source else 6, 0, swap=True)


def _grib_poll_recovery(poll_case, monkeypatch, source, bad_step, bad_width, offset, *, swap=False):
    cfg, clock, poll = poll_case
    station = pd.DataFrame([dict(station_id="WMO_55591", latitude=30., longitude=10., station_elev_m=3620.)])
    first = clock.now
    target = bad_step + 18
    width = 3 if "ifs" in source and bad_step <= 144 else 6
    payloads = {}

    def request(session, method, url, headers=None, **kw):
        if source == "naefs_bc":
            h = int(url[-3:])
        elif source == "noaa_gfs":
            h = int(url.split(".f")[-1][:3])
        else:
            h = int(re.search(r"-(\d+)h-oper", url)[1])
        bad = h == bad_step and clock.now == first
        if (h, bad) not in payloads:
            span, end = (bad_width, h - offset) if bad else (width, h)
            ifs = "ifs" in source
            maximum = _grib_field(4, "max", span, 290. if bad else 280., end, ifs=ifs)
            minimum = _grib_field(5, "min", span, 260. if swap and h == bad_step else 268., end, ifs=ifs)
            payloads[h, bad] = [_grib_field(0, "instant", 0, 276., h, ifs=ifs),
                                maximum, maximum if swap and bad else minimum]
        messages = payloads[h, bad]
        body = b"".join(messages)
        if url.endswith(".idx"):
            body = "".join(
                f"{i+1}:{sum(map(len, messages[:i]))}:d=2026122700:{var}:2 m above ground:{fcst}:\n"
                for i, (var, fcst) in enumerate([("TMP", f"{h} hour fcst"), ("TMAX", f"{h-6}-{h} hour max fcst"),
                                                 ("TMIN", f"{h-6}-{h} hour min fcst")])
            ).encode()
        elif url.endswith(".index"):
            body = "\n".join(json.dumps(dict(param=p, levtype="sfc", _offset=sum(map(len, messages[:i])),
                                             _length=len(messages[i])))
                             for i, p in enumerate(("2t", f"mx2t{width}", f"mn2t{width}"))).encode()
        elif headers:
            start, end = headers["Range"].removeprefix("bytes=").split("-")
            body = body[int(start):int(end)+1 if end else None]
        return official.HttpResponseRecord(206 if headers else 200, body, {"Last-Modified": clock.now.isoformat()},
                                           url, clock.now, "ok")

    monkeypatch.setattr(official, "request_with_retry", request)
    monkeypatch.setattr(extrema, "request_with_retry", request)
    monkeypatch.setattr(extrema, "utc_now", lambda: clock.now)
    original_sleep = collectors_v2.time.sleep
    def before_retry(seconds):
        cached = pd.read_parquet(cfg.live_forecasts_path)
        failed = cached.loc[cached.forecast_lead_hours.eq(bad_step)]
        assert failed[["fc_tmax_c", "fc_tmin_c", "fc_extrema_window_hours"]].isna().all().all()
        original_sleep(seconds)
    monkeypatch.setattr(collectors_v2.time, "sleep", before_retry)
    data, report = poll(source, leads=[], extrema_leads=[target], stations_df=station)
    assert report["stopped_reason"] == "all_complete" and report["poll_attempts"] == 2
    errors = report["extrema_step_errors"]
    assert len(errors) == (2 if source == "naefs_bc" else 1)
    reason = "decode_error" if swap else "invalid_extrema_window"
    assert all(e["reason"] == reason and e["attempt"] == 1 and e["step"] == bad_step for e in errors)
    admitted = cutoff.apply_cutoff_gate(data, INIT, "fast", STRICT).admitted_df
    daily = extrema.aggregate_24h_forecast_extrema(admitted, target_leads=[target])
    assert len(daily) == len(errors) and daily.extrema_method.eq(f"native_{width}h_agg_24h").all()
    assert np.allclose(daily.fc_tmax_24h_c, 6.85) and np.allclose(daily.fc_tmin_24h_c, -13.15 if swap else -5.15)


@pytest.mark.parametrize("unit,factor", [(1, 1), (0, 60), (10, 1/3), (11, 1/6), (13, 3600)])
def test_r6_grib_hour_bounds_and_instant_rejection(unit, factor):
    codes = official.eccodes
    gid = codes.codes_new_from_message(_grib_field(4, "max", 6, 280.))
    try:
        for key, value in (("indicatorOfUnitOfTimeRange", unit), ("forecastTime", int(24*factor)),
                           ("indicatorOfUnitForTimeRange", unit), ("lengthOfTimeRange", int(6*factor))):
            codes.codes_set(gid, key, value)
        payload = codes.codes_get_message(gid)
    finally:
        codes.codes_release(gid)
    for msg, valid in ((payload, True), (_grib_field(0, "instant", 0, 280.), False)):
        _, meta = official.decode_regular_ll_grib2_message(msg, np.array([30.]), np.array([10.]))
        assert official.matches_extrema_interval(meta, 30, 6) == valid
        assert not official.matches_extrema_interval(dict(meta, startStep=None), 30, 6)


@pytest.mark.parametrize("fault", ["first_seen", "effective", "empty_pair", "inverted", "tier", "missing_max"])
def test_r6_archived_native_repair(poll_case, monkeypatch, fault):
    cfg, clock, poll = poll_case
    first = clock.now
    values = [(4.694667, 5.766444, -7.802222), (-1.073556, 7.002667, -0.886222),
              (-3.376, -0.148444, -4.563778), (-5.857111, -3.300222, -6.437333)]
    attempts = []

    def fetch(stations, init, leads, stats, **kwargs):
        attempts.append(leads)
        records = []
        for stat in stats:
            if stat == "gespr":
                continue
            for h in leads:
                temp, tx, tn = values[(h-30)//6]
                row = _row(clock.now, h, "naefs_bc_" + stat, fc_tmax_c=tx, fc_tmin_c=tn, fc_extrema_window_hours=6)
                row["forecast_t2m_c"] = temp if clock.now == first else 99.
                records.append(row)
        frame = schemas.normalize_live_forecasts_v2_df(pd.DataFrame(records))
        if clock.now == first:
            bad = frame.model_name.eq(MEDIAN) & frame.forecast_lead_hours.eq(30)
            patch = dict(first_seen={"extrema_first_seen_utc": pd.NaT}, effective={"extrema_effective_avail_utc": pd.NaT},
                         empty_pair={"fc_tmax_c": np.nan, "fc_tmin_c": np.nan},
                         inverted={"fc_tmax_c": -1., "fc_tmin_c": 1.},
                         tier={"extrema_availability_tier": "live_late_catchup"}, missing_max={"fc_tmax_c": np.nan})
            for col, value in patch[fault].items():
                frame.loc[bad, col] = value
            assert not schemas.valid_native_extrema(frame[bad]).item()
            if fault == "inverted":
                daily = extrema.aggregate_24h_forecast_extrema(frame[frame.model_name.eq(MEDIAN)], target_leads=[48])
                assert daily.extrema_method.item() == "discrete_6h_t2m_maxmin"
        return frame

    monkeypatch.setattr(collectors_v2, "fetch_naefs_bc", fetch)
    data, report = poll("naefs_bc", extrema_leads=[48])
    assert attempts == [[30, 36, 42, 48], [30]]
    assert report["stopped_reason"] == "all_complete" and report["poll_attempts"] == 2
    error, = report["extrema_step_errors"]
    assert error["step"] == 30 and error["model"] == MEDIAN and error["attempt"] == 1
    row = data[data.model_name.eq(MEDIAN) & data.forecast_lead_hours.eq(30)].iloc[0]
    assert row.t2m_first_seen_utc == first and row.forecast_t2m_c == values[0][0]
    assert row.extrema_first_seen_utc == row.extrema_effective_avail_utc == clock.now
    assert row.extrema_upstream_lm_utc == clock.now - pd.Timedelta(seconds=10)
    admitted = cutoff.apply_cutoff_gate(data, INIT, "fast", STRICT).admitted_df
    day = extrema.aggregate_24h_forecast_extrema(admitted, target_leads=[48]).set_index("model_name").loc[MEDIAN]
    assert day.extrema_method == "native_6h_agg_24h"
    assert (day.fc_tmax_24h_c, day.fc_tmin_24h_c) == (7.002667, -7.802222)


@pytest.mark.parametrize("aifs", [True, False])
@pytest.mark.parametrize("fault", ["truncated", "duplicate", "wrong_id", "cached", "resume"])
def test_r6_inventory_recovery(poll_case, monkeypatch, aifs, fault):
    cfg, clock, poll = poll_case
    model = "ecmwf_aifs_ens" if aifs else "ecmwf_ifs_0p1"
    name = "ecmwf_aifs_ens_mean" if aifs else "ecmwf_ifs_0p1_ens_mean"
    expected = 51 if aifs else 50
    start = clock.now
    calls = _ensemble_feed(monkeypatch, clock, None)
    fetch_index = official._fetch_ecmwf_index_with_failover
    def index(session, path):
        src, base, rec, entries = fetch_index(session, path)
        if entries[0]["type"] == "pf" and clock.now == start and fault != "cached":
            if fault == "duplicate":
                entries.append(entries[0].copy())
            elif fault == "wrong_id":
                entries[49]["number"] = 51
            else:
                entries = entries[:48]
        return src, base, rec, entries
    monkeypatch.setattr(official, "_fetch_ecmwf_index_with_failover", index)
    frames = []
    fn = "fetch_ecmwf_aifs_ens" if aifs else "fetch_ecmwf_ifs_0p1"
    def capture(*args, **kwargs):
        assert kwargs["expected_pf_members"] == 50
        frame = getattr(official, fn)(*args, **kwargs)
        frames.append(frame)
        return frame
    monkeypatch.setattr(collectors_v2, fn, capture)
    if fault in ("cached", "resume"):
        old = _row(start - pd.Timedelta(minutes=1), 48, name, n_members=expected-2)
        old["forecast_t2m_c"] = (-9.8 + 48*.196)/49 if aifs else 1.
        if aifs:
            assert round(old["forecast_t2m_c"], 3) == -.008
        schemas.normalize_live_forecasts_v2_df(pd.DataFrame([old])).to_parquet(cfg.live_forecasts_path)
    opts = dict(include_ifs_0p1_ens=not aifs)
    if fault == "resume":
        partial, report = poll(model, poll_until_utc=None, **opts)
        assert report["stopped_reason"] != "all_complete"
        assert partial.set_index("model_name").loc[name, "missing_reason"] == "incomplete_ensemble"
        assert name not in cutoff.apply_cutoff_gate(partial, INIT, "fast", STRICT).admitted_df.model_name.tolist()
        clock.now += pd.Timedelta(minutes=1)
    data, report = poll(model, **opts)
    if fault != "cached":
        bad = frames[0].set_index("model_name").loc[name]
        assert bad.missing_reason == "incomplete_ensemble"
        assert pd.isna(bad.forecast_t2m_c) and pd.isna(bad.t2m_first_seen_utc)
        assert pd.isna(bad.upstream_last_modified_utc)
        gate = cutoff.apply_cutoff_gate(schemas.normalize_live_forecasts_v2_df(frames[0]), INIT, "fast", STRICT)
        assert name not in gate.admitted_df.model_name.tolist()
    assert report["stopped_reason"] == "all_complete"
    assert calls.count("pf") == (1 if fault == "cached" else 2)
    assert report["poll_attempts"] == (1 if fault in ("cached", "resume") else 2)
    for frame in (data, pd.read_parquet(cfg.live_forecasts_path)):
        row = frame.set_index("model_name").loc[name]
        assert row.n_members == expected and row.t2m_first_seen_utc == clock.now
        assert row.forecast_t2m_c == pytest.approx(0. if aifs else .196, abs=1e-10)


def test_r6_workflow_checkpoints_and_timing():
    path = deploy_repo._WORKFLOW_PATH
    raw = (ROOT / path).read_bytes()
    text = raw.decode().replace("\\\n", " ")
    checkout = text.split("Checkout durable", 1)[1].split("- name:", 1)[0]
    assert checkout.index("worktree add") < checkout.index("verify-ledger")
    assert "bash \"$RUNNER_TEMP/seal.sh\"" in text.split("git rebase --abort")[1]
    commands = [s for s in text.splitlines() if re.search(r"cli (verify-ledger|verify-live|seal-cutoff)", s)]
    assert len(commands) == 9
    assert all('--trusted-checkpoint "$PATH_CLITE_V2_TRUSTED_CHECKPOINT"' in s
               and "--require-git-ancestry" in s for s in commands)
    reports = ROOT / "docs/v22_reports"
    audit = json.loads((reports / "V22_WORKFLOW_TIMING_AUDIT.json").read_bytes())
    bom = json.loads((reports / "V22_COMPRESSION_BOM.json").read_bytes())
    assert audit["workflow_sha256"] == hashlib.sha256(raw).hexdigest() == bom["staged_files_sha256"][path]


def test_r6_tp08_no_short_ifs_six_hour_fallback():
    from path_clite_v2.tp08_feature_bridge import _daily_slots

    rows = [_row(CUT, h, "ecmwf_ifs_hres", fc_tmax_c=7., fc_tmin_c=-8., fc_extrema_window_hours=6)
            for h in range(6, 25, 6)]
    frame = schemas.normalize_live_forecasts_v2_df(pd.DataFrame(rows)).assign(_code="IFS")
    assert _daily_slots(frame, [24]).empty


def test_r7_git_input_before_and_after_seal(origin, tmp_path, monkeypatch, capsys):
    """Use a supplied offline historical mirror when available, otherwise build a portable two-blob history."""
    from path_clite_v2 import shadow_engine_v2 as shadow
    repo, _ = origin
    mirror = os.environ.get("M3_OFFLINE_LEDGER_MIRROR")
    filename = "live_forecasts_v2.parquet"
    if mirror:
        old, head = _export_commits(repo)[1:]
        repo = tmp_path / "historical"
        _git(tmp_path, "clone", "--no-local", "--no-checkout", str(Path(mirror).resolve()), str(repo))
        _git(repo, "checkout", "--detach", head)
        assert _git(repo, "rev-parse", "HEAD^") == old
        cp = ledger.load_trusted_checkpoint(BUNDLE / "registry/trusted_ledger_checkpoint.json")
        cp["ledger_commit"] = head
        cycle = "2026-12-26T12:00Z"
    else:
        cycle = (INIT + pd.Timedelta(hours=12)).isoformat()
        for value in (1., 4.):
            live = pd.DataFrame(_median_rows(value=value))
            live["forecast_init_time_utc"] = pd.Timestamp(cycle)
            live["forecast_valid_time_utc"] += pd.Timedelta(hours=12)
            live.to_parquet(repo / filename)
            _git(repo, "add", filename)
            _git(repo, "commit", "-m", "Harvest")
        old, head = [_git(repo, "rev-parse", ref) for ref in ("HEAD^", "HEAD")]
        cp = _deploy_checkpoint(repo, head)
    checkpoint = tmp_path / "trusted.json"
    checkpoint.write_text(json.dumps(cp))
    now = pd.Timestamp("2026-12-28T08:06:09Z")
    monkeypatch.setattr(cli, "utc_now", lambda: now)
    monkeypatch.setattr(shadow, "utc_now", lambda: now)
    forecast = repo / filename
    stale = subprocess.check_output(["git", "show", f"{old}:{filename}"], cwd=repo)
    fresh = forecast.read_bytes()
    sha = lambda raw: hashlib.sha256(raw).hexdigest()
    assert fresh != stale
    if mirror:
        assert sha(stale) == "008856caa5f1dc0a2c07769562dd9498fb00712433c9db81b4ab52a03ede5035"
        assert sha(fresh) == "0f8922360d08dcba3c9cd9a27892f46ee16f5f9399049125fa870a2c65d00e57"
    flag = "--require-git-ancestry"
    def seal(*args):
        return _ledger_cli(repo, "seal-cutoff", checkpoint, flag, "--cycle-utc", cycle, "--cutoff-channel", "full",
                           "--extrema-leads", "24,36,48,60,72,84", "--tp08-extrema-leads", "24,36,48,60,72,84",
                           "--require-live-input-for-prospective", *args)

    def verify_both(error=None):
        capsys.readouterr()
        assert _ledger_cli(repo, "verify-ledger", checkpoint, flag) == (2 if error else 0)
        if error:
            assert re.search(error, capsys.readouterr().out)
            with pytest.raises(schemas.LedgerIntegrityError, match=error):
                _ledger_cli(repo, "verify-live", checkpoint, flag)
        else:
            assert _ledger_cli(repo, "verify-live", checkpoint, flag, "--bootstrap-draws", "10") == 0

    lp = repo / "ledger_chain.jsonl"
    original = lp.read_bytes()
    forecast.write_bytes(stale)
    with pytest.raises(schemas.LedgerIntegrityError, match="SHA-256 mismatch"):
        seal("--input-commit", head, "--input-live-forecasts-sha256", sha(stale))
    verify_both("SHA-256 mismatch")
    forecast.write_bytes(fresh)
    with pytest.raises(schemas.LedgerIntegrityError, match="SHA-256 mismatch"):
        seal("--input-live-forecasts-sha256", sha(stale))
    assert lp.read_bytes() == original
    assert seal() == 0  # omitted input commit and digest are resolved from HEAD
    sealed = lp.read_bytes()
    entry = json.loads(sealed.splitlines()[-1])
    assert entry["input_commit"] == head and entry["input_live_forecasts_sha256"] == sha(fresh)
    assert entry["seq"] == cp["n_entries"] and sealed.startswith(original)
    if mirror:
        assert entry["snapshot_rows"] == 5280
    verify_both()
    forecast.write_bytes(stale)
    verify_both("SHA-256 mismatch")
    forecast.write_bytes(fresh)
    path = repo / "snapshots" / (entry["snapshot_id"] + ".audit.json")
    raw = path.read_bytes()
    audit = json.loads(raw)
    for change in (dict(input_commit=old), dict(input_live_forecasts_sha256=sha(stale))):
        path.write_text(json.dumps({**audit, **change}))
        verify_both("Audit sidecar differs")
    path.write_bytes(b'{"input_commit":"bad",' + raw[1:])
    verify_both("Duplicate JSON key")
    path.unlink()
    verify_both("audit.json")
    # Even coordinated edits with a recomputed chain hash must pass the independent Git checks.
    for change, error in [
        (dict(input_commit=old, input_live_forecasts_sha256=sha(stale)), "ancestry"),
        (dict(input_commit="f" * 40), "ancestry"),
        (dict(input_live_forecasts_sha256=sha(stale)), "committed blob"),
    ]:
        path.write_text(json.dumps({**audit, **change}))
        forged = {**entry, **change}
        forged.pop("entry_sha256")
        forged["entry_sha256"] = ledger.compute_entry_sha256(forged)
        lp.write_bytes(original + ledger.canonical_json_bytes(forged) + b"\n")
        verify_both(error)
    path.write_bytes(raw)
    lp.write_bytes(sealed)
    assert _git(repo, "rev-parse", "HEAD") == head
    verify_both()


def test_r7_cached_subset_cannot_reach_shadow(poll_case):
    cfg, clock, _ = poll_case
    rows = []
    for model, count, value in (("ecmwf_aifs_ens_mean", 49, -.008), ("ecmwf_ifs_0p1_ens_mean", 48, 1.)):
        for lead, n in zip((48, 24, 36, 60), (count, None, 1, 2)):
            rows.append(dict(_row(clock.now, lead, model, fc_wind_ms=5., n_members=n), forecast_t2m_c=value))
    schemas.normalize_live_forecasts_v2_df(pd.DataFrame(rows)).to_parquet(cfg.live_forecasts_path)
    cached = pd.read_parquet(cfg.live_forecasts_path)
    gate = cutoff.apply_cutoff_gate(cached, INIT, "full", STRICT, require_full_ensemble_inventory=True)
    assert gate.admitted_df.empty and not gate.models_included
    assert gate.audit_df.missing_reason.eq("incomplete_ensemble").all()
    assert gate.audit_df[[c for fields in schemas.FORECAST_FIELD_GROUPS.values() for c in fields]].isna().all().all()
    engine = ShadowEngineV2(paths=cfg, enable_tp08=False, enable_legacy_comparators=False, num_threads=1)
    args = dict(cycle_utc=INIT, cutoff_channel="full", cutoff_mode=STRICT, target_leads=[48],
                extrema_leads=[], issued_utc=INIT + pd.Timedelta(hours=11))
    predictions, gate, _ = engine.generate_shadow_frame(cached, None, **args)
    assert predictions.empty and gate.admitted_df.empty
    with pytest.raises(RuntimeError, match="L7"):
        engine.seal_cutoff(cached, None, **args)
    assert not cfg.ledger_path.exists()
    # Check the final passthrough even when a caller supplies a legacy low-level gate.
    legacy = cutoff.apply_cutoff_gate(cached, INIT, "full", STRICT)
    assert len(legacy.admitted_df) == len(rows)
    emitted, _ = engine._generate_v21_rows(legacy, "test", cached, cached, cached, None, {48}, [])
    assert emitted == []


def _wire_field(param, kind, member, value):
    codes = official.eccodes
    gid = codes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        codes.codes_set(gid, "shortName", param)
        if kind != "fc":
            codes.codes_set(gid, "productDefinitionTemplateNumber", 1)
            codes.codes_set(gid, "dataType", kind)
            codes.codes_set(gid, "perturbationNumber", member)
        codes.codes_set(gid, "stepRange", "48")
        if param == "2t":
            codes.codes_set(gid, "packingType", "grid_ieee")
            codes.codes_set(gid, "precision", 2)
        if value is None:
            codes.codes_set(gid, "bitmapPresent", 1)
            value = codes.codes_get(gid, "missingValue")
        codes.codes_set_values(gid, np.full(codes.codes_get(gid, "numberOfPoints"), value, dtype=float))
        return codes.codes_get_message(gid)
    finally:
        codes.codes_release(gid)


def _wire_ensemble(monkeypatch, clock, aifs, fault):
    """Serve complete indexes independently of the encoded identities and station bitmaps."""
    from functools import lru_cache
    encode = lru_cache(None)(_wire_field)
    state = SimpleNamespace(bad=True, requests=0)
    @lru_cache(None)
    def product(kind, bad):
        body = bytearray()
        index = []
        for number in range(1, 51) if kind == "pf" else [0]:
            fields = ("2t", "10u", "10v") if kind != "fc" else ("2t",)
            for param in fields:
                actual, wire_kind = number, kind
                if param == "2t" and bad:
                    if fault == "duplicate" and number >= 49:
                        actual -= 48
                    elif fault == "cf_in_pf" and number == 1:
                        wire_kind, actual = "cf", 0
                    elif fault == "pf_in_cf" and kind == "cf":
                        wire_kind, actual = "pf", 1
                if param == "2t":
                    value = 273.35 + (-10 if actual in (1, 2) else 10 if actual >= 49 else 0)
                else:
                    first = number == (0 if aifs else 1)
                    if bad and not first and fault == "missing_wind":
                        continue
                    u, v = (3., 4.) if first else (1., 0.)
                    value = u if param == "10u" else v
                    if bad and fault == "bitmap" and not first and param == "10v":
                        value = None
                msg = encode(param, wire_kind, actual, value)
                index.append(json.dumps(dict(param=param, levtype="sfc", type=kind, number=number,
                                             _offset=len(body), _length=len(msg))))
                body.extend(msg)
        return "\n".join(index).encode(), bytes(body)

    def request(session, method, url, headers=None, **kwargs):
        kind = "pf" if "-pf." in url or "-ef-sfc." in url else "cf" if "-cf." in url else "fc"
        idx, body = product(kind, state.bad)
        if url.endswith(".index"):
            if kind == "pf":
                state.requests += 1
            body = idx
        else:
            start, end = headers["Range"].removeprefix("bytes=").split("-")
            body = body[int(start):int(end)+1]
        return official.HttpResponseRecord(206 if headers else 200, body, {"Last-Modified": clock.now.isoformat()},
                                            url, clock.now, "ok")

    monkeypatch.setattr(official, "request_with_retry", request)
    return state


@pytest.mark.parametrize("aifs,fault", [(True, "duplicate"), (False, "duplicate"), (True, "cf_in_pf"),
                                        (False, "cf_in_pf"), (True, "pf_in_cf")])
def test_r7_ensemble_wire_identity(poll_case, monkeypatch, aifs, fault):
    cfg, clock, poll = poll_case
    model = "ecmwf_aifs_ens" if aifs else "ecmwf_ifs_0p1"
    name = model + ("_mean" if aifs else "_ens_mean")
    state = _wire_ensemble(monkeypatch, clock, aifs, fault)
    sleep = collectors_v2.time.sleep
    def repair(seconds):
        cached = pd.read_parquet(cfg.live_forecasts_path)
        row = cached.set_index("model_name").loc[name]
        assert row.missing_reason in ("incomplete_ensemble", "decode_error")
        assert pd.isna(row.forecast_t2m_c) and pd.isna(row.t2m_first_seen_utc)
        assert name not in cutoff.apply_cutoff_gate(cached, INIT, "fast", STRICT).models_included
        state.bad = False
        sleep(seconds)
    monkeypatch.setattr(collectors_v2.time, "sleep", repair)
    data, report = poll(model, include_ifs_0p1_ens=not aifs)
    assert report["stopped_reason"] == "all_complete" and report["poll_attempts"] == state.requests == 2
    gate = cutoff.apply_cutoff_gate(data, INIT, "fast", STRICT, require_full_ensemble_inventory=True)
    row = gate.admitted_df.set_index("model_name").loc[name]
    assert row.n_members == (51 if aifs else 50)
    assert row.forecast_t2m_c == pytest.approx(.2, abs=1e-10)
    if not aifs:
        assert pd.isna(row.fc_wind_ms) and pd.isna(row.wind_first_seen_utc)


@pytest.mark.parametrize("aifs", [True, False])
@pytest.mark.parametrize("fault,resume", [("missing_wind", False), ("bitmap", False), ("bitmap", True)])
def test_r7_wind_requires_all_finite_pairs(poll_case, monkeypatch, aifs, fault, resume):
    cfg, clock, poll = poll_case
    model = "ecmwf_aifs_ens" if aifs else "ecmwf_ifs_0p1"
    name = model + ("_mean" if aifs else "_ens_mean")
    state = _wire_ensemble(monkeypatch, clock, aifs, fault)
    first, sleep = clock.now, collectors_v2.time.sleep
    options = dict(include_ifs_0p1_ens=not aifs, include_ens_wind=not aifs)
    def check_partial():
        frame = pd.read_parquet(cfg.live_forecasts_path)
        row = frame.set_index("model_name").loc[name]
        assert row.forecast_t2m_c == pytest.approx(.2, abs=1e-10) and row.t2m_first_seen_utc == first
        assert row[["fc_wind_ms", "fc_wind_raw_ms", "fc_u10_ms", "fc_v10_ms", "wind_first_seen_utc",
                    "wind_effective_avail_utc", "wind_upstream_lm_utc"]].isna().all()
        gate = cutoff.apply_cutoff_gate(frame, INIT, "fast", STRICT, require_full_ensemble_inventory=True)
        assert pd.isna(gate.admitted_df.set_index("model_name").loc[name, "fc_wind_ms"])
    def advance(seconds):
        check_partial()
        state.bad = resume
        sleep(seconds)
    monkeypatch.setattr(collectors_v2.time, "sleep", advance)
    data, report = poll(model, **options)
    if resume:
        assert report["stopped_reason"] == "max_transient_retries_exhausted"
        assert report["poll_attempts"] == state.requests == 4
        check_partial()
        state.bad = False
        sleep(60)
        data, report = poll(model, **options)
    assert report["stopped_reason"] == "all_complete" and state.requests == (5 if resume else 2)
    assert report["poll_attempts"] == (1 if resume else 2)
    for frame in (data, pd.read_parquet(cfg.live_forecasts_path)):
        row = frame.set_index("model_name").loc[name]
        assert row.wind_first_seen_utc == row.wind_upstream_lm_utc == row.wind_effective_avail_utc == clock.now
        assert row.t2m_first_seen_utc == row.t2m_upstream_lm_utc == row.t2m_effective_avail_utc == first
        assert row.n_members == (51 if aifs else 50)
        assert row.fc_wind_ms == row.fc_wind_raw_ms == pytest.approx(1 + 4 / row.n_members)
        assert row.fc_u10_ms == pytest.approx(1 + 2 / row.n_members)
        assert row.fc_v10_ms == pytest.approx(4 / row.n_members)
    poll(model, **options)
    assert state.requests == (5 if resume else 2)
    for col in ("wind_first_seen_utc", "wind_upstream_lm_utc", "wind_effective_avail_utc"):
        frame = data.copy()
        frame[col] = pd.NaT
        gate = cutoff.apply_cutoff_gate(frame, INIT, "fast", STRICT, require_full_ensemble_inventory=True)
        assert pd.isna(gate.admitted_df.set_index("model_name").loc[name, "fc_wind_ms"])


def test_r7_sidecar_input_ancestry_cannot_reverse(origin):
    repo, _ = origin
    commits = []
    for value in (1., 2.):
        pd.DataFrame(_median_rows(value=value)).to_parquet(repo / "live_forecasts_v2.parquet")
        _git(repo, "add", "live_forecasts_v2.parquet")
        _git(repo, "commit", "-m", "New forecast")
        commits.append(_git(repo, "rev-parse", "HEAD"))
    entries = []
    for seq, commit in enumerate(reversed(commits)):
        cycle = INIT + pd.Timedelta(hours=12 * seq)
        sid = ledger.build_snapshot_id(cycle, "fast", STRICT)
        entry = dict(schema_version=ledger.LEDGER_V2, seq=seq, snapshot_id=sid, snapshot_sha256="b"*64,
                     cycle_utc=cycle.isoformat(), cutoff_channel="fast", cutoff_mode=STRICT,
                     issued_utc=(cycle + pd.Timedelta(hours=6)).isoformat(), input_commit=commit,
                     input_live_forecasts_sha256=ledger._forecast_digest(repo, commit))
        (repo / "snapshots" / f"{sid}.audit.json").write_text(json.dumps(entry))
        entries.append(entry)
    ledger._verify_forecast_inputs(repo, entries[::-1], None, commits[-1])
    with pytest.raises(ValueError, match="ancestry"):
        ledger._verify_forecast_inputs(repo, entries, None, commits[-1])


@pytest.mark.parametrize("param", ["tmax", "tmin", "mx2t3", "mn2t3", "mx2t6", "mn2t6",
                                   "2t", "2d", "2r", "10u", "10v", "10si", "sp"])
def test_r7_field_requires_level_and_statistic(param):
    maximum = param in ("tmax", "mx2t3", "mx2t6")
    minimum = param in ("tmin", "mn2t3", "mn2t6")
    meta = dict(shortName=param, typeOfLevel="surface" if param == "sp" else "heightAboveGround",
                level=10 if param.startswith("10") else 2, stepType="max" if maximum else "min",
                typeOfStatisticalProcessing=2 if maximum else 3)
    assert official.matches_grib_field(meta, param)
    assert not official.matches_grib_field(dict(meta, typeOfLevel="isobaricInhPa"), param)
    if param != "sp":
        assert not official.matches_grib_field(dict(meta, level=15), param)
    if maximum or minimum:
        assert not official.matches_grib_field(dict(meta, stepType="instant"), param)
        assert not official.matches_grib_field(dict(meta, typeOfStatisticalProcessing=0), param)
