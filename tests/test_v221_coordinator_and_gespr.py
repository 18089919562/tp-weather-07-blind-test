"""Path C-Lite v2.2.1 Fault-Injection, Adversarial & Iter 6 Contract Suite (FI-01..FI-09, R2..R6)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import errno
import gzip
import hashlib
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import eccodes
import numpy as np
import pandas as pd
import pytest
import requests
from urllib3.exceptions import ReadTimeoutError
from urllib3.response import HTTPResponse

from path_clite_v2 import cli, collectors_v2, coordinator, cutoff, deploy_repo, ledger, schemas, shadow_engine_v2
from tp07_eval.official_pp import collectors as official_collectors, http_utils as official_http
from tp07_eval.official_pp.http_utils import HttpResponseRecord, decode_regular_ll_grib2_message

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "bundle"
WORKER_WF = ROOT / ".github" / "workflows" / "path_clite_v2_blind_test.yml"
COORD_WF = ROOT / ".github" / "workflows" / "path_clite_v2_coordinator.yml"
TIER2_DIR = ROOT / "docs" / "tier2_external_scheduler"
_ts, _td = lambda s: pd.Timestamp(s).as_unit("ns"), pd.Timedelta
_CP, _HR = subprocess.CompletedProcess, HttpResponseRecord
_WP, _CPW, _REPO, _WPID = deploy_repo._WORKFLOW_PATH, deploy_repo._COORDINATOR_WORKFLOW_PATH, deploy_repo.PRODUCTION_GITHUB_FULL_NAME, deploy_repo.PRODUCTION_WORKFLOW_ID
_jout = lambda cap: json.loads(cap.readouterr().out)
dr, co, cv2, oc, hu, sc, se2 = deploy_repo, coordinator, collectors_v2, official_collectors, official_http, schemas, shadow_engine_v2
def _fapi(cr: tuple[int, Any, Any], ws: str = "disabled_manually", rs: str = "completed"):
    def _api(c, **_k):
        u = c[-1]
        if u.endswith("/protection"): return _CP(c, 1, "", "HTTP 403")
        if u == f"repos/{_REPO}/actions/workflows/{_WPID}": return _CP(c, 0, json.dumps({"id": _WPID, "path": _WP, "state": ws}), "")
        if u == f"repos/{_REPO}/actions/workflows/path_clite_v2_coordinator.yml": return _CP(c, *cr)
        assert u == f"repos/{_REPO}/actions/runs?per_page=100"
        return _CP(c, 0, json.dumps([{"total_count": 1, "workflow_runs": [{"id": 1, "status": rs}]}]), "")
    return _api
_seal_args = lambda art, ch, cyc="2026-12-29T00:00:00Z", leads="24": ["--artifacts-dir", str(art), "--bundle-dir", str(BUNDLE), "--seed-dir", str(BUNDLE / "seed"), "seal-cutoff", "--cycle-utc", cyc, "--cutoff-channel", ch, "--cutoff-mode", "prospective_strict", "--leads", leads, "--extrema-leads", "", "--no-tp08", "--no-ext-t2m", "--require-live-input-for-prospective"]


def _utc(y: int, m: int, d: int, H: int, M: int = 0, S: int = 0, us: int = 0) -> dt.datetime:
    return dt.datetime(y, m, d, H, M, S, us, tzinfo=dt.timezone.utc)


def _paths(art: Path) -> sc.PathConfig:
    return sc.resolve_paths(artifacts_dir=art, bundle_dir=BUNDLE, seed_dir=BUNDLE / "seed")


def _stn1() -> pd.DataFrame:
    return pd.DataFrame([{"station_id": "WMO_55591", "latitude": 31.5, "longitude": 92.0, "station_elev_m": 3650.0}])


def _h(code: int, body: str, reason: str = "OK") -> str:
    return f"HTTP/2.0 {code} {reason}\r\nContent-Type: application/json\r\n\r\n{body}"


def _fc_row(
    model: str, init_ts: pd.Timestamp, lead: int, seen: pd.Timestamp, *,
    lm: Any = "AUTO", reason: str = "ok", is_spread: bool | None = None,
    t2m: float = 2.0, spr: float = 1.2, n_members: int | None = None, **extra: Any,
) -> dict[str, Any]:
    is_spr = (model in ("noaa_gefs_spr", "naefs_bc_gespr")) if is_spread is None else bool(is_spread)
    lm_val = (seen - _td(minutes=1) if reason == "ok" else pd.NaT) if lm == "AUTO" else lm
    row = {
        "station_id": "WMO_55591", "model_name": model,
        "model_short": "G_ENS_SPR" if is_spr else model[:8].upper(),
        "provenance_class": "official_raw_nwp", "provenance_class_code": 1,
        "is_official_agency": True, "elevation_adjusted": False, "is_spread": is_spr,
        "forecast_init_time_utc": init_ts, "forecast_lead_hours": int(lead),
        "forecast_valid_time_utc": init_ts + _td(hours=int(lead)),
        "upstream_last_modified_utc": lm_val, "wall_clock_first_seen_utc": seen,
        "collector_fetch_done_utc": seen, "missing_reason": reason,
        "forecast_t2m_c": np.nan if (is_spr or reason != "ok") else float(t2m),
        "fc_t2m_spread_c": (float(spr) if reason == "ok" else np.nan) if is_spr else np.nan,
        "n_members": (30 if "gefs" in model else 1) if n_members is None else n_members,
        "source": "TEST",
    }
    row.update(extra)
    return row


def _fc_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return sc.normalize_live_forecasts_v2_df(pd.DataFrame(rows))


def _acq(wt: Path, bare: Path, cyc: str, wave: str, now: Any, **kw: Any) -> dict[str, Any]:
    fn = now if callable(now) else (lambda _t=now: _t)
    kw.setdefault("trigger_tier", "tier1_coordinator")
    kw.setdefault("retry_sleep_s", 0.0)
    return co.acquire_slot_lease(wt, nominal_init_utc=cyc, wave=wave, remote_url=str(bare), now_fn=fn, **kw)


def _ver(wt: Path, bare: Path, cyc: str, wave: str, tok: str, now: Any, **kw: Any) -> dict[str, Any]:
    fn = now if callable(now) else (lambda _t=now: _t)
    kw.setdefault("retry_sleep_s", 0.0)
    return co.verify_slot_lease(wt, nominal_init_utc=cyc, wave=wave, lease_token=tok, remote_url=str(bare), now_fn=fn, **kw)


def _comp(wt: Path, bare: Path, cyc: str, wave: str, tok: str, status: str, now: Any, **kw: Any) -> dict[str, Any]:
    fn = now if callable(now) else (lambda _t=now: _t)
    kw.setdefault("retry_sleep_s", 0.0)
    return co.complete_slot_lease(wt, nominal_init_utc=cyc, wave=wave, lease_token=tok, status=status, remote_url=str(bare), now_fn=fn, **kw)


def _tick(wt: Path, chain: Path, bare: Path, now: Any, **kw: Any) -> dict[str, Any]:
    fn = now if callable(now) else (lambda _t=now: _t)
    kw.setdefault("retry_sleep_s", 0.0)
    return co.run_coordinator_tick(wt, ledger_chain_path=chain, remote_url=str(bare), now_fn=fn, **kw)


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY")}
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(["git", *args], cwd=str(cwd), env=env, capture_output=True, text=True, check=True).stdout.strip()


def _init_bare_remote_with_main_and_ledger(
    tmp_path: Path, *, sealed_entries: list[dict[str, Any]] | None = None
) -> tuple[Path, Path, str, str, str]:
    bare = tmp_path / "origin.git"; bare.mkdir(); _git(bare, "init", "--bare")
    sw = tmp_path / "_seed_wt"; sw.mkdir()
    _git(sw, "init", "-b", "main"); _git(sw, "config", "user.name", "test-bot")
    _git(sw, "config", "user.email", "test-bot@example.invalid"); _git(sw, "remote", "add", "origin", str(bare))
    (sw / "README.md").write_text("main-placeholder\n", encoding="utf-8")
    _git(sw, "add", "README.md"); _git(sw, "commit", "-m", "init main"); _git(sw, "push", "origin", "HEAD:refs/heads/main")
    main_sha = _git(bare, "rev-parse", "refs/heads/main")
    _git(sw, "checkout", "--orphan", "blind-test-ledger"); _git(sw, "rm", "-rf", "--ignore-unmatch", ".")
    lines = [json.dumps(e, sort_keys=True) for e in (sealed_entries or [])]
    chain_text = ("\n".join(lines) + "\n") if lines else ""
    (sw / "ledger_chain.jsonl").write_text(chain_text, encoding="utf-8")
    _git(sw, "add", "ledger_chain.jsonl"); _git(sw, "commit", "-m", "init ledger"); _git(sw, "push", "origin", "HEAD:refs/heads/blind-test-ledger")
    ledger_sha = _git(bare, "rev-parse", "refs/heads/blind-test-ledger")
    chain_ro = tmp_path / "ro_ledger_chain.jsonl"; chain_ro.write_text(chain_text, encoding="utf-8")
    return bare, chain_ro, main_sha, ledger_sha, hashlib.sha256(chain_text.encode("utf-8")).hexdigest()


def _read_remote_lease(bare: Path, slot_key: str) -> dict[str, Any]:
    return json.loads(_git(bare, "show", f"refs/heads/blind-test-leases:leases/{slot_key}.json"))


def _make_synthetic_gespr_grib2(
    *, short_name: str, value: float, derived_forecast: int | None = 2, n_members: int = 30,
    step_hours: int = 24, data_date: int = 20261229, data_time: int = 0,
    level_override: int | None = None, type_of_surface_override: int | None = None, step_type_override: str | None = None,
) -> bytes:
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for k, v in (
            ("Ni", 9), ("Nj", 7), ("latitudeOfFirstGridPointInDegrees", 33.0), ("latitudeOfLastGridPointInDegrees", 30.0),
            ("longitudeOfFirstGridPointInDegrees", 90.0), ("longitudeOfLastGridPointInDegrees", 94.0),
            ("iDirectionIncrementInDegrees", 0.5), ("jDirectionIncrementInDegrees", 0.5),
            ("jScansPositively", 0), ("iScansNegatively", 0), ("dataDate", int(data_date)), ("dataTime", int(data_time)),
        ):
            eccodes.codes_set(gid, k, v)
        if derived_forecast is not None:
            pdt = 12 if step_type_override in ("avg", "max", "min", "accum") else 2
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", pdt)
            eccodes.codes_set(gid, "derivedForecast", int(derived_forecast))
            eccodes.codes_set(gid, "numberOfForecastsInEnsemble", int(n_members))
            if pdt == 12:
                eccodes.codes_set(gid, "stepType", step_type_override)
        else:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", 0)
        eccodes.codes_set(gid, "indicatorOfUnitOfTimeRange", 1)
        eccodes.codes_set(gid, "forecastTime", int(step_hours))
        if step_type_override in ("avg", "max", "min", "accum"):
            eccodes.codes_set(gid, "lengthOfTimeRange", 6)
        if short_name == "2t":
            p = (0, 0, 0, type_of_surface_override or 103, 2 if level_override is None else int(level_override))
        elif short_name in ("10u", "10v"):
            p = (0, 2, 2 if short_name == "10u" else 3, type_of_surface_override or 103, 10 if level_override is None else int(level_override))
        else:
            raise ValueError(f"Unsupported synthetic short_name={short_name!r}")
        for k, v in zip(("discipline", "parameterCategory", "parameterNumber", "typeOfFirstFixedSurface", "scaledValueOfFirstFixedSurface"), p):
            eccodes.codes_set(gid, k, v)
        eccodes.codes_set(gid, "scaleFactorOfFirstFixedSurface", 0)
        eccodes.codes_set_values(gid, np.full(63, float(value), dtype=np.float64))
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def test_fi01_duplicate_trigger_idempotency_dispatch_rollback_and_pruning(tmp_path, capsys):
    bare, chain_ro, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    t_open, slot_key = _utc(2026, 12, 29, 15, 22), "20261229_12Z_harvest-wave1"
    old_res = _acq(tmp_path / "seed_leases", bare, "2026-12-10T00:00:00Z", "harvest-wave1", _utc(2026, 12, 10, 3, 20))
    assert old_res["acquired"] is True
    assert "leases/20261210_00Z_harvest-wave1.json" in _git(bare, "ls-tree", "-r", "--name-only", "refs/heads/blind-test-leases")

    dispatched: list[dict[str, Any]] = []
    fake_dispatch = lambda **kw: (dispatched.append(kw), {"dispatched": True, "http_status": 204})[1]
    coord_dir = tmp_path / "coord_wt"
    tick1 = _tick(coord_dir, chain_ro, bare, t_open, coordinator_run_id=1001, dispatch_github=True, dispatcher=fake_dispatch)
    assert tick1["claimed_count"] >= 1
    w1 = next(a for a in tick1["actions"] if a["slot_key"] == slot_key)
    assert w1["acquired"] is True and w1["dispatched"] is True
    assert any(d["action"] == "harvest-wave1" and d["cycle_utc"] == "2026-12-29T12:00:00Z" for d in dispatched)

    doc = _read_remote_lease(bare, slot_key)
    assert set(doc.keys()) == {"schema_version", "slot_key", "nominal_init_utc", "wave", "cutoff_channel", "cutoff_utc", "status", "trigger_tier", "lease_token", "coordinator_run_id", "worker_run_id", "claimed_utc", "lease_expires_utc", "completed_utc", "outcome"}
    assert doc["schema_version"] == "path_clite_v221_slot_lease_v1" and doc["status"] == "claimed"
    assert doc["coordinator_run_id"] == 1001 and doc["cutoff_utc"] == "2026-12-29T17:45:00Z"
    assert "leases/20261210_00Z_harvest-wave1.json" not in _git(bare, "ls-tree", "-r", "--name-only", "refs/heads/blind-test-leases").splitlines()

    t2_dir = tmp_path / "tier2_wt"
    assert cli.main(["claim-slot", "--leases-dir", str(t2_dir), "--remote-url", str(bare), "--cycle-utc", "auto", "--wave", "harvest-wave1", "--trigger-tier", "tier2_external", "--worker-run-id", "2002", "--now-utc", "2026-12-29T15:23:00Z"]) == 0
    co_out = _jout(capsys)
    assert co_out["acquired"] is False and co_out["reason"] == "already_claimed"

    assert cli.main(["complete-slot", "--leases-dir", str(t2_dir), "--remote-url", str(bare), "--cycle-utc", "2026-12-29T12:00:00Z", "--wave", "harvest-wave1", "--lease-token", doc["lease_token"], "--status", "completed", "--worker-run-id", "2001", "--now-utc", "2026-12-29T15:30:00Z"]) == 0
    assert _jout(capsys)["updated"] is True
    assert cli.main(["claim-slot", "--leases-dir", str(t2_dir), "--remote-url", str(bare), "--cycle-utc", "2026-12-29T12:00:00Z", "--wave", "harvest-wave1", "--trigger-tier", "tier2_external", "--now-utc", "2026-12-29T15:31:00Z"]) == 0
    c3 = _jout(capsys)
    assert c3["acquired"] is False and c3["reason"] == "already_completed"

    t_pf = _utc(2026, 12, 29, 16, 12)
    tf = _tick(coord_dir, chain_ro, bare, t_pf, coordinator_run_id=1002, dispatch_github=True, dispatcher=lambda **kw: (_ for _ in ()).throw(co.GitHubDispatchHTTPError(422, "workflow_dispatch rejected")))
    pf_key = "20261229_12Z_harvest-pre-fast"
    pf_fail = next(a for a in tf["actions"] if a["slot_key"] == pf_key)
    assert pf_fail["acquired"] is True and pf_fail["dispatched"] is False
    assert _read_remote_lease(bare, pf_key)["status"] == "dispatch_failed"

    dispatched.clear()
    tr = _tick(coord_dir, chain_ro, bare, t_pf + dt.timedelta(minutes=5), coordinator_run_id=1003, dispatch_github=True, dispatcher=fake_dispatch)
    pf_ok = next(a for a in tr["actions"] if a["slot_key"] == pf_key)
    assert pf_ok["acquired"] is True and pf_ok["reason"] == "reclaimed_after_dispatch_failed" and pf_ok["dispatched"] is True
    assert _read_remote_lease(bare, pf_key)["status"] == "claimed"


@pytest.mark.parametrize("bootstrap_empty", [True, False])
def test_fi02_concurrent_cas_race_strictly_one_winner(tmp_path, bootstrap_empty):
    bare, _, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    t_now = _utc(2026, 12, 29, 15, 20)
    if not bootstrap_empty:
        _acq(tmp_path / "seed_wt", bare, "2026-12-29T00:00:00Z", "collect-obs", _utc(2026, 12, 29, 1, 20))
    barrier, done_ev = threading.Barrier(2, timeout=15.0), threading.Event()

    def _racer(idx: int) -> dict[str, Any]:
        return _acq(
            tmp_path / f"racer_{idx}", bare, "2026-12-29T12:00:00Z", "harvest-wave1", t_now,
            trigger_tier="tier1_coordinator" if idx == 0 else "tier2_external", coordinator_run_id=5000 + idx,
            max_retries=3, retry_sleep_s=0.02, _before_push_hook=lambda att, _d: (barrier.wait(), done_ev.set()) if att == 0 else None,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0, f1 = pool.submit(_racer, 0), pool.submit(_racer, 1)
        results = [f0.result(), f1.result()]
    assert done_ev.is_set()
    winners, losers = [r for r in results if r["acquired"]], [r for r in results if not r["acquired"]]
    assert len(winners) == 1 and len(losers) == 1
    assert losers[0]["reason"] == "already_claimed" and losers[0]["attempts"] >= 2
    rem = _read_remote_lease(bare, "20261229_12Z_harvest-wave1")
    assert rem["lease_token"] == winners[0]["lease_token"] and rem["status"] == "claimed"
    with pytest.raises(RuntimeError, match="Force-push is strictly forbidden"):
        co._run_git(["push", "--force", "origin", "HEAD:refs/heads/blind-test-leases"], cwd=tmp_path)


def test_fi03_late_runner_post_lease_double_cutoff_recheck(tmp_path, capsys):
    bare, _, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    wt, cyc = tmp_path / "worker_wt", "2026-12-29T00:00:00Z"
    claim = _acq(wt, bare, cyc, "harvest-wave1", _utc(2026, 12, 29, 5, 42, 30), coordinator_run_id=7001)
    assert claim["acquired"] is True
    tok = claim["lease_token"]
    bv = _ver(wt, bare, cyc, "harvest-wave1", "0" * 32, _utc(2026, 12, 29, 5, 42, 45), worker_run_id=8888)
    assert bv["proceed"] is False and bv["status"] == "lease_token_mismatch"
    assert _read_remote_lease(bare, "20261229_00Z_harvest-wave1")["status"] == "claimed"

    assert cli.main(["verify-slot-lease", "--leases-dir", str(wt), "--remote-url", str(bare), "--cycle-utc", cyc, "--wave", "harvest-wave1", "--lease-token", tok, "--worker-run-id", "7002", "--now-utc", "2026-12-29T05:43:05Z"]) == 0
    out = _jout(capsys)
    assert out["proceed"] is False and out["status"] == "missed_cutoff_post_lease"
    rd = _read_remote_lease(bare, "20261229_00Z_harvest-wave1")
    assert rd["status"] == "missed_cutoff_post_lease" and rd["worker_run_id"] == 7002 and rd["completed_utc"] == "2026-12-29T05:43:05Z"

    sc = _acq(wt, bare, cyc, "seal-fast", _utc(2026, 12, 29, 5, 43, 30), coordinator_run_id=7010)
    assert sc["acquired"] is True
    sv = _ver(wt, bare, cyc, "seal-fast", sc["lease_token"], _utc(2026, 12, 29, 5, 44, 50), worker_run_id=7011)
    assert sv["proceed"] is True and sv["status"] == "verified"
    assert _read_remote_lease(bare, "20261229_00Z_seal-fast")["worker_run_id"] == 7011


def test_fi04_stale_lease_ttl_recovery_and_stale_token_protection(tmp_path):
    bare, chain_ro, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    wt, cyc = tmp_path / "coord_wt", "2026-12-29T00:00:00Z"
    first = _acq(wt, bare, cyc, "harvest-wave1", _utc(2026, 12, 29, 3, 15), coordinator_run_id=4001)
    assert first["acquired"] is True and first["lease"]["lease_expires_utc"] == "2026-12-29T04:10:00Z"
    stale_tok = first["lease_token"]
    sk = _acq(wt, bare, cyc, "harvest-wave1", _utc(2026, 12, 29, 4, 9, 59), coordinator_run_id=4002)
    assert sk["acquired"] is False and sk["reason"] == "already_claimed"

    dispatched: list[dict[str, Any]] = []
    tk = _tick(wt, chain_ro, bare, _utc(2026, 12, 29, 4, 10, 1), coordinator_run_id=4003, dispatch_github=True, dispatcher=lambda **kw: (dispatched.append(kw), {"dispatched": True, "http_status": 204})[1])
    w1 = next(a for a in tk["actions"] if a["slot_key"] == "20261229_00Z_harvest-wave1")
    assert w1["acquired"] is True and w1["reason"] == "stolen_expired_lease" and w1["dispatched"] is True
    nd = _read_remote_lease(bare, "20261229_00Z_harvest-wave1")
    assert nd["lease_token"] != stale_tok and nd["coordinator_run_id"] == 4003
    sc = _comp(wt, bare, cyc, "harvest-wave1", stale_tok, "failed_transient", _utc(2026, 12, 29, 4, 11))
    assert sc["updated"] is False and sc["reason"] == "lease_token_mismatch"
    assert _read_remote_lease(bare, "20261229_00Z_harvest-wave1")["status"] == "claimed"


def test_fi05_strict_branch_isolation_and_sealed_ledger_skip(tmp_path):
    sealed_entry = {"snapshot_id": "20261229_00Z_fast_prospective_strict", "cycle_utc": "2026-12-29T00:00:00Z", "cutoff_channel": "fast", "cutoff_mode": "prospective_strict"}
    bare, chain_ro, m_sha, l_sha, c_sha = _init_bare_remote_with_main_and_ledger(tmp_path, sealed_entries=[sealed_entry])
    t_seal = _utc(2026, 12, 29, 5, 44)
    assert any(s.slot_key == "20261229_00Z_seal-fast" for s in co.evaluate_open_slots(t_seal))
    assert not any(s.slot_key == "20261229_00Z_seal-fast" for s in co.evaluate_open_slots(t_seal, ledger_chain_path=chain_ro))
    tk = _tick(tmp_path / "coord_wt", chain_ro, bare, t_seal, coordinator_run_id=5001, dispatch_github=False)
    assert tk["sealed_prospective_count"] == 1
    assert not any(a["slot_key"] == "20261229_00Z_seal-fast" for a in tk["actions"])
    assert any(a["slot_key"] == "20261229_00Z_collect-obs" and a["acquired"] for a in tk["actions"])
    assert _git(bare, "rev-parse", "refs/heads/main") == m_sha
    assert _git(bare, "rev-parse", "refs/heads/blind-test-ledger") == l_sha
    assert hashlib.sha256((_git(bare, "show", "refs/heads/blind-test-ledger:ledger_chain.jsonl") + "\n").encode()).hexdigest() == c_sha
    for bad_b in ("main", "blind-test-ledger", "other-branch"):
        with pytest.raises(ValueError, match="disallowed branch"):
            _acq(tmp_path / "bad_wt", bare, "2026-12-29T00:00:00Z", "collect-obs", t_seal, branch=bad_b)


def _extract_complete_slot_classifier() -> str:
    blk = WORKER_WF.read_text(encoding="utf-8").split("- name: Complete slot lease on blind-test-leases", 1)[1].split("python -B -m path_clite_v2.cli complete-slot", 1)[0].split("run: |", 1)[1]
    return "\n".join(ln.lstrip() for ln in blk.splitlines() if ln.strip())


def _run_workflow_lease_classifier(*, exec_outcome: str, gate_outcome: str, push_outcome: str, marker_path: Path, extra_env: dict[str, str] | None = None) -> str:
    env = {"PATH": os.environ.get("PATH", ""), "EXEC_OUTCOME": exec_outcome, "GATE_OUTCOME": gate_outcome, "PUSH_OUTCOME": push_outcome, "PATH_CLITE_V2_L7_MARKER_PATH": str(marker_path), **(extra_env or {})}
    return subprocess.run(["bash", "-c", _extract_complete_slot_classifier() + '\necho "$LEASE_STATUS"\n'], env=env, capture_output=True, text=True, check=True).stdout.strip()


@pytest.mark.parametrize("channel", ["fast", "full"])
def test_fi06_l7_empty_harvest_refusal_preserved_and_recorded_terminal(tmp_path, monkeypatch, channel):
    bare, chain_ro, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    art = tmp_path / f"art_{channel}"; paths = _paths(art); art.mkdir(parents=True, exist_ok=True)
    other_df = _fc_df([_fc_row("ecmwf_aifs_single", _ts("2026-12-28T00:00:00Z"), 24, _ts("2026-12-28T04:00:00Z"), t2m=1.2)])
    other_df.to_parquet(paths.live_forecasts_path, index=False)
    t_cut = cutoff.compute_cutoff_utc(_ts("2026-12-29T00:00:00Z"), channel)
    wave, wt = f"seal-{channel}", tmp_path / f"wt_{channel}"
    claim = _acq(wt, bare, "2026-12-29T00:00:00Z", wave, t_cut.to_pydatetime() + dt.timedelta(seconds=5))
    assert claim["acquired"] is True

    mp = tmp_path / f"l7_marker_{channel}.json"
    monkeypatch.setenv("PATH_CLITE_V2_L7_MARKER_PATH", str(mp))
    monkeypatch.setattr(cli, "utc_now", lambda: t_cut + _td(seconds=10))
    monkeypatch.setattr(shadow_engine_v2, "utc_now", lambda: t_cut + _td(seconds=10))
    with pytest.raises(RuntimeError, match="Refusing illegal L7 empty snapshot"):
        cli.main(_seal_args(art, channel, leads="6,12,24"))
    assert not paths.ledger_path.exists() and mp.is_file()
    mdoc = json.loads(mp.read_text(encoding="utf-8"))
    assert mdoc["schema_version"] == "path_clite_v221_l7_refusal_marker_v1" and mdoc["cycle_utc"] == "2026-12-29T00:00:00Z" and mdoc["cutoff_channel"] == channel and mdoc["cutoff_mode"] == "prospective_strict" and "Refusing illegal L7 empty snapshot" in mdoc["error"]
    exec_st = _run_workflow_lease_classifier(exec_outcome="failure", gate_outcome="success", push_outcome="skipped", marker_path=mp)
    assert exec_st == "failed_l7"

    part = tmp_path / f"sub_art_{channel}"; part.mkdir(parents=True, exist_ok=True); other_df.to_parquet(part / "live_forecasts_v2.parquet", index=False)
    sm = tmp_path / f"sub_l7_marker_{channel}.json"
    senv = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT / "src"), "PATH_CLITE_V2_L7_MARKER_PATH": str(sm)}
    scmd = [sys.executable, "-B", "-m", "path_clite_v2.cli", *_seal_args(part, channel, cyc="2026-12-27T00:00:00Z", leads="6,12,24")]
    p1 = subprocess.run(scmd, env=senv, capture_output=True, text=True, timeout=60)
    assert p1.returncode != 0 and "Refusing illegal L7 empty snapshot" in (p1.stderr + p1.stdout) and sm.is_file() and not (part / "ledger_chain.jsonl").exists()
    sm.unlink(); assert not sm.exists()
    p2 = subprocess.run(scmd, env=senv, capture_output=True, text=True, timeout=60)
    assert p2.returncode != 0 and sm.is_file() and not (part / "ledger_chain.jsonl").exists()
    rdoc = json.loads(sm.read_text(encoding="utf-8"))
    assert rdoc["cycle_utc"] == "2026-12-27T00:00:00Z" and rdoc["cutoff_channel"] == channel
    assert _run_workflow_lease_classifier(exec_outcome="success", gate_outcome="success", push_outcome="failure", marker_path=sm) == "failed_l7"

    assert _comp(wt, bare, "2026-12-29T00:00:00Z", wave, claim["lease_token"], exec_st, t_cut.to_pydatetime() + dt.timedelta(seconds=15), worker_run_id=9001, outcome="execute=failure,gate=success,push=skipped")["updated"] is True
    tk2 = _tick(wt, chain_ro, bare, t_cut.to_pydatetime() + dt.timedelta(minutes=5), dispatch_github=False)
    sa = next(a for a in tk2["actions"] if a["slot_key"] == f"20261229_00Z_{wave}")
    assert sa["acquired"] is False and sa["reason"] == "already_failed_l7"


def test_fi07_gespr_grib2_guard_unit_safety_completion_isolation_and_shadow_parity(tmp_path, monkeypatch):
    g2t = _make_synthetic_gespr_grib2(short_name="2t", value=1.45)
    gu10 = _make_synthetic_gespr_grib2(short_name="10u", value=0.60)
    gv10 = _make_synthetic_gespr_grib2(short_name="10v", value=0.80)
    g_df0 = _make_synthetic_gespr_grib2(short_name="2t", value=275.15, derived_forecast=0)
    g_k = _make_synthetic_gespr_grib2(short_name="2t", value=270.0)
    g_neg = _make_synthetic_gespr_grib2(short_name="2t", value=-0.5)
    lats, lons = np.array([31.5]), np.array([92.0])
    v_ok, m_ok = decode_regular_ll_grib2_message(g2t, lats, lons, expected_derived_forecast=2)
    assert v_ok[0] == pytest.approx(1.45, abs=1e-2) and m_ok["derivedForecast"] == 2 and m_ok["numberOfForecastsInEnsemble"] == 30
    with pytest.raises(ValueError, match="derivedForecast=2"):
        decode_regular_ll_grib2_message(g_df0, lats, lons, expected_derived_forecast=2)

    stns, init_ts, seen_ts, lm_hdr = _stn1(), _ts("2026-12-29T00:00:00Z"), _ts("2026-12-29T04:00:00Z"), "Tue, 29 Dec 2026 03:56:00 GMT"

    def _run_fetch(tb: bytes) -> pd.DataFrame:
        n1, n2, n3 = len(tb), len(gu10), len(gv10)
        idx = f"1:0:d=2026122900:TMP:2 m above ground:24 hour fcst:ens std dev\n2:{n1}:d=2026122900:UGRD:10 m above ground:24 hour fcst:ens std dev\n3:{n1+n2}:d=2026122900:VGRD:10 m above ground:24 hour fcst:ens std dev\n4:{n1+n2+n3}:d=2026122900:PRES:surface:24 hour fcst:ens std dev\n".encode()
        blob = tb + gu10 + gv10
        def _req(_s, _m, u, headers=None, **_k):
            assert "gespr.t00z.pgrb2a.0p50.f024" in u
            if u.endswith(".idx"): return _HR(200, idx, {"Last-Modified": lm_hdr}, u, seen_ts, "ok", "")
            m = re.match(r"bytes=(\d+)-(\d+)?", (headers or {}).get("Range", "")); assert m is not None
            s, e = int(m.group(1)), int(m.group(2)) if m.group(2) is not None else len(blob) - 1
            return _HR(206, blob[s:e+1], {"Last-Modified": lm_hdr}, u, seen_ts, "ok", "")
        monkeypatch.setattr(official_collectors, "request_with_retry", _req)
        return oc.fetch_raw_nwp_comparators(stns, init_ts, [24], models=("noaa_gefs_spr",), max_workers=1)

    df_ok = _run_fetch(g2t); assert len(df_ok) == 1; row = df_ok.iloc[0]
    assert row["model_name"] == "noaa_gefs_spr" and row["model_short"] == "G_ENS_SPR" and bool(row["is_spread"]) is True and int(row["n_members"]) == 30 and row["provenance_class"] == "official_raw_nwp" and row["missing_reason"] == "ok"
    assert row["fc_t2m_spread_c"] == pytest.approx(1.45, abs=1e-2) and pd.isna(row["forecast_t2m_c"]) and row["fc_wind_err_est_ms"] == pytest.approx(1.0, abs=1e-2)
    for col in ("forecast_t2m_c", "fc_wind_ms", "fc_wind_raw_ms", "fc_u10_ms", "fc_v10_ms", "fc_wind_dir_deg", "fc_dpt_c", "fc_rh_pct", "fc_cloud_pct", "fc_sp_hpa", "fc_tmax_c", "fc_tmin_c", "fc_extrema_window_hours"):
        assert pd.isna(row[col])
    for bn, bb in (("df0", g_df0), ("k270", g_k), ("neg", g_neg)):
        db = _run_fetch(bb); assert len(db) == 1; br = db.iloc[0]
        assert br["missing_reason"] == "decode_error" and pd.isna(br["fc_t2m_spread_c"]) and pd.isna(br["forecast_t2m_c"]) and bool(br["is_spread"]) is True, bn

    calls: list[tuple[tuple[str, ...], list[int]]] = []
    def _fp1(_s, init, leads, *, models, **_k):
        calls.append((tuple(models), list(leads)))
        return pd.DataFrame([_fc_row(m, init, lh, seen_ts, lm=seen_ts - _td(minutes=2), t2m=2.5, spr=1.45, n_members=30, source="NOAA_GEFS_AWS_S3") for m in models for lh in leads])
    monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", _fp1)
    monkeypatch.setattr(collectors_v2, "utc_now", lambda: seen_ts)
    mdf, rep = cv2.collect_cycle_forecasts_v2(init_ts, paths=_paths(tmp_path / "poll_art"), stations_df=stns, leads=[6, 24], extrema_leads=[24], models=["noaa_gefs_avg", "noaa_gefs_spr"], poll_until_utc=cutoff.compute_cutoff_utc(init_ts, "fast"), poll_interval_s=30.0, max_workers=1, resume=True)
    assert rep["poll_attempts"] == 1 and rep["stopped_reason"] == "all_complete" and [l for m, l in calls if "noaa_gefs_spr" in m] == [[6, 24]] and (mdf["model_name"] == "noaa_gefs_spr").sum() == 2

    monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda s, i, l, *, models, **k: (_ for _ in ()).throw(TimeoutError("sim")) if "noaa_gefs_spr" in models else _fp1(s, i, l, models=models))
    idf, irep = cv2.collect_cycle_forecasts_v2(init_ts, paths=_paths(tmp_path / "iso_art"), stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gefs_avg", "noaa_gefs_spr"], poll_until_utc=None, max_workers=1, resume=False)
    ar = idf.loc[idf["model_name"] == "noaa_gefs_avg"]
    assert "non_fatal_error" in irep["model_logs"]["noaa_gefs_spr"] and len(ar) == 1 and ar.iloc[0]["missing_reason"] == "ok" and ar.iloc[0]["forecast_t2m_c"] == pytest.approx(2.5)

    eng = se2.ShadowEngineV2(paths=_paths(tmp_path / "sh_art"), enable_legacy_comparators=False, enable_tp08=True, enable_ext_t2m=True, num_threads=1)
    iss_ts = cutoff.compute_cutoff_utc(init_ts, "fast") + _td(seconds=10)
    live_wo = _fc_df([_fc_row(m, init_ts, 24, seen_ts, lm=seen_ts - _td(minutes=2), t2m=t, fc_wind_ms=3.2, fc_wind_raw_ms=3.2, fc_rh_pct=45.0, fc_cloud_pct=20.0, fc_sp_hpa=650.0) for m, t in (("noaa_gfs", 1.5), ("ecmwf_aifs_single", 2.0), ("dwd_icon_global", 1.8), ("noaa_gefs_avg", 1.7))])
    live_wi = pd.concat([live_wo, _fc_df([_fc_row("noaa_gefs_spr", init_ts, 24, seen_ts, lm=seen_ts - _td(minutes=2), spr=1.45, fc_wind_err_est_ms=1.0, n_members=30)])], ignore_index=True)
    sh_wo, _, _ = eng.generate_shadow_frame(live_wo, None, cycle_utc=init_ts, cutoff_channel="fast", cutoff_mode="prospective_strict", issued_utc=iss_ts, target_leads=(24,), extrema_leads=())
    sh_wi, _, _ = eng.generate_shadow_frame(live_wi, None, cycle_utc=init_ts, cutoff_channel="fast", cutoff_mode="prospective_strict", issued_utc=iss_ts, target_leads=(24,), extrema_leads=())
    assert not sh_wo.empty and "raw_noaa_gefs_avg" in set(sh_wo["model_tag"]) and any(t.startswith("tp07_") for t in sh_wo["model_tag"]) and any(t.startswith("tp08_") for t in sh_wo["model_tag"]) and not any("spr" in str(t) for t in sh_wi["model_tag"])
    pd.testing.assert_frame_equal(sh_wo, sh_wi, check_exact=True)


def test_fi08_dual_workflow_deploy_budget_and_writer_fence(tmp_path, monkeypatch):
    stage = tmp_path / "offline_stage"
    info = dr.build_standalone_deploy_repo(stage, paths=_paths(ROOT / "artifacts" / "path_clite_v2"), mode="offline-test")
    assert info["offline_smoke_passed"] is True
    assert info["main_total_bytes"] < 23_500_000, f"Exceeded 23.5 MB target: {info['main_total_bytes']}"
    assert info["main_max_file_bytes"] < 5_000_000
    tp = set(_git(stage, "ls-tree", "-r", "--name-only", "HEAD").splitlines())
    assert _WP in tp and _CPW in tp

    repo, wpid, wp, cp, CP = _REPO, _WPID, _WP, _CPW, _CP
    _mkapi = lambda ws, cr, rs="completed": _fapi(cr, ws=ws, rs=rs)

    c_act = (0, _h(200, json.dumps({"id": 999, "path": cp, "state": "active"})), "")
    c_dis = (0, _h(200, json.dumps({"id": 999, "path": cp, "state": "disabled_manually"})), "")
    monkeypatch.setattr(deploy_repo, "_run_cmd", _mkapi("disabled_manually", c_act))
    with pytest.raises(RuntimeError, match="coordinator workflow is disabled_manually"): dr._require_writer_fence(tmp_path, "gh", {}, repo, [])
    monkeypatch.setattr(deploy_repo, "_run_cmd", _mkapi("active", c_dis))
    with pytest.raises(RuntimeError, match="production writer is disabled_manually"): dr._require_writer_fence(tmp_path, "gh", {}, repo, [])
    monkeypatch.setattr(deploy_repo, "_run_cmd", _mkapi("disabled_manually", (0, _h(200, json.dumps({"id": 999, "path": ".github/workflows/other.yml", "state": "disabled_manually"})), "")))
    with pytest.raises(RuntimeError, match="coordinator workflow is disabled_manually"): dr._require_writer_fence(tmp_path, "gh", {}, repo, [])
    for er in ((1, _h(500, '{"message":"err"}', "Err"), "500"), (1, _h(403, '{"message":"no"}', "Forb"), "403"), (1, "HTTP/2.0 4040 Weird\r\n\r\n{}", "404"), (1, "", "gh: Not Found (HTTP 404)")):
        monkeypatch.setattr(deploy_repo, "_run_cmd", _mkapi("disabled_manually", er))
        with pytest.raises(RuntimeError): dr._require_writer_fence(tmp_path, "gh", {}, repo, [], allow_missing_coordinator=True)
    c404 = (1, _h(404, '{"message":"Not Found"}', "Not Found"), "HTTP 404")
    monkeypatch.setattr(deploy_repo, "_run_cmd", _mkapi("disabled_manually", c404))
    with pytest.raises(RuntimeError, match="HTTP 404"): dr._require_writer_fence(tmp_path, "gh", {}, repo, [])
    st_out: dict[str, Any] = {}
    assert dr._require_writer_fence(tmp_path, "gh", {}, repo, [], allow_missing_coordinator=True, state_out=st_out) == "workflow_disabled" and st_out["coordinator_present"] is False
    for bj in ("null", "[]", *[json.dumps(d) for d in ({"path": cp, "state": "disabled_manually"}, *({"id": v, "path": cp, "state": "disabled_manually"} for v in (0, -1, 1.5, True, "469268109")))]):
        monkeypatch.setattr(deploy_repo, "_run_cmd", _mkapi("disabled_manually", (0, _h(200, bj), "")))
        for am in (False, True):
            with pytest.raises(RuntimeError, match="coordinator workflow is disabled_manually"): dr._require_writer_fence(tmp_path, "gh", {}, repo, [], allow_missing_coordinator=am)
    monkeypatch.setattr(deploy_repo, "_run_cmd", _mkapi("disabled_manually", c_dis))
    assert dr._require_writer_fence(tmp_path, "gh", {}, repo, []) == "workflow_disabled"


def test_fi09_staggered_cron_stdlib_and_tier2_zero_secret_payload_lint():
    cr = COORD_WF.read_text(encoding="utf-8")
    crons = re.findall(r"-\s*cron:\s*['\"]([^'\"]+)['\"]", cr)
    assert len(crons) == 3
    all_m: set[int] = set()
    for expr in crons:
        mf, *rest = expr.split(); mins = [int(x) for x in mf.split(",")]
        assert rest == ["*", "*", "*", "*"] and len(mins) == 4 and [mins[i+1] - mins[i] for i in range(3)] == [15, 15, 15] and not (all_m & set(mins))
        all_m.update(mins)
    assert all_m == {2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57} and all_m.isdisjoint({0, 5, 10, 15, 30, 45})
    assert "cancel-in-progress: false" in cr and "group: path-clite-v2-coordinator" in cr and "contents: write" in cr and "actions: write" in cr and "timeout-minutes: 5" in cr and "pip install" not in cr and "apt-get" not in cr

    wr = WORKER_WF.read_text(encoding="utf-8")
    assert re.findall(r"-\s*cron:", wr) == [] and "group: path-clite-v2-${{ github.run_id }}" in wr and "cancel-in-progress: false" in wr
    dsec = wr.split("workflow_dispatch:", 1)[1].split("permissions:", 1)[0]
    for inp in ("action", "cycle_utc", "cutoff_mode", "dry_run", "lease_token", "trigger_tier"):
        assert f"      {inp}:" in dsec
    assert "noaa_gefs_spr" in wr.split("harvest-pre-fast)", 1)[1].split(";;", 1)[0]

    exp_specs = {
        ("harvest-mosmix", 0, -1, 22, 20, 0, "fast", 25, "cutoff_minus_120s"), ("harvest-mosmix", 12, 0, 10, 20, 0, "fast", 25, "cutoff_minus_120s"),
        ("harvest-wave1", 0, 0, 3, 15, 0, "fast", 55, "cutoff_minus_120s"), ("harvest-wave1", 12, 0, 15, 15, 0, "fast", 55, "cutoff_minus_120s"),
        ("harvest-pre-fast", 0, 0, 4, 10, 0, "fast", 110, "cutoff_minus_120s"), ("harvest-pre-fast", 12, 0, 16, 10, 0, "fast", 110, "cutoff_minus_120s"),
        ("seal-fast", 0, 0, 5, 43, 30, "fast", 15, "cutoff_plus_6h"), ("seal-fast", 12, 0, 17, 43, 30, "fast", 15, "cutoff_plus_6h"),
        ("harvest-wave3a", 0, 0, 6, 45, 0, "full", 35, "cutoff_minus_120s"), ("harvest-wave3a", 12, 0, 18, 45, 0, "full", 35, "cutoff_minus_120s"),
        ("harvest-wave3b", 0, 0, 7, 35, 0, "full", 30, "cutoff_minus_120s"), ("harvest-wave3b", 12, 0, 19, 35, 0, "full", 30, "cutoff_minus_120s"),
        ("harvest-wave4", 0, 0, 8, 25, 0, "full", 90, "cutoff_minus_120s"), ("harvest-wave4", 12, 0, 20, 25, 0, "full", 90, "cutoff_minus_120s"),
        ("seal-full", 0, 0, 9, 58, 30, "full", 20, "cutoff_plus_6h"), ("seal-full", 12, 0, 21, 58, 30, "full", 20, "cutoff_plus_6h"),
        ("collect-obs", 0, 0, 1, 15, 0, "obs", 15, "daily_2355z"),
    }
    act_specs = {(s.wave, s.cycle_hour, s.open_day_offset, s.open_hour, s.open_minute, s.open_second, s.cutoff_channel, s.lease_ttl_minutes, s.close_mode) for s in co.COORDINATOR_SLOTS}
    assert len(co.COORDINATOR_SLOTS) == 17 and act_specs == exp_specs
    cwaves = {s.wave for s in co.COORDINATOR_SLOTS}
    assert cwaves == {v[0] for v in cutoff.SCHEDULE_SLOTS.values()}
    for cyc in ("2026-12-29T00:00:00Z", "2026-12-29T12:00:00Z"):
        for ch in ("fast", "full"):
            assert co.format_utc(co.compute_cutoff_utc_stdlib(cyc, ch)) == sc.format_utc_iso(cutoff.compute_cutoff_utc(cyc, ch))

    py3 = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
    probe = f"import sys; assert sys.version_info[:2]==(3,12); sys.path.insert(0,{str(ROOT/'src')!r}); import path_clite_v2.coordinator as c, path_clite_v2.cli as cli; cli.build_parser(); bad=[m for m in sys.modules if m.split('.')[0] in {{'numpy','pandas','pyarrow','requests','scipy','eccodes','lightgbm'}}]; assert not bad, bad; print(len(c.COORDINATOR_SLOTS))"
    pr = subprocess.run([py3, "-B", "-S", "-c", probe], env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=30)
    assert pr.returncode == 0 and pr.stdout.strip() == "17", pr.stderr

    spat = re.compile(r"\b(?:ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]{10,}\b")
    for fp in (TIER2_DIR / "cloudflare_worker/worker.js", TIER2_DIR / "cloudflare_worker/wrangler.toml", TIER2_DIR / "cron_job_org_17_slots.json", TIER2_DIR / "systemd_tp06_trigger.sh", TIER2_DIR / "README.md"):
        assert fp.is_file() and not spat.search(fp.read_text(encoding="utf-8"))
    js = (TIER2_DIR / "cloudflare_worker/worker.js").read_text(encoding="utf-8")
    js_slots = re.findall(r'\{\s*hour:\s*(\d+),\s*minute:\s*(\d+),\s*action:\s*"([a-z0-9-]+)",\s*cycleDayOffset:\s*(-?\d+),\s*cycleHour:\s*(\d+)\s*\}', js)
    assert len(js_slots) == 17 and {(a, int(ch)) for _, _, a, _, ch in js_slots} == {(s.wave, s.cycle_hour) for s in co.COORDINATOR_SLOTS}
    assert 'trigger_tier: "tier2_external"' in js and "env.GITHUB_PAT" in js and 'crons = ["*/5 * * * *"]' in (TIER2_DIR / "cloudflare_worker/wrangler.toml").read_text(encoding="utf-8")
    cjo = json.loads((TIER2_DIR / "cron_job_org_17_slots.json").read_text(encoding="utf-8"))
    assert len(cjo["jobs"]) == 17 and cjo["headers"]["Authorization"] == "Bearer ${GITHUB_PAT}" and cjo["required_pat_scope"]["permissions"]["actions"] == "write" and cjo["required_pat_scope"]["permissions"]["contents"] == "none"
    wkeys = {"action", "cycle_utc", "cutoff_mode", "dry_run", "lease_token", "trigger_tier"}
    assert {j["body"]["inputs"]["action"] for j in cjo["jobs"]} == cwaves
    for j in cjo["jobs"]:
        i = j["body"]["inputs"]
        assert set(i.keys()) == wkeys and i["trigger_tier"] == "tier2_external" and i["cutoff_mode"] == "prospective_strict" and i["dry_run"] == "false" and i["cycle_utc"] == ("next" if i["action"] == "harvest-mosmix" else "auto")
    sh = (TIER2_DIR / "systemd_tp06_trigger.sh").read_text(encoding="utf-8"); assert "resolve_explicit_cycle_utc" in sh
    chk_sh = f"source <(sed -n '/^resolve_explicit_cycle_utc()/,/^}}/p' {str(TIER2_DIR/'systemd_tp06_trigger.sh')!r}); echo \"$(TP_WEATHER_NOW_UTC=2026-12-29T00:05:00Z resolve_explicit_cycle_utc harvest-mosmix 00Z)\"; echo \"$(TP_WEATHER_NOW_UTC=2026-12-28T22:20:00Z resolve_explicit_cycle_utc harvest-mosmix 00Z)\"; echo \"$(TP_WEATHER_NOW_UTC=2026-12-30T00:05:00Z resolve_explicit_cycle_utc seal-full 12Z)\""
    assert subprocess.run(["bash", "-c", chk_sh], capture_output=True, text=True, check=True).stdout.splitlines() == ["2026-12-29T00:00:00Z", "2026-12-29T00:00:00Z", "2026-12-29T12:00:00Z"]


def test_r2_a01_a06_a08_a11_worker_workflow_completion_retroactive_and_guards(tmp_path):
    raw = WORKER_WF.read_text(encoding="utf-8")
    assert "id: verify_gate" in raw
    cb = raw.split("- name: Complete slot lease on blind-test-leases", 1)[1].split("- name: Upload", 1)[0]
    assert "GATE_OUTCOME: ${{ steps.verify_gate.outcome }}" in cb and "|| true" not in cb and "$PATH_CLITE_V2_L7_MARKER_PATH" in cb
    nm, hm = tmp_path / "absent.json", tmp_path / "present.json"
    hm.write_text('{"error":"Refusing illegal L7 empty snapshot"}\n', encoding="utf-8")
    for eo, go, po, mp, exp in (("success", "success", "success", nm, "completed"), ("success", "failure", "skipped", nm, "failed_transient"), ("success", "success", "skipped", nm, "failed_transient"), ("success", "success", "failure", nm, "failed_transient"), ("success", "success", "failure", hm, "failed_l7")):
        assert _run_workflow_lease_classifier(exec_outcome=eo, gate_outcome=go, push_outcome=po, marker_path=mp) == exp
    assert 'if [[ "$ACTION" != "verify" && "$DRY_RUN" != "true" && "$MODE" == "prospective_strict" ]]; then' in raw
    assert "runner.temp" not in raw.split("steps:", 1)[0]
    db = raw.split("id: dispatch", 1)[1].split("- name: Install pure-CPU", 1)[0]
    assert 'PATH_CLITE_V2_L7_MARKER_PATH="${RUNNER_TEMP:?RUNNER_TEMP must be set}/path_clite_v2_l7_marker.json"' in db and 'echo "PATH_CLITE_V2_L7_MARKER_PATH=${PATH_CLITE_V2_L7_MARKER_PATH}" >> "$GITHUB_ENV"' in db
    assert 'rm -f "$PATH_CLITE_V2_L7_MARKER_PATH"' in raw.split("<<'SEAL'", 1)[1].split("\n          SEAL", 1)[0]
    pb = raw.split("id: push_ledger", 1)[1].split("- name: Complete slot lease", 1)[0]
    assert "--mode publish_fence" in pb and "check_publish_fence" in pb.split("commit_ledger_changes() {", 1)[1].split("\n          }", 1)[0]
    plb = pb.split("for attempt in 1 2 3 4 5; do", 1)[1].split("if git push origin blind-test-ledger; then", 1)[0]
    assert "check_publish_fence" in plb and 'if [ "$attempt" -gt 1 ]' not in plb and pb.count("check_publish_fence") >= 4
    assert '-a "$GITHUB_STEP_SUMMARY"' in raw
    for v in ("CLAIM_JSON", "VERIFY_JSON", "FENCE_JSON"):
        assert f'tee "${v}" -a ' not in raw and f'tee "${v}" | tee -a "$GITHUB_STEP_SUMMARY"' in raw
    hb = raw.split("id: execute", 1)[1].split("id: verify_gate", 1)[0].split('if [[ "$ACTION" == harvest-* ]]; then', 1)[1]
    assert "--mode publish_fence" in hb and hb.index("--mode publish_fence") < hb.index("refresh forecasts")
    for blk in (raw.split("- name: Upload 90-Day Redundancy Artifacts", 1)[1].split("- name: Optional", 1)[0], raw.split("- name: Optional Zero-Secret-Hardcoded Google Drive Mirror", 1)[1]):
        assert "steps.execute.outcome == 'success'" in blk and "steps.lease_verify.outputs.proceed == 'true'" in blk


def test_r2_a02_a08a_f4_lease_expiry_renewal_worker_binding_publish_fence_and_immutability(tmp_path, monkeypatch):
    bare, _, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    wt, cyc = tmp_path / "wt", "2026-12-29T00:00:00Z"
    ticks = iter([_utc(2026, 12, 29, 5, 42, 59), _utc(2026, 12, 29, 5, 43, 1)])
    rc = _acq(wt, bare, cyc, "harvest-wave1", lambda: next(ticks))
    assert rc["acquired"] is False and rc["reason"] == "missed_cutoff_pre_lease"

    cl = _acq(wt, bare, cyc, "harvest-wave1", _utc(2026, 12, 29, 3, 15), coordinator_run_id=101)
    assert cl["acquired"] is True; tok = cl["lease_token"]
    ev = _ver(wt, bare, cyc, "harvest-wave1", tok, _utc(2026, 12, 29, 4, 10, 1), worker_run_id=501)
    assert ev["proceed"] is False and ev["status"] == "lease_expired"
    ov = _ver(wt, bare, cyc, "harvest-wave1", tok, _utc(2026, 12, 29, 3, 20), worker_run_id=501)
    doc = _read_remote_lease(bare, "20261229_00Z_harvest-wave1")
    assert ov["proceed"] is True and ov["status"] == "verified" and doc["worker_run_id"] == 501 and doc["lease_expires_utc"] == "2026-12-29T04:15:00Z"
    rb = _ver(wt, bare, cyc, "harvest-wave1", tok, _utc(2026, 12, 29, 3, 21), worker_run_id=502)
    assert rb["proceed"] is False and rb["status"] == "worker_run_id_conflict"
    pf1 = _ver(wt, bare, cyc, "harvest-wave1", tok, _utc(2026, 12, 29, 4, 14, 59), worker_run_id=501, mode="publish_fence")
    assert pf1["proceed"] is True and pf1["status"] == "publish_fence_ok"
    pf2 = _ver(wt, bare, cyc, "harvest-wave1", tok, _utc(2026, 12, 29, 4, 14, 59), worker_run_id=502, mode="publish_fence")
    assert pf2["proceed"] is False and pf2["status"] == "worker_run_id_conflict"
    pf3 = _ver(wt, bare, cyc, "harvest-wave1", tok, _utc(2026, 12, 29, 4, 15, 1), worker_run_id=501, mode="publish_fence")
    assert pf3["proceed"] is False and pf3["status"] == "lease_expired"
    c1 = _comp(wt, bare, cyc, "harvest-wave1", tok, "completed", _utc(2026, 12, 29, 3, 25), worker_run_id=502)
    assert c1["updated"] is False and c1["reason"] == "worker_run_id_conflict"
    assert _comp(wt, bare, cyc, "harvest-wave1", tok, "completed", _utc(2026, 12, 29, 3, 25), worker_run_id=501)["updated"] is True
    c3 = _comp(wt, bare, cyc, "harvest-wave1", tok, "completed", _utc(2026, 12, 29, 3, 26), worker_run_id=501)
    assert c3["updated"] is False and c3["reason"] == "already_terminal_same"
    c4 = _comp(wt, bare, cyc, "harvest-wave1", tok, "failed_transient", _utc(2026, 12, 29, 3, 26), worker_run_id=501)
    assert c4["updated"] is False and c4["reason"] == "terminal_state_immutable"
    assert _read_remote_lease(bare, "20261229_00Z_harvest-wave1")["status"] == "completed"


def test_r2_a03_p02_staged_initial_coordinator_install_and_branch_lock_no_bypass(tmp_path, monkeypatch):
    repo = _REPO
    wd = {"id": 469268108, "path": _WP, "state": "disabled_manually"}
    ca = {"id": 469268109, "path": _CPW, "state": "active"}
    for wp, cp, m in (({**wd, "state": "active"}, {**ca, "state": "disabled_manually"}, "production writer"), (wd, ca, "coordinator workflow")):
        rep = iter([{"lock_branch": {"enabled": True}}, wp, cp, [{"total_count": 0, "workflow_runs": []}]])
        monkeypatch.setattr(deploy_repo, "_checked", lambda *a, **k: json.dumps(next(rep)))
        with pytest.raises(RuntimeError, match=m): dr._require_writer_fence(tmp_path, "gh", {}, repo, [])
    monkeypatch.undo()
    calls: list[list[str]] = []
    h404, h200 = _h(404, '{"message":"Not Found"}', "Not Found"), _h(200, json.dumps(ca))
    seq = iter([_CP([], 1, h404, "404"), _CP([], 0, h200, ""), _CP([], 0, "", "")])
    monkeypatch.setattr(deploy_repo, "_run_cmd", lambda c, **_k: (calls.append(list(c)), next(seq))[1])
    log: list[dict[str, Any]] = []
    out = dr._disable_newly_indexed_coordinator(tmp_path, "gh", {}, repo, log, poll_attempts=3, poll_sleep_s=0.0)
    assert out["id"] == 469268109 and any("-i" in c and c[-1].endswith("path_clite_v2_coordinator.yml") for c in calls) and any("-X" in c and "PUT" in c and c[-1].endswith("/workflows/469268109/disable") for c in calls) and any(e["step"] == "disable_newly_indexed_coordinator" and e["rc"] == 0 for e in log)
    monkeypatch.setattr(deploy_repo, "_run_cmd", lambda c, **_k: _CP(c, 1, h404, "404"))
    with pytest.raises(RuntimeError, match="not indexed"): dr._disable_newly_indexed_coordinator(tmp_path, "gh", {}, repo, [], poll_attempts=2, poll_sleep_s=0.0)


def test_r2_f1_f3_a04_a05_a07_git_guards_lower_bound_infra_errors_and_dispatch_recovery(tmp_path, monkeypatch, capsys):
    bare, chain_ro, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path); wt = tmp_path / "wt"
    for ba in (["push", "origin", "+HEAD:refs/heads/blind-test-leases"], ["push", "origin", ":refs/heads/blind-test-leases"], ["push", "-fu", "origin", "HEAD:refs/heads/blind-test-leases"], ["push", "-d", "origin", "blind-test-leases"], ["push", "--delete", "origin", "blind-test-leases"], ["push", "--mirror", "origin"], ["push", "--prune", "origin", "HEAD:refs/heads/blind-test-leases"], ["push", "--all", "origin"], ["push", "--tags", "origin"], ["-c", "http.sslVerify=false", "push", "--force", "origin", "HEAD:refs/heads/blind-test-leases"], ["-C", str(tmp_path), "push", "-f", "origin", "HEAD:refs/heads/blind-test-leases"], ["push", "origin", "HEAD:refs/heads/main"], ["push", "origin", "HEAD:refs/heads/blind-test-ledger"]):
        with pytest.raises(RuntimeError, match="Force-push is strictly forbidden"): co._run_git(ba, cwd=tmp_path)
    for bb in (" blind-test-leases ", "\tblind-test-leases\n", "main", "blind-test-ledger"):
        with pytest.raises(ValueError, match="disallowed branch"): co._validate_lease_branch(bb)
    sc = co._sanitize_error_text("Authorization: token super_secret_999 failed")
    assert "super_secret_999" not in sc and "Authorization: token ***" in sc
    for cyc, wv, nw in (("2026-12-29T12:00:00Z", "harvest-mosmix", "2026-12-29T00:05:00Z"), ("2099-01-01T00:00:00Z", "harvest-wave1", "2026-12-29T12:00:00Z"), ("2026-12-29T12:00:00Z", "harvest-wave1b", "2026-12-29T11:59:59Z")):
        ok, rsn, _ = co.check_cutoff_window(cyc, wv, now_utc=nw, phase="pre_lease")
        assert ok is False and rsn == "before_harvest_window"
    assert co._is_cas_ref_contention("remote: error: cannot lock ref 'refs/heads/blind-test-leases': is at a403b9c but expected 0000000\n ! [rejected] HEAD -> blind-test-leases (non-fast-forward)") is True
    for im in ("remote: Permission denied to bot.\nfatal: unable to access ... The requested URL returned error: 403", "error: RPC failed; HTTP 500 curl 22 The requested URL returned error: 500\nerror: failed to push some refs", "fatal: could not resolve host: github.com"):
        assert co._is_cas_ref_contention(im) is False
    monkeypatch.setattr(coordinator, "_commit_and_cas_push", lambda *_a, **_k: (False, "fatal: unable to access ... The requested URL returned error: 403"))
    rc_cl = cli.main(["claim-slot", "--leases-dir", str(wt), "--remote-url", str(bare), "--cycle-utc", "2026-12-29T12:00:00Z", "--wave", "harvest-wave1", "--now-utc", "2026-12-29T15:20:00Z", "--max-retries", "1"])
    cj = _jout(capsys); assert rc_cl == 1 and cj["infra_error"] is True and cj["reason"] == "infra_error"; monkeypatch.undo()
    tu = _tick(wt, chain_ro, bare, _utc(2026, 12, 29, 15, 20), dispatch_github=True, dispatcher=lambda **_k: (_ for _ in ()).throw(TimeoutError("timed out")))
    assert tu["dispatch_failed_count"] >= 1 and tu["dispatch_delivery_uncertain_count"] >= 1 and next(a for a in tu["actions"] if a["slot_key"] == "20261229_12Z_harvest-wave1")["dispatch_delivery_uncertain"] is True and _read_remote_lease(bare, "20261229_12Z_harvest-wave1")["status"] == "claimed"
    monkeypatch.setattr(coordinator, "dispatch_github_workflow", lambda **_k: (_ for _ in ()).throw(co.GitHubDispatchHTTPError(422, "workflow disabled")))
    monkeypatch.setattr(coordinator, "complete_slot_lease", lambda *_a, **_k: {"updated": False, "reason": "cas_contention_exhausted", "infra_error": False})
    rc_t = cli.main(["coordinator-tick", "--leases-dir", str(wt), "--ledger-chain", str(chain_ro), "--remote-url", str(bare), "--now-utc", "2026-12-29T16:15:00Z", "--dispatch-github"])
    to = _jout(capsys); assert rc_t == 1 and to["dispatch_failed_count"] >= 1 and to["dispatch_recovery_failed_count"] >= 1
    assert cli.main(["complete-slot", "--leases-dir", str(wt), "--remote-url", str(bare), "--cycle-utc", "2026-12-29T12:00:00Z", "--wave", "harvest-wave1", "--lease-token", "a" * 32, "--status", "completed", "--now-utc", "2026-12-29T15:25:00Z"]) == 1


def test_r2_b01_p01_b06_gespr_grib2_field_step_init_units_inf_nan_and_mirror_failover(monkeypatch):
    from tp07_eval.official_pp.http_utils import validate_single_grib2_message
    v2t = _make_synthetic_gespr_grib2(short_name="2t", value=1.45)
    w10u = _make_synthetic_gespr_grib2(short_name="10u", value=0.625)
    bads = [w10u, _make_synthetic_gespr_grib2(short_name="2t", value=1.45, level_override=10), _make_synthetic_gespr_grib2(short_name="2t", value=1.45, step_hours=0), _make_synthetic_gespr_grib2(short_name="2t", value=1.45, data_date=20261228), _make_synthetic_gespr_grib2(short_name="2t", value=1.45, data_time=1200), _make_synthetic_gespr_grib2(short_name="2t", value=1.45, n_members=20), _make_synthetic_gespr_grib2(short_name="2t", value=1.45, step_type_override="avg")]
    lats, lons, it = np.array([31.5]), np.array([92.0]), _ts("2026-12-29T00:00:00Z")
    with pytest.raises(ValueError, match="Truncated or corrupt GRIB2 message"): validate_single_grib2_message(v2t + w10u)
    okv, okm = decode_regular_ll_grib2_message(v2t, lats, lons, expected_derived_forecast=2)
    oc._validate_gespr_decoded("2t", okv, okm, valid_mask=np.array([True]), expected_lead_h=24, expected_init_utc=it, expected_n_members=30)
    for bm_bytes in bads:
        bv, bm = decode_regular_ll_grib2_message(bm_bytes, lats, lons, expected_derived_forecast=2)
        with pytest.raises(ValueError, match="GEFS gespr"): oc._validate_gespr_decoded("2t", bv, bm, valid_mask=np.array([True]), expected_lead_h=24, expected_init_utc=it, expected_n_members=30)
    for bv in (np.array([np.nan]), np.array([np.inf]), np.array([-np.inf]), np.array([1.45, np.inf])):
        with pytest.raises(ValueError, match="non-finite"): oc._validate_gespr_decoded("2t", bv, okm, expected_lead_h=24, expected_init_utc=it, expected_n_members=30)
    with pytest.raises(ValueError, match="non-empty"): oc._validate_gespr_decoded("2t", okv, {})
    with pytest.raises(ValueError, match="integral"): oc._validate_gespr_decoded("2t", okv, {**okm, "derivedForecast": 2.5})
    with pytest.raises(ValueError, match="units"): oc._validate_gespr_decoded("2t", okv, {**okm, "units": "m s**-1"})

    seen, lm = _ts("2026-12-29T04:00:00Z"), "Tue, 29 Dec 2026 03:56:00 GMT"
    idx = f"1:0:d=2026122900:TMP:2 m above ground:24 hour fcst:ens std dev\n2:{len(v2t)}:d=2026122900:PRES:surface:24 hour fcst:ens std dev\n".encode()
    m0 = f"{oc.NOAA_GEFS_MIRRORS[0][1]}/gefs.20261229/00/atmos/pgrb2ap5/gespr.t00z.pgrb2a.0p50.f024"
    m1 = f"{oc.NOAA_GEFS_MIRRORS[1][1]}/gefs.20261229/00/atmos/pgrb2ap5/gespr.t00z.pgrb2a.0p50.f024"
    hits: list[str] = []
    def _fo(_s, _m, u, **_k):
        if u.endswith(".idx"): return _HR(200, idx, {"Last-Modified": lm}, u, seen, "ok", "")
        hits.append(u)
        return _HR(200, v2t + w10u, {"Last-Modified": lm}, u, seen, "ok", "") if u == m0 else _HR(206, v2t, {"Last-Modified": lm}, u, seen, "ok", "")
    monkeypatch.setattr(official_collectors, "request_with_retry", _fo)
    df = oc.fetch_raw_nwp_comparators(_stn1(), it, [24], models=("noaa_gefs_spr",), max_workers=1)
    assert m0 != m1 and len(hits) == 2 and hits[0] != hits[1] and hits == [m0, m1] and df.iloc[0]["missing_reason"] == "ok" and df.iloc[0]["fc_t2m_spread_c"] == pytest.approx(1.45, abs=1e-2)


@pytest.mark.parametrize("channel", ["fast", "full"])
def test_r2_b02_spread_rows_never_alter_l7_empty_snapshot_authorization(tmp_path, channel):
    it = _ts("2026-12-29T00:00:00Z"); tc = cutoff.compute_cutoff_utc(it, channel)
    tok, tlate, tiss = tc - _td(minutes=10), tc + _td(minutes=5), tc + _td(minutes=10)
    cases = [
        ("late_avg_only", [_fc_row("noaa_gefs_avg", it, 24, tlate, lm=tlate, t2m=1.5, n_members=30)], True, ["noaa_gefs_avg"]),
        ("late_avg_timely_spr", [_fc_row("noaa_gefs_avg", it, 24, tlate, lm=tlate, t2m=1.5, n_members=30), _fc_row("noaa_gefs_spr", it, 24, tok, lm=tok, n_members=30)], True, ["noaa_gefs_avg"]),
        ("late_avg_failed_spr", [_fc_row("noaa_gefs_avg", it, 24, tlate, lm=tlate, t2m=1.5, n_members=30), _fc_row("noaa_gefs_spr", it, 24, tok, lm=pd.NaT, reason="timeout", n_members=30)], True, ["noaa_gefs_avg"]),
        ("late_spr_only", [_fc_row("noaa_gefs_spr", it, 24, tlate, lm=tlate, n_members=30)], False, []),
    ]
    for cn, rows, ok_s, exc in cases:
        df = _fc_df(rows); gate = cutoff.apply_cutoff_gate(df, it, channel, "prospective_strict")
        assert gate.models_included == [] and gate.models_excluded_cutoff == exc and gate.models_missing_other == [], cn
        if any(r["is_spread"] for r in rows):
            assert "noaa_gefs_spr" in gate.spread_models_audit and gate.per_model_audit["noaa_gefs_spr"]["is_spread_diagnostic"] is True
        art = tmp_path / f"b02_{channel}_{cn}"; paths = _paths(art)
        eng = se2.ShadowEngineV2(paths=paths, enable_legacy_comparators=False, enable_tp08=False, enable_ext_t2m=False)
        if ok_s:
            res = eng.seal_cutoff(df, None, cycle_utc=it, cutoff_channel=channel, cutoff_mode="prospective_strict", issued_utc=tiss, target_leads=(24,), extrema_leads=(), require_live_input_for_prospective=True)
            ver = ledger.verify_ledger_chain(paths.ledger_path, base_dir=art, raise_on_error=True)
            assert res["ledger_entry"]["snapshot_rows"] == 0 and paths.ledger_path.is_file() and ver.valid is True and "noaa_gefs_spr" not in ver.entries[-1]["models_excluded_cutoff"]
        else:
            with pytest.raises(RuntimeError, match="Refusing illegal L7 empty snapshot"):
                eng.seal_cutoff(df, None, cycle_utc=it, cutoff_channel=channel, cutoff_mode="prospective_strict", issued_utc=tiss, target_leads=(24,), extrema_leads=(), require_live_input_for_prospective=True)
            assert not paths.ledger_path.exists()

    from path_clite_v2.registry import ShadowModelRegistry
    reg = ShadowModelRegistry.load(BUNDLE / "registry" / "model_registry.json")
    ba = tmp_path / f"b02_ledger_{channel}"; ba.mkdir(parents=True, exist_ok=True)
    sr = ledger.write_immutable_snapshot(sc.empty_df_for_schema(sc.SHADOW_FORECASTS_V2_SCHEMA), ba / "snapshots", cycle_utc=it, cutoff_channel=channel, cutoff_mode="prospective_strict")
    with pytest.raises(sc.LedgerIntegrityError, match="diagnostic-only spread model"):
        ledger.append_ledger_entry(ba / "ledger_chain.jsonl", base_dir=ba, snapshot_result=sr, cycle_utc=it, cutoff_channel=channel, cutoff_mode="prospective_strict", issued_utc=tiss, target_vars=[], leads_hours=[], models_included=[], models_excluded_cutoff=["noaa_gefs_spr"], models_missing_other=[], models_partially_excluded_cutoff={}, tp07_bundle_sha256="a" * 64, tp07_dual_head_bundle_sha256=reg.ledger_bundle_map()["tp07_round1"], tp07_ext_t2m_bundle_sha256=reg.ledger_bundle_map()["tp07_ext_t2m"], registered_model_bundles_sha256=reg.ledger_bundle_map(), ledger_schema_version=ledger.LEDGER_V2)


def test_r2_b03_gespr_post_point_ordering_isolated_normalization_and_nonblocking_budget(tmp_path, monkeypatch):
    stns, it, seen = _stn1(), _ts("2026-12-29T00:00:00Z"), _ts("2026-12-29T04:00:00Z")
    tc = cutoff.compute_cutoff_utc(it, "fast")
    _okf = lambda m, ls, r="ok": _fc_df([_fc_row(m, it, lh, seen, reason=r, spr=1.1) for lh in ls])
    order: list[str] = []
    monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda _s, _i, ls, *, models, **_k: (order.append(models[0]), "not_a_dataframe" if models[0] == "noaa_gefs_spr" else _okf(models[0], ls))[1])
    monkeypatch.setattr(collectors_v2, "fetch_noaa_aigfs", lambda _s, _i, ls, **_k: (order.append("noaa_aigfs"), _okf("noaa_aigfs", ls))[1])
    monkeypatch.setattr(collectors_v2, "fetch_dwd_icon_global", lambda _s, _i, ls, **_k: (order.append("dwd_icon_global"), _okf("dwd_icon_global", ls))[1])
    monkeypatch.setattr(collectors_v2, "utc_now", lambda: seen); monkeypatch.setattr(cv2.time, "sleep", lambda _s: None)
    df1, r1 = cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / "b03_order"), stations_df=stns, leads=[24], extrema_leads=[], models="wave1", poll_until_utc=tc, poll_interval_s=1.0, max_workers=1, resume=True)
    assert order[-1] == "noaa_gefs_spr" and set(order[:-1]) == {"noaa_gfs", "noaa_gefs_avg", "noaa_aigfs", "dwd_icon_global"} and "non_fatal_error" in r1["model_logs"]["noaa_gefs_spr"] and r1["poll_attempts"] == 1 and r1["stopped_reason"] == "all_point_models_complete" and set(df1.loc[df1["missing_reason"] == "ok", "model_name"]) == {"noaa_gfs", "noaa_gefs_avg", "noaa_aigfs", "dwd_icon_global"}

    c404 = {"n": 0}
    monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda _s, _i, ls, *, models, **_k: (c404.__setitem__("n", c404["n"] + 1), _okf(models[0], ls, "http_404_not_published"))[1])
    _, r2 = cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / "b03_404"), stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gefs_spr"], poll_until_utc=tc, poll_interval_s=1.0, max_workers=1, resume=True)
    assert c404["n"] == 2 and r2["stopped_reason"] == "max_transient_retries_exhausted"

    cdec = {"n": 0}
    monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda _s, _i, ls, *, models, **_k: (cdec.__setitem__("n", cdec["n"] + 1), _okf(models[0], ls, "decode_error"))[1])
    cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / "b03_dec"), stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gefs_spr"], poll_until_utc=tc, poll_interval_s=1.0, max_workers=1, resume=True)
    assert cdec["n"] == 1

    monkeypatch.setattr(collectors_v2, "utc_now", lambda: tc - _td(seconds=125))
    _, r4 = cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / "b03_margin"), stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gefs_spr"], poll_until_utc=tc, poll_interval_s=1.0, max_workers=1, resume=True)
    assert r4["model_logs"]["noaa_gefs_spr"].get("skipped_reason") == "deadline_safety_margin"


def test_r3_fix13_stage_main_refuses_protected_source_roots(tmp_path):
    er, lr, ereg, etp, swc, eart = (tmp_path / n for n in ("fake_eroot", "fake_lroot", "ext_registry", "ext_tp07_round1", "stage_containing_csv", "ext_artifacts"))
    ecsv, eoff = swc / "bundle/static/master_stations.csv", tmp_path / "offline_ledger_in/ledger_chain.jsonl"
    sentinels = [er / "src/path_clite_v2/sentinel.py", er / "tests/test_sentinel.py", er / ".github/workflows/path_clite_v2_blind_test.yml", er / "bundle/registry/model_registry.json", lr / "src/tp07/sentinel.py", ereg / "model_registry.json", etp / "model.txt.gz", ecsv, eart / "ledger_chain.jsonl", eart / "snapshots/snap.parquet", eoff]
    for sp in sentinels: sp.parent.mkdir(parents=True, exist_ok=True); sp.write_text(f"sentinel:{sp.name}\n", encoding="utf-8")
    cfg = dataclasses.replace(sc.resolve_paths(artifacts_dir=eart, bundle_dir=er / "bundle", seed_dir=er / "bundle/seed"), registry_dir=ereg, tp07_round1_dir=etp, master_stations_csv=ecsv)
    sym = tmp_path / "symlink_to_ext_art"; sym.symlink_to(eart)
    for d in (er, lr, er / "src", er.parent, ereg, etp, swc, ecsv.parent, eart, cfg.snapshots_dir, cfg.verification_dir, eoff.parent, sym, ROOT):
        with pytest.raises(RuntimeError, match="Refusing to stage into protected source root"): dr._stage_main(d, cfg, er, lr, extra_input_paths=[eoff])
    with pytest.raises(PermissionError, match="Write blocked"): dr._stage_main(Path("/home/antigravity/tp_weather_07"), cfg, er, lr)
    for sp in sentinels:
        assert sp.is_file() and sp.read_text(encoding="utf-8") == f"sentinel:{sp.name}\n"


def _load_yaml_str(text: str) -> Any:
    try:
        import yaml  # type: ignore[import-not-found]
        return yaml.safe_load(text)
    except ModuleNotFoundError:
        return json.loads(subprocess.run(["/usr/bin/python3", "-B", "-c", "import json,sys,yaml; print(json.dumps(yaml.safe_load(sys.stdin.read())))"], input=text, capture_output=True, text=True, check=True, timeout=20).stdout)


def _make_local_upgrade_origin(remote: Path, monkeypatch, *, coord_yaml: str | None = None) -> tuple[Path, dict[str, Any]]:
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file"); monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    for r in ("AUTHOR", "COMMITTER"): monkeypatch.setenv(f"GIT_{r}_NAME", "Offline"); monkeypatch.setenv(f"GIT_{r}_EMAIL", "test@example.invalid")
    remote.mkdir(parents=True, exist_ok=True); _git(remote, "init", "-b", "main")
    if coord_yaml is None:
        _git(remote, "commit", "--allow-empty", "-m", "v1")
    else:
        wf = remote / _CPW; wf.parent.mkdir(parents=True, exist_ok=True); wf.write_text(coord_yaml, encoding="utf-8")
        _git(remote, "add", _CPW); _git(remote, "commit", "-m", "v1_coord")
    _git(remote, "checkout", "-b", "blind-test-ledger")
    it = _ts("2026-12-27T00:00:00Z")
    snap = ledger.write_immutable_snapshot(sc.empty_df_for_schema(sc.SHADOW_FORECASTS_V2_SCHEMA), remote / "snapshots", cycle_utc=it, cutoff_channel="fast", cutoff_mode="prospective_strict")
    ent = ledger.append_ledger_entry(remote / "ledger_chain.jsonl", snapshot_result=snap, cycle_utc=it, cutoff_channel="fast", cutoff_mode="prospective_strict", issued_utc=cutoff.compute_cutoff_utc(it, "fast") + _td(seconds=2), models_included=[], models_excluded_cutoff=["ecmwf_aifs_single"], models_missing_other=[], target_vars=[], leads_hours=[], tp07_bundle_sha256=sc.FROZEN_TP07_DIR_BUNDLE_SHA256, tp07_dual_head_bundle_sha256=sc.FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256, tp07_ext_t2m_bundle_sha256=sc.FROZEN_TP07_EXT_T2M_BUNDLE_SHA256)[0]
    _git(remote, "add", "ledger_chain.jsonl", "snapshots"); _git(remote, "commit", "-m", "floor")
    anc = (0, ent["entry_sha256"])
    for a, v in (("SEQ20_LIVE_ANCHOR_SEQ", anc[0]), ("SEQ20_LIVE_ANCHOR_ENTRY_SHA256", anc[1]), ("PRODUCTION_FLOOR_ANCHORS", [anc]), ("_smoke_test", lambda *a, **k: {}), ("_resolve_gh_executable", lambda: "offline-gh")):
        monkeypatch.setattr(deploy_repo, a, v)
    return remote, ent


def test_r4_a_p0_01_github_actions_expression_context_lint():
    rre = re.compile(r"\$\{\{[^}]*\brunner\.", re.IGNORECASE)
    def _scan(obj: Any, where: str) -> None:
        if isinstance(obj, str): assert not rre.search(obj), f"{where}: {obj!r}"
        elif isinstance(obj, dict):
            for k, v in obj.items(): _scan(v, f"{where}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj): _scan(v, f"{where}[{i}]")
    for wp in (WORKER_WF, COORD_WF):
        doc = _load_yaml_str(wp.read_text(encoding="utf-8")); assert isinstance(doc, dict)
        for tk in ("env", "concurrency", "name"):
            if tk in doc: _scan(doc[tk], f"{wp.name}:{tk}")
        for jid, j in (doc.get("jobs") or {}).items():
            for jk in ("env", "if", "name", "outputs", "runs-on"):
                if jk in j: _scan(j[jk], f"{wp.name}:jobs.{jid}.{jk}")
    idoc = _load_yaml_str(dr._INERT_COORDINATOR_BOOTSTRAP_YAML)
    ob = idoc.get("on") if "on" in idoc else idoc.get("true") or idoc.get(True)
    assert isinstance(ob, dict) and "schedule" not in ob and "workflow_dispatch" in ob and idoc["permissions"] == {"contents": "read"}
    _scan(idoc, "inert_bootstrap")


@pytest.mark.parametrize("fail_mode", ["poll_timeout", "poll_http_500", "disable_put_fail"])
def test_r4_a_p0_02_inert_bootstrap_fails_closed_before_scheduled_push(tmp_path, monkeypatch, fail_mode):
    remote, entry = _make_local_upgrade_origin(tmp_path / "origin", monkeypatch)
    monkeypatch.setattr(dr.time, "sleep", lambda _s: None)
    run, pc, CP = dr._run_cmd, {"n": 0}, _CP
    def _loc(c, **kw):
        if c[0] == "git":
            if c[1] == "clone": c = [*c[:-2], str(remote), "."]
            if c[1] == "push": pc["n"] += 1
            return run(c, **kw)
        u = c[-1]
        if u.endswith("/protection"): return CP(c, 1, "", "HTTP 403")
        if u.endswith("/actions/workflows/469268108"): return CP(c, 0, json.dumps({"id": 469268108, "path": _WP, "state": "disabled_manually"}), "")
        if u.endswith("/actions/workflows/path_clite_v2_coordinator.yml"):
            if pc["n"] == 0 or fail_mode == "poll_timeout": return CP(c, 1, _h(404, '{"message":"Not Found"}', "Not Found"), "404")
            if fail_mode == "poll_http_500": return CP(c, 1, _h(500, '{"message":"boom"}', "Err"), "500")
            return CP(c, 0, _h(200, json.dumps({"id": 469268109, "path": _CPW, "state": "active"})), "")
        if u.endswith("/actions/workflows/469268109/disable"): return CP(c, 1, _h(500, '{"message":"disable failed"}', "Err"), "500")
        return CP(c, 0, '[{"total_count":0,"workflow_runs":[]}]' if u.endswith("per_page=100") else "", "")
    monkeypatch.setattr(deploy_repo, "_run_cmd", _loc)
    with pytest.raises(RuntimeError):
        dr.upgrade_production_repo(tmp_path / f"stage_{fail_mode}", push_main=True, allow_production_upgrade=True, trusted_anchor_seq=0, trusted_anchor_sha256=entry["entry_sha256"])
    rc = _git(remote, "show", f"refs/heads/main:{_CPW}")
    assert pc["n"] == 1 and "schedule:" not in rc and "actions: write" not in rc and "contents: read" in rc


def test_r4_a_p2_01_branch_lock_reporting_alignment(tmp_path, monkeypatch):
    remote, entry = _make_local_upgrade_origin(tmp_path / "origin_bl", monkeypatch)
    run, CP = dr._run_cmd, _CP
    def _loc(c, **kw):
        if c[0] == "git": return run([*c[:-2], str(remote), "."] if c[1] == "clone" else c, **kw)
        u = c[-1]
        if u.endswith("/protection"): return CP(c, 0, '{"lock_branch":{"enabled":true}}', "")
        if u.endswith("/actions/workflows/469268108"): return CP(c, 0, json.dumps({"id": 469268108, "path": _WP, "state": "disabled_manually"}), "")
        if u.endswith("/actions/workflows/path_clite_v2_coordinator.yml"): return CP(c, 0, f"HTTP/2.0 200 OK\r\n\r\n{json.dumps({'id': 469268109, 'path': _CPW, 'state': 'disabled_manually'})}", "")
        if u.endswith("per_page=100"): return CP(c, 0, '[{"total_count":0,"workflow_runs":[]}]', "")
        assert c[1:] == ["auth", "status"]; return CP(c, 0, "", "")
    monkeypatch.setattr(deploy_repo, "_run_cmd", _loc)
    rep = dr.upgrade_production_repo(tmp_path / "stage_bl", push_main=True, allow_production_upgrade=True, trigger_dispatch=True, trusted_anchor_seq=0, trusted_anchor_sha256=entry["entry_sha256"])
    idx = {w["path"]: w for w in rep["workflows_indexed"]}
    assert rep["writer_fence"] == "branch_lock" and rep["workflow_registered"] is True and rep["workflow_state"] == "disabled_manually" and rep["workflow_dispatch_deferred"] is True and rep["workflow_dispatch_triggered"] is False
    assert idx[_WP] == {"id": 469268108, "path": _WP, "state": "disabled_manually"}
    assert idx[_CPW] == {"id": 469268109, "path": _CPW, "state": "disabled_manually"}
    assert cli._deployment_succeeded(rep, push_requested=True, dispatch_requested=True)


def test_r4_a_p1_01_02_03_05_06_coordinator_hardening(tmp_path, monkeypatch, capsys):
    bare, chain_ro, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    wt, t0 = tmp_path / "coord_wt", _utc(2026, 12, 29, 15, 20)
    for bg in (["push", "--signed", "--force", "origin", "HEAD:refs/heads/blind-test-leases"], ["push", "--recurse-submodules", "-f", "origin", "HEAD:refs/heads/blind-test-leases"], ["push", "--verbose", "origin", "HEAD:refs/heads/blind-test-leases"], ["push", "--unknown-flag", "origin", "HEAD:refs/heads/blind-test-leases"], ["-c", "alias.x=push --force", "x", "origin", "HEAD:refs/heads/blind-test-leases"], ["--git-dir=/tmp", "push", "origin", "HEAD:refs/heads/blind-test-leases"], ["send-pack", "origin", "HEAD:refs/heads/blind-test-leases"], ["update-ref", "refs/heads/main", "HEAD"]):
        with pytest.raises(RuntimeError): co._run_git(bg, cwd=tmp_path)

    ne = tmp_path / "nonempty_dir"; ne.mkdir(); (ne / "keep.txt").write_text("precious\n")
    with pytest.raises(ValueError, match="nonempty uninitialized"): co.sync_lease_repo(ne, remote_url=str(bare))
    assert (ne / "keep.txt").read_text() == "precious\n"
    ur = tmp_path / "unrelated_repo"; ur.mkdir(); _git(ur, "init", "-b", "main"); (ur / "code.py").write_text("important = 1\n")
    with pytest.raises(ValueError, match="missing sentinel"): co.sync_lease_repo(ur, remote_url=str(bare))
    assert (ur / "code.py").read_text() == "important = 1\n"
    ar = tmp_path / "auth_checkout"; ar.mkdir(); _git(ar, "init", "-b", "main"); _git(ar, "remote", "add", "origin", str(bare))
    for bo in (ar, ar / "sub_leases", ar.parent, ROOT):
        with pytest.raises(ValueError, match="overlapping protected"): co.init_isolated_lease_repo(bo, auth_source_repo=ar)
    stgt, sdir = tmp_path / "sym_target", tmp_path / "sym_leases"; stgt.mkdir(); sdir.symlink_to(stgt)
    with pytest.raises(ValueError, match="symlink"): co.sync_lease_repo(sdir, remote_url=str(bare))

    tok = _acq(wt, bare, "2026-12-29T12:00:00Z", "harvest-wave1", t0, coordinator_run_id=11)["lease_token"]
    assert _ver(wt, bare, "2026-12-29T12:00:00Z", "harvest-wave1", tok, t0 + dt.timedelta(seconds=30), worker_run_id=777)["proceed"] is True
    base_c = ["complete-slot", "--leases-dir", str(wt), "--remote-url", str(bare), "--cycle-utc", "2026-12-29T12:00:00Z", "--wave", "harvest-wave1"]
    assert cli.main([*base_c, "--lease-token", tok, "--status", "completed", "--now-utc", "2026-12-29T15:25:00Z"]) == 1
    assert _jout(capsys)["reason"] == "worker_run_id_required" and _read_remote_lease(bare, "20261229_12Z_harvest-wave1")["status"] == "claimed"
    assert cli.main([*base_c, "--lease-token", tok, "--status", "dispatch_failed", "--now-utc", "2026-12-29T15:25:00Z"]) == 1 and _jout(capsys)["reason"] == "worker_already_bound"
    assert cli.main([*base_c, "--lease-token", "0" * 32, "--status", "completed", "--worker-run-id", "777", "--now-utc", "2026-12-29T15:25:00Z"]) == 1 and _jout(capsys)["reason"] == "lease_token_mismatch"
    assert cli.main([*base_c, "--lease-token", tok, "--status", "completed", "--worker-run-id", "777", "--now-utc", "2026-12-29T15:25:00Z"]) == 0 and _jout(capsys)["updated"] is True
    assert cli.main([*base_c, "--lease-token", tok, "--status", "completed", "--worker-run-id", "777", "--now-utc", "2026-12-29T15:26:00Z"]) == 0 and _jout(capsys)["reason"] == "already_terminal_same"
    assert cli.main([*base_c, "--lease-token", tok, "--status", "failed_transient", "--worker-run-id", "777", "--now-utc", "2026-12-29T15:26:00Z"]) == 1 and _jout(capsys)["reason"] == "terminal_state_immutable"

    assert co._is_cas_ref_contention("a403b9c [rejected] (fetch first)") is True
    assert co._is_cas_ref_contention("! [remote rejected] HEAD -> blind-test-leases (pre-receive hook declined)\nerror: failed to push some refs to 'origin'") is False
    assert co._is_cas_ref_contention("error: failed to push some refs to 'origin'") is False
    monkeypatch.setattr(coordinator, "_commit_and_cas_push", lambda *_a, **_k: (False, "! [rejected] HEAD -> blind-test-leases (non-fast-forward)"))
    assert cli.main(["claim-slot", "--leases-dir", str(wt), "--remote-url", str(bare), "--cycle-utc", "2026-12-29T12:00:00Z", "--wave", "harvest-pre-fast", "--now-utc", "2026-12-29T16:15:00Z", "--max-retries", "1"]) == 1
    eo = _jout(capsys); assert eo["infra_error"] is True and eo["reason"] == "cas_contention_exhausted"; monkeypatch.undo()
    c2 = _acq(wt, bare, "2026-12-29T12:00:00Z", "harvest-pre-fast", _utc(2026, 12, 29, 16, 15))
    monkeypatch.setattr(coordinator, "_commit_and_cas_push", lambda *_a, **_k: (False, "! [rejected] HEAD -> blind-test-leases (non-fast-forward)"))
    assert cli.main(["verify-slot-lease", "--leases-dir", str(wt), "--remote-url", str(bare), "--cycle-utc", "2026-12-29T12:00:00Z", "--wave", "harvest-pre-fast", "--lease-token", c2["lease_token"], "--worker-run-id", "888", "--now-utc", "2026-12-29T16:16:00Z", "--max-retries", "1"]) == 1
    vo = _jout(capsys); assert vo["infra_error"] is True and vo["status"] == "cas_contention_exhausted"; monkeypatch.undo()

    for code in (504, 503, 502, 500, 408): assert co._is_uncertain_dispatch_error(co.GitHubDispatchHTTPError(code, "up")) is True
    for code in (400, 401, 403, 404, 422): assert co._is_uncertain_dispatch_error(co.GitHubDispatchHTTPError(code, "rej")) is False
    assert co._is_uncertain_dispatch_error(co.MissingGitHubTokenError("Missing GITHUB_TOKEN")) is False
    assert co._is_uncertain_dispatch_error(co.GitHubDispatchHTTPError(503, "upstream says Missing GITHUB_TOKEN")) is True
    assert co._is_uncertain_dispatch_error(RuntimeError("Missing GITHUB_TOKEN")) is True
    assert co._is_uncertain_dispatch_error(RuntimeError("GitHub dispatch HTTP 422: spoofed")) is True
    monkeypatch.setattr(coordinator, "dispatch_github_workflow", lambda **_k: (_ for _ in ()).throw(co.GitHubDispatchHTTPError(504, "Gateway Timeout")))
    assert cli.main(["coordinator-tick", "--leases-dir", str(wt), "--ledger-chain", str(chain_ro), "--remote-url", str(bare), "--now-utc", "2026-12-29T18:50:00Z", "--dispatch-github"]) == 1
    o504 = _jout(capsys)
    assert o504["dispatch_delivery_uncertain_count"] >= 1 and next(a for a in o504["actions"] if a["slot_key"] == "20261229_12Z_harvest-wave3a")["dispatch_delivery_uncertain"] is True and _read_remote_lease(bare, "20261229_12Z_harvest-wave3a")["status"] == "claimed"


def test_r4_b_p0_03_pre_spr_persistence_fake_clock_11s_deadline_ordering_and_classification(tmp_path, monkeypatch):
    stns, it = _stn1(), _ts("2026-12-29T00:00:00Z")
    tc = cutoff.compute_cutoff_utc(it, "fast"); pdl = tc - _td(seconds=120)
    clk = {"now": pdl - _td(seconds=11)}
    for m in (collectors_v2, official_collectors, official_http): monkeypatch.setattr(m, "utc_now", lambda: clk["now"])
    for m in (cv2.time, hu.time): monkeypatch.setattr(m, "sleep", lambda s: clk.__setitem__("now", clk["now"] + _td(seconds=float(s))))
    pc, pbs, stos, ac, ofr = _paths(tmp_path / "b03_11s"), {}, [], {"n": 0}, oc.fetch_raw_nwp_comparators
    _mp = lambda m, r="ok": _fc_df([_fc_row(m, it, 24, clk["now"], lm=clk["now"] - _td(seconds=30) if r == "ok" else pd.NaT, reason=r, t2m=2.1)])
    class _Stall:
        def request(self, method, url, headers=None, params=None, timeout=None):
            stos.append(timeout); el = min(30.0, float(timeout[1]) if isinstance(timeout, tuple) else float(timeout))
            clk["now"] += _td(seconds=el); raise requests.exceptions.ReadTimeout(f"sim {el:.2f}s")
        def close(self): pass
    def _disp(s, i, l, *, models, max_workers=1, session=None, deadline_utc=None):
        m = models[0]
        if m == "noaa_gefs_spr":
            assert pc.live_forecasts_path.is_file() and deadline_utc is not None
            dd = pd.read_parquet(pc.live_forecasts_path); pbs["m"] = set(dd.loc[dd["missing_reason"] == "ok", "model_name"])
            return ofr(s, i, l, models=(m,), max_workers=1, session=_Stall(), deadline_utc=deadline_utc)
        if m == "ecmwf_aifs_single": ac["n"] += 1; return _mp(m, "http_404_not_published" if ac["n"] == 1 else "ok")
        return _mp(m)
    monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", _disp)
    m11, r11 = cv2.collect_cycle_forecasts_v2(it, paths=pc, stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gfs", "noaa_gefs_avg", "ecmwf_aifs_single", "noaa_gefs_spr"], poll_until_utc=tc, poll_interval_s=5.0, max_workers=1, resume=True)
    assert pbs["m"] == {"noaa_gfs", "noaa_gefs_avg"} and len(stos) == 1 and stos[0][1] <= 1.0 + 1e-6 and ac["n"] == 2 and clk["now"] < pdl and r11["stopped_reason"] == "all_point_models_complete" and set(m11.loc[m11["missing_reason"] == "ok", "model_name"]) == {"noaa_gfs", "noaa_gefs_avg", "ecmwf_aifs_single"}

    order: list[str] = []; clk["now"] = _ts("2026-12-29T04:00:00Z")
    monkeypatch.setattr(collectors_v2, "fetch_open_meteo_dem_ref", lambda _s, _i, ls, *, models, **_k: (order.append("open_meteo"), _fc_df([_fc_row(f"open_meteo_dem_{models[0]}", it, ls[0], clk["now"], lm=pd.NaT, t2m=1.9, provenance_class="third_party_dem_ref", provenance_class_code=4, is_official_agency=False, elevation_adjusted=True, source="OPEN_METEO")]))[1])
    monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda _s, _i, ls, *, models, **_k: (order.append(models[0]), _mp(models[0]) if models[0] != "noaa_gefs_spr" else _fc_df([_fc_row("noaa_gefs_spr", it, 24, clk["now"], lm=clk["now"] - _td(seconds=10))]))[1])
    cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / "b03_om"), stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gfs", "noaa_gefs_spr"], include_open_meteo_class4=True, poll_until_utc=None, max_workers=1, resume=False)
    assert order == ["noaa_gfs", "open_meteo", "noaa_gefs_spr"]

    for sr, ec in (("http_403_forbidden", 1), ("http_400_bad_request", 1), ("unclassified_vendor_glitch", 2)):
        clk["now"] = _ts("2026-12-29T04:00:00Z"); cnt = {"g": 0, "s": 0}
        monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda _s, _i, ls, *, models, _r=sr, _c=cnt, **_k: (_c.__setitem__("g", _c["g"] + 1), _mp(models[0], "http_404_not_published" if _c["g"] < 4 else "ok"))[1] if models[0] == "noaa_gfs" else (_c.__setitem__("s", _c["s"] + 1), _fc_df([_fc_row("noaa_gefs_spr", it, 24, clk["now"], lm=pd.NaT, reason=_r)]))[1])
        _, rcls = cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / f"b03_{sr}"), stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gfs", "noaa_gefs_spr"], poll_until_utc=tc, poll_interval_s=5.0, max_workers=1, resume=True)
        assert cnt == {"g": 4, "s": ec} and rcls["stopped_reason"] == "all_point_models_complete"


def test_r4_b_p2_nonfinite_mirror_recovery_failed_provenance_and_tier2_diagnostics(tmp_path, monkeypatch):
    v2t = _make_synthetic_gespr_grib2(short_name="2t", value=1.45)
    stns = pd.DataFrame([{"station_id": "WMO_55591", "latitude": 31.5, "longitude": 92.0, "station_elev_m": 3650.0}, {"station_id": "WMO_55299", "latitude": 31.0, "longitude": 92.5, "station_elev_m": 4507.0}])
    it, seen, lm = _ts("2026-12-29T00:00:00Z"), _ts("2026-12-29T04:00:00Z"), "Tue, 29 Dec 2026 03:56:00 GMT"
    idx = f"1:0:d=2026122900:TMP:2 m above ground:24 hour fcst:ens std dev\n2:{len(v2t)}:d=2026122900:PRES:surface:24 hour fcst:ens std dev\n".encode()
    rdec = oc.decode_regular_ll_grib2_message
    m0, m1 = (f"{oc.NOAA_GEFS_MIRRORS[i][1]}/gefs.20261229/00/atmos/pgrb2ap5/gespr.t00z.pgrb2a.0p50.f024" for i in (0, 1))
    for bp in (np.array([1.45, np.nan]), np.array([1.45, np.inf])):
        hits, au = [], {"u": ""}
        monkeypatch.setattr(official_collectors, "request_with_retry", lambda _s, _m, u, _au=au, _mh=hits, **_k: _HR(200, idx, {"Last-Modified": lm}, u, seen, "ok", "") if u.endswith(".idx") else (_mh.append(u), _au.__setitem__("u", u), _HR(206, v2t, {"Last-Modified": lm}, u, seen, "ok", ""))[2])
        monkeypatch.setattr(official_collectors, "decode_regular_ll_grib2_message", lambda raw, la, lo, *, expected_derived_forecast=None, _bp=bp, _au=au: (_bp.copy(), rdec(raw, la, lo, expected_derived_forecast=expected_derived_forecast)[1]) if _au["u"] == m0 else rdec(raw, la, lo, expected_derived_forecast=expected_derived_forecast))
        df_r = oc.fetch_raw_nwp_comparators(stns, it, [24], models=("noaa_gefs_spr",), max_workers=1)
        assert m0 != m1 and len(hits) == 2 and hits[0] != hits[1] and hits == [m0, m1] and (df_r["missing_reason"] == "ok").all() and np.allclose(df_r["fc_t2m_spread_c"].to_numpy(), [1.45, 1.45], atol=1e-2)

    monkeypatch.setattr(official_collectors, "request_with_retry", lambda _s, _m, u, **_k: _HR(200 if u.endswith(".idx") else 206, idx if u.endswith(".idx") else v2t, {"Last-Modified": lm}, u, seen, "ok", ""))
    monkeypatch.setattr(official_collectors, "decode_regular_ll_grib2_message", lambda raw, la, lo, **kw: (np.array([1.45, np.nan]), rdec(raw, la, lo, **kw)[1]))
    daf = sc.normalize_live_forecasts_v2_df(oc.fetch_raw_nwp_comparators(stns, it, [24], models=("noaa_gefs_spr",), max_workers=1))
    assert (daf["missing_reason"] == "decode_error").all() and (daf["availability_tier"] == "live_unavailable").all() and daf["t2m_availability_tier"].isna().all() and daf["t2m_upstream_lm_utc"].isna().all() and daf["t2m_first_seen_utc"].isna().all()

    wurl = (TIER2_DIR / "cloudflare_worker/worker.js").resolve().as_uri()
    cfp = f"import w from {json.dumps(wurl)};\nconst t=Date.UTC(2026,11,29,15,15,0);\nglobalThis.fetch=async()=>({{ok:false,status:500,text:async()=>'err'}});\nlet rej=false; try{{await w.scheduled({{scheduledTime:t}},{{GITHUB_PAT:'d'}},{{}});}}catch(e){{rej=/HTTP 500/.test(String(e));}}\nif(!rej)process.exit(2);\nglobalThis.fetch=async()=>({{ok:true,status:204,text:async()=>''}});\nawait w.scheduled({{scheduledTime:t}},{{GITHUB_PAT:'d'}},{{}});\nconsole.log('CF_OK');\n"
    cf = subprocess.run(["node", "--input-type=module", "-e", cfp], capture_output=True, text=True, timeout=20)
    assert cf.returncode == 0 and "CF_OK" in cf.stdout, cf.stderr

    mb, cap, pat = tmp_path / "mock_bin", tmp_path / "curl_payload.json", tmp_path / "dummy_pat"
    mb.mkdir(); pat.write_text("dummy_local_test_pat\n")
    mc = mb / "curl"
    mc.write_text('#!/usr/bin/env bash\nwhile [[ $# -gt 0 ]]; do\n  if [[ "$1" == "-d" ]]; then printf "%s" "$2" > ' + json.dumps(str(cap)) + '; shift 2; continue; fi\n  shift\ndone\n')
    mc.chmod(0o755)
    sp = subprocess.run(["bash", str(TIER2_DIR / "systemd_tp06_trigger.sh"), "harvest-wave1", "12Z"], env={**os.environ, "PATH": f"{mb}:{os.environ.get('PATH','')}", "TP_WEATHER_PAT_FILE": str(pat), "TP_WEATHER_NOW_UTC": "2026-12-29T15:15:00Z", "GITHUB_REF": 'refs/heads/main"quoted\\slash'}, capture_output=True, text=True, timeout=20)
    assert sp.returncode == 0, sp.stderr
    pb = json.loads(cap.read_text(encoding="utf-8"))
    assert pb["ref"] == 'refs/heads/main"quoted\\slash' and pb["inputs"]["action"] == "harvest-wave1" and pb["inputs"]["cycle_utc"] == "2026-12-29T12:00:00Z" and pb["inputs"]["trigger_tier"] == "tier2_external"


def test_r5_a_p0_01_02_p1_04_p2_02_http_framing_fix13_recovery_and_cleanup(tmp_path, monkeypatch):
    repo, wpid, wp, cp, CP = _REPO, _WPID, _WP, _CPW, _CP
    nf = '{"message":"Not Found"}'
    for bad in ("HTTP/1.1 404 X\nbadfield\n\nnull", f"HTTP/1.1 404 X\n obs: x\n\n{nf}", "HTTP/2 404\n\nHTTP/2 500\n\n{}", "HTTP/2 302\n\nHTTP/2 404\n\n{}", "HTTP/2 4040\n\n{}", "HTTP/2 100\n\n"):
        assert dr._parse_http_included_output(bad)[2] is True
    ok100 = f"HTTP/2 100\n\nHTTP/2 404\nContent-Type: application/json\n\n{nf}"
    assert dr._parse_http_included_output(ok100)[:2] == (404, nf)
    bads = [(1, f"HTTP/2 404\n\n{b}", "404") for b in ("{", "null", "[]", "{}", "<html>404</html>", f"HTTP/2 500\n\n{nf}")] + [(1, f"HTTP/1.1 404 X\nbadfield\n\n{nf}", "404"), (1, f"HTTP/2 302\n\nHTTP/2 404\n\n{nf}", "404"), (1, f"HTTP/2 4040\n\n{nf}", "404"), (1, "", "gh: Not Found (HTTP 404)"), (1, _h(403, '{"message":"No"}'), "403"), (1, _h(500, '{"message":"Err"}'), "500"), (0, json.dumps({"id": 999, "path": cp, "state": "disabled_manually"}), "")]
    for br in bads:
        monkeypatch.setattr(deploy_repo, "_run_cmd", _fapi(br))
        with pytest.raises(RuntimeError): dr._require_writer_fence(tmp_path, "gh", {}, repo, [], allow_missing_coordinator=True)
    monkeypatch.setattr(deploy_repo, "_run_cmd", _fapi((1, ok100, "404")))
    assert dr._require_writer_fence(tmp_path, "gh", {}, repo, [], allow_missing_coordinator=True) == "workflow_disabled"
    monkeypatch.undo()

    er, es, sr, ss, od, sd = (tmp_path / n for n in ("er", "es", "sr", "ss", "od", "sd"))
    for d in (er, es, sr, od, sd): d.mkdir()
    (es / "k.py").write_text("x=1\n"); (sr / "k.git").write_text("b\n"); (sd / "a.txt").write_text("ok\n")
    (er / "src").symlink_to(es); ss.symlink_to(tmp_path / "u")
    cfg = _paths(tmp_path / "art")
    for tgt, rem in ((es, None), (sr, sr), (ss, None)):
        with pytest.raises(RuntimeError): dr._prepare_staging(tgt, cfg, er, er, remote=rem)
        with pytest.raises(RuntimeError): dr._stage_main(tgt, cfg, er, er, remote=rem)
    assert (es / "k.py").is_file() and (sr / "k.git").is_file()
    with pytest.raises(RuntimeError, match="not strictly contained"): dr._copy_tree_clean(sd, od, staging_parent=tmp_path / "sp")
    with pytest.raises(ValueError, match="symlink"): dr._copy_tree_clean(sd, ss, staging_parent=tmp_path)
    with pytest.raises(TypeError): dr._copy_tree_clean(sd, od)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="standalone staging git repo"): dr._create_orphan_ledger_branch(od, mode="offline-test")

    orig_run = dr._run_cmd
    for tag, yml, ok in (("inert", dr._INERT_COORDINATOR_BOOTSTRAP_YAML, True), ("sched", dr._INERT_COORDINATOR_BOOTSTRAP_YAML + "#x\n", False)):
        rm, ent = _make_local_upgrade_origin(tmp_path / f"o_{tag}", monkeypatch, coord_yaml=yml)
        st = {"c": "active", "p": 0, "d": 0}
        def _sim(c, _r=rm, _s=st, **kw):
            if c[0] == "git":
                if c[1] == "clone": c = [*c[:-2], str(_r), "."]
                if c[1] == "push": _s["p"] += 1
                return orig_run(c, **kw)
            u = c[-1]
            if u.endswith("/protection"): return CP(c, 1, "", "HTTP 403")
            if u.endswith(f"/workflows/{wpid}"): return CP(c, 0, json.dumps({"id": wpid, "path": wp, "state": "disabled_manually"}), "")
            if u.endswith("path_clite_v2_coordinator.yml"): return CP(c, 0, _h(200, json.dumps({"id": 469268109, "path": cp, "state": _s["c"]})), "")
            if u.endswith("/workflows/469268109/disable"): _s["d"] += 1; _s["c"] = "disabled_manually"; return CP(c, 0, "", "")
            return CP(c, 0, '[{"total_count":0,"workflow_runs":[]}]' if u.endswith("per_page=100") else "", "")
        monkeypatch.setattr(deploy_repo, "_run_cmd", _sim)
        kw = dict(push_main=True, allow_production_upgrade=True, trusted_anchor_seq=0, trusted_anchor_sha256=ent["entry_sha256"])
        if ok:
            assert dr.upgrade_production_repo(tmp_path / f"st_{tag}", **kw)["remote_pushed"] is True and st["d"] == 1 and st["p"] == 1 and "schedule:" in _git(rm, "show", f"refs/heads/main:{cp}")
        else:
            with pytest.raises(RuntimeError, match="coordinator workflow is disabled_manually"): dr.upgrade_production_repo(tmp_path / f"st_{tag}", **kw)
            assert st["p"] == 0 and st["d"] == 0


def test_r5_a_chl1_p0_01_p1_01_02_03_verbatim_push_ledger_cas_dispatch_symlink_git(tmp_path, monkeypatch, capsys):
    bare, chain_ro, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    t0, cyc, wv = _utc(2026, 12, 29, 15, 20), "2026-12-29T12:00:00Z", "harvest-wave1"
    for bad in (["branch", "-D", "main"], ["branch", "-D", "blind-test-ledger"], ["branch", "-f", "blind-test-leases", "HEAD"], ["reset", "--hard", "HEAD"], ["checkout", "main"], ["symbolic-ref", "HEAD", "refs/heads/main"], ["fetch", "origin", "main"], ["init", "-b", "main"]):
        with pytest.raises(RuntimeError, match="Disallowed git"): co._run_git(bad, cwd=tmp_path)

    rt, se, dtgt, sd = (tmp_path / n for n in ("rt", "se", "dtgt", "sd"))
    rt.mkdir(); se.symlink_to(rt); sd.symlink_to(dtgt)
    for sym in (se, sd):
        for fn in (lambda s=sym: _acq(s, bare, cyc, wv, t0, trigger_tier="manual"), lambda s=sym: _ver(s, bare, cyc, wv, "a" * 32, t0), lambda s=sym: _comp(s, bare, cyc, wv, "a" * 32, "completed", t0), lambda s=sym: _tick(s, chain_ro, bare, t0, dry_run=False), lambda s=sym: _tick(s, chain_ro, bare, t0, dry_run=True), lambda s=sym: cli.main(["claim-slot", "--leases-dir", str(s), "--remote-url", str(bare), "--cycle-utc", cyc, "--wave", wv, "--now-utc", "2026-12-29T15:20:00Z"])):
            with pytest.raises(ValueError, match="symlink"): fn()
    assert not list(rt.iterdir()) and not dtgt.exists()

    monkeypatch.setattr(coordinator, "dispatch_github_workflow", lambda **_k: (_ for _ in ()).throw(co.GitHubDispatchHTTPError(503, "upstream says Missing GITHUB_TOKEN")))
    assert cli.main(["coordinator-tick", "--leases-dir", str(tmp_path / "wtm"), "--ledger-chain", str(chain_ro), "--remote-url", str(bare), "--now-utc", "2026-12-29T15:20:00Z", "--dispatch-github"]) == 1
    assert _jout(capsys)["dispatch_delivery_uncertain_count"] >= 1 and _read_remote_lease(bare, "20261229_12Z_harvest-wave1")["status"] == "claimed"
    monkeypatch.undo()

    t1, t2, tn = "1" * 32, "2" * 32, _utc(2026, 12, 29, 16, 15)
    ef, ep = co.format_utc(tn + dt.timedelta(minutes=20)), co.format_utc(tn - dt.timedelta(minutes=5))
    _lr = lambda st, tk=t1, ex=ef: {"status": st, "lease_token": tk, "lease_expires_utc": ex}
    for lbl, frec, einf, erc in (("missing", None, True, 1), ("empty", {}, True, 1), ("retryable", _lr("failed_transient"), True, 1), ("expired", _lr("claimed", t2, ep), True, 1), ("same_tok", _lr("claimed"), True, 1), ("terminal", _lr("completed"), False, 0), ("competing", _lr("claimed", t2), False, 0)):
        assert (not co._classify_post_exhaustion_lease(frec, now=tn, own_token=t1)[0]) is einf, lbl
        vwt, seed = tmp_path / f"ve_{lbl}", {**_lr("claimed"), "worker_run_id": None}
        for attr, fn in (("sync_lease_repo", lambda *a, **k: True), ("_validate_safe_lease_dir", lambda p, **k: (Path(p).mkdir(parents=True, exist_ok=True), Path(p).resolve())[1]), ("_write_lease_file_atomic", lambda *a, **k: Path(vwt)), ("_commit_and_cas_push", lambda *a, **k: (False, "! [rejected] (non-fast-forward)"))):
            monkeypatch.setattr(coordinator, attr, fn)
        ca = ["--leases-dir", str(vwt), "--remote-url", str(bare), "--cycle-utc", cyc, "--wave", "harvest-pre-fast", "--now-utc", "2026-12-29T16:15:00Z", "--max-retries", "1"]
        cv = {"n": 0}
        monkeypatch.setattr(coordinator, "_read_lease_file", lambda _d, _sk, _f=frec, _c=cv: (_c.__setitem__("n", _c["n"] + 1), seed if _c["n"] <= 2 else _f)[1])
        assert cli.main(["verify-slot-lease", *ca, "--lease-token", t1, "--worker-run-id", "555"]) == erc and _jout(capsys)["infra_error"] is einf
        if lbl != "same_tok":
            c2 = {"n": 0}
            monkeypatch.setattr(coordinator, "_read_lease_file", lambda _d, _sk, _f=frec, _c=c2: (_c.__setitem__("n", _c["n"] + 1), None if _c["n"] <= 2 else _f)[1])
            monkeypatch.setattr(coordinator, "prune_old_leases", lambda *a, **k: [])
            assert cli.main(["claim-slot", *ca]) == erc and _jout(capsys)["infra_error"] is einf
        monkeypatch.undo()

    steps = {s.get("id"): s["run"] for s in _load_yaml_str(WORKER_WF.read_text(encoding="utf-8"))["jobs"]["blind-test"]["steps"] if s.get("id")}
    push_sh, harv_sh = steps["push_ledger"], "set -euo pipefail\n" + steps["execute"][steps["execute"].index('if [[ "$ACTION" == harvest-* ]]; then'):]
    be = tmp_path / "be"; be.mkdir(); bb, _, _, _, _ = _init_bare_remote_with_main_and_ledger(be)
    ws = be / "ws"; _git(be, "clone", str(bb), str(ws)); _git(ws, "config", "user.name", "T"); _git(ws, "config", "user.email", "t@e.invalid")
    art = ws / "lwt"; _git(ws, "fetch", "origin", "blind-test-ledger:refs/remotes/origin/blind-test-ledger"); _git(ws, "worktree", "add", "-B", "blind-test-ledger", str(art), "origin/blind-test-ledger")
    nr = co.utc_now(); sc = nr.replace(hour=0, minute=0, second=0, microsecond=0)
    cl = _acq(be / "lease_wt", bb, sc, "collect-obs", nr, worker_run_id=4242)
    rtmp, summ, pybin = be / "rtmp", be / "rtmp/s.md", be / "pb"
    rtmp.mkdir(); summ.write_text(""); pybin.mkdir()
    shim = pybin / "python"
    shim.write_text(f"#!/usr/bin/env bash\nif [[ \"$*\" == *\"publish_fence\"* && -n \"${{FENCE_FAIL_AT:-}}\" ]]; then\n  c=\"$RUNNER_TEMP/fc\"; n=$(( $(cat \"$c\" 2>/dev/null || echo 0) + 1 )); echo \"$n\" > \"$c\"\n  if [[ \"$n\" -ge \"$FENCE_FAIL_AT\" ]]; then echo '{{\"proceed\":false}}'; exit 0; fi\nfi\nexec {sys.executable} \"$@\"\n")
    shim.chmod(0o755); (art / "verification").mkdir(exist_ok=True); (art / "verification/ok.txt").write_text("ok\n")
    env = {**os.environ, "PATH": f"{pybin}:{os.environ.get('PATH','')}", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT/"src"), "RUNNER_TEMP": str(rtmp), "GITHUB_WORKSPACE": str(ws), "GITHUB_STEP_SUMMARY": str(summ), "GITHUB_RUN_ID": "4242", "PATH_CLITE_V2_ARTIFACTS_DIR": str(art), "ACTION": "collect-obs", "CYCLE": co.format_utc(sc), "MODE": "prospective_strict", "LEASE_MANAGED": "true", "LEASE_TOKEN": cl["lease_token"]}
    _sh = lambda code, **ov: subprocess.run(["bash", "-c", code], env={**env, **ov}, capture_output=True, text=True, timeout=60)
    hb = _git(bb, "rev-parse", "refs/heads/blind-test-ledger")
    assert _sh(push_sh).returncode == 0 and _git(bb, "rev-parse", "refs/heads/blind-test-ledger") != hb
    assert json.loads((rtmp / "publish_fence.json").read_text())["proceed"] is True and summ.read_text().count('"proceed": true') >= 2
    (art / "live_forecasts_v2.parquet").write_bytes(b"v1"); ha = _git(art, "rev-parse", "HEAD")
    ph = _sh(harv_sh, ACTION=wv, GITHUB_RUN_ID="9999")
    assert ph.returncode != 0 and "Publish fence rejected" in ph.stderr and _git(art, "rev-parse", "HEAD") == ha and _sh(push_sh, ACTION=wv, GITHUB_RUN_ID="9999").returncode != 0
    (rtmp / "fc").unlink(missing_ok=True); (art / "verification/ok2.txt").write_text("2\n"); h2 = _git(bb, "rev-parse", "refs/heads/blind-test-ledger")
    p2 = _sh(push_sh, FENCE_FAIL_AT="2")
    assert p2.returncode != 0 and "Publish fence rejected" in p2.stderr and _git(bb, "rev-parse", "refs/heads/blind-test-ledger") == h2
    other = be / "other"; _git(be, "clone", "-b", "blind-test-ledger", str(bb), str(other)); _git(other, "config", "user.name", "C"); _git(other, "config", "user.email", "c@e.invalid")
    (other / "o.txt").write_text("r\n"); _git(other, "add", "o.txt"); _git(other, "commit", "-m", "c"); _git(other, "push", "origin", "blind-test-ledger")
    for act, fat in ((wv, "2"), ("seal-fast", "3")):
        _git(art, "reset", "--hard", h2); (rtmp / "fc").unlink(missing_ok=True)
        (art / ("live_forecasts_v2.parquet" if act == wv else "ledger_chain.jsonl")).write_bytes(b"loc")
        if act == wv: _git(art, "add", "live_forecasts_v2.parquet"); _git(art, "commit", "-m", "loc")
        pc = _sh(push_sh, ACTION=act, FENCE_FAIL_AT=fat)
        assert pc.returncode != 0 and "Publish fence rejected" in pc.stderr


def test_r5_b_p0_01_02_p1_03_04_05_cancellable_deadline_90s_poll_http401_naefs_starvation(tmp_path, monkeypatch):
    hu = official_http; stns = _stn1()
    it, t04 = _ts("2026-12-29T00:00:00Z"), _ts("2026-12-29T04:00:00Z")
    tcf, tcu = cutoff.compute_cutoff_utc(it, "fast"), cutoff.compute_cutoff_utc(it, "full")
    pdl, ofr = tcf - _td(seconds=120), oc.fetch_raw_nwp_comparators
    v2t = _make_synthetic_gespr_grib2(short_name="2t", value=1.45)
    _idx = lambda h, ln: f"1:0:d=2026122900:TMP:2 m above ground:{h} hour fcst:ens std dev\n2:{ln}:d=2026122900:PRES:surface:{h} hour fcst:ens std dev\n".encode()
    clk = {"now": _ts("2026-12-29T05:00:00Z")}
    _lm = lambda: {"Last-Modified": (clk["now"] - _td(seconds=10)).strftime("%a, %d %b %Y %H:%M:%S GMT")}
    def _set_clk():
        for m in (hu, official_collectors, collectors_v2): monkeypatch.setattr(m, "utc_now", lambda: clk["now"])
        monkeypatch.setattr(hu.time, "sleep", lambda s: clk.__setitem__("now", clk["now"] + _td(seconds=float(s))))
    _set_clk()

    scnt, cf = {"n": 0}, {"closed": False, "ch": 0}
    assert hu.request_with_retry(SimpleNamespace(request=lambda *a, **k: scnt.__setitem__("n", scnt["n"] + 1)), "GET", "https://e.invalid/x", deadline_utc=clk["now"] + _td(microseconds=200)).error_reason == "timeout" and scnt["n"] == 0
    class _TR:
        status_code, headers, url = 200, {}, "https://e.invalid/t"
        def iter_content(self, chunk_size=65536):
            for _ in range(3): clk["now"] += _td(seconds=0.9); cf["ch"] += 1; yield b"c"
        def close(self): cf["closed"] = True
    assert hu.request_with_retry(SimpleNamespace(request=lambda method, url, headers=None, params=None, timeout=None, stream=False: (clk.__setitem__("now", clk["now"] + _td(seconds=0.9)), _TR())[1]), "GET", "https://e.invalid/t", deadline_utc=clk["now"] + _td(seconds=1.0), max_attempts=1).error_reason == "timeout" and cf["closed"] and cf["ch"] == 1
    assert hu.request_with_retry(SimpleNamespace(request=lambda method, url, headers=None, params=None, timeout=None: (clk.__setitem__("now", clk["now"] + _td(seconds=1.5)), SimpleNamespace(status_code=200, headers={}, url=url, content=b"l"))[1]), "GET", "https://e.invalid/l", deadline_utc=clk["now"] + _td(seconds=1.0), max_attempts=1).error_reason == "timeout"
    monkeypatch.undo(); ev = threading.Event()
    idx3 = f"1:0:d=2026122900:TMP:2 m above ground:24 hour fcst:ens std dev\n2:{len(v2t)}:d=2026122900:UGRD:10 m above ground:24 hour fcst:ens std dev\n3:{len(v2t)*2}:d=2026122900:VGRD:10 m above ground:24 hour fcst:ens std dev\n".encode()
    monkeypatch.setattr(official_collectors, "request_with_retry", lambda _s, _m, u, headers=None, cancel_event=None, **_k: _HR(200, idx3, {}, u, hu.utc_now(), "ok", None) if u.endswith(".idx") else ((cancel_event or ev).wait(5.0), _HR(206, v2t, {}, u, hu.utc_now(), "ok", None))[1])
    tw0 = hu.time.monotonic()
    dfp = ofr(stns, it, [24], models=("noaa_gefs_spr",), max_workers=3, deadline_utc=hu.utc_now() + _td(milliseconds=120))
    ev.set(); assert (hu.time.monotonic() - tw0) < 1.5 and dfp.iloc[0]["missing_reason"] == "timeout"
    monkeypatch.undo(); _set_clk()

    _mkr = lambda m, l, r, spr=False: _fc_df([_fc_row(m, it, l, clk["now"], lm=clk["now"] - _td(seconds=10) if r == "ok" else pd.NaT, reason=r, is_spread=spr, n_members=30 if spr else 1)])
    _cv = lambda name, models, **kw: cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / name), stations_df=stns, extrema_leads=[], models=models, max_workers=1, **kw)

    clk["now"] = pdl - _td(seconds=100); sleeps: list[float] = []; gp = {"n": 0}
    monkeypatch.setattr(cv2.time, "sleep", lambda s: (sleeps.append(float(s)), clk.__setitem__("now", clk["now"] + _td(seconds=float(s)))))
    monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda _s, _i, ls, *, models, **_k: (gp.__setitem__("n", gp["n"] + 1), _mkr("noaa_gfs", ls[0], "http_404_not_published" if gp["n"] == 1 else "ok"))[1] if models[0] == "noaa_gfs" else (clk.__setitem__("now", clk["now"] + _td(seconds=15)), _mkr(models[0], ls[0], "timeout", spr=True))[1])
    d90, r90 = _cv("p90", ["noaa_gfs", "noaa_gefs_spr"], leads=[24], poll_until_utc=tcf, poll_interval_s=90.0)
    assert gp["n"] == 2 and sleeps == [pytest.approx(75.0)] and clk["now"] == pdl - _td(seconds=10) and r90["stopped_reason"] == "all_point_models_complete" and d90.loc[d90["model_name"] == "noaa_gfs", "missing_reason"].item() == "ok"

    for code, espr in ((401, 1), (410, 1), (408, 2), (429, 2), (503, 2)):
        clk["now"] = t04; cnt = {"g": 0, "s": 0}
        sc_req = SimpleNamespace(request=lambda method, url, headers=None, params=None, timeout=None, stream=False, _c=code: SimpleNamespace(status_code=_c, headers={}, url=url, content=b"e"))
        monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda s, i, ls, *, models, deadline_utc=None, _c=cnt, _sc=sc_req, **_k: (_c.__setitem__("g", _c["g"] + 1), _mkr("noaa_gfs", ls[0], "http_404_not_published" if _c["g"] < 3 else "ok"))[1] if models[0] == "noaa_gfs" else (_c.__setitem__("s", _c["s"] + 1), ofr(s, i, ls, models=(models[0],), max_workers=1, session=_sc, deadline_utc=deadline_utc))[1])
        dst, _ = _cv(f"s{code}", ["noaa_gfs", "noaa_gefs_spr"], leads=[24], poll_until_utc=tcf, poll_interval_s=5.0)
        assert cnt == {"g": 3, "s": espr} and set(dst["missing_reason"]).issubset(sc.MISSING_REASONS_V2)

    clk["now"] = tcu - _td(seconds=135); pre_ok = {}
    def _nh(_s, _m, u, **_k):
        if "naefs_gespr." in u:
            dp = pd.read_parquet(tmp_path / "nf/live_forecasts_v2.parquet"); pre_ok["m"] = set(dp.loc[dp["missing_reason"] == "ok", "model_name"])
            clk["now"] = tcu + _td(minutes=2)
            return _HR(200, b"GRIB" + b"\x00" * 32, {"Last-Modified": "Tue, 29 Dec 2026 10:02:00 GMT"}, u, clk["now"], "ok", None)
        return _HR(200, b"GRIB" + b"\x00" * 32, _lm(), u, clk["now"], "ok", None)
    monkeypatch.setattr(official_collectors, "request_with_retry", _nh)
    monkeypatch.setattr(official_collectors, "decode_naefs_grib2_bytes", lambda *a, **k: {"2t": np.array([2.5]), "10si": np.array([3.0])})
    monkeypatch.setattr(collectors_v2, "fetch_naefs_bc", oc.fetch_naefs_bc)
    monkeypatch.setattr(collectors_v2, "fetch_ecmwf_aifs_ens", lambda s, i, ls, **k: pd.concat([_mkr(f"ecmwf_aifs_ens_{x}", 24, "ok").assign(fc_wind_ms=4.0, fc_u10_ms=3.0, fc_v10_ms=2.6, wind_first_seen_utc=clk["now"], wind_upstream_lm_utc=clk["now"] - _td(seconds=10), n_members=51 if x == "mean" else 1) for x in ("mean", "cf")], ignore_index=True))
    dnf, _ = _cv("nf", "wave3a", leads=[24], poll_until_utc=tcu, poll_interval_s=30.0)
    ar = dnf.loc[dnf["model_name"] == "naefs_bc_geavg"].iloc[0]
    assert {"naefs_bc_geavg", "naefs_bc_ge50pt"} <= pre_ok["m"] and ar["t2m_first_seen_utc"] < tcu and ar["t2m_availability_tier"] == "live_wallclock_verified"
    assert "naefs_bc_geavg" in set(cutoff.apply_cutoff_gate(dnf, it, "full", "prospective_strict").admitted_df["model_name"])

    clk["now"] = t04; gp2 = {"n": 0}
    vbl = {h: _make_synthetic_gespr_grib2(short_name="2t", value=1.45, step_hours=h) for h in (6, 12, 24)}
    def _sth(_s, _m, u, deadline_utc=None, **_k):
        lh = int(u.split(".f")[-1][:3])
        if lh == 6: clk["now"] = pd.Timestamp(deadline_utc); return _HR(None, b"", {}, u, clk["now"], "timeout", "st")
        vb = vbl[lh]; return _HR(200 if u.endswith(".idx") else 206, _idx(lh, len(vb)) if u.endswith(".idx") else vb, _lm(), u, clk["now"], "ok", None)
    monkeypatch.setattr(official_collectors, "request_with_retry", _sth)
    monkeypatch.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda s, i, ls, *, models, deadline_utc=None, **_k: (gp2.__setitem__("n", gp2["n"] + 1), pd.concat([_mkr("noaa_gfs", h, "http_404_not_published" if gp2["n"] < 2 else "ok") for h in ls], ignore_index=True))[1] if models[0] == "noaa_gfs" else ofr(s, i, ls, models=(models[0],), max_workers=1, deadline_utc=deadline_utc))
    dst2, _ = _cv("stv", ["noaa_gfs", "noaa_gefs_spr"], leads=[6, 12, 24], poll_until_utc=tcf, poll_interval_s=5.0)
    assert set(dst2.loc[(dst2["model_name"] == "noaa_gefs_spr") & (dst2["missing_reason"] == "ok"), "forecast_lead_hours"]) == {12, 24}

    clk["now"] = t04; dlm = t04 + _td(seconds=1.0)
    monkeypatch.setattr(official_collectors, "request_with_retry", lambda _s, _m, u, **_k: _HR(200, _idx(24, len(v2t)), _lm(), u, clk["now"], "ok", None) if u.endswith(".idx") else (clk.__setitem__("now", dlm), _HR(206, b"CORRUPT" + b"\x00" * (len(v2t) - 7), _lm(), u, clk["now"], "ok", None))[1])
    assert ofr(stns, it, [24], models=("noaa_gefs_spr",), max_workers=1, deadline_utc=dlm).iloc[0]["missing_reason"] == "timeout"


def test_r6_a_raw_http_fix13_bootstrap_fence_coord_workflow_l7_marker(tmp_path, monkeypatch, capsys):
    """Iter 6 Slice A regressions: A-R5 P0-01/02, P1-01..04, P2-01..07, B-05-R5-1/2, R5-CHL1."""
    # 1. A-R5 P0-01 / B-05-R5-1 / R5-CHL1-P2-01: Raw-byte HTTP framing + strict ASCII + reject NaN/Infinity JSON
    nf = '{"message":"Not Found"}'
    for bad in (b"HTTP/2 404\r\r" + nf.encode(), b"HTTP/2 404\r\r\n\r\n" + nf.encode(), b"HTTP/2 404\r\nX: 1\r\r\n\r\n" + nf.encode(), b"HTTP/2 404\rX: ok\n\n" + nf.encode(), b"HTTP/2 404 \x01\n\n" + nf.encode(), "HTTP/2 \uff14\uff10\uff14\n\n" + nf, "HTTP/2\t404\n\n" + nf, "HTTP/2 404\n\nHTTP/guide"):
        assert dr._parse_http_included_output(bad)[2] is True
    emit = tmp_path / "emit_cr.py"; emit.write_text('import sys; sys.stdout.buffer.write(b"HTTP/2 404\\r\\r{\\"message\\":\\"Not Found\\"}")\n')
    raw_res = dr._run_cmd([sys.executable, str(emit), "-i"], cwd=tmp_path)
    assert isinstance(raw_res.stdout, bytes) and b"\r\r" in raw_res.stdout and dr._parse_http_included_output(raw_res.stdout)[2] is True
    for bad_j in ('{"message":"Not Found","x":NaN}', '{"message":"Not Found","x":Infinity}', '{"message":"Not Found","x":-Infinity}'):
        assert dr._is_valid_github_404_error(dr._CommandError("e", returncode=1, http_status=404, http_body=bad_j)) is False

    # 2. A-R5 P0-02 / R5-CHL1-P0-01 / P2-02 / R5-CHL1-P1-01: Unified FIX-13 recursive symlink protection & pkg_root/sentinel guards
    er = tmp_path / "er6"; er.mkdir()
    for d in ("src/path_clite_v2", "src/tp07_eval", "src/tp07", "src/path_clite", "tests", ".github/workflows", "bundle/registry", "bundle/models", "tp06"):
        (er / d).mkdir(parents=True)
    cfg = dataclasses.replace(_paths(tmp_path / "art6"), bundle_dir=er / "bundle", registry_dir=er / "bundle/registry", tp06_outputs_dir=er / "tp06")
    for nm, lk, is_f in (("wf", er / ".github/workflows/path_clite_v2_blind_test.yml", True), ("offpp", er / "src/tp07_eval/official_pp", False), ("reg", er / "bundle/registry/model_registry.json", True), ("tp08", er / "bundle/models/tp08_t2m_frozen", False), ("tp06", er / "tp06/legacy_weights.npz", True), ("sub", er / "src/linked_child", False)):
        v = tmp_path / f"v_{nm}"; v.mkdir(); (v / "keep.txt").write_text("ok")
        if is_f: (v / "f.dat").write_text("x"); lk.symlink_to(v / "f.dat")
        else: lk.symlink_to(v)
        for dest in (v, v / "empty_sub"):
            with pytest.raises(RuntimeError): dr._prepare_staging(dest, cfg, er, er)
            with pytest.raises(RuntimeError): dr._stage_main(dest, cfg, er, er)
        assert (v / "keep.txt").is_file()
    with pytest.raises(RuntimeError): dr._assert_destructive_child_target(ROOT / "docs/v22_reports", label="test")
    unrel = tmp_path / "unrel6"; unrel.mkdir(); _git(unrel, "init", "-b", "main")
    with pytest.raises(ValueError, match="standalone staging git repo"): dr._create_orphan_ledger_branch(unrel, mode="offline-test")
    sym_art, st6 = tmp_path / "sym_art", tmp_path / "st6"; (tmp_path / "real_art").mkdir(); st6.mkdir(); sym_art.symlink_to(tmp_path / "real_art")
    with pytest.raises(ValueError, match="symlink"): dr.export_offline_deploy_bundle(st6, {"offline_smoke_passed": True}, paths=dataclasses.replace(_paths(tmp_path / "real_art"), artifacts_dir=sym_art))

    # 3. A-R5 P1-03: Bootstrap worktree rejects symlink .github before write & verifies committed blob
    bs = tmp_path / "bs_repo"; bs.mkdir(); _git(bs, "init", "-b", "main"); _git(bs, "config", "user.name", "T"); _git(bs, "config", "user.email", "t@e.invalid")
    (bs / ".github").symlink_to(tmp_path / "real_art"); _git(bs, "add", ".github"); _git(bs, "commit", "-m", "sym")
    with pytest.raises(ValueError, match="Unsafe symlink"): dr._build_inert_coordinator_bootstrap_commit(bs, _git(bs, "rev-parse", "HEAD"), [])

    # 4. B-05-R5-2 & A-R5 P2-04: Duplicate worker ID 469268108 rejected; disabled_inactivity during polling rejected; ID drift rejected
    repo, wpid, wp, cp, CP = _REPO, _WPID, _WP, _CPW, _CP
    monkeypatch.setattr(deploy_repo, "_run_cmd", _fapi((0, _h(200, json.dumps({"id": wpid, "path": cp, "state": "disabled_manually"})).encode(), b"")))
    with pytest.raises(RuntimeError): dr._require_writer_fence(tmp_path, "gh", {}, repo, [], allow_missing_coordinator=False)
    monkeypatch.setattr(deploy_repo, "_run_cmd", lambda c, **_k: CP(c, 0, _h(200, json.dumps({"id": 469268109, "path": cp, "state": "disabled_inactivity"})).encode(), b""))
    with pytest.raises(RuntimeError, match="Unexpected coordinator workflow state"): dr._disable_newly_indexed_coordinator(tmp_path, "gh", {}, repo, [], poll_attempts=1, poll_sleep_s=0)
    monkeypatch.setattr(deploy_repo, "_run_cmd", lambda c, **_k: CP(c, 0, _h(200, json.dumps({"id": 469268110, "path": cp, "state": "active"})).encode(), b""))
    with pytest.raises(RuntimeError, match="ID changed"): dr._disable_newly_indexed_coordinator(tmp_path, "gh", {}, repo, [], poll_attempts=1, poll_sleep_s=0, expected_coord_id=469268109)
    monkeypatch.undo()

    # 5. A-R5 P1-01/02, P2-03/05/06: Coordinator blank token, subsecond verify, overflow, symlink leases/, orphan newline, publish_fence worker_run_id, dry-run sync error
    with pytest.raises(RuntimeError, match="Disallowed git"): co._run_git(["checkout", "--orphan", "_orphan_init_deadbeef\n"], cwd=tmp_path)
    now_sub = _utc(2026, 12, 29, 4, 30, 0, 800000)
    for bad_rec in ({"status": "claimed", "lease_token": "   ", "lease_expires_utc": "2026-12-29T05:00:00Z"}, {"status": "claimed", "lease_token": "b" * 32, "lease_expires_utc": "2026-12-29T04:30:00Z"}, {"status": "claimed", "lease_token": "b" * 32, "lease_expires_utc": "9999-12-31T23:59:59-23:59"}):
        assert co._classify_post_exhaustion_lease(bad_rec, now=now_sub, own_token="a" * 32)[0] is False
    sl = tmp_path / "sym_lease_repo"; sl.mkdir(); (sl / "leases").symlink_to("/home/antigravity/tp_weather_d4_d8")
    with pytest.raises(ValueError, match="symlink"): co._write_lease_file_atomic(sl, "20261229_00Z_harvest-wave1", {"a": 1})
    with pytest.raises(ValueError, match="symlink"): co.prune_old_leases(sl, now_utc=now_sub)

    bare, chain_ro, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    wt = tmp_path / "pf_wt"; cl = _acq(wt, bare, "2026-12-29T00:00:00Z", "harvest-wave1", _utc(2026, 12, 29, 3, 20))
    assert _ver(wt, bare, "2026-12-29T00:00:00Z", "harvest-wave1", cl["lease_token"], _utc(2026, 12, 29, 3, 21), mode="publish_fence")["status"] == "worker_run_id_required"
    assert _ver(wt, bare, "2026-12-29T00:00:00Z", "harvest-wave1", cl["lease_token"], _utc(2026, 12, 29, 3, 21), worker_run_id=501, mode="publish_fence")["status"] == "worker_not_bound"
    rc_dry = cli.main(["coordinator-tick", "--leases-dir", str(tmp_path / "dry_bad"), "--remote-url", str(tmp_path / "missing.git"), "--now-utc", "2026-12-29T15:20:00Z", "--dry-run"])
    dry_out = _jout(capsys); assert rc_dry == 1 and dry_out["infra_error_count"] == 1 and dry_out["sync_error"]

    # 6. A-R5 P1-04 (L7 marker RO refusal), P2-01 (set -euo pipefail in execute), P2-07 (README qualified)
    art_m = tmp_path / "art_m"; _paths(art_m); art_m.mkdir(parents=True)
    _fc_df([_fc_row("ecmwf_aifs_single", _ts("2026-12-28T00:00:00Z"), 24, _ts("2026-12-28T04:00:00Z"))]).to_parquet(art_m / "live_forecasts_v2.parquet", index=False)
    tc = cutoff.compute_cutoff_utc(_ts("2026-12-29T00:00:00Z"), "fast")
    monkeypatch.setenv("PATH_CLITE_V2_L7_MARKER_PATH", "/home/antigravity/tp_weather_d4_d8/forbidden_marker.json")
    monkeypatch.setattr(cli, "utc_now", lambda: tc + _td(seconds=10)); monkeypatch.setattr(shadow_engine_v2, "utc_now", lambda: tc + _td(seconds=10))
    with pytest.raises(PermissionError, match="Write blocked"):
        cli.main(_seal_args(art_m, "fast"))
    assert not Path("/home/antigravity/tp_weather_d4_d8/forbidden_marker.json").exists()
    exec_run = [s["run"] for s in _load_yaml_str(WORKER_WF.read_text(encoding="utf-8"))["jobs"]["blind-test"]["steps"] if s.get("id") == "execute"][0]
    assert exec_run.splitlines()[0].strip() == "set -euo pipefail"
    readme = (TIER2_DIR / "README.md").read_text(encoding="utf-8")
    assert "排队延迟 `0s`" not in readme and "100% 防重复执行" not in readme and "0s-queue dispatch" not in readme


def test_r6_b_cancellable_deadlines_timely_spread_persist_mirrors_naefs_upsert_shadow(tmp_path, monkeypatch):
    """Iter 6 Slice B regressions: B-03-R5-1..6, R5-CHL2-P0-01/02, REV1-R5, B-UPSERT-R5-1..3, B-HTTP/NAEFS/SHADOW-R5-1."""
    hu, oc, stns = official_http, official_collectors, _stn1()
    it = _ts("2026-12-29T00:00:00Z")
    tcf = cutoff.compute_cutoff_utc(it, "fast"); pdl = tcf - _td(seconds=120)

    # 1. B-03-R5-1 / REV1-R5-P1-02 / B-HTTP-R5-1: Unbuffered read1 trickle, final-chunk boundary, wrapped ReadTimeout, real TCP header drip, serial/singleton pool
    clk = {"now": _ts("2026-12-29T05:00:00Z")}
    with monkeypatch.context() as mp:
        mp.setattr(hu, "utc_now", lambda: clk["now"])
        class _SlowRaw(io.RawIOBase):
            def __init__(self): self.reads = 0
            def readable(self): return True
            def readinto(self, b):
                if self.reads >= 30: return 0
                self.reads += 1; clk["now"] += _td(seconds=0.4); b[0] = 120; return 1
        sr = _SlowRaw()
        raw_r = HTTPResponse(body=io.BufferedReader(sr, buffer_size=64), headers={"Content-Length": "30"}, status=200, preload_content=False)
        rr = requests.Response(); rr.status_code = 200; rr.url = "https://e.invalid/tr"; rr.raw = raw_r
        assert hu.request_with_retry(SimpleNamespace(request=lambda *a, **k: rr), "GET", rr.url, deadline_utc=clk["now"] + _td(seconds=1.0), max_attempts=1).error_reason == "timeout" and sr.reads <= 3

        dl_b = clk["now"] + _td(seconds=1.0)
        class _Bnd:
            status_code, headers, url = 200, {}, "https://e.invalid/b"
            def iter_content(self, chunk_size=65536): clk["now"] = dl_b - _td(microseconds=500); yield b"ok_final"
            def close(self): pass
        rb = hu.request_with_retry(SimpleNamespace(request=lambda *a, **k: _Bnd()), "GET", "https://e.invalid/b", deadline_utc=dl_b, max_attempts=1)
        assert rb.error_reason == "ok" and rb.content == b"ok_final"
        assert hu.request_with_retry(SimpleNamespace(request=lambda *a, **k: (_ for _ in ()).throw(requests.exceptions.ConnectionError(ReadTimeoutError(None, None, "read timed out")))), "GET", "https://e.invalid/rt", max_attempts=1).error_reason == "timeout"

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", 0)); port = srv.getsockname()[1]; srv.listen(2)
    def _drip():
        try:
            c, _ = srv.accept(); c.recv(4096); c.sendall(b"HTTP/1.1 200 OK\r\n")
            for i in range(6):
                time.sleep(0.25)
                try: c.sendall(f"X-H{i}: v\r\n".encode())
                except OSError: break
            c.close()
        except OSError: pass
    threading.Thread(target=_drip, daemon=True).start()
    t0m = time.monotonic()
    with hu.build_http_session(ipv4_only=True) as s_tcp:
        rd = hu.request_with_retry(s_tcp, "GET", f"http://127.0.0.1:{port}/d", deadline_utc=hu.utc_now() + _td(milliseconds=350), max_attempts=1)
    srv.close(); assert rd.error_reason == "timeout" and (time.monotonic() - t0m) < 0.8
    for w, n in ((1, 3), (4, 1)):
        ce = threading.Event(); t0p = time.monotonic()
        rp = oc._run_cancellable_pool(lambda x: (time.sleep(0.35), "ok")[1], list(range(n)), workers=w, deadline_ts=hu.utc_now() + _td(milliseconds=70), cancel_event=ce, on_timeout=lambda x, c: ("to", c))
        assert (time.monotonic() - t0p) < 0.25 and ce.is_set() and all(x[0] == "to" for x in rp)

    # 2. R5-CHL2-P0-01: Real-wallclock parallel NAEFS preserves timely sibling leads {12, 24} when lead 6 stalls
    with monkeypatch.context() as mp:
        mp.setattr(oc, "request_with_retry", lambda _s, _m, u, cancel_event=None, **k: ((cancel_event.wait(2.0) if cancel_event else time.sleep(2.0)), _HR(None, b"", {}, u, hu.utc_now(), "timeout", "st"))[1] if "bcf006" in u else _HR(200, b"GRIB" + b"\x00" * 32, {"Last-Modified": (hu.utc_now() - _td(seconds=5)).strftime("%a, %d %b %Y %H:%M:%S GMT")}, u, hu.utc_now(), "ok", None))
        mp.setattr(oc, "decode_naefs_grib2_bytes", lambda *a, **k: {"2t": np.array([1.25]), "10si": np.array([2.1])})
        df_par = oc.fetch_naefs_bc(stns, it, [6, 12, 24], stats=("gespr",), max_workers=3, deadline_utc=hu.utc_now() + _td(milliseconds=220))
        assert set(df_par.loc[df_par["missing_reason"] == "ok", "forecast_lead_hours"]) == {12, 24}

    # 3. B-03-R5-2 (11s slow optional upsert & OSError) + B-03-R5-3 ([timeout, 403] vs [403, timeout]) + B-03-R5-5 (preflight + cross-model fairness) + B-03-R5-6 + B-NAEFS-R5-1
    with monkeypatch.context() as mp:
        for mode in ("slow11", "oserr"):
            clk["now"] = pdl - _td(seconds=11); gp = {"n": 0}
            for m in (hu, oc, collectors_v2): mp.setattr(m, "utc_now", lambda: clk["now"])
            mp.setattr(cv2.time, "sleep", lambda s: clk.__setitem__("now", clk["now"] + _td(seconds=float(s))))
            mp.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda _s, _i, ls, *, models, _g=gp, **_k: (_g.__setitem__("n", _g["n"] + 1), _fc_df([_fc_row("noaa_gfs", it, ls[0], clk["now"], reason="http_404_not_published" if _g["n"] == 1 else "ok")]))[1] if models[0] == "noaa_gfs" else (clk.__setitem__("now", clk["now"] + _td(seconds=0.5)), _fc_df([_fc_row(models[0], it, ls[0], clk["now"], is_spread=True)]))[1])
            orig_u = sc.upsert_live_forecasts_v2
            def _u(df, dest, _m=mode, _ou=orig_u, **kw):
                if "noaa_gefs_spr" in set(df["model_name"]):
                    if _m == "slow11": clk["now"] += _td(seconds=11.0)
                    else: raise OSError("opt_fail")
                return _ou(df, dest, **kw)
            mp.setattr(collectors_v2, "upsert_live_forecasts_v2", _u)
            do, ro = cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / f"r6_{mode}"), stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gfs", "noaa_gefs_spr"], max_workers=1, poll_until_utc=tcf, poll_interval_s=5.0)
            assert gp["n"] == 2 and ro["stopped_reason"] in ("all_complete", "all_point_models_complete") and do.loc[do["model_name"] == "noaa_gfs", "missing_reason"].item() == "ok"

        mp.setattr(collectors_v2, "upsert_live_forecasts_v2", sc.upsert_live_forecasts_v2)
        for order in (("to", "403"), ("403", "to")):
            clk["now"] = _ts("2026-12-29T04:00:00Z"); att = {"g": 0, "s": 0}
            mp.setattr(oc, "request_with_retry", lambda _s, _m, u, _o=order, **k: _HR(None, b"", {}, u, clk["now"], "timeout", "to") if _o[0 if "amazonaws" in u else 1] == "to" else _HR(403, b"no", {}, u, clk["now"], "http_403_forbidden", "403"))
            ofr = oc.fetch_raw_nwp_comparators
            mp.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda s, i, ls, *, models, deadline_utc=None, _a=att, **k: (_a.__setitem__("g", _a["g"] + 1), _fc_df([_fc_row("noaa_gfs", it, ls[0], clk["now"], reason="http_404_not_published" if _a["g"] < 3 else "ok")]))[1] if models[0] == "noaa_gfs" else (_a.__setitem__("s", _a["s"] + 1), ofr(s, i, ls, models=(models[0],), max_workers=1, deadline_utc=deadline_utc))[1])
            cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / f"mix_{order[0]}"), stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gfs", "noaa_gefs_spr"], max_workers=1, poll_until_utc=tcf, poll_interval_s=5.0)
            assert att == {"g": 3, "s": 2}

        clk["now"] = _ts("2026-12-29T04:00:00Z"); cm = {"g": 0, "n": 0}
        mp.setattr(collectors_v2, "fetch_raw_nwp_comparators", lambda s, i, ls, *, models, deadline_utc=None, **k: (cm.__setitem__("g", cm["g"] + 1), clk.__setitem__("now", pd.Timestamp(deadline_utc)), _fc_df([_fc_row("noaa_gefs_spr", it, h, clk["now"], reason="timeout") for h in ls]))[2])
        mp.setattr(collectors_v2, "fetch_naefs_bc", lambda s, i, ls, *, stats=("gespr",), deadline_utc=None, **k: (cm.__setitem__("n", cm["n"] + 1), _fc_df([_fc_row("naefs_bc_gespr", it, h, clk["now"], spr=1.3) for h in ls]))[1])
        df_cm, _ = cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / "cm_fair"), stations_df=stns, leads=[6, 12, 24], extrema_leads=[], models=["noaa_gefs_spr", "naefs_bc_gespr"], max_workers=1, poll_until_utc=tcf, poll_interval_s=5.0)
        assert cm["n"] >= 1 and set(df_cm.loc[(df_cm["model_name"] == "naefs_bc_gespr") & (df_cm["missing_reason"] == "ok"), "forecast_lead_hours"]) == {6, 12, 24}

        dl_pf = clk["now"] + _td(milliseconds=5)
        mp.setattr(oc, "request_with_retry", lambda _s, _m, u, **k: _HR(None, b"", {}, u, clk["now"], "timeout", "pf", attempted_http=False))
        assert set(oc.fetch_naefs_bc(stns, it, [6, 12], stats=("gespr",), max_workers=1, deadline_utc=dl_pf).attrs["deferred_leads"]) == {("naefs_bc_gespr", 6), ("naefs_bc_gespr", 12)}
        assert set(oc.fetch_raw_nwp_comparators(stns, it, [6, 12], models=("noaa_gefs_spr",), max_workers=1, deadline_utc=dl_pf).attrs["deferred_leads"]) == {("noaa_gefs_spr", 6), ("noaa_gefs_spr", 12)}

        dl_de = clk["now"] + _td(seconds=1)
        mp.setattr(oc, "request_with_retry", lambda _s, _m, u, **k: _HR(200, b"GRIB" + b"\x00" * 32, {}, u, clk["now"], "ok", None))
        mp.setattr(oc, "decode_naefs_grib2_bytes", lambda *a, **k: (clk.__setitem__("now", dl_de + _td(seconds=1)), (_ for _ in ()).throw(ValueError("bad")))[1])
        dfe = oc.fetch_naefs_bc(stns, it, [24], stats=("gespr",), max_workers=1, deadline_utc=dl_de)
        assert dfe.iloc[0]["missing_reason"] == "timeout" and not dfe.attrs["lead_http_statuses"]

        for bad_d in ({"2t": np.array([-2.0])}, {"2t": np.array([np.inf]), "10si": np.array([1.5])}):
            mp.setattr(oc, "decode_naefs_grib2_bytes", lambda *a, _bd=bad_d, **k: _bd)
            db = oc.fetch_naefs_bc(stns, it, [24], stats=("gespr",), max_workers=1)
            assert db.iloc[0]["missing_reason"] == "decode_error" and db.iloc[0]["availability_tier"] == "live_unavailable"

    # 4. B-UPSERT-R5-1/2/3: dir fsync (with real EIO surfacing & EINVAL ignore), fractional/mixed PK, incomplete_ensemble vocab & pre-replace contract guard
    dest = tmp_path / "ups.parquet"
    with pytest.raises(ValueError, match="Non-integer"): sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("ecmwf_aifs_ens_mean", it, 12, it, n_members=51), {**_fc_row("ecmwf_aifs_ens_mean", it, 12, it, n_members=51), "forecast_lead_hours": 12.1}]), dest)
    dm, _ = sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("ecmwf_aifs_ens_mean", it, 12, it, n_members=51), {**_fc_row("ecmwf_aifs_ens_mean", it, 12, it, n_members=51), "forecast_lead_hours": "12"}]), dest)
    assert len(dm) == 1 and sc.validate_parquet_contract(dest, sc.LIVE_FORECASTS_V2_SCHEMA, primary_key=sc.LIVE_FORECASTS_V2_PK)["pk_duplicates"] == 0
    dq, _ = sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("ecmwf_aifs_ens_mean", it, 24, it, n_members=50)]), dest)
    assert dq.loc[dq["forecast_lead_hours"] == 24, "missing_reason"].item() == "incomplete_ensemble" and sc.validate_parquet_contract(dest, sc.LIVE_FORECASTS_V2_SCHEMA, primary_key=sc.LIVE_FORECASTS_V2_PK)["rows"] == 2
    old_b = dest.read_bytes()
    with pytest.raises(ValueError, match="unknown missing_reason"): sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("noaa_gfs", it, 48, it, reason="bogus_reason")]), dest)
    assert dest.read_bytes() == old_b
    with monkeypatch.context() as mp:
        orig_fsync = os.fsync; seen_fs = {"n": 0}
        def _eio_dir(fd):
            seen_fs["n"] += 1
            if seen_fs["n"] == 2: raise OSError(errno.EIO, "disk err")
            return orig_fsync(fd)
        mp.setattr(os, "fsync", _eio_dir)
        with pytest.raises(OSError) as ei: sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("noaa_gfs", it, 72, it)]), dest)
        assert ei.value.errno == errno.EIO and dest.is_file() and sc.validate_parquet_contract(dest, sc.LIVE_FORECASTS_V2_SCHEMA, primary_key=sc.LIVE_FORECASTS_V2_PK)["rows"] == 3

    # 5. B-SHADOW-R5-1: Explicit diagnostic spread exclusion before shadow-model builders
    eng = se2.ShadowEngineV2(paths=_paths(tmp_path / "sh6"), enable_legacy_comparators=False, enable_tp08=False, enable_ext_t2m=False, num_threads=1)
    seen_builders: list[set[str]] = []
    orig_v21 = eng._generate_v21_rows
    def _spy(g, sid, adm, adm_m, live_f, *a, **k):
        seen_builders.extend([set(adm["model_name"]), set(adm_m["model_name"]), set(live_f["model_name"])])
        return orig_v21(g, sid, adm, adm_m, live_f, *a, **k)
    monkeypatch.setattr(eng, "_generate_v21_rows", _spy)
    t_ok = tcf - _td(minutes=10)
    mix_df = _fc_df([_fc_row("noaa_gfs", it, 24, t_ok, lm=t_ok), _fc_row("naefs_bc_gespr", it, 24, t_ok, lm=t_ok, n_members=30), _fc_row("noaa_gefs_spr", it, 24, t_ok, lm=t_ok, n_members=30)])
    eng.generate_shadow_frame(mix_df, None, cycle_utc=it, cutoff_channel="fast", cutoff_mode="prospective_strict", issued_utc=tcf + _td(seconds=5), target_leads=(24,), extrema_leads=())
    assert seen_builders and all(not (s & cutoff.SPREAD_DIAGNOSTIC_MODELS) for s in seen_builders)


def test_r7_a_strict_http_dup_json_reverse_links_worker_id_nondict_l7_marker_readme(tmp_path, monkeypatch, capsys):
    """Iter 7 Slice A regressions: P0-A, B-R6 P1-01, A-R6 P2-01..05."""
    nf = '{"message":"Not Found"}'
    for bad in (f"HTTP/2 404 Not\tFound\r\n\r\n{nf}", f"HTTP/2 404 \t\r\n\r\n{nf}", f"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 404 Not Found\n\n{nf}", f"HTTP/1.1 100 Continue\n\nHTTP/1.1 404 Not Found\r\n\r\n{nf}"):
        assert dr._parse_http_included_output(bad)[2] is True
    for ok_b in (f"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 404 Not Found\r\n\r\n{nf}", f"HTTP/1.1 100 Continue\n\nHTTP/1.1 404 Not Found\n\n{nf}"):
        assert dr._parse_http_included_output(ok_b)[:3] == (404, nf, False)
    for dj in ('{"id":469268108,"id":777,"path":"' + _CPW + '","state":"disabled_manually"}', '{"id":777,"path":"' + _CPW + '","state":"active","state":"disabled_manually"}'):
        with pytest.raises(ValueError, match="duplicate JSON key"): dr._json_loads_strict(dj)
        monkeypatch.setattr(dr, "_run_cmd", _fapi((0, _h(200, dj).encode(), b"")))
        with pytest.raises(ValueError, match="duplicate JSON key"): dr._require_writer_fence(tmp_path, "gh", {}, _REPO, [], allow_missing_coordinator=True)
    monkeypatch.setattr(dr, "_run_cmd", _fapi((1, f"HTTP/2 404 Not\tFound\r\n\r\n{nf}".encode(), b"404")))
    with pytest.raises(RuntimeError): dr._require_writer_fence(tmp_path, "gh", {}, _REPO, [], allow_missing_coordinator=True)
    monkeypatch.undo()

    er, s1, s2 = tmp_path / "er7", tmp_path / "rs1", tmp_path / "rs2"
    (er / "src/path_clite_v2").mkdir(parents=True); (er / "src/path_clite_v2/k.py").write_text("x=1\n")
    s1.mkdir(); (s1 / "src").symlink_to(er / "src")
    (s2 / "src").mkdir(parents=True); (s2 / "src/nlk").symlink_to(er / "src/path_clite_v2")
    dc: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(dr.shutil, "rmtree", lambda p, *a, **k: dc.append(f"rm:{p}"))
        mp.setattr(Path, "unlink", lambda self, *a, **k: dc.append(f"ul:{self}"))
        for stg in (s1, s2):
            with pytest.raises(RuntimeError, match="reverse staging symlink"): dr._stage_main(stg, _paths(tmp_path / "a7"), er, er)
    assert dc == [] and (er / "src/path_clite_v2/k.py").is_file()

    bare, chain_ro, _, _, _ = _init_bare_remote_with_main_and_ledger(tmp_path)
    wt, cyc, t0 = tmp_path / "wt7", "2026-12-29T00:00:00Z", _utc(2026, 12, 29, 3, 20)
    tok = _acq(wt, bare, cyc, "harvest-wave1", t0)["lease_token"]
    assert _ver(wt, bare, cyc, "harvest-wave1", tok, t0, worker_run_id=7)["proceed"] is True
    for bw in ("7", 7.5, "bad", True, 0, -1, None):
        r = _ver(wt, bare, cyc, "harvest-wave1", tok, t0, worker_run_id=bw, mode="publish_fence")
        assert r["proceed"] is False and r["status"] in ("worker_run_id_invalid", "worker_run_id_required")
    base_rec = _read_remote_lease(bare, "20261229_00Z_harvest-wave1")
    for bsw in ("7", 7.5, "bad", True, 0, -1):
        with monkeypatch.context() as mp:
            mp.setattr(co, "sync_lease_repo", lambda *a, **k: True)
            mp.setattr(co, "_validate_safe_lease_dir", lambda p, **k: (Path(p).mkdir(parents=True, exist_ok=True), Path(p).resolve())[1])
            mp.setattr(co, "_read_lease_file", lambda *a, _r={**base_rec, "worker_run_id": bsw}, **k: dict(_r))
            rv = _ver(tmp_path / "sw", bare, cyc, "harvest-wave1", tok, t0, worker_run_id=7, mode="publish_fence")
            assert rv["proceed"] is False and rv["status"] == "worker_run_id_invalid"
    for idx_j, raw_j in enumerate(("[1]", "[]", "null", "42")):
        nd = tmp_path / f"nd_{idx_j}"; co.init_isolated_lease_repo(nd, remote_url=str(bare))
        (nd / "leases").mkdir(parents=True, exist_ok=True); (nd / "leases/20261229_12Z_harvest-wave1.json").write_text(raw_j)
        with pytest.raises(ValueError, match="Invalid lease JSON object"): co._read_lease_file(nd, "20261229_12Z_harvest-wave1")
        with monkeypatch.context() as mp:
            mp.setattr(co, "sync_lease_repo", lambda *a, **k: True)
            assert cli.main(["coordinator-tick", "--leases-dir", str(nd), "--now-utc", "2026-12-29T15:20:00Z", "--dry-run"]) == 1
            od = _jout(capsys); assert od["infra_error_count"] == 1 and od["sync_error"]
            assert co.run_coordinator_tick(nd, ledger_chain_path=chain_ro, now_fn=lambda: _utc(2026, 12, 29, 15, 20), dispatch_github=False)["infra_error_count"] >= 1

    am = tmp_path / "am7"; am.mkdir(parents=True)
    _fc_df([_fc_row("ecmwf_aifs_single", _ts("2026-12-28T00:00:00Z"), 24, _ts("2026-12-28T04:00:00Z"))]).to_parquet(am / "live_forecasts_v2.parquet", index=False)
    tc = cutoff.compute_cutoff_utc(_ts(cyc), "fast")
    with monkeypatch.context() as mp:
        mp.setenv("PATH_CLITE_V2_L7_MARKER_PATH", str(tmp_path / "ro/m.json"))
        mp.setattr(cli, "utc_now", lambda: tc + _td(seconds=10)); mp.setattr(se2, "utc_now", lambda: tc + _td(seconds=10))
        mp.setattr(Path, "write_text", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("denied")) if self.name == "m.json" else Path.write_bytes(self, a[0].encode()))
        with pytest.raises(RuntimeError, match="L7_REFUSAL_MARKER_WRITE_ERROR"): cli.main(_seal_args(am, "fast"))
        assert "L7_REFUSAL_MARKER_WRITE_ERROR:" in capsys.readouterr().err
    assert _run_workflow_lease_classifier(exec_outcome="failure", gate_outcome="success", push_outcome="skipped", marker_path=tmp_path / "no.json", extra_env={"PATH_CLITE_V2_L7_REFUSED": "true"}) == "failed_l7"
    rm = (TIER2_DIR / "README.md").read_text(encoding="utf-8")
    assert "cutoff - 120s" in rm and "lead=12h" in rm and "不设 `cutoff + 1s` 执行上限" in rm


def test_r7_b_real_tcp_read1_nonblock_cancel_opt_norm_delayed_sess_m4_cas_longdouble_vocab_shadow(tmp_path, monkeypatch):
    """Iter 7 Slice B regressions: P0-B/C, P1-02..06, P2-01..03, R6-CHL2 & REV1-R6 real-TCP closures."""
    stns, it = _stn1(), _ts("2026-12-29T00:00:00Z")
    tcf = cutoff.compute_cutoff_utc(it, "fast"); pdl = tcf - _td(seconds=120)

    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", 0)); port = srv.getsockname()[1]; srv.listen(16)
    v2t = _make_synthetic_gespr_grib2(short_name="2t", value=1.45, step_hours=12)
    def _srv():
        for _ in range(9):
            try: c, _ = srv.accept()
            except OSError: break
            def _h(conn):
                try:
                    rq = conn.recv(4096)
                    if b"/tr" in rq:
                        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 30\r\n\r\n")
                        for _ in range(15): time.sleep(0.15); conn.sendall(b"x")
                    elif b"/tc" in rq: conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n0123456789")
                    elif b"/rs" in rq: conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n12345"); conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
                    elif b"/st" in rq: conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n12345"); time.sleep(2.0)
                    else: conn.sendall(f"HTTP/1.1 200 OK\r\nContent-Length: {len(v2t)}\r\n\r\n".encode() + v2t)
                except OSError: pass
                finally:
                    try: conn.close()
                    except Exception: pass
            threading.Thread(target=_h, args=(c,), daemon=True).start()
    threading.Thread(target=_srv, daemon=True).start()
    u = lambda p: f"http://127.0.0.1:{port}{p}"
    with hu.build_http_session(ipv4_only=True) as s:
        for icw in (False, True):
            t0 = time.monotonic()
            assert hu.request_with_retry(s, "GET", u("/tr"), deadline_utc=hu.utc_now() + _td(milliseconds=250), max_attempts=1, _in_cancellable_worker=icw).error_reason == "timeout" and (time.monotonic() - t0) < 0.5
        for path in ("/tc", "/rs"):
            assert hu.request_with_retry(s, "GET", u(path), deadline_utc=hu.utc_now() + _td(seconds=2), max_attempts=1).error_reason == "network_error"
        t0 = time.monotonic()
        assert hu.request_with_retry(s, "GET", u("/st"), timeout=(10.0, 0.15), deadline_utc=hu.utc_now() + _td(seconds=0.8), max_attempts=1).error_reason == "timeout" and (time.monotonic() - t0) < 0.45
    ce, ar, al = threading.Event(), [], threading.Lock(); dlm = hu.utc_now() + _td(milliseconds=220)
    def _ml(p):
        with hu.build_http_session(ipv4_only=True) as s2:
            return p, hu.request_with_retry(s2, "GET", u(p), deadline_utc=dlm, cancel_event=ce, active_resps=ar, active_lock=al, _in_cancellable_worker=True, max_attempts=1).error_reason
    t0 = time.monotonic()
    res_m = oc._run_cancellable_pool(_ml, ["/st", "/o1", "/o2"], workers=3, deadline_ts=dlm, cancel_event=ce, on_timeout=lambda p, _: (p, "timeout"), active_resps=ar, active_lock=al)
    srv.close(); assert dict(res_m) == {"/st": "timeout", "/o1": "ok", "/o2": "ok"} and (time.monotonic() - t0) < 0.4

    ev = threading.Event()
    class _BR(io.RawIOBase):
        def readable(self): return True
        def readinto(self, b): ev.wait(1.0); return 0
    rb = requests.Response(); rb.status_code, rb.url = 200, "http://e.invalid/b"
    rb.raw = HTTPResponse(body=io.BufferedReader(_BR(), buffer_size=64), headers={"Content-Length": "10"}, status=200, preload_content=False)
    t0 = time.monotonic()
    assert hu.request_with_retry(SimpleNamespace(request=lambda *a, **k: rb), "GET", rb.url, deadline_utc=hu.utc_now() + _td(milliseconds=90), max_attempts=1).error_reason == "timeout" and (time.monotonic() - t0) < 0.18
    class _BC:
        status_code, headers, url = 200, {}, "http://e.invalid/c"
        def iter_content(self, chunk_size=65536): ev.wait(1.0); yield b"x"
        def close(self): ev.wait(1.0)
    t0 = time.monotonic()
    assert hu.request_with_retry(SimpleNamespace(request=lambda *a, **k: _BC()), "GET", "http://e.invalid/c", deadline_utc=hu.utc_now() + _td(milliseconds=80), max_attempts=1).error_reason == "timeout" and (time.monotonic() - t0) < 0.16
    ev.set()

    clk = {"now": _ts("2026-12-29T05:00:00Z")}
    with monkeypatch.context() as mp:
        for m in (hu, oc, cv2): mp.setattr(m, "utc_now", lambda: clk["now"])
        dl_g, gzb = clk["now"] + _td(seconds=1), gzip.compress(b"gz_ok")
        class _GR(io.RawIOBase):
            def __init__(self, d): self.b, self.f = io.BytesIO(d), True
            def readable(self): return True
            def readinto(self, dst):
                if self.f: self.f = False; clk["now"] = dl_g - _td(microseconds=500)
                d = self.b.read(len(dst)); dst[:len(d)] = d; return len(d)
        for hdrs, rd, exp in (({"Content-Length": str(len(gzb)), "Content-Encoding": "gzip"}, gzb, b"gz_ok"), ({}, b"eof_ok", b"eof_ok")):
            clk["now"] = _ts("2026-12-29T05:00:00Z")
            rq = requests.Response(); rq.status_code, rq.url = 200, "http://e.invalid/g"
            rq.raw = HTTPResponse(body=io.BufferedReader(_GR(rd)), headers=hdrs, status=200, preload_content=False)
            og = hu.request_with_retry(SimpleNamespace(request=lambda *a, _r=rq, **k: _r), "GET", rq.url, deadline_utc=dl_g, max_attempts=1)
            assert og.error_reason == "ok" and og.content == exp
        clk["now"] = _ts("2026-12-29T05:00:00Z")
        mp.setattr(oc, "request_with_retry", lambda _s, _m, u_, **k: (clk.__setitem__("now", dl_g - _td(microseconds=500)), _HR(200, b"GRIB" + b"\x00" * 32, {}, u_, clk["now"], "ok", None))[1])
        mp.setattr(oc, "decode_naefs_grib2_bytes", lambda *a, **k: {"2t": np.array([1.2]), "10si": np.array([1.5])})
        assert oc.fetch_naefs_bc(stns, it, [24], stats=("gespr",), max_workers=1, deadline_utc=dl_g).iloc[0]["missing_reason"] == "ok"

        clk["now"] = pdl - _td(seconds=11); gcalls, ts0 = [], clk["now"]
        mp.setattr(cv2.time, "sleep", lambda s: clk.__setitem__("now", clk["now"] + _td(seconds=float(s))))
        onorm = cv2.normalize_live_forecasts_v2_df
        mp.setattr(cv2, "normalize_live_forecasts_v2_df", lambda df, *a, **k: (clk.__setitem__("now", ts0 + _td(seconds=11)) if (not df.empty and "noaa_gefs_spr" in set(df["model_name"])) else None, onorm(df, *a, **k))[1])
        mp.setattr(cv2, "fetch_raw_nwp_comparators", lambda _s, _i, ls, *, models, **_k: (gcalls.append((clk["now"] - ts0).total_seconds()), _fc_df([_fc_row("noaa_gfs", it, ls[0], clk["now"], reason="http_404_not_published" if len(gcalls) == 1 else "ok")]))[1] if models[0] == "noaa_gfs" else (clk.__setitem__("now", clk["now"] + _td(seconds=0.5)), _fc_df([_fc_row("noaa_gefs_spr", it, ls[0], clk["now"], is_spread=True)]))[1])
        dn, rn = cv2.collect_cycle_forecasts_v2(it, paths=_paths(tmp_path / "p0c"), stations_df=stns, leads=[24], extrema_leads=[], models=["noaa_gfs", "noaa_gefs_spr"], max_workers=1, poll_until_utc=tcf, poll_interval_s=5.0)
        assert len(gcalls) == 2 and gcalls[1] == pytest.approx(5.0) and rn["stopped_reason"] in ("all_complete", "all_point_models_complete") and dn.loc[dn["model_name"] == "noaa_gfs", "missing_reason"].item() == "ok"

    with monkeypatch.context() as mp:
        obs, hcnt = oc.build_http_session, {"n": 0}
        mp.setattr(oc, "build_http_session", lambda *a, **k: (time.sleep(0.16), obs(*a, **k))[1])
        mp.setattr(hu, "request_with_retry", lambda *a, **k: (hcnt.__setitem__("n", hcnt["n"] + 1), _HR(200, b"", {}, "", hu.utc_now(), "ok", None))[1])
        for mod, fn in (("noaa_gefs_spr", lambda d: oc.fetch_raw_nwp_comparators(stns, it, [24], models=("noaa_gefs_spr",), max_workers=1, deadline_utc=d)), ("naefs_bc_gespr", lambda d: oc.fetch_naefs_bc(stns, it, [24], stats=("gespr",), max_workers=1, deadline_utc=d))):
            assert (mod, 24) in set(fn(hu.utc_now() + _td(milliseconds=40)).attrs.get("deferred_leads") or ()) and hcnt["n"] == 0

    tok_ts, tlate = _ts("2026-12-29T09:57:45Z"), _ts("2026-12-29T10:02:05Z")
    m4r = _fc_row("naefs_bc_geavg", it, 24, tlate, lm=tok_ts - _td(seconds=30), t2m=5.0, fc_t2m_spread_c=2.0, t2m_first_seen_utc=tlate, t2m_upstream_lm_utc=tok_ts - _td(seconds=30))
    m4p = tmp_path / "m4.parquet"; pd.DataFrame([m4r]).to_parquet(m4p, index=False)
    imp = cv2.import_m4_cached_forecasts(m4p)
    assert set(imp["model_name"]) == {"naefs_bc_geavg", "naefs_bc_gespr"} and imp.loc[imp["model_name"] == "naefs_bc_geavg", "fc_t2m_spread_c"].isna().all()
    d14 = tmp_path / "d14.parquet"; sc.upsert_live_forecasts_v2(pd.DataFrame([m4r]), d14)
    r14, _ = sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("naefs_bc_geavg", it, 24, tok_ts, lm=tok_ts - _td(seconds=30), t2m=5.0, t2m_first_seen_utc=tok_ts, t2m_upstream_lm_utc=tok_ts - _td(seconds=30))]), d14)
    assert r14.iloc[0]["t2m_first_seen_utc"] == tok_ts and pd.isna(r14.iloc[0]["fc_t2m_spread_c"]) and "naefs_bc_geavg" in set(cutoff.apply_cutoff_gate(r14, it, "full", "prospective_strict").admitted_df["model_name"])

    d15 = tmp_path / "d15.parquet"; sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("noaa_gfs", it, 24, tok_ts, lm=pd.NaT, reason="http_404_not_published")]), d15)
    owt, fired = sc.pq.write_table, {"n": 0}
    with monkeypatch.context() as mp:
        mp.setattr(sc.pq, "write_table", lambda tbl, p, *a, **k: (owt(tbl, p, *a, **k), (fired.__setitem__("n", 1), sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("noaa_gfs", it, 24, tok_ts + _td(seconds=5), t2m=11.0)]), d15)) if fired["n"] == 0 else None)[0])
        sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("noaa_gefs_spr", it, 24, tok_ts + _td(seconds=2), spr=1.8)]), d15)
    f15 = pd.read_parquet(d15)
    assert f15.loc[f15["model_name"] == "noaa_gfs", "forecast_t2m_c"].item() == 11.0 and f15.loc[f15["model_name"] == "noaa_gefs_spr", "missing_reason"].item() == "ok" and not list(d15.parent.glob("*.lock"))
    ob15 = d15.read_bytes()
    with pytest.raises(ValueError, match="unknown missing_reason"): sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("noaa_gfs", it, 24, tok_ts + _td(seconds=9), reason="bogus_reason")]), d15)
    assert d15.read_bytes() == ob15
    ldb = np.longdouble("12.000000000000000001"); assert ldb != 12
    for df_ld in (pd.DataFrame([_fc_row("noaa_gfs", it, 12, tok_ts)] * 2).assign(forecast_lead_hours=pd.Series([12, ldb], dtype=object)), pd.DataFrame([_fc_row("noaa_gfs", it, 12, tok_ts)]).assign(forecast_lead_hours=pd.Series(np.array([ldb], dtype=np.longdouble))), pd.DataFrame([{**_fc_row("noaa_gfs", it, 12, tok_ts), "forecast_lead_hours": 40000}])):
        with pytest.raises(ValueError): sc.upsert_live_forecasts_v2(df_ld, d15)
    for eno in (errno.EINVAL, errno.EBADF, errno.ENOSYS, errno.EPERM):
        with monkeypatch.context() as mp:
            ofs, cnt = os.fsync, {"n": 0}
            mp.setattr(os, "fsync", lambda fd, _e=eno, _c=cnt: (_c.__setitem__("n", _c["n"] + 1), (_ for _ in ()).throw(OSError(_e, "ign")) if _c["n"] == 2 else ofs(fd))[1])
            sc.upsert_live_forecasts_v2(pd.DataFrame([_fc_row("noaa_gfs", it, 48, tok_ts)]), d15)

    eng7 = se2.ShadowEngineV2(paths=_paths(tmp_path / "sh7"), enable_legacy_comparators=False, enable_tp08=True, enable_ext_t2m=False, num_threads=1)
    spys: list[set[str]] = []
    for attr in ("_generate_v21_rows", "_generate_tp08_rows"):
        ofn = getattr(eng7, attr)
        monkeypatch.setattr(eng7, attr, lambda *a, _o=ofn, **k: ([spys.append(set(x["model_name"])) for x in a if isinstance(x, pd.DataFrame) and "model_name" in x.columns], _o(*a, **k))[1])
    tso = tcf - _td(minutes=10)
    mix7 = _fc_df([_fc_row(m, it, 24, tso, lm=tso, t2m=2.0, fc_wind_ms=3.0, fc_wind_raw_ms=3.0, fc_rh_pct=45.0, fc_cloud_pct=20.0, fc_sp_hpa=650.0) for m in ("noaa_gfs", "ecmwf_aifs_single", "dwd_icon_global", "noaa_gefs_avg")] + [_fc_row(m, it, 24, tso, lm=tso, n_members=30) for m in ("naefs_bc_gespr", "noaa_gefs_spr")])
    eng7.generate_shadow_frame(mix7, None, cycle_utc=it, cutoff_channel="fast", cutoff_mode="prospective_strict", issued_utc=tcf + _td(seconds=5), target_leads=(24,), extrema_leads=())
    assert len(spys) >= 4 and all(not (s & cutoff.SPREAD_DIAGNOSTIC_MODELS) for s in spys)


def test_r8_geavg_provenance_and_m4_split(tmp_path):
    """Iter 8: R7-CHL2-P0-01, R7-CHL2-P1-01/REV2-R7-P1-01, R7-CHL2-P2-01."""
    it = _ts("2026-12-29T00:00:00Z")
    t55l, t55f, t57l, t57f = _ts("2026-12-29T09:55:00Z"), _ts("2026-12-29T09:55:15Z"), _ts("2026-12-29T09:57:15Z"), _ts("2026-12-29T09:57:45Z")
    t59l, t59f, t00l, t00f = _ts("2026-12-29T09:59:00Z"), _ts("2026-12-29T09:59:15Z"), _ts("2026-12-29T10:00:30Z"), _ts("2026-12-29T10:00:45Z")
    t02l, t02f = _ts("2026-12-29T10:02:00Z"), _ts("2026-12-29T10:02:05Z")
    g = lambda l, f, lm, **kw: _fc_row("naefs_bc_geavg", it, l, f, lm=lm, t2m=kw.pop("t2m", 5.0), t2m_upstream_lm_utc=kw.pop("tl", lm), t2m_first_seen_utc=kw.pop("tf", f), **kw)
    up = lambda rs, p: sc.upsert_live_forecasts_v2(pd.DataFrame(rs), p)[0]
    gt = lambda d, m="prospective_strict": cutoff.apply_cutoff_gate(d, it, "full", m)

    for qc, qv in (("fc_t2m_p50_c", 6.25), ("fc_t2m_p90_c", 9.99)):
        p = tmp_path / f"p0_{qc}.parquet"; up([g(24, t02f, t02l, **{qc: qv})], p); m = up([g(24, t57f, t57l)], p)
        assert m.iloc[0][qc] == qv and m.iloc[0]["t2m_first_seen_utc"] == t02f and len(gt(m).admitted_df) == 0
    pa = tmp_path / "p0a.parquet"; up([g(24, t02f, t02l, fc_t2m_spread_c=2.0, fc_t2m_p50_c=6.25)], pa); ma = up([g(24, t57f, t57l, t2m=4.8)], pa)
    assert pd.isna(ma.iloc[0]["fc_t2m_p50_c"]) and pd.isna(ma.iloc[0]["fc_t2m_spread_c"]) and ma.iloc[0]["forecast_t2m_c"] == 4.8 and len(gt(ma).admitted_df) == 1

    for via in (False, True):
        p = tmp_path / f"p1a_{via}.parquet"; raw = pd.DataFrame([g(24, t00f, t00l, fc_t2m_spread_c=2.0)])
        if via: mp = tmp_path / "m4s.parquet"; raw.to_parquet(mp, index=False); raw = cv2.import_m4_cached_forecasts(mp)
        sc.upsert_live_forecasts_v2(raw, p); m = up([g(24, t59f, t59l)], p); r = m.loc[m["model_name"] == "naefs_bc_geavg"].iloc[0]
        assert r["upstream_last_modified_utc"] == t59l and r["effective_avail_utc"] == t59f and r["availability_tier"] == "live_wallclock_verified"
        assert all("naefs_bc_geavg" in set(gt(m, md).models_included) for md in ("prospective_strict", "retroactive_catchup_audit"))

    pw = tmp_path / "p1b.parquet"
    up([g(24, t02f, t02l, tl=t57l, tf=t57f, fc_wind_ms=3.0, fc_wind_err_est_ms=1.5, wind_upstream_lm_utc=t02l, wind_first_seen_utc=t02f), g(48, t02f, t02l, fc_t2m_p50_c=6.25), g(72, t55f, t55l)], pw)
    mw = up([g(24, t57f, t57l, fc_wind_ms=3.0, wind_upstream_lm_utc=t57l, wind_first_seen_utc=t57f), g(48, t57f, t57l), g(72, t59f, t59l)], pw)
    w24, w48, w72 = (mw.loc[mw["forecast_lead_hours"] == h].iloc[0] for h in (24, 48, 72))
    assert w24["upstream_last_modified_utc"] == t57l and pd.isna(w24["fc_wind_err_est_ms"]) and w48["upstream_last_modified_utc"] == t02l and w48["fc_t2m_p50_c"] == 6.25 and w72["upstream_last_modified_utc"] == t55l
    assert all(sorted(gt(mw, md).admitted_df["forecast_lead_hours"].tolist()) == [24, 72] for md in ("prospective_strict", "retroactive_catchup_audit"))
    pe = tmp_path / "p1c.parquet"; up([g(24, t02f, t02l, tl=t57l, tf=t57f, fc_wind_err_est_ms=1.5, wind_upstream_lm_utc=t02l, wind_first_seen_utc=t02f)], pe); me = up([g(24, t57f, t57l)], pe)
    assert me.iloc[0]["upstream_last_modified_utc"] == t57l and pd.isna(me.iloc[0]["fc_wind_err_est_ms"]) and pd.isna(me.iloc[0]["wind_availability_tier"])

    mp2 = tmp_path / "m4p2.parquet"; pd.DataFrame([g(24, t57f, t57l, fc_t2m_spread_c=2.0, fc_dpt_c=-3.5, fc_wind_dir_deg=180.0, fc_rh_pct=50.0, fc_tmax_c=8.0, extrema_method="native")]).to_parquet(mp2, index=False)
    spr = cv2.import_m4_cached_forecasts(mp2).loc[lambda d: d["model_name"] == "naefs_bc_gespr"].iloc[0]
    assert bool(spr["is_spread"]) and spr["fc_t2m_spread_c"] == 2.0 and spr["t2m_availability_tier"] == "live_wallclock_verified"
    assert all(pd.isna(spr[c]) for c in ("fc_dpt_c", "fc_wind_dir_deg", "fc_rh_pct", "fc_tmax_c", "extrema_method", "aux_availability_tier", "wind_availability_tier", "extrema_availability_tier"))


def test_r9_gh_api_include_lf_status_crlf_headers(tmp_path, monkeypatch):
    p, nf, h, c, q = dr._parse_http_included_output, '{"message":"Not Found"}', "HTTP/2.0 404", "HTTP/1.1 100 Continue", "\r\n\r\n"
    f, s = f"{h} Not Found", f'{{"id":9,"path":"{_CPW}","state":"disabled_manually"}}'
    g4, g2 = f"{f}\nAccess-Control-Allow-Origin: *\r\nContent-Type: application/json{q}{nf}".encode(), f"HTTP/2.0 200 OK\nX:1{q}{s}".encode()
    assert p(g4) == p(f"{c}\nX:1{q}{f}\nY:2{q}{nf}") == (404, nf, False) and p(g2) == (200, s, False)
    assert all(p(f"{x}{q}{nf}".encode())[2] for x in (f"{c}{q}{f}\nY:2", f"{c}\nX:1{q}{f}\r\nY:2", f"{f}\n", f"{f}\nX:1\nY:2", f"{f}\r\nX:1\nY:2", f"{h} Not\tFound\nX:1", f"{h}\nNot Found", f"{h}\r\r\nX:1"))
    for cr, am in (((1, g4, b""), True), ((0, g2, b""), False)):
        monkeypatch.setattr(dr, "_run_cmd", _fapi(cr)); assert dr._require_writer_fence(tmp_path, "gh", {}, _REPO, [], allow_missing_coordinator=am) == "workflow_disabled"
