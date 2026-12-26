"""Feature F14: Standalone GitHub Repository Packager & Deployment Verifier (<30 MB, Zero Hardcoded Home Paths).

Assembles a completely self-contained, zero-cost, unattended GitHub Actions repository with:
- `main` branch: `src/{path_clite_v2,tp07,tp07_eval,path_clite}/`, `.github/workflows/path_clite_v2_blind_test.yml`,
  `bundle/models/{tp07_round1_frozen,tp07_ext_t2m,tp06_frozen}/`, `bundle/seed/`, `bundle/static/master_stations.csv`,
  pinned `requirements.txt` (incl. `eccodeslib`/`eckitlib`/`omfiles`/`s3fs`), `README.md`, `.gitignore`.
- `blind-test-ledger` branch: initial verified immutable `snapshots/`, `ledger_chain.jsonl`, `live_obs_v2.parquet`,
  `live_forecasts_v2.parquet`, `shadow_forecasts_v2.parquet`, and `verification/`.
- Runs offline standalone smoke test (`PYTHONPATH=src PATH_CLITE_V2_BUNDLE_DIR=<repo>/bundle python -m path_clite_v2.cli verify-ledger ...`).
- Optionally creates remote GitHub repo via REST (`gh api -X POST user/repos`, NEVER calling `gh auth setup-git`!),
  pushes `main` and `blind-test-ledger`, triggers `workflow_dispatch`, and emits an honest
  `path_clite_v2_deployment_report.json` (or exports a push-ready `.tar.gz` if remote repo creation is HTTP 403).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final, Mapping

from path_clite_v2.live_verification import TARGET_8_WEEK_END_UTC, TARGET_8_WEEK_START_UTC
from path_clite_v2.schemas import (
    FROZEN_TP06_D100_SHA256,
    FROZEN_V04_LEGACY_SHA256,
    PathConfig,
    assert_safe_v2_output_path,
    atomic_write_json,
    compute_file_sha256,
    format_utc_iso,
    resolve_paths,
    utc_now,
)

PINNED_REQUIREMENTS_TXT: Final[str] = """# TP-Weather 0.7 Path C-Lite v2 — Pure CPU Unattended Blind-Test Dependencies
numpy==2.5.5
pandas==3.1.2
pyarrow==27.0.0
scipy==1.18.1
scikit-learn==1.10.0
lightgbm==4.6.0
eccodes==2.51.0
eccodeslib==2.50.2.38
eckitlib==2.5.1.38
findlibs==0.1.5
cffi==2.1.1
requests==2.34.2
urllib3==2.8.1
omfiles==1.2.0
fsspec==2026.9.0
s3fs==2026.9.0
PyYAML==6.0.2
pytest==9.2.0
"""

DEPLOY_README_MD: Final[str] = """# TP-Weather 0.7 — Path C-Lite v2 Real Arrival-Time Cutoff Blind Test (Winter 2026/27)

Unattended, zero-cost, pure-CPU real-time prospective blind-test runner for **TP-Weather 0.7**
(`tp07_round1` + `tp07_ext_t2m`) against Fair Calibrated single models (`AIFS`, `IFS`, `GFS`, `EqW(Big3)`),
official post-processing products (`DWD MOSMIX_L`, `NOAA/ECCC NAEFS BC`), high-resolution official NWP
(`ECMWF IFS 0.1°`, `AIFS-ENS`, `NOAA AI-GFS`, `DWD ICON`, `CMA GRAPES`), and strictly segregated Class-4
third-party references across the Tibetan Plateau (`M4_120` station universe).

## Branches
- **`main`**: Reproducible pure-CPU code, SHA-256-locked frozen models (`tp07_round1_frozen`, `tp07_ext_t2m`, `tp06_frozen`), compact zero-holdout causal history seed (`bundle/seed/`), and `.github/workflows/path_clite_v2_blind_test.yml`.
- **`blind-test-ledger`**: Append-only immutable per-cutoff snapshots (`snapshots/<YYYYMMDD>_<CC>Z_<channel>_<mode>.parquet`), cryptographic SHA-256 hash-chain ledger (`ledger_chain.jsonl`), live forecast/observation stores (`live_forecasts_v2.parquet`, `live_obs_v2.parquet`), and rolling verification reports (`verification/`).

## Arrival-Time Cutoff Semantics
- **Fast Channel** uses `T_cut = init_utc + 5h45m` (`05:45Z` / `17:45Z`), scheduled at `45 5,17 * * *`.
- **Full Channel** uses `T_cut = init_utc + 10h00m` (`10:00Z` / `22:00Z`), scheduled at `0 10,22 * * *`.
- **Pre-Cutoff Wave Harvesters**: Wave-aligned harvest crons collect upstream feeds within `<= 60 min` of publication (`live_wallclock_verified`) and hard-stop `30 s` before `T_cut`.
- **Prospective Strict Mode**: Admits ONLY `missing_reason == "ok"`, `availability_tier == "live_wallclock_verified"`, `max(upstream_last_modified_utc, wall_clock_first_seen_utc) <= T_cut`, and `forecast_valid_time_utc > T_cut`.
- **≥8-Week Winter Window**: Target prospective span `2026-12-25` through `2027-02-19+` (56+ calendar days); daily commits to `blind-test-ledger` prevent GitHub's 60-day schedule auto-disable and serve as independent third-party timestamps.
"""

DEPLOY_GITIGNORE: Final[str] = """__pycache__/
*.py[cod]
.pytest_cache/
*.tmp
.DS_Store
artifacts/
"""


def _copy_tree_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache", "*.tmp"),
    )


ANTIGRAVITY_GH_PATH: Final[Path] = Path("/opt/antigravity/bin/gh")
_ANTIGRAVITY_APP_DATA_DIR: Final[Path] = Path("/opt/antigravity")
_ANTIGRAVITY_GH_TOKEN_FILE: Final[Path] = Path("/opt/antigravity/tokens/github/token.json")


def _resolve_gh_executable(preferred: str | Path | None = None) -> str:
    """Prefer Antigravity's authenticated plugin wrapper when installed, else PATH `gh`."""
    cand = Path(preferred) if preferred is not None else ANTIGRAVITY_GH_PATH
    if cand.is_file() and os.access(cand, os.X_OK):
        return str(cand)
    return shutil.which("gh") or "gh"


def _build_gh_env(gh_exe: str | None = None) -> dict[str, str]:
    """Preserve full `os.environ` while ensuring the authenticated `gh` wrapper locates its token & POSIX tools.

    Never opens or reads any token file in Python; only passes directory/file-path env vars if unset.
    """
    env = dict(os.environ)
    wrapper = ANTIGRAVITY_GH_PATH
    if wrapper.is_file() and os.access(wrapper, os.X_OK):
        bin_dir = str(wrapper.parent)
        parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and p != bin_dir]
        parts.insert(0, bin_dir)
        for sys_dir in ("/usr/bin", "/bin"):
            if sys_dir not in parts:
                parts.append(sys_dir)
        env["PATH"] = os.pathsep.join(parts)
        if not env.get("GH_TOKEN") and not env.get("GITHUB_TOKEN"):
            if not env.get("ANTIGRAVITY_APP_DATA_DIR"):
                env["ANTIGRAVITY_APP_DATA_DIR"] = str(_ANTIGRAVITY_APP_DATA_DIR)
            if not env.get("GITHUB_TOKEN_FILE") and _ANTIGRAVITY_GH_TOKEN_FILE.is_file():
                env["GITHUB_TOKEN_FILE"] = str(_ANTIGRAVITY_GH_TOKEN_FILE)
    elif gh_exe and os.sep in gh_exe:
        exe_dir = str(Path(gh_exe).parent)
        parts = [p for p in env.get("PATH", "").split(os.pathsep) if p and p != exe_dir]
        parts.insert(0, exe_dir)
        env["PATH"] = os.pathsep.join(parts)
    return env


def _sanitize_auth_output(text: str | None, limit: int = 600) -> str:
    """Strip any line containing 'token:' (case-insensitive) before storing CLI output in reports."""
    cleaned = "\n".join(
        ln for ln in (text or "").splitlines() if "token:" not in ln.lower()
    )
    return cleaned[:limit]


def _is_unauthenticated_gh_output(rc: int, stdout: str | None, stderr: str | None) -> bool:
    combined = f"{stdout or ''}\n{stderr or ''}".lower()
    return (
        int(rc) == 4
        or "gh auth login" in combined
        or "populate the gh_token" in combined
    )


def _run_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def build_standalone_deploy_repo(
    staging_dir: Path | str,
    *,
    paths: PathConfig | None = None,
    eval_root: Path | str | None = None,
    legacy_tp07_root: Path | str | None = None,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Assemble a clean self-contained standalone git repository (`main` + `blind-test-ledger`) and run offline smoke test."""
    cfg = paths or resolve_paths()
    sdir = assert_safe_v2_output_path(staging_dir)
    package_root = Path(__file__).resolve().parents[2]
    eroot = Path(eval_root).resolve() if eval_root is not None else package_root
    if (eroot / "src" / "tp07").is_dir():
        lroot = eroot
    elif legacy_tp07_root is not None:
        lroot = Path(legacy_tp07_root).resolve()
    elif (eroot.parent / "tp_weather_07" / "src" / "tp07").is_dir():
        lroot = (eroot.parent / "tp_weather_07").resolve()
    else:
        lroot = eroot
    py_bin = str(python_exe) if python_exe is not None else sys.executable

    # Never clear a caller-supplied tree or stage into a source or data directory.
    inputs = [
        lroot / "src", cfg.seed_dir, cfg.tp07_round1_dir, cfg.tp07_ext_t2m_dir,
        cfg.tp06_outputs_dir, cfg.master_stations_csv.parent, cfg.artifacts_dir,
    ]
    for root in (package_root, eroot):
        inputs.extend(root / name for name in ("src", "tests", "bundle", ".github", ".git", "artifacts/path_clite_v2"))
    for source in inputs:
        source = source.resolve()
        if sdir.is_relative_to(source) or source.is_relative_to(sdir):
            raise ValueError(f"Staging directory overlaps deployment input: {source}")
    if sdir.exists() and (not sdir.is_dir() or any(sdir.iterdir())):
        raise FileExistsError(f"Refusing to overwrite nonempty staging directory: {sdir}")
    sdir.mkdir(parents=True, exist_ok=True)

    # 1. Source packages and portable regression tests
    src_dst = sdir / "src"
    src_dst.mkdir(parents=True, exist_ok=True)
    _copy_tree_clean(eroot / "src" / "path_clite_v2", src_dst / "path_clite_v2")
    _copy_tree_clean(lroot / "src" / "tp07", src_dst / "tp07")

    # Minimal legacy path_clite/schemas.py so tp07_eval.official_pp.__init__ imports cleanly on CI
    pc_dst = src_dst / "path_clite"
    pc_dst.mkdir(parents=True, exist_ok=True)
    (pc_dst / "__init__.py").write_text('"""Minimal read-only legacy schema shim for tp07_eval.official_pp."""\n', encoding="utf-8")
    shutil.copy2(lroot / "src" / "path_clite" / "schemas.py", pc_dst / "schemas.py")

    tp07_eval_dst = src_dst / "tp07_eval"
    tp07_eval_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(eroot / "src" / "tp07_eval" / "__init__.py", tp07_eval_dst / "__init__.py")
    for subpkg in ("common", "fair_baseline", "ext_t2m", "ext_vars", "official_pp"):
        _copy_tree_clean(eroot / "src" / "tp07_eval" / subpkg, tp07_eval_dst / subpkg)
    _copy_tree_clean(eroot / "tests", sdir / "tests")

    # 2. Workflow, README, requirements.txt, .gitignore
    wf_src = eroot / ".github" / "workflows" / "path_clite_v2_blind_test.yml"
    wf_dst = sdir / ".github" / "workflows" / "path_clite_v2_blind_test.yml"
    wf_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(wf_src, wf_dst)
    (sdir / "requirements.txt").write_text(PINNED_REQUIREMENTS_TXT, encoding="utf-8")
    (sdir / "README.md").write_text(DEPLOY_README_MD, encoding="utf-8")
    (sdir / ".gitignore").write_text(DEPLOY_GITIGNORE, encoding="utf-8")

    # 3. Compact standalone bundle (`models/`, `seed/`, `static/`)
    bdir = sdir / "bundle"
    _copy_tree_clean(cfg.tp07_round1_dir, bdir / "models" / "tp07_round1_frozen")
    if cfg.tp07_ext_t2m_dir.is_dir():
        _copy_tree_clean(cfg.tp07_ext_t2m_dir, bdir / "models" / "tp07_ext_t2m")

    tp06_dst = bdir / "models" / "tp06_frozen"
    tp06_dst.mkdir(parents=True, exist_ok=True)
    for fname in (*FROZEN_TP06_D100_SHA256.keys(), *FROZEN_V04_LEGACY_SHA256.keys()):
        fp = cfg.tp06_outputs_dir / fname
        if fp.is_file():
            shutil.copy2(fp, tp06_dst / fname)

    _copy_tree_clean(cfg.seed_dir, bdir / "seed")
    st_dst = bdir / "static"
    st_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg.master_stations_csv, st_dst / "master_stations.csv")

    # Compute BOM metrics on `main` working tree before `.git`
    all_files = [p for p in sdir.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)
    max_file = max(all_files, key=lambda p: p.stat().st_size)
    max_file_bytes = int(max_file.stat().st_size)
    if total_bytes >= 30 * 1024**2 or max_file_bytes >= 5 * 1024**2:
        raise ValueError(f"Standalone main exceeds size limits: total={total_bytes}, largest={max_file_bytes}")

    # 4. Initialize git repo with `main` branch + orphan `blind-test-ledger` branch
    _run_cmd(["git", "init", "-b", "main"], cwd=sdir)
    _run_cmd(["git", "add", "."], cwd=sdir)
    c_main = _run_cmd(
        [
            "git",
            "commit",
            "-m",
            "Initialize TP-Weather 0.7 Path C-Lite v2 standalone blind-test pipeline",
        ],
        cwd=sdir,
    )
    if c_main.returncode != 0:
        raise RuntimeError(f"git commit on main failed: {c_main.stderr}")
    main_sha = _run_cmd(["git", "rev-parse", "HEAD"], cwd=sdir).stdout.strip()

    # Create orphan `blind-test-ledger` branch carrying initial immutable snapshots + ledger + obs + verification
    _run_cmd(["git", "checkout", "--orphan", "blind-test-ledger"], cwd=sdir)
    _run_cmd(["git", "rm", "-rf", "--quiet", "."], cwd=sdir)
    # Remove any untracked files left over before copying ledger files
    for child in list(sdir.iterdir()):
        if child.name == ".git":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()

    ledger_copied: list[str] = []
    if cfg.snapshots_dir.is_dir():
        _copy_tree_clean(cfg.snapshots_dir, sdir / "snapshots")
        ledger_copied.append("snapshots/")
    if cfg.verification_dir.is_dir():
        _copy_tree_clean(cfg.verification_dir, sdir / "verification")
        ledger_copied.append("verification/")
    for single in ("ledger_chain.jsonl", "live_obs_v2.parquet", "live_forecasts_v2.parquet", "shadow_forecasts_v2.parquet"):
        sp = cfg.artifacts_dir / single
        if sp.is_file():
            shutil.copy2(sp, sdir / single)
            ledger_copied.append(single)

    ledger_bytes = sum(p.stat().st_size for p in sdir.rglob("*") if p.is_file() and ".git" not in p.parts)
    _run_cmd(["git", "add", "."], cwd=sdir)
    c_led = _run_cmd(
        ["git", "commit", "-m", "Seed initial verified Path C-Lite v2 blind-test ledger & immutable snapshots"],
        cwd=sdir,
    )
    if c_led.returncode != 0:
        raise RuntimeError(f"git commit on blind-test-ledger failed: {c_led.stderr}")
    ledger_sha = _run_cmd(["git", "rev-parse", "HEAD"], cwd=sdir).stdout.strip()

    # Switch back to `main` and checkout `blind-test-ledger` into `artifacts/path_clite_v2` via git worktree for smoke test
    _run_cmd(["git", "checkout", "main"], cwd=sdir)

    # 5. Offline standalone smoke test (simulating GitHub Actions runner with zero devbox assumptions!)
    smoke_art = sdir / "_smoke_ledger"
    _run_cmd(["git", "worktree", "add", str(smoke_art), "blind-test-ledger"], cwd=sdir)
    smoke_env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "PYTHONPATH": str(sdir / "src"),
        "PATH_CLITE_V2_BUNDLE_DIR": str(sdir / "bundle"),
        "PATH_CLITE_V2_ARTIFACTS_DIR": str(smoke_art),
    }
    smoke_ver = _run_cmd(
        [
            py_bin,
            "-m",
            "path_clite_v2.cli",
            "--artifacts-dir",
            str(smoke_art),
            "--bundle-dir",
            str(sdir / "bundle"),
            "verify-ledger",
            "--require-nonempty",
        ],
        cwd=sdir,
        env=smoke_env,
        timeout=60,
    )
    smoke_ver_live = _run_cmd(
        [
            py_bin,
            "-m",
            "path_clite_v2.cli",
            "--artifacts-dir",
            str(smoke_art),
            "--bundle-dir",
            str(sdir / "bundle"),
            "verify-live",
            "--bootstrap-draws",
            "100",
        ],
        cwd=sdir,
        env=smoke_env,
        timeout=420,
    )
    # Clean up temporary worktree cleanly
    _run_cmd(["git", "worktree", "remove", "--force", str(smoke_art)], cwd=sdir)
    if smoke_art.exists():
        shutil.rmtree(smoke_art)

    if smoke_ver.returncode != 0:
        raise RuntimeError(f"Standalone verify-ledger smoke failed:\n{smoke_ver.stdout}\n{smoke_ver.stderr}")
    if smoke_ver_live.returncode != 0:
        raise RuntimeError(f"Standalone verify-live smoke failed:\n{smoke_ver_live.stdout}\n{smoke_ver_live.stderr}")

    return {
        "staging_dir": str(sdir),
        "main_commit_sha": main_sha,
        "ledger_commit_sha": ledger_sha,
        "main_file_count": len(all_files),
        "main_total_bytes": int(total_bytes),
        "main_total_mb": round(total_bytes / (1024 * 1024), 3),
        "main_max_file": str(max_file.relative_to(sdir)),
        "main_max_file_mb": round(max_file_bytes / (1024 * 1024), 3),
        "ledger_total_bytes": int(ledger_bytes),
        "ledger_total_mb": round(ledger_bytes / (1024 * 1024), 3),
        "ledger_contents": ledger_copied,
        "offline_smoke_verify_ledger_rc": int(smoke_ver.returncode),
        "offline_smoke_verify_live_rc": int(smoke_ver_live.returncode),
        "offline_smoke_passed": bool(smoke_ver.returncode == 0 and smoke_ver_live.returncode == 0),
    }


_WORKFLOW_PATH: Final[str] = ".github/workflows/path_clite_v2_blind_test.yml"


def _is_active_workflow(w: Any) -> bool:
    return (
        isinstance(w, Mapping)
        and w.get("path") in (_WORKFLOW_PATH, Path(_WORKFLOW_PATH).name)
        and w.get("state") == "active"
    )


def _report_time(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Missing or invalid UTC timestamp")
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        raise ValueError("Expected timezone-aware UTC timestamp")
    try:
        return timestamp.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError("Invalid UTC timestamp") from exc


def verify_deployment_report_strict(report: Mapping[str, Any]) -> dict[str, Any]:
    """Validate affirmative deployment evidence. A fallback bundle cannot certify a live run."""
    if not isinstance(report, Mapping):
        raise ValueError("Expected a deployment report object")
    for flag in (
        "gh_cli_authenticated", "remote_repo_created", "remote_pushed",
        "workflow_registered", "workflow_dispatch_triggered",
    ):
        if report.get(flag) is not True:
            raise ValueError(f"{flag} must be true")
    workflows = report.get("workflows_indexed")
    if not isinstance(workflows, list) or not any(map(_is_active_workflow, workflows)):
        raise ValueError("Expected an active indexed path_clite_v2_blind_test.yml workflow")

    run_id = report.get("workflow_run_id")
    if type(run_id) is not int or run_id <= 0:
        raise ValueError("workflow_run_id must be a positive integer")
    url = report.get("workflow_run_url")
    match = re.fullmatch(
        r"https://github\.com/([a-zA-Z0-9][a-zA-Z0-9-]*)/([a-zA-Z0-9_.-]+)/actions/runs/([1-9][0-9]*)/?",
        url if isinstance(url, str) else "",
    )
    if match is None or match[3] != str(run_id):
        raise ValueError("workflow_run_url must identify the reported GitHub Actions run")
    placeholders = {
        ".", "..", "example", "example-org", "example-repo", "owner", "repo", "placeholder",
        "org", "todo", "your-org", "your-owner", "your-repo", "your-username", "username",
    }
    if match[1].lower() in placeholders or match[2].lower() in placeholders:
        raise ValueError("workflow_run_url contains a placeholder owner or repository")
    target = f"{match[1]}/{match[2]}"
    repo_url = f"https://github.com/{target}"
    if report.get("target_repo", target) != target or report.get("repo_url", repo_url) != repo_url:
        raise ValueError("workflow_run_url contradicts the target repository")
    if report.get("workflow_run_status") != "completed" or report.get("workflow_run_conclusion") != "success":
        raise ValueError("Expected a completed, successful deployment workflow run")

    build = report.get("build_info")
    if not isinstance(build, Mapping) or build.get("offline_smoke_passed") is not True:
        raise ValueError("Expected build_info with offline_smoke_passed=true")
    for key, limit in (("main_total_mb", 30.0), ("main_max_file_mb", 5.0)):
        value = build.get(key)
        if type(value) not in (float, int) or not 0 <= value < limit:
            raise ValueError(f"{key} must be a nonnegative number below {limit} MB")

    coverage = report.get("calendar_coverage_statement")
    if not isinstance(coverage, Mapping):
        raise ValueError("Expected a calendar_coverage_statement")
    generated = _report_time(report.get("generated_utc"))
    end = _report_time(coverage.get("target_8_week_end_utc"))
    if end != _report_time(TARGET_8_WEEK_END_UTC):
        raise ValueError("Incorrect target_8_week_end_utc")
    completed = coverage.get("eight_week_window_physically_completed")
    days = coverage.get("n_prospective_nonempty_days", 0)
    if type(completed) is not bool or type(days) is not int or days < 0:
        raise ValueError("Invalid calendar completion flag or prospective day count")
    if completed and (generated < end or days < 56):
        raise ValueError("Eight-week completion requires elapsed calendar time and 56 verified nonempty days")

    log = report.get("command_log")
    if not isinstance(log, list) or not all(isinstance(item, Mapping) for item in log):
        raise ValueError("Expected a command_log containing command records")
    if report.get("exact_http_error") or report.get("blocker_reason"):
        raise ValueError("Deployment report records a blocker or HTTP error")
    for record in log:
        msg = str(record).lower()
        # Also recognize a command represented as an argv list.
        words = re.sub(r"""[\s,'"]+""", " ", msg)
        if "token:" in msg or "gh auth login" in words or re.search(r"\bhttp\s+403\b", words):
            raise ValueError("Sensitive output or authentication failure in command_log")
        # A missing repository at the initial existence check can be created by
        # the next command. All other nonzero return codes are failures.
        rc = record.get("rc", 0)
        if type(rc) is not int or (rc != 0 and not (rc == 1 and record.get("step") == "check_repo" and "404" in msg)):
            raise ValueError("Unsuccessful command in command_log")
    return {"valid": True, "workflow_run_id": run_id, "workflow_run_url": url}


def _find_dispatch_run(
    runs: list[dict[str, Any]], dispatch_ts: datetime, workflow_id: int | None, run_id: int | None,
) -> dict[str, Any] | None:
    """Select the newest matching dispatch, then poll only that same run."""
    earliest = dispatch_ts - timedelta(seconds=60)
    has_timestamps = any("created_at" in row for row in runs)
    for row in runs:
        if type(row.get("id")) is not int or row["id"] <= 0:
            continue
        if run_id is not None and row["id"] != run_id:
            continue
        if row.get("event", "workflow_dispatch") != "workflow_dispatch" or row.get("head_branch", "main") != "main":
            continue
        if workflow_id is not None and row.get("workflow_id", workflow_id) != workflow_id:
            continue
        if has_timestamps:
            try:
                created = _report_time(row.get("created_at"))
            except ValueError:
                continue
            if created < earliest:
                continue
        return row
    return None


def deploy_repo_to_github(
    staging_dir: Path | str,
    build_info: dict[str, Any],
    *,
    paths: PathConfig | None = None,
    owner: str = "18089919562",
    repo_name: str = "tp-weather-07-blind-test",
    private: bool = False,
    trigger_dispatch: bool = True,
    dispatch_dry_run: bool = True,
    wait_seconds: int = 360,
    fail_on_unauthenticated: bool = True,
) -> dict[str, Any]:
    """Attempt live GitHub repo creation via REST `gh api` + `git push` + `workflow_dispatch` verification.

    STRICT RULES:
    - NEVER runs `gh auth setup-git` (respects preconfigured `~/.gitconfig` credential helper).
    - Runs pre-flight `[gh_exe, "auth", "status"]` (never `--show-token`) before mutating API calls.
      When unauthenticated (or `rc == 4` / `"gh auth login"`), fails fast with `RuntimeError` if
      `fail_on_unauthenticated=True` BEFORE overwriting `path_clite_v2_deployment_report.json`.
    - If `POST user/repos` returns an authenticated server error (e.g., HTTP 403), captures verbatim
      error honestly, exports a clean push-ready tarball into
      `artifacts/path_clite_v2/tp_weather_07_blind_test_deploy_bundle.tar.gz`, and NEVER falsely claims live deployment!
    """
    cfg = paths or resolve_paths()
    sdir = Path(staging_dir).resolve()
    full_name = f"{owner}/{repo_name}"
    repo_url = f"https://github.com/{full_name}"
    gh_exe = _resolve_gh_executable()
    gh_env = _build_gh_env(gh_exe)

    report: dict[str, Any] = {
        "schema_version": "path_clite_v21_deployment_report_v1",
        "generated_utc": format_utc_iso(utc_now()),
        "target_repo": full_name,
        "repo_url": repo_url,
        "private": bool(private),
        "gh_executable": gh_exe,
        "gh_cli_authenticated": False,
        "build_info": build_info,
        "remote_repo_created": False,
        "remote_pushed": False,
        "workflow_registered": False,
        "workflow_dispatch_triggered": False,
        "workflow_run_id": None,
        "workflow_run_url": None,
        "workflow_run_status": None,
        "workflow_run_conclusion": None,
        "fallback_bundle_tar_gz": None,
        "fallback_bundle_sha256": None,
        "calendar_coverage_statement": {
            "deployment_date_utc": format_utc_iso(utc_now()),
            "target_prospective_start_utc": TARGET_8_WEEK_START_UTC,
            "target_8_week_end_utc": TARGET_8_WEEK_END_UTC,
            "v21_live_deployment_start_utc": "2026-12-26T00:00:00Z",
            "v21_live_56d_target_end_utc": "2027-02-20T00:00:00Z",
            "required_calendar_days": 56,
            "eight_week_window_physically_completed": False,
            "explanation": (
                "Physically accumulating >=8 weeks (56 calendar days) of genuine winter prospective "
                "blind-test forecasts requires real-world calendar progression under the unattended "
                "4x daily UTC GitHub Actions cron schedule (45 5,17 * * * and 0 10,22 * * *), running "
                "continuously from v2.1 live deployment on 2026-12-26 through 2027-02-20 (56 full days) "
                "with zero clock forgery."
            ),
        },
        "command_log": [],
    }

    # Pre-flight authentication check (NEVER pass --show-token; strip any 'token:' lines)
    auth_chk = _run_cmd([gh_exe, "auth", "status"], cwd=sdir, env=gh_env, timeout=30)
    auth_stdout = _sanitize_auth_output(auth_chk.stdout)
    auth_stderr = _sanitize_auth_output(auth_chk.stderr)
    report["command_log"].append(
        {
            "step": "auth_status",
            "rc": int(auth_chk.returncode),
            "stdout": auth_stdout,
            "stderr": auth_stderr,
        }
    )
    if auth_chk.returncode != 0:
        report["gh_cli_authenticated"] = False
        report["blocker_reason"] = "github_cli_unauthenticated"
        report["exact_http_error"] = (auth_stderr or auth_stdout).strip()
        if fail_on_unauthenticated:
            raise RuntimeError(
                f"GitHub CLI unauthenticated (gh_executable={gh_exe!r}, rc={auth_chk.returncode}): "
                f"{report['exact_http_error']}"
            )
    else:
        report["gh_cli_authenticated"] = True

    if report["gh_cli_authenticated"]:
        # Check if repo already exists first (logged on both rc == 0 and non-zero)
        chk = _run_cmd([gh_exe, "api", f"repos/{full_name}"], cwd=sdir, env=gh_env, timeout=30)
        if chk.returncode == 0:
            report["remote_repo_created"] = True
            report["command_log"].append(
                {
                    "step": "check_repo",
                    "rc": 0,
                    "note": "already_exists",
                    "stdout": (chk.stdout or "")[:300],
                    "stderr": (chk.stderr or "")[:300],
                }
            )
        else:
            report["command_log"].append(
                {
                    "step": "check_repo",
                    "rc": int(chk.returncode),
                    "stdout": (chk.stdout or "")[:600],
                    "stderr": (chk.stderr or "")[:600],
                }
            )
            if _is_unauthenticated_gh_output(chk.returncode, chk.stdout, chk.stderr):
                report["gh_cli_authenticated"] = False
                report["blocker_reason"] = "github_cli_unauthenticated"
                report["exact_http_error"] = (chk.stderr or chk.stdout).strip()
                if fail_on_unauthenticated:
                    raise RuntimeError(
                        f"GitHub CLI unauthenticated during check_repo (gh_executable={gh_exe!r}, rc={chk.returncode}): "
                        f"{report['exact_http_error']}"
                    )
            else:
                create_cmd = [
                    gh_exe,
                    "api",
                    "-X",
                    "POST",
                    "user/repos",
                    "-f",
                    f"name={repo_name}",
                    "-f",
                    "description=TP-Weather 0.7 Path C-Lite v2 Arrival-Time Blind Test (>=8-Week Winter 2026/27)",
                    "-F",
                    f"private={'true' if private else 'false'}",
                    "-F",
                    "auto_init=false",
                ]
                cr = _run_cmd(create_cmd, cwd=sdir, env=gh_env, timeout=45)
                report["command_log"].append(
                    {
                        "step": "create_repo_rest",
                        "rc": int(cr.returncode),
                        "stdout": (cr.stdout or "")[:600],
                        "stderr": (cr.stderr or "")[:600],
                    }
                )
                if cr.returncode == 0:
                    report["remote_repo_created"] = True
                elif _is_unauthenticated_gh_output(cr.returncode, cr.stdout, cr.stderr):
                    report["gh_cli_authenticated"] = False
                    report["blocker_reason"] = "github_cli_unauthenticated"
                    report["exact_http_error"] = (cr.stderr or cr.stdout).strip()
                    if fail_on_unauthenticated:
                        raise RuntimeError(
                            f"GitHub CLI unauthenticated during create_repo_rest (gh_executable={gh_exe!r}, rc={cr.returncode}): "
                            f"{report['exact_http_error']}"
                        )
                else:
                    report["blocker_reason"] = "github_rest_create_repo_failed"
                    report["exact_http_error"] = (cr.stderr or cr.stdout).strip()

    if report["remote_repo_created"]:
        # Configure remote and push `main` and `blind-test-ledger` cleanly (separate git commands, NEVER gh auth setup-git!)
        _run_cmd(["git", "remote", "remove", "origin"], cwd=sdir, env=gh_env)
        _run_cmd(["git", "remote", "add", "origin", f"{repo_url}.git"], cwd=sdir, env=gh_env)
        p_main = _run_cmd(["git", "push", "-u", "origin", "main"], cwd=sdir, env=gh_env, timeout=180)
        p_led = _run_cmd(["git", "push", "-u", "origin", "blind-test-ledger"], cwd=sdir, env=gh_env, timeout=180)
        report["command_log"].append({"step": "push_main", "rc": int(p_main.returncode), "stderr": p_main.stderr[:400]})
        report["command_log"].append({"step": "push_ledger", "rc": int(p_led.returncode), "stderr": p_led.stderr[:400]})

        if p_main.returncode == 0 and p_led.returncode == 0:
            report["remote_pushed"] = True
            # Give GitHub time to index the newly pushed workflow YAML (retry up to 5 times)
            workflow: dict[str, Any] | None = None
            for _attempt in range(5):
                time.sleep(6)
                wf_chk = _run_cmd(
                    [gh_exe, "api", f"repos/{full_name}/actions/workflows"],
                    cwd=sdir,
                    env=gh_env,
                    timeout=30,
                )
                if wf_chk.returncode == 0:
                    try:
                        wf_data = json.loads(wf_chk.stdout)
                        wfs = wf_data.get("workflows", [])
                        workflow = next((w for w in wfs if _is_active_workflow(w)), None)
                        report["workflow_registered"] = workflow is not None
                        report["workflows_indexed"] = [
                            {"id": w.get("id"), "name": w.get("name"), "path": w.get("path"), "state": w.get("state")}
                            for w in wfs
                        ]
                        if workflow is not None:
                            break
                    except Exception:
                        pass

            if trigger_dispatch and report["workflow_registered"] and workflow is not None:
                dispatch_ts = utc_now()
                disp = _run_cmd(
                    [
                        gh_exe,
                        "api",
                        "-X",
                        "POST",
                        f"repos/{full_name}/actions/workflows/path_clite_v2_blind_test.yml/dispatches",
                        "-f",
                        "ref=main",
                        "-f",
                        "inputs[action]=verify",
                        "-f",
                        f"inputs[dry_run]={'true' if dispatch_dry_run else 'false'}",
                    ],
                    cwd=sdir,
                    env=gh_env,
                    timeout=30,
                )
                report["command_log"].append(
                    {"step": "workflow_dispatch", "rc": int(disp.returncode), "stderr": disp.stderr[:400]}
                )
                if disp.returncode == 0:
                    report["workflow_dispatch_triggered"] = True
                    # Poll run completion cleanly up to wait_seconds
                    deadline = time.monotonic() + float(wait_seconds)
                    run_id: int | None = None
                    while time.monotonic() < deadline:
                        time.sleep(8)
                        runs_r = _run_cmd(
                            [gh_exe, "api", f"repos/{full_name}/actions/runs?per_page=5"],
                            cwd=sdir,
                            env=gh_env,
                            timeout=30,
                        )
                        if runs_r.returncode != 0:
                            continue
                        try:
                            runs_data = json.loads(runs_r.stdout).get("workflow_runs", [])
                        except Exception:
                            continue
                        latest = _find_dispatch_run(runs_data, dispatch_ts, workflow.get("id"), run_id)
                        if latest is None:
                            continue
                        run_id = latest["id"]
                        report["workflow_run_id"] = run_id
                        report["workflow_run_url"] = str(latest.get("html_url", ""))
                        report["workflow_run_status"] = str(latest.get("status", ""))
                        report["workflow_run_conclusion"] = latest.get("conclusion")
                        if latest.get("status") == "completed":
                            break

    # If remote push did NOT succeed, export a clean push-ready tarball inside artifacts/path_clite_v2/
    if not report["remote_pushed"]:
        tar_dest = assert_safe_v2_output_path(cfg.artifacts_dir / "tp_weather_07_blind_test_deploy_bundle.tar.gz")
        with tarfile.open(tar_dest, "w:gz") as tf:
            tf.add(sdir, arcname=repo_name)
        report["fallback_bundle_tar_gz"] = str(tar_dest)
        report["fallback_bundle_sha256"] = compute_file_sha256(tar_dest)
        report["manual_push_instructions"] = [
            f"tar -xzf {tar_dest.name} && cd {repo_name}",
            f"gh repo create {full_name} --{'private' if private else 'public'} --source=. --remote=origin",
            "git push -u origin main && git push -u origin blind-test-ledger",
        ]

    report_path = atomic_write_json(report, cfg.artifacts_dir / "path_clite_v2_deployment_report.json")
    if report["workflow_run_conclusion"] == "success":
        verify_deployment_report_strict(report)
        report_path = atomic_write_json(report, cfg.artifacts_dir / "deployment_report_v21.json")
    report["report_path"] = str(report_path)
    return report


def export_offline_deploy_bundle(
    staging_dir: Path | str,
    build_info: dict[str, Any],
    *,
    paths: PathConfig | None = None,
    repo_name: str = "tp-weather-07-blind-test",
    existing_report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Package an offline-smoke-verified standalone staging repo into the deploy bundle tarball with ZERO remote API calls.

    Preserves verbatim prior authenticated GitHub CLI command_log / HTTP 403 evidence in
    `path_clite_v2_deployment_report.json` while refreshing `generated_utc`, `build_info`,
    `fallback_bundle_sha256`, and `calendar_coverage_statement.deployment_date_utc`.
    """
    cfg = paths or resolve_paths()
    sdir = Path(staging_dir).resolve()
    if not sdir.is_dir():
        raise FileNotFoundError(f"Staging directory not found: {sdir}")
    if not bool(build_info.get("offline_smoke_passed")):
        raise ValueError("Refusing to export deploy bundle when offline_smoke_passed is not True")

    tar_dest = assert_safe_v2_output_path(cfg.artifacts_dir / "tp_weather_07_blind_test_deploy_bundle.tar.gz")
    tar_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = assert_safe_v2_output_path(tar_dest.parent / f".{tar_dest.name}.tmp")
    try:
        with tarfile.open(tmp_tar, "w:gz") as tf:
            tf.add(sdir, arcname=repo_name)
        os.replace(tmp_tar, tar_dest)
    finally:
        if tmp_tar.exists():
            try:
                tmp_tar.unlink()
            except OSError:
                pass

    tar_sha = compute_file_sha256(tar_dest)
    rep_src = (
        Path(existing_report_path)
        if existing_report_path is not None
        else (cfg.artifacts_dir / "path_clite_v2_deployment_report.json")
    )
    if not rep_src.is_file():
        raise FileNotFoundError(f"Existing deployment report required for offline bundle refresh: {rep_src}")

    report: dict[str, Any] = json.loads(rep_src.read_text(encoding="utf-8"))
    now_iso = format_utc_iso(utc_now())
    report["generated_utc"] = now_iso
    report["build_info"] = dict(build_info)
    report["fallback_bundle_tar_gz"] = str(tar_dest)
    report["fallback_bundle_sha256"] = tar_sha
    cal_stmt = dict(report.get("calendar_coverage_statement") or {})
    cal_stmt["deployment_date_utc"] = now_iso
    report["calendar_coverage_statement"] = cal_stmt

    report_path = atomic_write_json(report, cfg.artifacts_dir / "path_clite_v2_deployment_report.json")
    report["report_path"] = str(report_path)
    return report

