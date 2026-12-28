"""Build a standalone Path C-Lite v2.2 repository or upgrade production main.

Offline builds seed a local ledger. Production upgrades verify the existing
remote ledger in a detached worktree and can only push main.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final, Iterator, Mapping, Sequence

from path_clite_v2.ledger import (
    PRODUCTION_FLOOR_ANCHORS,
    SEQ20_LIVE_ANCHOR_ENTRY_SHA256,
    SEQ20_LIVE_ANCHOR_SEQ,
    TRUSTED_CHECKPOINT_SCHEMA_VERSION,
    load_trusted_checkpoint,
    CHECKPOINT_BINDINGS,
    verify_checkpoint_history,
    verify_ledger_chain,
)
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
threadpoolctl==3.8.0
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

DEPLOY_README_MD: Final[str] = """# Path C-Lite v2.2 winter blind test

This CPU-only runner compares TP-0.7 (`tp07_round1` and `tp07_ext_t2m`) with all six frozen
TP-0.8 lag0 suites across the Tibetan Plateau. The three temperature suites are
`tp08_t2m_core_00z_24_72`, `tp08_t2m_ext_12_168` and `tp08_t2m_app_6_18_g1`.
The other suites are `tp08_tmax_official`, `tp08_tmin_official` and `tp08_wind10m`.
Scoring keeps calibrated baselines, official products and Class-4 references separate.

## Reproducibility

The `main` branch contains the runner, pinned dependencies, workflow and causal history seed.
`bundle/registry/model_registry.json` identifies the models. The artifact lock in
`bundle/registry/artifact_lock.json` pins both stored and raw SHA-256 digests.
The runner reads locked `.txt.gz` boosters in memory. Run
`PYTHONPATH=src python -B -m path_clite_v2.cli audit-registry` to check the bundle.

The `blind-test-ledger` branch holds immutable snapshots, observations, forecasts and rolling
verification reports. Its append-only v1/v2 cryptographic ledger (`ledger_chain.jsonl`)
links each entry to its predecessor by SHA-256. Upgrades preserve the v1 prefix and verify
the entire chain against a trusted historical entry before deploying main.

## Arrival-time cutoffs

Fast seals run at 05:45 and 17:45 UTC. Full seals run at 10:00 and 22:00 UTC.
Prospective scoring requires verified publication and receipt by the cutoff and a later
forecast valid time. The winter target is 56 nonempty, verified prospective days from
2026-12-25 through 2027-02-19 or later. Retrospective audits do not count toward this target.
"""

DEPLOY_GITIGNORE: Final[str] = """__pycache__/
*.py[cod]
.pytest_cache/
*.tmp
.DS_Store
artifacts/
"""


_FORBIDDEN_TREE_NAMES: Final[frozenset[str]] = frozenset({
    "__pycache__", ".pytest_cache", ".agents", ".aws", ".codex", ".git", "docs", "artifacts",
})


def _copy_file_no_symlink(src: Path, dst: Path) -> None:
    if src.is_symlink():
        raise ValueError(f"Refusing to stage symlink from source tree: {src}")
    shutil.copy2(src, dst)


def _copy_tree_clean(src: Path, dst: Path) -> None:
    if src.is_symlink():
        raise ValueError(f"Refusing to stage symlink from source tree: {src}")
    for root, dirs, files in os.walk(src, followlinks=False):
        kept_dirs: list[str] = []
        for d in dirs:
            if d in _FORBIDDEN_TREE_NAMES:
                continue
            p = Path(root) / d
            if p.is_symlink():
                raise ValueError(f"Refusing to stage symlink from source tree: {p}")
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for fn in files:
            if fn.endswith((".pyc", ".pyo", ".tmp")):
                continue
            p = Path(root) / fn
            if p.is_symlink():
                raise ValueError(f"Refusing to stage symlink from source tree: {p}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        symlinks=False,
        ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.pyo", ".pytest_cache", "*.tmp",
            ".agents", ".aws", ".codex", ".git", "docs", "artifacts",
        ),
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


PRODUCTION_GITHUB_OWNER: Final[str] = "18089919562"
PRODUCTION_GITHUB_REPO: Final[str] = "tp-weather-07-blind-test"
PRODUCTION_GITHUB_FULL_NAME: Final[str] = f"{PRODUCTION_GITHUB_OWNER}/{PRODUCTION_GITHUB_REPO}"
PRODUCTION_WORKFLOW_ID: Final[int] = 469268108
_WORKFLOW_PATH: Final[str] = ".github/workflows/path_clite_v2_blind_test.yml"
_MAIN_PATHS = ("src", "tests", _WORKFLOW_PATH, "requirements.txt", "README.md", ".gitignore", "bundle")
_REGISTRY_PATH = "bundle/registry/model_registry.json"
_LOCK_PATH = "bundle/registry/artifact_lock.json"
_CHECKPOINT_PATH: Final[str] = "bundle/registry/trusted_ledger_checkpoint.json"
_LEDGER_REF = "refs/remotes/origin/blind-test-ledger"
_UPGRADE_SCHEMA = "path_clite_v22_deployment_report_v1"
_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def _checked(
    cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, timeout: int = 120,
    log: list[dict[str, Any]] | None = None, step: str | None = None,
) -> str:
    """Fail closed on command errors. Never record URLs, credentials or command output in the log."""
    if cmd[0] == "git":
        # An inherited Git hook environment can redirect even a command with an explicit cwd.
        env = dict(os.environ if env is None else env)
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
            env.pop(key, None)
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
    result = _run_cmd(cmd, cwd=cwd, env=env, timeout=timeout)
    label = step or " ".join(cmd[:2])
    if log is not None:
        log.append({"step": label, "rc": result.returncode})
    if result.returncode:
        detail = _sanitize_auth_output(result.stderr or result.stdout)
        detail = re.sub(r"(https?://)[^/\s]+@", r"\1", detail)
        raise RuntimeError(f"{label} failed (rc={result.returncode}): {detail}")
    return result.stdout


def _check_byte_budgets(total_bytes: int, max_file_bytes: int) -> None:
    if total_bytes >= 30_000_000 or total_bytes >= 30 * 1024**2:
        raise ValueError(f"Standalone main exceeds total byte budget: total_bytes={total_bytes}")
    if max_file_bytes >= 5_000_000 or max_file_bytes >= 5 * 1024**2:
        raise ValueError(f"Standalone main exceeds file byte budget: max_file_bytes={max_file_bytes}")


def _check_main_files(sizes: Mapping[str, int]) -> tuple[int, int]:
    total = sum(sizes.values())
    largest = max(sizes.values(), default=0)
    _check_byte_budgets(total, largest)
    for name in sizes:
        if name.startswith("bundle/models/") and name.endswith(".txt"):
            if name + ".gz" in sizes:
                raise ValueError(f"Dual .txt and .txt.gz model files: {name}")
            if _LOCK_PATH in sizes:
                raise ValueError(f"Uncompressed .txt model with artifact lock: {name}")
    return total, largest


def _check_main_path(path: Path) -> None:
    if any(
        part in ("__pycache__", ".pytest_cache", ".agents", ".aws", ".codex")
        or part.endswith((".pyc", ".pyo", ".tmp"))
        for part in path.parts
    ):
        raise ValueError(f"Cache or temporary path in standalone main: {path}")


def _audit_staging_main_tree(sdir: Path, *, check_git_tree: bool = False) -> dict[str, Any]:
    """Inventory the deployable working tree and optionally prove HEAD has the same bytes."""
    sizes: dict[str, int] = {}
    by_directory: dict[str, int] = {}

    def walk_error(exc: OSError) -> None:
        raise exc

    for root, dirs, files in os.walk(sdir, onerror=walk_error):
        dirs[:] = [d for d in dirs if d != ".git" and not d.startswith("_smoke_")]
        for name in dirs + files:
            path = Path(root) / name
            rel = path.relative_to(sdir)
            _check_main_path(rel)
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink in standalone main: {rel}")
            if name in dirs:
                continue
            if not path.is_file():
                raise ValueError(f"Expected regular file in standalone main: {rel}")
            with path.open("rb") as stream:
                if stream.read(len(_LFS_HEADER)) == _LFS_HEADER:
                    raise ValueError(f"Git LFS pointer in standalone main: {rel}")
            size = path.stat().st_size
            sizes[rel.as_posix()] = size
            directory = rel.parts[0] if len(rel.parts) > 1 else "."
            by_directory[directory] = by_directory.get(directory, 0) + size

    total, largest = _check_main_files(sizes)
    git_total = git_max = None
    if check_git_tree:
        # NUL delimiters keep spaces, tabs and non-ASCII names unambiguous.
        tree = _checked(["git", "ls-tree", "-r", "-l", "-z", "HEAD"], cwd=sdir)
        blobs: dict[str, int] = {}
        object_ids: dict[str, str] = {}
        for record in tree.split("\0"):
            if not record:
                continue
            meta, name = record.split("\t", 1)
            mode, kind, oid, size_text = meta.split()
            _check_main_path(Path(name))
            if kind != "blob" or mode not in ("100644", "100755"):
                raise ValueError(f"Unexpected Git tree entry: {name}")
            blobs[name] = int(size_text)
            object_ids[name] = oid
        git_total, git_max = _check_main_files(blobs)
        if blobs != sizes:
            raise ValueError("Committed main paths or blob sizes differ from the audited working tree")
        # Also catch same-size substitutions and Git clean filters (including LFS).
        for name, oid in object_ids.items():
            digest = hashlib.new("sha256" if len(oid) == 64 else "sha1")
            digest.update(f"blob {sizes[name]}\0".encode("ascii"))
            digest.update((sdir / name).read_bytes())
            if digest.hexdigest() != oid:
                raise ValueError(f"Committed Git blob differs from audited file: {name}")

    top = sorted(sizes, key=lambda name: (-sizes[name], name))[:10]
    return {
        "file_count": len(sizes), "total_bytes": total, "total_mb": round(total / 1024**2, 3),
        "max_file": top[0] if top else None, "max_file_bytes": largest,
        "max_file_mb": round(largest / 1024**2, 3),
        "top_10_largest_files": [
            {"path": name, "bytes": sizes[name], "sha256": compute_file_sha256(sdir / name)}
            for name in top
        ],
        "git_tree_total_bytes": git_total, "git_tree_max_blob_bytes": git_max,
        "by_directory_bytes": dict(sorted(by_directory.items())),
    }


def _prepare_staging(
    staging_dir: Path | str, cfg: PathConfig, eroot: Path, lroot: Path, remote: Path | None = None,
) -> Path:
    sdir = assert_safe_v2_output_path(staging_dir)
    inputs = [p for p in vars(cfg).values() if isinstance(p, Path)]
    inputs.extend((lroot / "src", cfg.master_stations_csv.parent))
    if remote is not None:
        inputs.append(remote)
    for root in (Path(__file__).resolve().parents[2], eroot):
        inputs.extend(root / name for name in ("src", "tests", "bundle", ".github", ".git", "artifacts/path_clite_v2"))
    for source in inputs:
        source = source.resolve()
        if sdir.is_relative_to(source) or source.is_relative_to(sdir):
            raise ValueError(f"Staging directory overlaps deployment input: {source}")
    if sdir.exists() and (not sdir.is_dir() or any(sdir.iterdir())):
        raise FileExistsError(f"Refusing to overwrite nonempty staging directory: {sdir}")
    sdir.mkdir(parents=True, exist_ok=True)
    return sdir


def _stage_main(sdir: Path, cfg: PathConfig, eroot: Path, lroot: Path) -> None:
    """Replace only the managed paths, removing stale files from previous releases."""
    for parent in (sdir / ".github", sdir / ".github/workflows"):
        if parent.is_symlink():
            raise ValueError(f"Unsafe workflow parent: {parent}")
    for name in _MAIN_PATHS:
        dest = sdir / name
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
        elif dest.is_dir():
            shutil.rmtree(dest)

    src_dst = sdir / "src"
    for package in ("path_clite_v2", "tp08_t2m", "tp08_extvars"):
        _copy_tree_clean(eroot / "src" / package, src_dst / package)
    _copy_tree_clean(lroot / "src/tp07", src_dst / "tp07")

    pc_dst = src_dst / "path_clite"
    pc_dst.mkdir()
    (pc_dst / "__init__.py").write_text('"""Minimal read-only legacy schema shim for tp07_eval.official_pp."""\n', encoding="utf-8")
    _copy_file_no_symlink(lroot / "src/path_clite/schemas.py", pc_dst / "schemas.py")
    eval_src = eroot / "src/tp07_eval"
    eval_dst = src_dst / "tp07_eval"
    eval_dst.mkdir()
    _copy_file_no_symlink(eval_src / "__init__.py", eval_dst / "__init__.py")
    for subpkg in ("common", "fair_baseline", "ext_t2m", "ext_vars", "official_pp"):
        _copy_tree_clean(eval_src / subpkg, eval_dst / subpkg)
    _copy_tree_clean(eroot / "tests", sdir / "tests")

    (sdir / _WORKFLOW_PATH).parent.mkdir(parents=True, exist_ok=True)
    _copy_file_no_symlink(eroot / _WORKFLOW_PATH, sdir / _WORKFLOW_PATH)
    (sdir / "requirements.txt").write_text(PINNED_REQUIREMENTS_TXT, encoding="utf-8")
    (sdir / "README.md").write_text(DEPLOY_README_MD, encoding="utf-8")
    (sdir / ".gitignore").write_text(DEPLOY_GITIGNORE, encoding="utf-8")

    bdir = sdir / "bundle"
    registry = cfg.registry_dir
    if registry is None or not registry.is_dir():
        registry = eroot / "bundle/registry"
    if registry.is_dir():
        (bdir / "registry").mkdir(parents=True)
        for name in ("model_registry.json", "model_registry.schema.json", "artifact_lock.json"):
            _copy_file_no_symlink(registry / name, bdir / "registry" / name)
        cp_src = registry / "trusted_ledger_checkpoint.json"
        if cp_src.exists() or cp_src.is_symlink():
            _copy_file_no_symlink(cp_src, bdir / "registry" / "trusted_ledger_checkpoint.json")

    models = bdir / "models"
    _copy_tree_clean(cfg.tp07_round1_dir, models / "tp07_round1_frozen")
    if cfg.tp07_ext_t2m_dir.is_dir():
        _copy_tree_clean(cfg.tp07_ext_t2m_dir, models / "tp07_ext_t2m")
    for name, source in (("tp08_t2m_frozen", cfg.tp08_t2m_dir), ("tp08_extvars_frozen", cfg.tp08_extvars_dir)):
        if source is None or not source.is_dir():
            source = eroot / "bundle/models" / name
        if source.is_dir():
            _copy_tree_clean(source, models / name)

    tp06_dst = models / "tp06_frozen"
    tp06_dst.mkdir()
    for name in (*FROZEN_TP06_D100_SHA256, *FROZEN_V04_LEGACY_SHA256):
        for candidate in (name + ".gz", name):
            source = cfg.tp06_outputs_dir / candidate
            if source.is_file() or source.is_symlink():
                _copy_file_no_symlink(source, tp06_dst / candidate)
                break

    _copy_tree_clean(cfg.seed_dir, bdir / "seed")
    (bdir / "static").mkdir()
    _copy_file_no_symlink(cfg.master_stations_csv, bdir / "static/master_stations.csv")


def _commit_main(sdir: Path, log: list[dict[str, Any]] | None = None) -> tuple[str, dict[str, Any]]:
    _audit_staging_main_tree(sdir, check_git_tree=False)
    _checked(["git", "add", "-f", "-A", "--", *_MAIN_PATHS], cwd=sdir, log=log)
    if _checked(["git", "diff", "--cached", "--name-only"], cwd=sdir):
        _checked(["git", "commit", "-m", "Deploy Path C-Lite v2.2 frozen blind-test pipeline"],
                 cwd=sdir, log=log, step="commit_main")
    main_sha = _checked(["git", "rev-parse", "HEAD"], cwd=sdir).strip()
    return main_sha, _audit_staging_main_tree(sdir, check_git_tree=True)


def _create_orphan_ledger_branch(sdir: Path, *, mode: str) -> None:
    if mode == "upgrade-production":
        raise RuntimeError("FORBIDDEN: orphan blind-test-ledger branch creation is strictly prohibited in upgrade-production mode!")
    if mode != "offline-test":
        raise ValueError(f"Unsupported deployment mode: {mode!r}")
    _checked(["git", "checkout", "--orphan", "blind-test-ledger"], cwd=sdir)
    _checked(["git", "rm", "-rf", "--quiet", "."], cwd=sdir)


def _seed_offline_ledger(sdir: Path, cfg: PathConfig, *, mode: str) -> str:
    _create_orphan_ledger_branch(sdir, mode=mode)
    for source, name in ((cfg.snapshots_dir, "snapshots"), (cfg.verification_dir, "verification")):
        if source.is_dir():
            _copy_tree_clean(source, sdir / name)
    for name in ("ledger_chain.jsonl", "live_obs_v2.parquet", "live_forecasts_v2.parquet", "shadow_forecasts_v2.parquet"):
        source = cfg.artifacts_dir / name
        if source.is_file():
            shutil.copy2(source, sdir / name)
    _checked(["git", "add", "-f", "."], cwd=sdir)
    _checked(["git", "commit", "-m", "Seed offline blind-test ledger and snapshots"], cwd=sdir)
    sha = _checked(["git", "rev-parse", "HEAD"], cwd=sdir).strip()
    _checked(["git", "checkout", "main"], cwd=sdir)
    return sha


@contextmanager
def _ledger_worktree(sdir: Path, sha: str) -> Iterator[Path]:
    """The CLI may write verification output only to this disposable detached checkout."""
    smoke_art = sdir / "_smoke_ledger"
    if smoke_art.exists() or smoke_art.is_symlink():
        raise FileExistsError(f"Reserved ledger worktree path already exists: {smoke_art}")
    _checked(["git", "worktree", "add", "--detach", str(smoke_art), sha], cwd=sdir)
    try:
        yield smoke_art
    finally:
        _checked(["git", "worktree", "remove", "--force", str(smoke_art)], cwd=sdir)


_TMP_MODEL_PREFIXES: Final[tuple[str, ...]] = ("D100_", "cold_s", "hist_s", "legacy_weights", "tp08_")


def _snapshot_sys_tmp_model_files() -> set[str]:
    sys_tmp = Path("/tmp")
    if not sys_tmp.is_dir():
        return set()
    found: set[str] = set()
    try:
        with os.scandir(sys_tmp) as entries:
            for ent in entries:
                if ent.name.startswith(_TMP_MODEL_PREFIXES) and ent.name.endswith((".txt", ".gz", ".npz")):
                    found.add(ent.name)
    except OSError:
        return set()
    return found


def _smoke_test(
    sdir: Path, smoke_art: Path, python_exe: str | None, *,
    trusted_anchor: tuple[int, str] | None = None,
    trusted_checkpoint: Path | str | None = None,
    expected_min_entries: int | None = None,
    verify_registry: bool = False,
    log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Exercise only the staged code, bundle and disposable ledger checkout."""
    smoke_tmp = sdir / "_smoke_tmp"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PATH_CLITE_V2_")}
    env.update({
        "TMPDIR": str(smoke_tmp), "TMP": str(smoke_tmp), "TEMP": str(smoke_tmp),
        "PYTHONPATH": str(sdir / "src"), "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1", "PYTHONSAFEPATH": "1",
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "PATH_CLITE_V2_BUNDLE_DIR": str(sdir / "bundle"),
        "PATH_CLITE_V2_ARTIFACTS_DIR": str(smoke_art),
    })

    def run(command: str, *args: str) -> dict[str, Any]:
        before_tmp = _snapshot_sys_tmp_model_files()
        stdout = _checked(
            [str(python_exe or sys.executable), "-P", "-B", "-m", "path_clite_v2.cli", command, *args],
            cwd=sdir, env=env, timeout=420, log=log, step=command,
        )
        for path in smoke_tmp.rglob("*"):
            if path.name.endswith((".txt", ".gz", ".npz")) and path.is_file():
                raise RuntimeError(f"Unexpected temporary model extraction during {command}: {path}")
        new_sys_tmp = _snapshot_sys_tmp_model_files() - before_tmp
        if new_sys_tmp:
            raise RuntimeError(f"Unexpected /tmp model extraction during {command}: {sorted(new_sys_tmp)}")
        data = json.loads(stdout)
        if not isinstance(data, dict) or data.get("valid", True) is not True:
            raise RuntimeError(f"Invalid {command} smoke result")
        return data

    has_registry = (sdir / _REGISTRY_PATH).is_file()
    bind_reg = bool(verify_registry or has_registry)
    ledger_args: list[str] = []
    live_args: list[str] = []
    if bind_reg:
        ledger_args.append("--verify-registry")
        live_args.append("--verify-registry")
    if trusted_checkpoint is not None:
        ledger_args.extend(["--trusted-checkpoint", str(trusted_checkpoint)])
        live_args.extend(["--trusted-checkpoint", str(trusted_checkpoint)])
    if trusted_anchor is not None:
        ledger_args.extend(["--trusted-anchor-seq", str(trusted_anchor[0]), "--trusted-anchor-sha256", trusted_anchor[1]])
    if expected_min_entries is not None:
        ledger_args.extend(["--expected-min-entries", str(expected_min_entries)])
    smoke_tmp.mkdir()
    try:
        ledger = run("verify-ledger", "--require-nonempty", *ledger_args)
        if ledger.get("valid") is not True or not ledger.get("head_sha256"):
            raise RuntimeError("Standalone verify-ledger did not verify a nonempty ledger")
        registry = None
        if has_registry:
            registry = run("audit-registry")
            if registry.get("valid") is not True or not registry.get("registry_sha256") or not registry.get("enabled_count"):
                raise RuntimeError("Standalone audit-registry did not verify any models")
        elif trusted_anchor is not None or verify_registry:
            raise ValueError("Production upgrade requires a locked model registry")
        live = run("verify-live", "--bootstrap-draws", "100", *live_args)
        verified = live.get("ledger_verification", {})
        if verified.get("valid") is not True or verified.get("head_sha256") != ledger["head_sha256"]:
            raise RuntimeError("Standalone verify-live did not verify the same ledger head")
        return {
            "offline_smoke_verify_ledger_rc": 0,
            "offline_smoke_audit_registry_rc": 0 if registry else None,
            "offline_smoke_verify_live_rc": 0,
            "offline_smoke_passed": True,
            "registry_sha256": registry["registry_sha256"] if registry else None,
            "registered_model_count": registry["enabled_count"] if registry else 0,
            "model_integrity_verified": registry is not None,
            "zero_tmp_model_extraction": True,
            "ledger_head_sha256": ledger["head_sha256"],
            "calendar_coverage_audit": live["calendar_coverage_audit"],
        }
    finally:
        shutil.rmtree(smoke_tmp)


def _build_info(
    sdir: Path, mode: str, main_sha: str, ledger_sha: str, bom: dict[str, Any],
    smoke_art: Path, python_exe: str | None, *, trusted_anchor: tuple[int, str] | None = None,
    trusted_checkpoint: Path | str | None = None,
    expected_min_entries: int | None = None,
    verify_registry: bool = False,
    log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    # Measure the fetched ledger before verify-live writes disposable reports.
    ledger_bytes = sum(p.stat().st_size for p in smoke_art.rglob("*") if p.is_file() and p.name != ".git")
    contents = sorted(p.name + ("/" if p.is_dir() else "") for p in smoke_art.iterdir() if p.name != ".git")
    return {
        "mode": mode, "staging_dir": str(sdir),
        "main_commit_sha": main_sha, "ledger_commit_sha": ledger_sha,
        **{"main_" + key: bom[key] for key in (
            "file_count", "total_bytes", "total_mb", "max_file", "max_file_bytes", "max_file_mb",
        )},
        **{key: bom[key] for key in (
            "git_tree_total_bytes", "git_tree_max_blob_bytes", "top_10_largest_files", "by_directory_bytes",
        )},
        "ledger_total_bytes": ledger_bytes, "ledger_total_mb": round(ledger_bytes / 1024**2, 3),
        "ledger_contents": contents,
        **_smoke_test(
            sdir,
            smoke_art,
            python_exe,
            trusted_anchor=trusted_anchor,
            trusted_checkpoint=trusted_checkpoint,
            expected_min_entries=expected_min_entries,
            verify_registry=verify_registry,
            log=log,
        ),
    }


def build_standalone_deploy_repo(
    staging_dir: Path | str,
    *,
    paths: PathConfig | None = None,
    eval_root: Path | str | None = None,
    legacy_tp07_root: Path | str | None = None,
    python_exe: str | None = None,
    mode: str = "offline-test",
) -> dict[str, Any]:
    """Build locally. Production mode stages an anchored upgrade without pushing."""
    if mode == "upgrade-production":
        if eval_root is not None or legacy_tp07_root is not None:
            raise ValueError("Production upgrades use the installed source tree")
        return upgrade_production_repo(staging_dir, paths=paths, python_exe=python_exe)["build_info"]
    if mode != "offline-test":
        raise ValueError(f"Unsupported deployment mode: {mode!r}")
    cfg = paths or resolve_paths()
    eroot = Path(eval_root).resolve() if eval_root is not None else Path(__file__).resolve().parents[2]
    lroot = eroot
    if not (eroot / "src/tp07").is_dir():
        if legacy_tp07_root is not None:
            lroot = Path(legacy_tp07_root).resolve()
        elif (eroot.parent / "tp_weather_07/src/tp07").is_dir():
            lroot = (eroot.parent / "tp_weather_07").resolve()

    sdir = _prepare_staging(staging_dir, cfg, eroot, lroot)
    _checked(["git", "init", "-b", "main"], cwd=sdir)
    _stage_main(sdir, cfg, eroot, lroot)
    main_sha, bom = _commit_main(sdir)
    ledger_sha = _seed_offline_ledger(sdir, cfg, mode=mode)
    with _ledger_worktree(sdir, ledger_sha) as smoke_art:
        return _build_info(sdir, mode, main_sha, ledger_sha, bom, smoke_art, python_exe)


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
    runs: list[dict[str, Any]],
    dispatch_ts: datetime,
    workflow_id: int | None,
    run_id: int | None,
    *,
    expected_head_sha: str | None = None,
    exclude_run_ids: set[int] | None = None,
) -> dict[str, Any] | None:
    """Select the newest matching dispatch, then poll only that same run."""
    earliest = dispatch_ts - timedelta(seconds=60)
    has_timestamps = any("created_at" in row for row in runs)
    has_head_sha = any("head_sha" in row for row in runs)
    for row in runs:
        if type(row.get("id")) is not int or row["id"] <= 0:
            continue
        if exclude_run_ids and row["id"] in exclude_run_ids:
            continue
        if run_id is not None and row["id"] != run_id:
            continue
        if row.get("event", "workflow_dispatch") != "workflow_dispatch" or row.get("head_branch", "main") != "main":
            continue
        if workflow_id is not None and row.get("workflow_id", workflow_id) != workflow_id:
            continue
        if expected_head_sha is not None and has_head_sha and row.get("head_sha") != expected_head_sha:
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


def check_new_repository_target(owner: str, repo_name: str) -> None:
    """Keep the two-branch bootstrap path separate from main-only upgrades."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", owner) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+", repo_name
    ) or repo_name in {".", ".."} or repo_name.lower().endswith(".git"):
        raise RuntimeError("Explicit canonical GitHub owner and repository name required")
    # POST user/repos targets the authenticated owner, regardless of 'owner'.
    if repo_name.lower() == PRODUCTION_GITHUB_REPO.lower():
        raise RuntimeError("FORBIDDEN: production repo requires upgrade-production (main only)")


def deploy_repo_to_github(
    staging_dir: Path | str,
    build_info: dict[str, Any],
    *,
    paths: PathConfig | None = None,
    owner: str = "",
    repo_name: str = "",
    private: bool = False,
    trigger_dispatch: bool = False,
    dispatch_dry_run: bool = True,
    wait_seconds: int = 360,
    fail_on_unauthenticated: bool = True,
    allow_create_repo: bool = False,
    forbid_existing_repo: bool = True,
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
    check_new_repository_target(owner, repo_name)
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
            resolved = json.loads(chk.stdout).get("full_name", full_name)
            if resolved.lower() != full_name.lower():
                raise RuntimeError("Refusing redirected repository target")
            if forbid_existing_repo:
                raise RuntimeError(
                    f"FORBIDDEN: target repository {full_name!r} already exists; "
                    "offline-test push cannot overwrite an existing repo. Use upgrade-production mode."
                )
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
            chk_combined = f"{chk.stdout or ''}\n{chk.stderr or ''}".lower()
            is_not_found = ("404" in chk_combined) or ("not found" in chk_combined)
            if _is_unauthenticated_gh_output(chk.returncode, chk.stdout, chk.stderr):
                report["gh_cli_authenticated"] = False
                report["blocker_reason"] = "github_cli_unauthenticated"
                report["exact_http_error"] = (chk.stderr or chk.stdout).strip()
                if fail_on_unauthenticated:
                    raise RuntimeError(
                        f"GitHub CLI unauthenticated during check_repo (gh_executable={gh_exe!r}, rc={chk.returncode}): "
                        f"{report['exact_http_error']}"
                    )
            elif not is_not_found:
                report["blocker_reason"] = "github_check_repo_failed"
                report["exact_http_error"] = (chk.stderr or chk.stdout).strip()
            elif not allow_create_repo:
                report["blocker_reason"] = "repo_creation_not_authorized"
                report["exact_http_error"] = (
                    f"Target repository {full_name!r} does not exist and allow_create_repo is False"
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
                    if json.loads(cr.stdout).get("full_name", "").lower() != full_name.lower():
                        raise RuntimeError("Created repository does not match the authorized target")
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
        _checked(["git", "remote", "add", "origin", f"{repo_url}.git"], cwd=sdir, env=gh_env)
        p_main = _run_cmd(["git", "push", "-u", "origin", "main"], cwd=sdir, env=gh_env, timeout=180)
        report["command_log"].append({"step": "push_main", "rc": int(p_main.returncode), "stderr": p_main.stderr[:400]})
        if p_main.returncode == 0:
            p_led = _run_cmd(["git", "push", "-u", "origin", "blind-test-ledger"], cwd=sdir, env=gh_env, timeout=180)
            report["command_log"].append({"step": "push_ledger", "rc": int(p_led.returncode), "stderr": p_led.stderr[:400]})
        else:
            p_led = None

        if p_main.returncode == 0 and p_led is not None and p_led.returncode == 0:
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
                        latest = _find_dispatch_run(
                            runs_data,
                            dispatch_ts,
                            workflow.get("id"),
                            run_id,
                            expected_head_sha=build_info.get("main_commit_sha"),
                        )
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


def _deployed_checkpoints(sdir: Path) -> list[dict[str, Any]]:
    """Read the first-parent deployment history before replacing any managed files."""
    from path_clite_v2.artifact_store import load_json_strict
    from path_clite_v2.registry import ShadowModelRegistry

    commits = _checked(
        ["git", "rev-list", "--first-parent", "--reverse", "HEAD", "--", _CHECKPOINT_PATH], cwd=sdir,
    )
    checkpoints = []
    for commit in commits.splitlines():
        # A deletion must fail closed instead of silently reverting to the floor.
        blob = _checked(["git", "show", f"{commit}:{_CHECKPOINT_PATH}"], cwd=sdir)
        cp = load_trusted_checkpoint(load_json_strict(blob))
        registry = _checked(["git", "show", f"{commit}:bundle/registry/model_registry.json"], cwd=sdir)
        digest = ShadowModelRegistry.from_payload(load_json_strict(registry)).registry_sha256()
        if digest != cp["registry_sha256"]:
            raise ValueError(f"Deployed checkpoint registry_sha256 mismatch at {commit}")
        checkpoints.append(cp)
    return checkpoints


def _verify_ledger_ancestry(
    sdir: Path, previous: Sequence[dict[str, Any]], current: dict[str, Any],
) -> None:
    """Prove every deployed ledger revision is on the path to the fetched head."""
    for older, newer in zip(previous, [*previous[1:], current]):
        base, tip = older["ledger_commit"], newer["ledger_commit"]
        _checked(["git", "cat-file", "-e", f"{base}^{{commit}}"], cwd=sdir,
                 step="Resolve checkpoint ledger commit")
        _checked(["git", "merge-base", "--is-ancestor", base, tip], cwd=sdir,
                 step="Verify checkpoint ledger ancestry")
        if base == tip and any(older.get(k) != newer.get(k) for k in CHECKPOINT_BINDINGS):
            raise RuntimeError("Inconsistent ledger metadata for identical checkpoint commit")


def _require_writer_fence(
    sdir: Path, gh_exe: str, gh_env: dict[str, str], full_name: str, log: list[dict[str, Any]],
    *, required: str | None = None,
) -> str:
    """Verify the same operator-held fence throughout cutover, using only GET requests."""
    api = [gh_exe, "api", "--hostname", "github.com"]
    locked = False
    if required != "workflow_disabled":
        try:
            protection = json.loads(_checked(
                [*api, f"repos/{full_name}/branches/blind-test-ledger/protection"],
                cwd=sdir, env=gh_env, log=log, step="check_ledger_lock",
            ))
            locked = protection.get("lock_branch", {}).get("enabled") is True
        except RuntimeError as exc:
            # Scoped tokens may lack protection read access. An unprotected
            # branch can also return 404. Neither response proves a fence.
            if not re.search(r"\bHTTP (?:403|404)\b", str(exc)):
                raise
        if not locked and required == "branch_lock":
            raise RuntimeError("Lock on blind-test-ledger lost during cutover")
    if not locked:
        workflow = json.loads(_checked(
            [*api, f"repos/{full_name}/actions/workflows/{PRODUCTION_WORKFLOW_ID}"],
            cwd=sdir, env=gh_env, log=log, step="check_disabled_writer",
        ))
        if (not isinstance(workflow, dict) or workflow.get("id") != PRODUCTION_WORKFLOW_ID
                or workflow.get("path") != _WORKFLOW_PATH or workflow.get("state") != "disabled_manually"):
            raise RuntimeError("Lock blind-test-ledger or verify the production writer is disabled_manually")

    runs = json.loads(_checked(
        [*api, "--paginate", "--slurp", f"repos/{full_name}/actions/runs?per_page=100"],
        cwd=sdir, env=gh_env, log=log, step="check_drained_writers",
    ))
    incomplete = "Incomplete Actions run inventory. Refusing cutover"
    if not isinstance(runs, list) or not runs:
        raise RuntimeError(incomplete)
    expected = None
    seen: set[int] = set()
    count = 0
    for page in runs:
        if not isinstance(page, dict) or not isinstance(page.get("workflow_runs"), list):
            raise RuntimeError(incomplete)
        total = page.get("total_count")
        if type(total) is not int or total < 0 or (expected is not None and total != expected):
            raise RuntimeError(incomplete)
        expected = total
        count += len(page["workflow_runs"])
        for run in page["workflow_runs"]:
            if not isinstance(run, dict) or run.get("status") != "completed":
                raise RuntimeError("Actions runs have not drained. Refusing cutover")
            rid = run.get("id")
            if type(rid) is not int or rid <= 0 or rid in seen:
                raise RuntimeError(incomplete)
            seen.add(rid)
    if count != expected or len(seen) != expected:
        raise RuntimeError(incomplete)
    return "branch_lock" if locked else "workflow_disabled"


def _verify_remote_heads(
    sdir: Path, gh_env: dict[str, str], main: str, ledger: str, log: list[dict[str, Any]], step: str,
) -> None:
    expected = {"refs/heads/main": main, "refs/heads/blind-test-ledger": ledger}
    refs = _checked(["git", "ls-remote", "--refs", "origin", *expected],
                    cwd=sdir, env=gh_env, log=log, step=step)
    if {ref: sha for sha, ref in (line.split() for line in refs.splitlines())} != expected:
        action = "Cutover verification failed" if step == "after_push" else "Aborting before push"
        raise RuntimeError(f"main or blind-test-ledger changed during {step}. {action}")


def upgrade_production_repo(
    staging_dir: Path | str,
    *,
    paths: PathConfig | None = None,
    owner: str = PRODUCTION_GITHUB_OWNER,
    repo_name: str = PRODUCTION_GITHUB_REPO,
    remote_url: str | None = None,
    push_main: bool = False,
    allow_production_upgrade: bool = False,
    trigger_dispatch: bool = False,
    dispatch_dry_run: bool = True,
    wait_seconds: int = 360,
    expected_workflow_id: int = PRODUCTION_WORKFLOW_ID,
    trusted_anchor_seq: int = SEQ20_LIVE_ANCHOR_SEQ,
    trusted_anchor_sha256: str = SEQ20_LIVE_ANCHOR_ENTRY_SHA256,
    expected_min_entries: int | None = None,
    v2_start_seq: int | None = None,
    floor_anchors: Sequence[tuple[int, str]] | None = None,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Upgrade `main` of an existing production blind-test repository while keeping `blind-test-ledger` strictly read-only.

    HARD PROHIBITIONS:
    - NEVER calls `git checkout --orphan blind-test-ledger`.
    - NEVER pushes, rewrites, or force-pushes `blind-test-ledger`.
    - Verifies full mixed v1/v2 historical chain + immutable floor anchors + verified bundle registry
      BEFORE and AFTER any `main` push, and refreshes `bundle/registry/trusted_ledger_checkpoint.json`
      dynamically from the verified live `origin/blind-test-ledger` head right before committing `main`.
    """
    from path_clite_v2.artifact_store import FrozenArtifactStore
    from path_clite_v2.registry import ShadowModelRegistry

    cfg = paths or resolve_paths()
    eroot = Path(__file__).resolve().parents[2]
    lroot = eroot
    full_name = f"{owner}/{repo_name}"
    repo_url = f"https://github.com/{full_name}"
    clone_url = str(remote_url) if remote_url is not None else f"{repo_url}.git"
    gh_exe = _resolve_gh_executable()
    gh_env = _build_gh_env(gh_exe)
    remote_path = Path(remote_url).resolve() if (remote_url is not None and Path(remote_url).exists()) else None
    live_push = push_main and remote_path is None
    if live_push:
        if (allow_production_upgrade is not True or full_name != PRODUCTION_GITHUB_FULL_NAME
                or clone_url != f"{repo_url}.git"):
            raise RuntimeError("Explicit production upgrade opt-in and canonical production URL required")
        if expected_workflow_id != PRODUCTION_WORKFLOW_ID:
            raise RuntimeError("Cannot override production writer workflow ID")
        if floor_anchors is not None or (trusted_anchor_seq, trusted_anchor_sha256) != (
            SEQ20_LIVE_ANCHOR_SEQ, SEQ20_LIVE_ANCHOR_ENTRY_SHA256
        ):
            raise RuntimeError("Cannot override production ledger anchors")
    elif remote_path is not None:
        clone_url = str(remote_path)
        gh_env["GIT_ALLOW_PROTOCOL"] = "file"
    sdir = _prepare_staging(staging_dir, cfg, eroot, lroot, remote=remote_path)

    # Verify source bundle's locked registry before cloning or staging.
    bundle_src = cfg.bundle_dir if (cfg.bundle_dir is not None and cfg.bundle_dir.is_dir()) else (eroot / "bundle")
    reg_dir = cfg.registry_dir if (cfg.registry_dir is not None and cfg.registry_dir.is_dir()) else (bundle_src / "registry")
    store = FrozenArtifactStore.from_bundle_dir(bundle_src)
    reg = ShadowModelRegistry.load(reg_dir / "model_registry.json", artifact_store=store)
    expected_bundles = reg.verify_all()
    expected_reg_sha = reg.registry_sha256()

    if floor_anchors is not None:
        effective_floor_anchors = [(int(s), str(h)) for s, h in floor_anchors]
    elif int(trusted_anchor_seq) == SEQ20_LIVE_ANCHOR_SEQ and str(trusted_anchor_sha256) == SEQ20_LIVE_ANCHOR_ENTRY_SHA256:
        effective_floor_anchors = list(PRODUCTION_FLOOR_ANCHORS)
    else:
        effective_floor_anchors = [(int(trusted_anchor_seq), str(trusted_anchor_sha256))]
    min_entries = (
        int(expected_min_entries)
        if expected_min_entries is not None
        else max(s for s, _ in effective_floor_anchors) + 1
    )

    command_log: list[dict[str, Any]] = []
    _checked(["git", "clone", "--branch", "main", "--single-branch", clone_url, "."], cwd=sdir, env=gh_env, log=command_log, step="clone_main")
    main_commit_before = _checked(["git", "rev-parse", "HEAD"], cwd=sdir).strip()
    if _checked(["git", "rev-parse", "--is-shallow-repository"], cwd=sdir).strip() != "false":
        raise RuntimeError("Full main history required for checkpoint verification")
    previous = _deployed_checkpoints(sdir)
    writer_fence = None
    if live_push:
        writer_fence = _require_writer_fence(sdir, gh_exe, gh_env, full_name, command_log)
    # An offline mirror may contain only the tip Git object for the ledger.
    # Its entire JSONL prefix and every referenced snapshot are still required.
    fetch_flags = ["--update-shallow"] if remote_path is not None and not push_main else []
    _checked(
        ["git", "fetch", *fetch_flags, "origin", "blind-test-ledger:refs/remotes/origin/blind-test-ledger"],
        cwd=sdir,
        env=gh_env,
        log=command_log,
        step="fetch_ledger_ro",
    )
    ledger_commit_before = _checked(["git", "rev-parse", "refs/remotes/origin/blind-test-ledger"], cwd=sdir).strip()
    if push_main and _checked(["git", "rev-parse", "--is-shallow-repository"], cwd=sdir).strip() != "false":
        raise RuntimeError("Full ledger history required before main push")

    anchor = (int(trusted_anchor_seq), str(trusted_anchor_sha256))
    with _ledger_worktree(sdir, ledger_commit_before) as pre_led_wt:
        pre_ver = verify_ledger_chain(
            pre_led_wt / "ledger_chain.jsonl",
            base_dir=pre_led_wt,
            verify_parquet_contents=True,
            require_nonempty=True,
            expected_min_entries=min_entries,
            v2_start_seq=v2_start_seq,
            trusted_checkpoint=previous[-1] if previous else None,
            trusted_anchor=anchor,
            expected_registered_bundles=expected_bundles,
            expected_registry_sha256=expected_reg_sha,
            raise_on_error=True,
        )
        for aseq, asha in effective_floor_anchors:
            if not 0 <= aseq < len(pre_ver.entries) or pre_ver.entries[aseq]["entry_sha256"] != asha:
                raise RuntimeError(f"Floor anchor mismatch at seq={aseq} before main upgrade")
        ledger_head_before = str(pre_ver.head_sha256)
        if not previous and pre_ver.first_v2_seq is not None:
            raise RuntimeError("Missing deployed checkpoint history for v2 ledger")
        resolved_v2_start_seq = pre_ver.first_v2_seq if pre_ver.first_v2_seq is not None else pre_ver.n_entries
        if v2_start_seq is not None and v2_start_seq != resolved_v2_start_seq:
            raise ValueError("v2_start_seq must match the verified cutover boundary")
        verify_checkpoint_history(previous, pre_ver.entries, v2_start_seq=resolved_v2_start_seq,
                                  expected_registry_sha256=expected_reg_sha, floor_anchors=effective_floor_anchors)
        checkpoint_payload: dict[str, Any] = {
            "schema_version": TRUSTED_CHECKPOINT_SCHEMA_VERSION,
            "floor_anchors": [
                {"seq": int(aseq), "entry_sha256": str(asha)} for aseq, asha in sorted(effective_floor_anchors)
            ],
            "ledger_commit": ledger_commit_before,
            "n_entries": int(pre_ver.n_entries),
            "v2_start_seq": int(resolved_v2_start_seq),
            "head_sha256": ledger_head_before,
            "registry_sha256": expected_reg_sha,
            "issued_utc": str(pre_ver.entries[-1]["issued_utc"]),
        }

    _verify_ledger_ancestry(sdir, previous, checkpoint_payload)
    # Replace ONLY managed `main` paths, refresh dynamic trusted checkpoint, then commit `main`.
    _verify_remote_heads(sdir, gh_env, main_commit_before, ledger_commit_before, command_log, "before_staging")
    _stage_main(sdir, cfg, eroot, lroot)
    cp_staged_path = sdir / _CHECKPOINT_PATH
    atomic_write_json(checkpoint_payload, cp_staged_path)
    main_commit_after, bom = _commit_main(sdir, log=command_log)

    # Run isolated Devbox-free smoke test against REAL fetched `origin/blind-test-ledger` copy!
    with _ledger_worktree(sdir, ledger_commit_before) as smoke_art:
        build_info = _build_info(
            sdir,
            "upgrade-production",
            main_commit_after,
            ledger_commit_before,
            bom,
            smoke_art,
            python_exe,
            trusted_anchor=anchor,
            trusted_checkpoint=cp_staged_path,
            expected_min_entries=min_entries,
            verify_registry=True,
            log=command_log,
        )

    ledger_commit_after = ledger_commit_before
    ledger_head_after = ledger_head_before
    remote_pushed = False
    workflow_registered = False
    workflow_id_actual: int | None = None
    workflow_state: str | None = None
    workflows_indexed: list[dict[str, Any]] = []
    workflow_dispatch_triggered = False
    workflow_run_id: int | None = None
    workflow_run_url: str | None = None
    workflow_run_status: str | None = None
    workflow_run_conclusion: str | None = None
    gh_authenticated = False

    if live_push:
        _require_writer_fence(sdir, gh_exe, gh_env, full_name, command_log, required=writer_fence)
    _verify_remote_heads(sdir, gh_env, main_commit_before, ledger_commit_before, command_log, "before_cutover")
    if push_main:
        _checked(["git", "push", "origin", f"{main_commit_after}:refs/heads/main"],
                 cwd=sdir, env=gh_env, timeout=180, log=command_log, step="push_main_only")
        remote_pushed = True

        # Re-fetch blind-test-ledger read-only to prove zero mutation on ledger branch!
        _checked(
            ["git", "fetch", "origin", "blind-test-ledger:refs/remotes/origin/blind-test-ledger"],
            cwd=sdir,
            env=gh_env,
            log=command_log,
            step="verify_ledger_unchanged_after_push",
        )
        ledger_commit_after = _checked(["git", "rev-parse", "refs/remotes/origin/blind-test-ledger"], cwd=sdir).strip()
        if ledger_commit_after != ledger_commit_before:
            raise RuntimeError(
                f"Remote blind-test-ledger changed unexpectedly during main upgrade: "
                f"{ledger_commit_before} -> {ledger_commit_after}"
            )
        with _ledger_worktree(sdir, ledger_commit_after) as post_led_wt:
            post_ver = verify_ledger_chain(
                post_led_wt / "ledger_chain.jsonl",
                base_dir=post_led_wt,
                verify_parquet_contents=True,
                require_nonempty=True,
                expected_min_entries=min_entries,
                trusted_anchor=anchor,
                trusted_checkpoint=checkpoint_payload,
                expected_registered_bundles=expected_bundles,
                expected_registry_sha256=expected_reg_sha,
                raise_on_error=True,
            )
            ledger_head_after = str(post_ver.head_sha256)

        if live_push:
            _require_writer_fence(sdir, gh_exe, gh_env, full_name, command_log, required=writer_fence)
            _verify_remote_heads(sdir, gh_env, main_commit_after, ledger_commit_before, command_log, "after_push")
            auth_chk = _run_cmd([gh_exe, "auth", "status"], cwd=sdir, env=gh_env, timeout=30)
            gh_authenticated = auth_chk.returncode == 0
            command_log.append(
                {
                    "step": "auth_status",
                    "rc": int(auth_chk.returncode),
                    "stdout": _sanitize_auth_output(auth_chk.stdout),
                    "stderr": _sanitize_auth_output(auth_chk.stderr),
                }
            )
        # A manually disabled writer must stay disabled. Its exact ID and path
        # were verified above, and dispatch is deferred to the operator.
        if writer_fence == "workflow_disabled":
            workflow_registered = True
            workflow_id_actual = PRODUCTION_WORKFLOW_ID
            workflow_state = "disabled_manually"
            workflows_indexed = [{"id": workflow_id_actual, "path": _WORKFLOW_PATH, "state": workflow_state}]
        elif live_push:
            wf_chk = _run_cmd([gh_exe, "api", f"repos/{full_name}/actions/workflows"], cwd=sdir, env=gh_env, timeout=30)
            command_log.append({"step": "check_workflow", "rc": int(wf_chk.returncode), "stderr": (wf_chk.stderr or "")[:300]})
            if wf_chk.returncode == 0:
                wfs = json.loads(wf_chk.stdout).get("workflows", [])
                workflows_indexed = [
                    {"id": w.get("id"), "name": w.get("name"), "path": w.get("path"), "state": w.get("state")}
                    for w in wfs
                ]
                wf = next((w for w in wfs if _is_active_workflow(w)), None)
                if wf is not None:
                    workflow_registered = True
                    workflow_id_actual = int(wf["id"])
                    workflow_state = str(wf["state"])
                    if expected_workflow_id is not None and workflow_id_actual != int(expected_workflow_id):
                        raise RuntimeError(f"Workflow ID mismatch: {workflow_id_actual} != {expected_workflow_id}")
            if trigger_dispatch and workflow_registered:
                pre_dispatch_run_ids: set[int] = set()
                pre_runs_r = _run_cmd(
                    [gh_exe, "api", f"repos/{full_name}/actions/runs?per_page=10"], cwd=sdir, env=gh_env, timeout=30,
                )
                if pre_runs_r.returncode == 0:
                    try:
                        pre_dispatch_run_ids = {
                            int(r["id"])
                            for r in json.loads(pre_runs_r.stdout).get("workflow_runs", [])
                            if type(r.get("id")) is int
                        }
                    except Exception:
                        pre_dispatch_run_ids = set()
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
                command_log.append({"step": "workflow_dispatch", "rc": int(disp.returncode), "stderr": (disp.stderr or "")[:300]})
                if disp.returncode == 0:
                    workflow_dispatch_triggered = True
                    deadline = time.monotonic() + float(wait_seconds)
                    run_id: int | None = None
                    while time.monotonic() < deadline:
                        time.sleep(8)
                        runs_r = _run_cmd([gh_exe, "api", f"repos/{full_name}/actions/runs?per_page=5"], cwd=sdir, env=gh_env, timeout=30)
                        if runs_r.returncode != 0:
                            continue
                        runs_data = json.loads(runs_r.stdout).get("workflow_runs", [])
                        latest = _find_dispatch_run(
                            runs_data,
                            dispatch_ts,
                            workflow_id_actual,
                            run_id,
                            expected_head_sha=main_commit_after,
                            exclude_run_ids=pre_dispatch_run_ids,
                        )
                        if latest is None:
                            continue
                        run_id = int(latest["id"])
                        workflow_run_id = run_id
                        workflow_run_url = str(latest.get("html_url", ""))
                        workflow_run_status = str(latest.get("status", ""))
                        workflow_run_conclusion = latest.get("conclusion")
                        if workflow_run_status == "completed":
                            break

    report: dict[str, Any] = {
        "schema_version": _UPGRADE_SCHEMA,
        "mode": "upgrade-production",
        "generated_utc": format_utc_iso(utc_now()),
        "target_repo": full_name,
        "repo_url": repo_url,
        "gh_cli_authenticated": gh_authenticated,
        "remote_repo_created": False,
        "remote_pushed": remote_pushed,
        "main_commit_before": main_commit_before,
        "main_commit_after": main_commit_after,
        "ledger_commit_before": ledger_commit_before,
        "ledger_commit_after": ledger_commit_after,
        "ledger_head_before": ledger_head_before,
        "ledger_head_after": ledger_head_after,
        "deployed_checkpoints_verified": len(previous),
        "writer_fence_verified": writer_fence is not None,
        "writer_fence": writer_fence,
        "historical_prefix_verified": True,
        "trusted_ledger_checkpoint": checkpoint_payload,
        "registry_sha256": build_info.get("registry_sha256"),
        "registered_model_count": build_info.get("registered_model_count"),
        "model_integrity_verified": bool(build_info.get("model_integrity_verified")),
        "main_total_bytes": int(build_info["main_total_bytes"]),
        "max_file_bytes": int(build_info["main_max_file_bytes"]),
        "workflow_id": workflow_id_actual if workflow_id_actual is not None else expected_workflow_id,
        "workflow_state": workflow_state or ("unverified_offline" if not push_main else "unknown"),
        "workflow_registered": workflow_registered,
        "workflows_indexed": workflows_indexed,
        "workflow_dispatch_triggered": workflow_dispatch_triggered,
        "workflow_dispatch_deferred": trigger_dispatch and writer_fence == "workflow_disabled",
        "workflow_run_id": workflow_run_id,
        "workflow_run_url": workflow_run_url,
        "workflow_run_status": workflow_run_status,
        "workflow_run_conclusion": workflow_run_conclusion,
        "build_info": build_info,
        "calendar_coverage_statement": {
            "deployment_date_utc": format_utc_iso(utc_now()) if live_push else None,
            "target_prospective_start_utc": TARGET_8_WEEK_START_UTC,
            "target_8_week_end_utc": TARGET_8_WEEK_END_UTC,
            "required_calendar_days": 56,
            "eight_week_window_physically_completed": False,
        },
        "command_log": command_log,
    }
    return report


