"""Path C-Lite v2 Command-Line Interface (`python -m path_clite_v2.cli`).

Subcommands:
- `coordinator-tick`  : (Stdlib-only) Tier 1 stateless UTC slot scan + CAS lease + dispatch.
- `claim-slot`        : (Stdlib-only) Atomic CAS slot claim on `blind-test-leases`.
- `verify-slot-lease` : (Stdlib-only) Verify held lease token + post-lease double cutoff check.
- `complete-slot`     : (Stdlib-only) Record completion outcome on `blind-test-leases`.
- `export-seed`       : One-time read-only export of compact `<5 MB` standalone seed bundle.
- `collect-forecasts` : Harvest forecasts for a cycle/wave with optional bounded pre-cutoff polling.
- `collect-obs`       : Upgrade/update `live_obs_v2.parquet` (SYNOP `333` Tmax/Tmin + METAR).
- `seal-cutoff`       : Run strict cutoff gate + `ShadowEngineV2` -> immutable snapshot + `ledger_chain.jsonl`.
- `audit-registry`    : Verify the frozen model registry and its artifact lock.
- `verify-ledger`     : Cryptographically verify entire `ledger_chain.jsonl` + all snapshots.
- `verify-live`       : Verify ledger & score immutable snapshots against `live_obs_v2.parquet`.
- `build-deploy-repo` : Assemble standalone `<30 MB` GitHub repo, smoke-test, and optionally push.
- `run-m5-pipeline`   : Full genuine M5 execution (seed export, obs, real-clock prospective + retroactive audit, verify).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from path_clite_v2 import coordinator as _coordinator

_STDLIB_COMMANDS = frozenset({"coordinator-tick", "claim-slot", "verify-slot-lease", "complete-slot"})
_HEAVY_LOADED = False
_HEAVY_SYMBOLS = frozenset(
    {
        "pd",
        "enforce_pure_cpu",
        "FrozenArtifactStore",
        "collect_cycle_forecasts_v2",
        "compute_cutoff_utc",
        "resolve_cycle_utc",
        "resolve_schedule_slot",
        "build_standalone_deploy_repo",
        "deploy_repo_to_github",
        "export_standalone_seed_bundle",
        "load_seed_bundle",
        "verify_ledger_chain",
        "verify_live_blind_test",
        "collect_live_obs_v2",
        "merge_live_obs_v2",
        "ShadowModelRegistry",
        "DEFAULT_EXTREMA_LEADS_V2",
        "DEFAULT_LEADS_V2",
        "LIVE_FORECASTS_V2_PK",
        "LIVE_FORECASTS_V2_SCHEMA",
        "LIVE_OBS_FORBIDDEN_LEAD_COLS",
        "LIVE_OBS_V2_PK",
        "LIVE_OBS_V2_SCHEMA",
        "PathConfig",
        "SHADOW_FORECASTS_V2_PK",
        "SHADOW_FORECASTS_V2_SCHEMA",
        "assert_safe_v2_output_path",
        "atomic_write_json",
        "atomic_write_parquet",
        "empty_df_for_schema",
        "format_utc_iso",
        "json_sanitize",
        "load_v2_stations",
        "resolve_paths",
        "to_utc_ns",
        "upsert_live_forecasts_v2",
        "utc_now",
        "validate_parquet_contract",
        "write_dir_sha256sums",
        "ShadowEngineV2",
    }
)


def _ensure_heavy_imports() -> None:
    global _HEAVY_LOADED
    if _HEAVY_LOADED:
        return
    import pandas as _pd
    from tp07_eval.common.config import enforce_pure_cpu as _enforce_pure_cpu
    from path_clite_v2.artifact_store import FrozenArtifactStore as _FrozenArtifactStore
    from path_clite_v2.collectors_v2 import collect_cycle_forecasts_v2 as _collect_cycle_forecasts_v2
    from path_clite_v2.cutoff import (
        compute_cutoff_utc as _compute_cutoff_utc,
        resolve_cycle_utc as _resolve_cycle_utc,
        resolve_schedule_slot as _resolve_schedule_slot,
    )
    from path_clite_v2.deploy_repo import (
        build_standalone_deploy_repo as _build_standalone_deploy_repo,
        deploy_repo_to_github as _deploy_repo_to_github,
    )
    from path_clite_v2.feature_bridge import (
        export_standalone_seed_bundle as _export_standalone_seed_bundle,
        load_seed_bundle as _load_seed_bundle,
    )
    from path_clite_v2.ledger import verify_ledger_chain as _verify_ledger_chain
    from path_clite_v2.live_verification import verify_live_blind_test as _verify_live_blind_test
    from path_clite_v2.obs_collector_v2 import (
        collect_live_obs_v2 as _collect_live_obs_v2,
        merge_live_obs_v2 as _merge_live_obs_v2,
    )
    from path_clite_v2.registry import ShadowModelRegistry as _ShadowModelRegistry
    from path_clite_v2 import schemas as _schemas
    from path_clite_v2.shadow_engine_v2 import ShadowEngineV2 as _ShadowEngineV2

    g = globals()
    bindings = {
        "pd": _pd,
        "enforce_pure_cpu": _enforce_pure_cpu,
        "FrozenArtifactStore": _FrozenArtifactStore,
        "collect_cycle_forecasts_v2": _collect_cycle_forecasts_v2,
        "compute_cutoff_utc": _compute_cutoff_utc,
        "resolve_cycle_utc": _resolve_cycle_utc,
        "resolve_schedule_slot": _resolve_schedule_slot,
        "build_standalone_deploy_repo": _build_standalone_deploy_repo,
        "deploy_repo_to_github": _deploy_repo_to_github,
        "export_standalone_seed_bundle": _export_standalone_seed_bundle,
        "load_seed_bundle": _load_seed_bundle,
        "verify_ledger_chain": _verify_ledger_chain,
        "verify_live_blind_test": _verify_live_blind_test,
        "collect_live_obs_v2": _collect_live_obs_v2,
        "merge_live_obs_v2": _merge_live_obs_v2,
        "ShadowModelRegistry": _ShadowModelRegistry,
        "DEFAULT_EXTREMA_LEADS_V2": _schemas.DEFAULT_EXTREMA_LEADS_V2,
        "DEFAULT_LEADS_V2": _schemas.DEFAULT_LEADS_V2,
        "LIVE_FORECASTS_V2_PK": _schemas.LIVE_FORECASTS_V2_PK,
        "LIVE_FORECASTS_V2_SCHEMA": _schemas.LIVE_FORECASTS_V2_SCHEMA,
        "LIVE_OBS_FORBIDDEN_LEAD_COLS": _schemas.LIVE_OBS_FORBIDDEN_LEAD_COLS,
        "LIVE_OBS_V2_PK": _schemas.LIVE_OBS_V2_PK,
        "LIVE_OBS_V2_SCHEMA": _schemas.LIVE_OBS_V2_SCHEMA,
        "PathConfig": _schemas.PathConfig,
        "SHADOW_FORECASTS_V2_PK": _schemas.SHADOW_FORECASTS_V2_PK,
        "SHADOW_FORECASTS_V2_SCHEMA": _schemas.SHADOW_FORECASTS_V2_SCHEMA,
        "assert_safe_v2_output_path": _schemas.assert_safe_v2_output_path,
        "atomic_write_json": _schemas.atomic_write_json,
        "atomic_write_parquet": _schemas.atomic_write_parquet,
        "empty_df_for_schema": _schemas.empty_df_for_schema,
        "format_utc_iso": _schemas.format_utc_iso,
        "json_sanitize": _schemas.json_sanitize,
        "load_v2_stations": _schemas.load_v2_stations,
        "resolve_paths": _schemas.resolve_paths,
        "to_utc_ns": _schemas.to_utc_ns,
        "upsert_live_forecasts_v2": _schemas.upsert_live_forecasts_v2,
        "utc_now": _schemas.utc_now,
        "validate_parquet_contract": _schemas.validate_parquet_contract,
        "write_dir_sha256sums": _schemas.write_dir_sha256sums,
        "ShadowEngineV2": _ShadowEngineV2,
    }
    for name, obj in bindings.items():
        g.setdefault(name, obj)
    _HEAVY_LOADED = True


def __getattr__(name: str) -> Any:
    if name in _HEAVY_SYMBOLS:
        _ensure_heavy_imports()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _parse_int_csv(val: str) -> list[int]:
    if not val or not str(val).strip():
        return []
    return sorted({int(tok.strip()) for tok in str(val).split(",") if tok.strip()})


def _print_json(obj: Any) -> None:
    if _HEAVY_LOADED:
        obj = json_sanitize(obj)
    print(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def _cmd_export_seed(args: argparse.Namespace) -> int:
    _ensure_heavy_imports()
    paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
    out = Path(args.out_dir) if args.out_dir else paths.seed_dir
    res = export_standalone_seed_bundle(out, paths=paths, core_days=args.core_days, ext_days=args.ext_days)
    _print_json(res)
    return 0


def _cmd_resolve_schedule(args: argparse.Namespace) -> int:
    _ensure_heavy_imports()
    slot = resolve_schedule_slot(args.cron, args.created_at)
    _print_json(slot)
    return 2 if slot["status"] == "missed_schedule_slot" else 0


def _cmd_collect_forecasts(args: argparse.Namespace) -> int:
    _ensure_heavy_imports()
    paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
    cycle_ts = resolve_cycle_utc(args.cycle_utc, cutoff_channel=args.cutoff_channel)
    leads = _parse_int_csv(args.leads) if args.leads else list(DEFAULT_LEADS_V2)
    ext_leads = _parse_int_csv(args.extrema_leads) if args.extrema_leads is not None else list(DEFAULT_EXTREMA_LEADS_V2)

    poll_until: Any = None
    if args.poll_until_utc:
        if args.poll_until_utc.lower() in ("fast", "full"):
            poll_until = compute_cutoff_utc(cycle_ts, args.poll_until_utc.lower())
        else:
            poll_until = to_utc_ns(args.poll_until_utc)

    models_arg: Any = args.models
    if "," in str(args.models):
        models_arg = [m.strip() for m in str(args.models).split(",") if m.strip()]

    _, rep = collect_cycle_forecasts_v2(
        cycle_ts, paths=paths, leads=leads, extrema_leads=ext_leads, models=models_arg,
        include_open_meteo_class4=bool(args.include_open_meteo), import_m4_cache_if_available=bool(args.import_m4_cache),
        include_ifs_0p1_ens=bool(args.include_ifs_0p1_ens), poll_until_utc=poll_until, poll_interval_s=float(args.poll_interval_s),
        max_poll_s=(float(args.max_poll_minutes) * 60.0 if args.max_poll_minutes is not None else None),
        max_workers=int(args.max_workers), resume=not bool(args.no_resume),
    )
    _print_json(rep)
    return 2 if rep["poll_attempts"] == 0 else 0


def _cmd_collect_obs(args: argparse.Namespace) -> int:
    _ensure_heavy_imports()
    paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
    _, rep = collect_live_obs_v2(
        paths=paths, begin_utc=args.begin_utc, end_utc=args.end_utc,
        fetch_ogimet=not bool(args.offline_only), fetch_metar=not bool(args.offline_only),
        ogimet_spacing_sec=float(args.ogimet_spacing_sec),
    )
    _print_json(rep)
    return 0


def _load_verified_registry(paths: Any) -> Any:
    _ensure_heavy_imports()
    if paths.bundle_dir is None or paths.registry_dir is None:
        raise ValueError("A bundle with a model registry and artifact lock is required")
    store = FrozenArtifactStore.from_bundle_dir(paths.bundle_dir)
    registry = ShadowModelRegistry.load(paths.registry_dir / "model_registry.json", artifact_store=store)
    registry.verify_all()
    return registry


def _cmd_audit_registry(args: argparse.Namespace) -> int:
    _ensure_heavy_imports()
    try:
        paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
        registry = _load_verified_registry(paths)
    except (OSError, ValueError, RuntimeError) as exc:
        _print_json({"valid": False, "error": str(exc)})
        return 2
    _print_json({
        "valid": True,
        "registry_sha256": registry.registry_sha256(),
        "enabled_count": len(registry.enabled_specs()),
        "disabled_count": len(registry.disabled_specs()),
        "registered_model_bundles_sha256": registry.ledger_bundle_map(),
    })
    return 0


def _read_live_forecasts(path: Path, expected_sha256: str | None) -> Any:
    _ensure_heavy_imports()
    if expected_sha256 is None:
        return pd.read_parquet(path) if path.is_file() else pd.DataFrame()
    # Decode exactly the bytes covered by the workflow's pre-inference digest.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("live_forecasts_v2.parquet SHA-256 mismatch before inference")
    return pd.read_parquet(io.BytesIO(raw))


def _seal_wait_seconds(now: Any, cutoff: Any) -> float:
    """Wait for a strictly later *whole* UTC second, as recorded by the ledger."""
    _ensure_heavy_imports()
    if cutoff - now > pd.Timedelta(seconds=120):
        raise ValueError(f"Cannot seal before cutoff {format_utc_iso(cutoff)}")
    earliest = cutoff + pd.Timedelta(seconds=1)
    return max(0.0, (earliest - now) / pd.Timedelta(seconds=1))


def _cmd_seal_cutoff(args: argparse.Namespace) -> int:
    _ensure_heavy_imports()
    if args.issued_utc is not None and str(args.cutoff_mode).strip().lower() == "prospective_strict":
        raise ValueError(
            "CLI --issued-utc override is forbidden in prospective_strict mode; "
            "use real UTC wall clock or --cutoff-mode retroactive_catchup_audit."
        )
    paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
    cycle_ts = resolve_cycle_utc(args.cycle_utc, cutoff_channel=args.cutoff_channel)
    if args.issued_utc is None:
        cutoff = compute_cutoff_utc(cycle_ts, args.cutoff_channel)
        while delay := _seal_wait_seconds(utc_now(), cutoff):
            time.sleep(delay)
    leads = _parse_int_csv(args.leads) if args.leads else list(DEFAULT_LEADS_V2)
    ext_leads = _parse_int_csv(args.extrema_leads) if args.extrema_leads is not None else list(DEFAULT_EXTREMA_LEADS_V2)

    # For a ledger checkout the engine reads and decodes the verified bytes under its write lock.
    git_input = (paths.artifacts_dir / ".git").exists() or args.require_git_ancestry or args.input_commit is not None
    live_fc = None if git_input else _read_live_forecasts(paths.live_forecasts_path, args.input_live_forecasts_sha256)
    live_obs = pd.read_parquet(paths.live_obs_path) if paths.live_obs_path.is_file() else None

    engine = ShadowEngineV2(
        paths=paths, enable_ext_t2m=not args.no_ext_t2m, num_threads=2,
        enable_tp08=not args.no_tp08, allow_tp08_app_18h=args.allow_tp08_app_18h,
    )
    try:
        res = engine.seal_cutoff(
            live_fc, live_obs, cycle_utc=cycle_ts, cutoff_channel=args.cutoff_channel, cutoff_mode=args.cutoff_mode,
            issued_utc=args.issued_utc, target_leads=leads, extrema_leads=ext_leads,
            tp08_extrema_leads=_parse_int_csv(args.tp08_extrema_leads) if args.tp08_extrema_leads is not None else None,
            input_commit=args.input_commit, input_live_forecasts_sha256=args.input_live_forecasts_sha256,
            require_live_input_for_prospective=args.require_live_input_for_prospective,
            v2_start_seq=args.v2_start_seq, trusted_checkpoint=args.trusted_checkpoint,
            require_git_ancestry=args.require_git_ancestry, append_consolidated=not bool(args.no_consolidated),
        )
    except RuntimeError as exc:
        marker = os.environ.get("PATH_CLITE_V2_L7_MARKER_PATH", "").strip()
        if marker and ("Refusing illegal L7 empty snapshot" in str(exc) or "Refusing to forge L7 empty snapshot" in str(exc)):
            marker_payload = {
                "schema_version": "path_clite_v221_l7_refusal_marker_v1", "cycle_utc": format_utc_iso(cycle_ts),
                "cutoff_channel": str(args.cutoff_channel), "cutoff_mode": str(args.cutoff_mode),
                "error": str(exc), "recorded_utc": format_utc_iso(utc_now()),
            }
            raw_marker = Path(marker)
            if raw_marker.is_symlink():
                raise PermissionError(f"Refusing symlink L7 refusal marker path: {raw_marker}") from exc
            marker_path = assert_safe_v2_output_path(raw_marker)
            if marker_path.is_symlink():
                raise PermissionError(f"Refusing symlink L7 refusal marker path: {marker_path}") from exc
            try:
                marker_path.parent.mkdir(parents=True, exist_ok=True)
                marker_path.write_text(json.dumps(marker_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
            except OSError as marker_exc:
                err_msg = f"L7_REFUSAL_MARKER_WRITE_ERROR: {type(marker_exc).__name__}: {marker_exc}"
                print(err_msg, file=sys.stderr)
                raise RuntimeError(f"{exc} ({err_msg})") from marker_exc
        raise
    _print_json(res)
    return 0


def _cmd_verify_ledger(args: argparse.Namespace) -> int:
    _ensure_heavy_imports()
    paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
    lp = Path(args.ledger_path) if args.ledger_path else paths.ledger_path
    if (args.trusted_anchor_seq is None) != (args.trusted_anchor_sha256 is None):
        _print_json({"valid": False, "violations": ["Supply --trusted-anchor-seq and --trusted-anchor-sha256 together"]})
        return 2
    expected_bundles, expected_reg_sha = None, None
    if bool(getattr(args, "verify_registry", False)):
        try:
            reg = _load_verified_registry(paths)
            expected_bundles, expected_reg_sha = reg.ledger_bundle_map(), reg.registry_sha256()
        except (OSError, ValueError, RuntimeError) as exc:
            _print_json({"valid": False, "violations": [f"Registry verification failed: {exc}"]})
            return 2
    anchor = None if args.trusted_anchor_seq is None else (args.trusted_anchor_seq, args.trusted_anchor_sha256)
    ver = verify_ledger_chain(
        lp, base_dir=lp.parent, verify_parquet_contents=not bool(args.skip_parquet),
        require_nonempty=args.require_nonempty, expected_head_sha256=args.expected_head_sha256,
        v2_start_seq=args.v2_start_seq, trusted_checkpoint=args.trusted_checkpoint,
        require_git_ancestry=args.require_git_ancestry, trusted_anchor=anchor,
        expected_min_entries=args.expected_min_entries, expected_registered_bundles=expected_bundles,
        expected_registry_sha256=expected_reg_sha, strict_v1_23_keys=args.strict_v1_23_keys, raise_on_error=False,
    )
    _print_json(ver.to_dict(include_entries=bool(args.show_entries)))
    return 0 if ver.valid else 2


def _cmd_verify_live(args: argparse.Namespace) -> int:
    _ensure_heavy_imports()
    paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
    _, summary = verify_live_blind_test(
        paths=paths, obs_cutoff_utc=args.obs_cutoff_utc, bootstrap_draws=int(args.bootstrap_draws),
        verify_registry=bool(getattr(args, "verify_registry", False)),
        trusted_checkpoint=getattr(args, "trusted_checkpoint", None),
        require_git_ancestry=args.require_git_ancestry, v2_start_seq=getattr(args, "v2_start_seq", None),
    )
    _print_json(summary)
    return 0


def _cmd_merge_live_parquet(args: argparse.Namespace) -> int:
    """Safely merge non-seal live forecast/obs Parquet updates on top of remote branch state without touching ledger/snapshots."""
    _ensure_heavy_imports()
    paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
    out: dict[str, Any] = {}
    if args.forecasts_parquet:
        fp = Path(args.forecasts_parquet)
        inc_fc = pd.read_parquet(fp) if fp.is_file() else empty_df_for_schema(LIVE_FORECASTS_V2_SCHEMA)
        _, fc_info = upsert_live_forecasts_v2(inc_fc, paths.live_forecasts_path)
        out["live_forecasts_v2"] = fc_info
    if args.obs_parquet:
        op = Path(args.obs_parquet)
        base_obs = pd.read_parquet(paths.live_obs_path) if paths.live_obs_path.is_file() else empty_df_for_schema(LIVE_OBS_V2_SCHEMA)
        inc_obs = pd.read_parquet(op) if op.is_file() else empty_df_for_schema(LIVE_OBS_V2_SCHEMA)
        out["live_obs_v2"] = atomic_write_parquet(merge_live_obs_v2(base_obs, inc_obs), paths.live_obs_path, LIVE_OBS_V2_SCHEMA, sort_by=LIVE_OBS_V2_PK)
    _print_json(out)
    return 0


def _deployment_succeeded(rep: Mapping[str, Any], *, push_requested: bool, dispatch_requested: bool) -> bool:
    if not push_requested:
        return True
    if rep.get("remote_pushed") is not True:
        return False
    if dispatch_requested:
        # A verified disabled writer cannot dispatch during the cutover.
        if rep.get("workflow_dispatch_deferred") is True:
            return (
                rep.get("mode") == "upgrade-production" and rep.get("writer_fence_verified") is True
                and rep.get("writer_fence") in ("workflow_disabled", "branch_lock")
                and rep.get("workflow_registered") is True and rep.get("workflow_state") == "disabled_manually"
                and rep.get("workflow_dispatch_triggered") is False
            )
        return (
            rep.get("workflow_registered") is True and rep.get("workflow_dispatch_triggered") is True
            and rep.get("workflow_run_status") == "completed" and rep.get("workflow_run_conclusion") == "success"
        )
    return True


def _cmd_build_deploy_repo(args: argparse.Namespace) -> int:
    _ensure_heavy_imports()
    from path_clite_v2.deploy_repo import check_new_repository_target, upgrade_production_repo

    mode = getattr(args, "mode", "offline-test")
    full_name = f"{args.owner}/{args.repo_name}"
    if mode != "upgrade-production" and args.push_github:
        check_new_repository_target(args.owner, args.repo_name)
        if not bool(args.allow_create_repo):
            raise RuntimeError(f"Refusing --push-github in mode={mode!r} without explicit --allow-create-repo (target={full_name!r}). For existing repos use --mode upgrade-production.")

    paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
    tmp_created = not bool(args.staging_dir)
    sdir = Path(args.staging_dir) if args.staging_dir else Path(tempfile.mkdtemp(prefix="path_clite_v2_deploy."))
    try:
        if mode == "upgrade-production":
            dispatch_req = bool(args.push_github and not args.no_dispatch)
            rep = upgrade_production_repo(
                sdir, paths=paths, owner=args.owner, repo_name=args.repo_name,
                push_main=bool(args.push_github), allow_production_upgrade=bool(args.push_github),
                trigger_dispatch=dispatch_req, wait_seconds=int(args.wait_seconds),
            )
            _print_json(rep)
            if not _deployment_succeeded(rep, push_requested=bool(args.push_github), dispatch_requested=dispatch_req):
                return 2
        else:
            build_info = build_standalone_deploy_repo(sdir, paths=paths, mode=mode)
            if args.push_github:
                dispatch_req = not bool(args.no_dispatch)
                rep = deploy_repo_to_github(
                    sdir, build_info, paths=paths, owner=args.owner, repo_name=args.repo_name,
                    private=bool(args.private), trigger_dispatch=dispatch_req, wait_seconds=int(args.wait_seconds),
                    allow_create_repo=bool(args.allow_create_repo), forbid_existing_repo=True,
                )
                _print_json(rep)
                if not _deployment_succeeded(rep, push_requested=True, dispatch_requested=dispatch_req):
                    return 2
            else:
                _print_json(build_info)
    finally:
        if tmp_created and not args.keep_staging and sdir.exists():
            import shutil
            shutil.rmtree(sdir, ignore_errors=True)
    return 0


def _cmd_run_m5_pipeline(args: argparse.Namespace) -> int:
    """Execute full genuine M5 pipeline: seed export -> obs upgrade/delta -> real-clock prospective + retroactive audit -> verify."""
    _ensure_heavy_imports()
    paths = resolve_paths(artifacts_dir=args.artifacts_dir, bundle_dir=args.bundle_dir, seed_dir=args.seed_dir)
    assert_safe_v2_output_path(paths.artifacts_dir).mkdir(parents=True, exist_ok=True)

    # Optional devbox ReadOnlyGuard wrap
    ro_before = None
    if paths.devbox_readonly_available:
        from tp07_eval.common.readonly_guard import assert_readonly_intact, snapshot_readonly_hashes

        ro_before = snapshot_readonly_hashes(include_v10_full_hash=False)

    # 1. Export compact standalone seed bundle if absent
    if not (paths.seed_dir / "history_seed_v2.parquet").is_file():
        seed_rep = export_standalone_seed_bundle(paths.seed_dir, paths=paths)
    else:
        sb = load_seed_bundle(paths.seed_dir, verify_sha256=True)
        seed_rep = {"seed_dir": str(sb.seed_dir), "reused_existing": True, "sha256_map": sb.sha256_map}

    # 2. Upgrade legacy live_obs.parquet offline (+ optional 1 polite 5-block Ogimet delta for 2026-12-25 15Z..21Z)
    obs_df, obs_rep = collect_live_obs_v2(
        paths=paths,
        begin_utc="2026-12-25T12:00:00Z",
        end_utc=utc_now(),
        fetch_ogimet=not bool(args.offline_obs),
        fetch_metar=not bool(args.offline_obs),
        ogimet_spacing_sec=4.6,
    )

    stns = load_v2_stations(paths)
    leads = list(DEFAULT_LEADS_V2)
    ext_leads = _parse_int_csv(args.extrema_leads) if args.extrema_leads else list(DEFAULT_EXTREMA_LEADS_V2)

    # 3. Collect cycles (retroactive 2026-12-21..24 00Z/12Z + 2026-12-25 00Z + real-clock 2026-12-25 12Z)
    retro_cycles = [
        "2026-12-21T00:00:00Z",
        "2026-12-21T12:00:00Z",
        "2026-12-22T00:00:00Z",
        "2026-12-22T12:00:00Z",
        "2026-12-23T00:00:00Z",
        "2026-12-23T12:00:00Z",
        "2026-12-24T00:00:00Z",
        "2026-12-24T12:00:00Z",
        "2026-12-25T00:00:00Z",
    ]
    prosp_cycle = "2026-12-25T12:00:00Z"

    collect_logs: dict[str, Any] = {}
    older_models = [
        "dwd_icon_global",
        "noaa_gfs",
        "noaa_aigfs",
        "noaa_gefs_avg",
        "ecmwf_aifs_single",
        "ecmwf_aifs_ens",
        "ecmwf_ifs_hres",
        "cma_grapes_global",
        "ecmwf_ifs_0p1",
    ]
    for cyc in [*retro_cycles, prosp_cycle]:
        is_recent_48h = cyc.startswith(("2026-12-24", "2026-12-25"))
        use_m4 = cyc.startswith(("2026-12-24", "2026-12-25T00"))
        # For 2026-12-25 12Z prospective strict (already >22:00Z), main leads suffice to prove real-clock cutoff_exceeded!
        cyc_ext = [] if cyc == prosp_cycle else ext_leads
        _, crep = collect_cycle_forecasts_v2(
            cyc, paths=paths, stations_df=stns, leads=leads, extrema_leads=cyc_ext,
            models="all" if is_recent_48h else older_models,
            include_open_meteo_class4=False,  # M4 cache provides 2026-12-24..25 Open-Meteo cleanly when API is 429
            import_m4_cache_if_available=use_m4, include_ifs_0p1_ens=False, max_workers=4, resume=True,
        )
        collect_logs[cyc] = {"m4_cached_imported_rows": crep["m4_cached_imported_rows"], "wind_clipped_count": crep["wind_clipped_count"], "live_forecasts_total_rows": crep["live_forecasts_total_rows"]}
        print(f"[collect] {cyc}: total_rows={crep['live_forecasts_total_rows']}", file=sys.stderr, flush=True)

    # 4. Seal snapshots strictly in chronological order:
    #    - 2026-12-21..24 (00Z/12Z) + 2026-12-25 00Z under `retroactive_catchup_audit` (fast then full)
    #    - 2026-12-25 12Z under `prospective_strict` (fast then full, using real UTC wall clock -> honest cutoff_exceeded!)
    live_fc = pd.read_parquet(paths.live_forecasts_path)
    engine = ShadowEngineV2(paths=paths, enable_ext_t2m=True, num_threads=2)

    seal_logs: list[dict[str, Any]] = []
    for cyc, mode in [(c, "retroactive_catchup_audit") for c in retro_cycles] + [(prosp_cycle, "prospective_strict")]:
        for ch in ("fast", "full"):
            sres = engine.seal_cutoff(live_fc, obs_df, cycle_utc=cyc, cutoff_channel=ch, cutoff_mode=mode, target_leads=leads, extrema_leads=ext_leads, append_consolidated=True)
            le = sres["ledger_entry"]
            seal_logs.append({
                "cycle_utc": cyc, "cutoff_channel": ch, "cutoff_mode": mode, "status": sres["status"],
                "snapshot_rows": le["snapshot_rows"], "models_included": le["models_included"],
                "models_excluded_cutoff": le["models_excluded_cutoff"],
                "models_partially_excluded_cutoff": le.get("models_partially_excluded_cutoff", {}),
            })

    # 5. Verify ledger + run live_verification.py
    ledger_ver = verify_ledger_chain(paths.ledger_path, base_dir=paths.artifacts_dir, verify_parquet_contents=True, raise_on_error=True)
    _, ver_summary = verify_live_blind_test(paths=paths)

    # Validate Parquet contracts
    c_fc = validate_parquet_contract(paths.live_forecasts_path, LIVE_FORECASTS_V2_SCHEMA, primary_key=LIVE_FORECASTS_V2_PK)
    c_obs = validate_parquet_contract(paths.live_obs_path, LIVE_OBS_V2_SCHEMA, primary_key=LIVE_OBS_V2_PK, forbidden_cols=tuple(LIVE_OBS_FORBIDDEN_LEAD_COLS))
    c_sh = validate_parquet_contract(paths.shadow_forecasts_path, SHADOW_FORECASTS_V2_SCHEMA, primary_key=SHADOW_FORECASTS_V2_PK)

    ro_after = None
    if paths.devbox_readonly_available and ro_before is not None:
        from tp07_eval.common.readonly_guard import assert_readonly_intact
        ro_after = assert_readonly_intact(ro_before, include_v10_full_hash=False)

    pipeline_summary = {
        "completed_utc": format_utc_iso(utc_now()), "seed": seed_rep,
        "obs": {k: v for k, v in obs_rep.items() if k != "ogimet_meta"} | {"ogimet_rows": obs_rep.get("ogimet_meta", {}).get("rows_fetched")},
        "collect_cycles": collect_logs, "sealed_snapshots": seal_logs,
        "ledger_verification": ledger_ver.to_dict(include_entries=False),
        "parquet_contracts": {"live_forecasts_v2": c_fc, "live_obs_v2": c_obs, "shadow_forecasts_v2": c_sh},
        "verification_strata_rows": ver_summary["total_scored_strata_rows"],
        "readonly_guard_intact": bool(ro_after is not None) if paths.devbox_readonly_available else "ci_standalone",
    }
    atomic_write_json(pipeline_summary, paths.artifacts_dir / "m5_pipeline_run_summary.json")
    _print_json(pipeline_summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="path_clite_v2.cli", description="TP-Weather 0.7 Path C-Lite v2 Blind-Test CLI")
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--bundle-dir", default=None)
    p.add_argument("--seed-dir", default=None)

    sub = p.add_subparsers(dest="command", required=True)

    p_seed = sub.add_parser("export-seed", help="Export compact standalone seed bundle (<5 MB, zero holdout obs)")
    p_seed.add_argument("--out-dir", default=None)
    p_seed.add_argument("--core-days", type=int, default=365)
    p_seed.add_argument("--ext-days", type=int, default=180)
    p_seed.set_defaults(func=_cmd_export_seed)

    p_slot = sub.add_parser("resolve-schedule", help="Bind a GitHub schedule to its original UTC slot")
    p_slot.add_argument("--cron", required=True)
    p_slot.add_argument("--created-at", required=True)
    p_slot.set_defaults(func=_cmd_resolve_schedule)

    p_cf = sub.add_parser("collect-forecasts", help="Collect live forecasts for a cycle/wave")
    p_cf.add_argument("--cycle-utc", default="auto")
    p_cf.add_argument("--cutoff-channel", default="full", choices=["fast", "full"])
    p_cf.add_argument("--models", default="all")
    p_cf.add_argument("--leads", default="6,12,24,48,72,120,168")
    p_cf.add_argument("--extrema-leads", default="24,48,72")
    p_cf.add_argument("--include-open-meteo", action="store_true")
    p_cf.add_argument("--import-m4-cache", action="store_true")
    p_cf.add_argument("--include-ifs-0p1-ens", action="store_true")
    p_cf.add_argument("--poll-until-utc", default=None, help="ISO UTC deadline or 'fast'/'full' cutoff")
    p_cf.add_argument("--max-poll-minutes", type=float, default=None, help="Hard cap on polling wall minutes")
    p_cf.add_argument("--poll-interval-s", type=float, default=90.0)
    p_cf.add_argument("--max-workers", type=int, default=4)
    p_cf.add_argument("--no-resume", action="store_true")
    p_cf.set_defaults(func=_cmd_collect_forecasts)

    p_co = sub.add_parser("collect-obs", help="Upgrade/collect live observations incl. SYNOP 333 Tmax/Tmin")
    p_co.add_argument("--begin-utc", default=None)
    p_co.add_argument("--end-utc", default=None)
    p_co.add_argument("--offline-only", action="store_true")
    p_co.add_argument("--ogimet-spacing-sec", type=float, default=4.6)
    p_co.set_defaults(func=_cmd_collect_obs)

    p_ar = sub.add_parser("audit-registry", help="Verify every enabled model against the frozen artifact lock")
    p_ar.set_defaults(func=_cmd_audit_registry)

    p_sc = sub.add_parser("seal-cutoff", help="Apply cutoff gate, run shadow engine, seal immutable snapshot + ledger")
    p_sc.add_argument("--cycle-utc", default="auto")
    p_sc.add_argument("--cutoff-channel", required=True, choices=["fast", "full"])
    p_sc.add_argument("--cutoff-mode", default="prospective_strict", choices=["prospective_strict", "retroactive_catchup_audit"])
    p_sc.add_argument("--issued-utc", default=None)
    p_sc.add_argument("--leads", default="6,12,24,48,72,120,168")
    p_sc.add_argument("--extrema-leads", default="24,48,72")
    p_sc.add_argument("--tp08-extrema-leads", help="Comma-separated TP-0.8 UTC day-end leads in hours")
    p_sc.add_argument("--input-commit", help="Ledger branch commit used for inference")
    p_sc.add_argument("--input-live-forecasts-sha256", help="Required SHA-256 of the live forecast input if supplied")
    p_sc.add_argument("--require-live-input-for-prospective", action="store_true")
    p_sc.add_argument("--v2-start-seq", type=int, default=None)
    p_sc.add_argument("--trusted-checkpoint", default=None)
    p_sc.add_argument("--require-git-ancestry", action="store_true")
    p_sc.add_argument("--allow-tp08-app-18h", action="store_true")
    p_sc.add_argument("--no-tp08", action="store_true")
    p_sc.add_argument("--no-ext-t2m", action="store_true")
    p_sc.add_argument("--no-consolidated", action="store_true")
    p_sc.set_defaults(func=_cmd_seal_cutoff)

    p_vl = sub.add_parser("verify-ledger", help="Cryptographically verify ledger_chain.jsonl + all snapshots")
    p_vl.add_argument("--ledger-path", default=None)
    p_vl.add_argument("--expected-head-sha256", default=None)
    p_vl.add_argument("--v2-start-seq", type=int)
    p_vl.add_argument("--trusted-checkpoint")
    p_vl.add_argument("--require-git-ancestry", action="store_true")
    p_vl.add_argument("--trusted-anchor-seq", type=int)
    p_vl.add_argument("--trusted-anchor-sha256")
    p_vl.add_argument("--expected-min-entries", type=int)
    p_vl.add_argument("--verify-registry", action="store_true", help="Bind v2 entries and checkpoint to verified bundle registry")
    p_vl.add_argument("--strict-v1-23-keys", action="store_true")
    p_vl.add_argument("--skip-parquet", action="store_true")
    p_vl.add_argument("--require-nonempty", action="store_true", help="Reject a missing or empty ledger")
    p_vl.add_argument("--show-entries", action="store_true")
    p_vl.set_defaults(func=_cmd_verify_ledger)

    p_vr = sub.add_parser("verify-live", help="Run rolling observation verification on verified ledger snapshots")
    p_vr.add_argument("--obs-cutoff-utc", default=None)
    p_vr.add_argument("--bootstrap-draws", type=int, default=2000)
    p_vr.add_argument("--verify-registry", action="store_true")
    p_vr.add_argument("--trusted-checkpoint", default=None)
    p_vr.add_argument("--require-git-ancestry", action="store_true")
    p_vr.add_argument("--v2-start-seq", type=int, default=None)
    p_vr.set_defaults(func=_cmd_verify_live)

    p_ml = sub.add_parser("merge-live-parquet", help="Merge non-seal live forecast/obs Parquet updates on conflict recovery")
    p_ml.add_argument("--forecasts-parquet", default=None)
    p_ml.add_argument("--obs-parquet", default=None)
    p_ml.set_defaults(func=_cmd_merge_live_parquet)

    p_dp = sub.add_parser("build-deploy-repo", help="Assemble standalone GitHub repo, smoke-test, and optionally push")
    p_dp.add_argument("--staging-dir", default=None)
    p_dp.add_argument("--mode", choices=["offline-test", "upgrade-production"], default="offline-test")
    p_dp.add_argument("--allow-create-repo", action="store_true")
    p_dp.add_argument("--keep-staging", action="store_true")
    p_dp.add_argument("--push-github", action="store_true")
    p_dp.add_argument("--owner", default="18089919562")
    p_dp.add_argument("--repo-name", default="tp-weather-07-blind-test")
    p_dp.add_argument("--private", action="store_true")
    p_dp.add_argument("--no-dispatch", action="store_true")
    p_dp.add_argument("--wait-seconds", type=int, default=240)
    p_dp.set_defaults(func=_cmd_build_deploy_repo)

    p_m5 = sub.add_parser("run-m5-pipeline", help="Run full M5 real-world pipeline (seed + obs + live/retro + verify)")
    p_m5.add_argument("--extrema-leads", default="24,48,72")
    p_m5.add_argument("--offline-obs", action="store_true")
    p_m5.set_defaults(func=_cmd_run_m5_pipeline)

    # Pure-stdlib v2.2.1 coordinator & atomic CAS lease subcommands
    _coordinator.register_subcommands(sub)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in _STDLIB_COMMANDS:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(k, "1")
    else:
        _ensure_heavy_imports()
        enforce_pure_cpu(max_threads=2)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
