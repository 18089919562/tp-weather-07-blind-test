"""CLI orchestrator for M3 Feature F7 — Lightweight Official Class-1 & Class-5 Data Backfill.

Produces exact 8 canonical files (`0o644`, `< 50 MB` total) in `/home/antigravity/tp_weather_07_eval/artifacts/ext_data_cache/`:
  1. `ifs_12z_wind.parquet`
  2. `aifs_12z_wind.parquet`
  3. `aifs_6h_d23_t2m.parquet`
  4. `ifs_mx2t3_mn2t3.parquet`
  5. `gfs_tmax_tmin.parquet`
  6. `ogimet_synop_333_backfill.parquet`
  7. `backfill_manifest.json`
  8. `SHA256SUMS`

Concurrency contract:
- Runs strictly serial Ogimet (`1` connection, `>= 4.2s` spacing) in a dedicated thread overlapped with
  AWS S3/GCS streams capped at `max_workers=3`, all sharing the global `<= 4` HTTP connection semaphore.
- Stages resumable checkpoints strictly in isolated temp dir and cleans them up upon successful verification
  so `artifacts/ext_data_cache/` contains ONLY the 8 canonical files.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from tp07.common.checksums import sha256_file
from tp07_eval.common.config import (
    EXT_DATA_CACHE_DIR,
    atomic_write_json,
    enforce_pure_cpu,
    write_dir_sha256sums,
)
from tp07_eval.common.readonly_guard import assert_readonly_intact, snapshot_readonly_hashes
from tp07_eval.ext_vars.backfill_common import (
    CACHE_HARD_CAP_BYTES,
    MAX_GLOBAL_HTTP_CONCURRENCY,
    compute_dir_total_bytes,
    current_peak_rss_mib,
    default_checkpoint_root,
    load_model_init_spines,
    load_operational_station_spine,
    utc_now_ns,
)
from tp07_eval.ext_vars.backfill_ecmwf import (
    run_aifs_6h_d23_t2m_backfill,
    run_ecmwf_12z_wind_backfill,
    run_ifs_mx2t3_mn2t3_backfill,
)
from tp07_eval.ext_vars.backfill_gfs import run_gfs_tmax_tmin_backfill
from tp07_eval.ext_vars.backfill_ogimet import OGIMET_MIN_SPACING_SEC, run_ogimet_synop_333_backfill

ALL_STREAM_NAMES: tuple[str, ...] = (
    "ifs_12z_wind",
    "aifs_12z_wind",
    "aifs_6h_d23_t2m",
    "ifs_mx2t3_mn2t3",
    "gfs_tmax_tmin",
    "ogimet_synop_333_backfill",
)


def finalize_cache_manifest_fixed_point(
    cache_dir: Path,
    manifest_payload: dict[str, Any],
    parquet_files: Sequence[Path],
    *,
    max_iters: int = 5,
) -> dict[str, Any]:
    """Write `backfill_manifest.json` + `SHA256SUMS` and converge `total_cache_bytes` to an exact 0-byte fixed point."""
    manifest_path = cache_dir / "backfill_manifest.json"
    sums_path = cache_dir / "SHA256SUMS"
    hashed_files = sorted([*parquet_files, manifest_path], key=lambda p: p.name)

    atomic_write_json(manifest_payload, manifest_path)
    write_dir_sha256sums(cache_dir, hashed_files, out_path=sums_path)

    converged = False
    final_total_bytes = -1
    for _ in range(max_iters):
        measured = compute_dir_total_bytes(cache_dir)
        manifest_payload["disk_budget"]["total_cache_bytes"] = int(measured)
        manifest_payload["disk_budget"]["total_cache_mib"] = round(measured / (1024.0 * 1024.0), 3)
        manifest_payload["disk_budget"]["within_budget"] = bool(measured < CACHE_HARD_CAP_BYTES)
        atomic_write_json(manifest_payload, manifest_path)
        write_dir_sha256sums(cache_dir, hashed_files, out_path=sums_path)
        final_total_bytes = compute_dir_total_bytes(cache_dir)
        if final_total_bytes == measured:
            converged = True
            break

    if not converged:
        raise RuntimeError(
            f"backfill_manifest.json total_cache_bytes did not converge after {max_iters} iterations "
            f"(recorded={manifest_payload['disk_budget']['total_cache_bytes']}, actual={final_total_bytes})"
        )
    actual_top_bytes = sum(p.stat().st_size for p in cache_dir.iterdir() if p.is_file())
    if final_total_bytes != actual_top_bytes or manifest_payload["disk_budget"]["total_cache_bytes"] != actual_top_bytes:
        raise AssertionError(
            f"Exact 0-byte fixed-point check failed: manifest={manifest_payload['disk_budget']['total_cache_bytes']}, "
            f"dir_total={final_total_bytes}, top_level={actual_top_bytes}"
        )
    if final_total_bytes >= CACHE_HARD_CAP_BYTES:
        raise RuntimeError(
            f"F7 cache disk cap violated: {final_total_bytes} B >= {CACHE_HARD_CAP_BYTES} B (50 MiB)"
        )
    return manifest_payload


def refresh_existing_cache_manifest(*, cache_dir: Path = EXT_DATA_CACHE_DIR) -> dict[str, Any]:
    """Refresh `backfill_manifest.json` & `SHA256SUMS` to exact 0-byte fixed point without modifying any Parquet."""
    enforce_pure_cpu(max_threads=2)
    manifest_path = cache_dir / "backfill_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing existing manifest: {manifest_path}")
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    parquet_files: list[Path] = []
    for sname in ALL_STREAM_NAMES:
        pq_path = cache_dir / f"{sname}.parquet"
        if not pq_path.is_file():
            raise FileNotFoundError(f"Missing expected cache parquet: {pq_path}")
        entry = manifest_payload["streams"][sname]
        actual_sha = sha256_file(pq_path)
        actual_bytes = int(pq_path.stat().st_size)
        if actual_sha != str(entry["sha256"]).lower() or actual_bytes != int(entry["bytes"]):
            raise AssertionError(
                f"Existing parquet mismatch for {pq_path.name}: sha={actual_sha} vs {entry['sha256']}, "
                f"bytes={actual_bytes} vs {entry['bytes']}"
            )
        parquet_files.append(pq_path)

    ro_before = snapshot_readonly_hashes(include_v10_full_hash=False)
    ro_ver = assert_readonly_intact(before_snapshot=ro_before, include_v10_full_hash=False)
    manifest_payload["readonly_guard"] = {
        "groups_verified": int(ro_ver["groups_verified"]),
        "before_digest": str(ro_ver["before_digest"]),
        "after_digest": str(ro_ver["after_digest"]),
        "intact": True,
    }
    return finalize_cache_manifest_fixed_point(cache_dir, manifest_payload, parquet_files)


def run_all_backfills(
    *,
    cache_dir: Path = EXT_DATA_CACHE_DIR,
    streams: Sequence[str] = ALL_STREAM_NAMES,
    s3_max_workers: int = 3,
    resume: bool = True,
    clean_checkpoints: bool = True,
    max_wall_sec: float | None = None,
    progress_log_path: Path | None = None,
) -> dict[str, Any]:
    """Run selected F7 backfill streams, enforce `< 50 MB` budget, write `backfill_manifest.json` + `SHA256SUMS`."""
    enforce_pure_cpu(max_threads=2)
    t_all = time.perf_counter()
    deadline_mono = (time.monotonic() + float(max_wall_sec)) if max_wall_sec is not None else None

    def _log(msg: str) -> None:
        ts = utc_now_ns().strftime("%Y-%m-%dT%H:%M:%SZ")
        line = f"[{ts}] [F7-backfill] {msg}"
        print(line, flush=True)
        if progress_log_path is not None:
            progress_log_path.parent.mkdir(parents=True, exist_ok=True)
            with progress_log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"- `{ts}` — [F7] {msg}\n")

    selected = set(streams)
    unknown = selected - set(ALL_STREAM_NAMES)
    if unknown:
        raise ValueError(f"Unknown backfill streams: {sorted(unknown)}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = default_checkpoint_root()

    _log("Capturing pre-backfill 11-group read-only SHA-256 snapshot...")
    ro_before = snapshot_readonly_hashes(include_v10_full_hash=False)

    stations_df = load_operational_station_spine()
    spines = load_model_init_spines()
    _log(f"Loaded operational station spine ({len(stations_df)} stations) and init spines.")

    stream_results: dict[str, dict[str, Any]] = {}
    ogimet_exc: list[BaseException] = []

    # Launch strictly-serial Ogimet thread overlapped with <= 3 S3/GCS workers (total <= 4 HTTP sockets)
    ogimet_thread: threading.Thread | None = None
    if "ogimet_synop_333_backfill" in selected:
        def _ogimet_runner() -> None:
            try:
                _log("Starting ogimet_synop_333_backfill (strictly serial >= 4.2s spacing)...")
                res = run_ogimet_synop_333_backfill(
                    out_path=cache_dir / "ogimet_synop_333_backfill.parquet",
                    min_spacing_sec=OGIMET_MIN_SPACING_SEC,
                    checkpoint_dir=ckpt_root,
                    resume=resume,
                    deadline_mono=deadline_mono,
                )
                stream_results["ogimet_synop_333_backfill"] = res
                _log(
                    f"Finished ogimet_synop_333_backfill: rows={res['rows']}, "
                    f"stns={res['unique_stations']}, chunks={res['chunks_succeeded']}/{res['chunks_total']}, "
                    f"completed={res['completed']}, degraded={res['degraded']}, bytes={res['bytes']}, wall={res['wall_sec']}s"
                )
            except BaseException as exc:
                ogimet_exc.append(exc)

        ogimet_thread = threading.Thread(target=_ogimet_runner, name="ogimet_serial", daemon=False)
        ogimet_thread.start()

    # Run S3/GCS streams sequentially in fast-to-large order (workers <= 3 while Ogimet runs)
    s3_workers = max(1, min(int(s3_max_workers), 3 if ogimet_thread is not None else 4))

    if "ifs_12z_wind" in selected and (deadline_mono is None or time.monotonic() < deadline_mono):
        _log(f"Starting ifs_12z_wind (workers={s3_workers})...")
        res = run_ecmwf_12z_wind_backfill(
            model_name="ecmwf_ifs_hres",
            model_family="ifs",
            out_path=cache_dir / "ifs_12z_wind.parquet",
            stations_df=stations_df,
            max_workers=s3_workers,
            checkpoint_dir=ckpt_root,
            resume=resume,
            deadline_mono=deadline_mono,
        )
        stream_results["ifs_12z_wind"] = res
        _log(
            f"Finished ifs_12z_wind: rows={res['rows']}, inits={res['unique_inits']}, "
            f"ok={res['tasks_succeeded']}/{res['tasks_attempted']}, completed={res['completed']}, "
            f"gcs={res['gcs_failover_count']}, bytes={res['bytes']}, wall={res['wall_sec']}s"
        )
        gc.collect()

    if "aifs_12z_wind" in selected and (deadline_mono is None or time.monotonic() < deadline_mono):
        _log(f"Starting aifs_12z_wind (workers={s3_workers})...")
        res = run_ecmwf_12z_wind_backfill(
            model_name="ecmwf_aifs_single",
            model_family="aifs-single",
            out_path=cache_dir / "aifs_12z_wind.parquet",
            stations_df=stations_df,
            max_workers=s3_workers,
            checkpoint_dir=ckpt_root,
            resume=resume,
            deadline_mono=deadline_mono,
        )
        stream_results["aifs_12z_wind"] = res
        _log(
            f"Finished aifs_12z_wind: rows={res['rows']}, inits={res['unique_inits']}, "
            f"ok={res['tasks_succeeded']}/{res['tasks_attempted']}, completed={res['completed']}, "
            f"gcs={res['gcs_failover_count']}, bytes={res['bytes']}, wall={res['wall_sec']}s"
        )
        gc.collect()

    if "aifs_6h_d23_t2m" in selected and (deadline_mono is None or time.monotonic() < deadline_mono):
        _log(f"Starting aifs_6h_d23_t2m (workers={s3_workers})...")
        res = run_aifs_6h_d23_t2m_backfill(
            out_path=cache_dir / "aifs_6h_d23_t2m.parquet",
            stations_df=stations_df,
            max_workers=s3_workers,
            checkpoint_dir=ckpt_root,
            resume=resume,
            deadline_mono=deadline_mono,
        )
        stream_results["aifs_6h_d23_t2m"] = res
        _log(
            f"Finished aifs_6h_d23_t2m: rows={res['rows']}, inits={res['unique_inits']}, "
            f"ok={res['tasks_succeeded']}/{res['tasks_attempted']}, completed={res['completed']}, "
            f"gcs={res['gcs_failover_count']}, bytes={res['bytes']}, wall={res['wall_sec']}s"
        )
        gc.collect()

    if "ifs_mx2t3_mn2t3" in selected and (deadline_mono is None or time.monotonic() < deadline_mono):
        _log(f"Starting ifs_mx2t3_mn2t3 (workers={s3_workers})...")
        res = run_ifs_mx2t3_mn2t3_backfill(
            out_path=cache_dir / "ifs_mx2t3_mn2t3.parquet",
            stations_df=stations_df,
            max_workers=s3_workers,
            checkpoint_dir=ckpt_root,
            resume=resume,
            deadline_mono=deadline_mono,
        )
        stream_results["ifs_mx2t3_mn2t3"] = res
        _log(
            f"Finished ifs_mx2t3_mn2t3: rows={res['rows']}, inits={res['unique_inits']}, "
            f"native_runs={res['native_mx2t3_runs']}, ok={res['tasks_succeeded']}/{res['tasks_attempted']}, "
            f"completed={res['completed']}, gcs={res['gcs_failover_count']}, bytes={res['bytes']}, wall={res['wall_sec']}s"
        )
        gc.collect()

    if "gfs_tmax_tmin" in selected and (deadline_mono is None or time.monotonic() < deadline_mono):
        gfs_workers = 3 if (ogimet_thread is not None and ogimet_thread.is_alive()) else 4
        _log(f"Starting gfs_tmax_tmin (workers={gfs_workers})...")
        res = run_gfs_tmax_tmin_backfill(
            out_path=cache_dir / "gfs_tmax_tmin.parquet",
            stations_df=stations_df,
            max_workers=gfs_workers,
            checkpoint_dir=ckpt_root,
            resume=resume,
            deadline_mono=deadline_mono,
        )
        stream_results["gfs_tmax_tmin"] = res
        _log(
            f"Finished gfs_tmax_tmin: rows={res['rows']}, inits={res['unique_inits']}, "
            f"ok={res['tasks_succeeded']}/{res['tasks_attempted']}, completed={res['completed']}, "
            f"bytes={res['bytes']}, wall={res['wall_sec']}s"
        )
        gc.collect()

    if ogimet_thread is not None:
        ogimet_thread.join()
        if ogimet_exc:
            raise ogimet_exc[0]

    # Attach exact per-file SHA-256 digests
    ordered_streams: dict[str, dict[str, Any]] = {}
    parquet_files: list[Path] = []
    for sname in ALL_STREAM_NAMES:
        pq_path = cache_dir / f"{sname}.parquet"
        if sname in stream_results:
            entry = dict(stream_results[sname])
            entry["sha256"] = sha256_file(pq_path)
            entry["bytes"] = int(pq_path.stat().st_size)
            ordered_streams[sname] = entry
        elif pq_path.is_file():
            ordered_streams[sname] = {
                "file": pq_path.name,
                "sha256": sha256_file(pq_path),
                "bytes": int(pq_path.stat().st_size),
                "reused_existing": True,
            }
        if pq_path.is_file():
            parquet_files.append(pq_path)

    # Verify read-only red-line immutability post-backfill
    ro_ver = assert_readonly_intact(before_snapshot=ro_before, include_v10_full_hash=False)

    manifest_path = cache_dir / "backfill_manifest.json"
    sums_path = cache_dir / "SHA256SUMS"

    # Compute tentative total bytes (including manifest + SHA256SUMS after writing)
    total_wall_sec = round(time.perf_counter() - t_all, 2)
    manifest_payload: dict[str, Any] = {
        "schema_version": "m3_ext_data_cache_v1",
        "generated_utc": utc_now_ns(),
        "runtime": {
            "max_threads": 2,
            "max_http_concurrency": MAX_GLOBAL_HTTP_CONCURRENCY,
            "ogimet_serial_min_spacing_sec": OGIMET_MIN_SPACING_SEC,
            "peak_rss_mib": current_peak_rss_mib(),
            "total_wall_sec": total_wall_sec,
        },
        "disk_budget": {
            "hard_cap_bytes": CACHE_HARD_CAP_BYTES,
            "total_cache_bytes": 0,
            "total_cache_mib": 0.0,
            "within_budget": True,
        },
        "readonly_guard": {
            "groups_verified": int(ro_ver["groups_verified"]),
            "before_digest": str(ro_ver["before_digest"]),
            "after_digest": str(ro_ver["after_digest"]),
            "intact": True,
        },
        "station_spine": {
            "operational_station_count": int(len(stations_df)),
            "zero_res_aws_in_operational_cache": True,
            "wmo_52866_reconciliation": (
                "Empirically verified against op_strict_v1.1 and surface_obs_hourly barometer pressure: "
                "WMO_52866 (2262m) ended 2023-12-31 (0 rows in val/test); WMO_52866_LOC2 (2434.2m, CORE_27_YR, "
                "mean Dec pressure 759.1 hPa matching Ogimet WMO 52866 761.7 hPa) is the unique active 2025-2026 "
                "Xining WMO 52866 site; WMO_52866_AIRPORT, WMO_55591_AIRPORT, and WMO_56778_AIRPORT are strictly excluded."
            ),
        },
        "upstream_empirical_boundaries": {
            "ecmwf_ifs_s3_start_utc": "2024-02-29T00:00:00Z",
            "ecmwf_ifs_mx2t3_cycle49r1_start_utc": "2024-11-12T12:00:00Z",
            "ecmwf_aifs_single_s3_start_utc": "2025-02-25T12:00:00Z",
            "ecmwf_aifs_has_native_mx2t": False,
            "noaa_isd_gsod_retirement_utc": "2025-08-24T23:59:59Z",
            "noaa_ghcnd_sflag2_onset_utc": "2025-01-01T00:00:00Z",
            "noaa_ghcnd_sflag2_note": (
                "38 TP stations in NOAA_GHCND switched on 2025-01-01 to SFLAG=2 (03..21Z excluding 00Z dawn min), "
                "cured by Ogimet 333 (D+1) 00Z true continuous 24h extrema."
            ),
        },
        "streams": ordered_streams,
    }

    # Converge total_cache_bytes & total_cache_mib to an exact 0-byte fixed point including manifest + SHA256SUMS
    finalize_cache_manifest_fixed_point(cache_dir, manifest_payload, parquet_files)
    final_total_bytes = int(manifest_payload["disk_budget"]["total_cache_bytes"])

    all_completed = all(
        (s in stream_results and bool(stream_results[s].get("completed", True)))
        for s in selected
    )
    if clean_checkpoints and all_completed and ckpt_root.exists():
        shutil.rmtree(ckpt_root, ignore_errors=True)

    _log(
        f"F7 run finished (all_completed={all_completed}): total_cache_bytes={final_total_bytes} "
        f"({final_total_bytes / (1024*1024):.2f} MiB < 50 MiB), wall={total_wall_sec}s, "
        f"peak_rss={manifest_payload['runtime']['peak_rss_mib']} MiB."
    )
    return manifest_payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="M3 F7 Lightweight Official Class-1 & Class-5 Data Backfill")
    parser.add_argument(
        "--streams",
        nargs="+",
        choices=ALL_STREAM_NAMES,
        default=list(ALL_STREAM_NAMES),
        help="Subset of streams to backfill (default: all 6).",
    )
    parser.add_argument("--s3-workers", type=int, default=3, help="Max concurrent S3/GCS workers (<=3 with Ogimet, <=4 solo).")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing temp checkpoints.")
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Keep isolated /tmp checkpoints after completion.",
    )
    parser.add_argument("--max-wall-sec", type=float, default=None, help="Graceful wall-time budget in seconds.")
    parser.add_argument("--progress-log", type=Path, default=None, help="Optional progress markdown log path.")
    parser.add_argument(
        "--refresh-manifest-only",
        action="store_true",
        help="Re-converge backfill_manifest.json & SHA256SUMS to exact 0-byte fixed point without touching any Parquet.",
    )
    args = parser.parse_args(argv)

    if args.refresh_manifest_only:
        manifest = refresh_existing_cache_manifest(cache_dir=EXT_DATA_CACHE_DIR)
        print(
            f"[F7-backfill] Refreshed manifest fixed-point: total_cache_bytes={manifest['disk_budget']['total_cache_bytes']} "
            f"({manifest['disk_budget']['total_cache_mib']} MiB), 6/6 Parquets bit-for-bit preserved.",
            flush=True,
        )
        return

    run_all_backfills(
        streams=args.streams,
        s3_max_workers=args.s3_workers,
        resume=not args.no_resume,
        clean_checkpoints=not args.keep_checkpoints,
        max_wall_sec=args.max_wall_sec,
        progress_log_path=args.progress_log,
    )


if __name__ == "__main__":
    main()
