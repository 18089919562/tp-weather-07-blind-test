"""ECMWF Open Data (AWS S3 primary + GCS failover) Class-1 backfill streams for M3 F7.

Streams produced inside `artifacts/ext_data_cache/`:
1. `ifs_12z_wind.parquet`    — 204 12Z IFS runs (2024-03-04..2026-12-14) x 10 leads (12..168h) `10u/10v/wind`.
2. `aifs_12z_wind.parquet`   — 132 12Z AIFS runs (2025-02-27..2026-12-14) x 10 leads (12..168h) `10u/10v/wind`.
3. `aifs_6h_d23_t2m.parquet` — 133 00Z + 132 12Z AIFS runs x missing 6h `2t` steps (`has_native_mx2t=False`).
4. `ifs_mx2t3_mn2t3.parquet` — 307 Cycle 49r1+ runs (`>=2024-11-12 12Z`) native 3h `mx2t3/mn2t3` + 6h `2t`,
                               plus 102 pre-49r1 S3 runs (`2024-02-29..2024-11-12 00Z`) 6h `2t` only.

All HTTP requests are date-interleaved to prevent AWS S3 `503 SlowDown`, strictly bounded by the global
`<= 4` connection semaphore, and automatically fail over to official `storage.googleapis.com/ecmwf-open-data`.
"""

from __future__ import annotations

import gc
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from tp07_eval.common.config import atomic_write_parquet, to_utc_ns
from tp07_eval.ext_vars.backfill_common import (
    AIFS_BACKFILL_6H_LEADS,
    ByteRangeSpec,
    ECMWF_GCS_BASE_URL,
    ECMWF_IFS_CYCLE49R1_START_UTC,
    ECMWF_IFS_S3_START_UTC,
    ECMWF_S3_BASE_URL,
    IFS_DAY_STEPS_3H,
    SYNOPTIC_DAY_STEPS_6H,
    WIND_12Z_LEADS,
    bilinear_interp_regular_grid,
    coalesce_byte_ranges,
    decode_regular_grib2_message,
    default_checkpoint_root,
    enforce_pure_cpu,
    http_get_with_semaphore,
    load_model_init_spines,
    load_operational_station_spine,
    make_http_session,
    parse_upstream_timestamp_utc,
    split_grib2_messages,
    utc_now_ns,
    write_checkpoint_json,
    write_checkpoint_parquet,
)

_THREAD_LOCAL = threading.local()


def _get_session():
    sess = getattr(_THREAD_LOCAL, "ecmwf_session", None)
    if sess is None:
        sess = make_http_session(pool_maxsize=2)
        _THREAD_LOCAL.ecmwf_session = sess
    return sess


def build_ecmwf_rel_path(model_family: str, init_ts: pd.Timestamp, lead_h: int, ext: str) -> str:
    """Build ECMWF Open Data relative object key (`ifs` or `aifs-single`, `00z`/`12z`, `oper`)."""
    ts = pd.Timestamp(init_ts).tz_convert("UTC")
    ymd = ts.strftime("%Y%m%d")
    cc = ts.strftime("%H")
    return f"{ymd}/{cc}z/{model_family}/0p25/oper/{ymd}{cc}0000-{int(lead_h)}h-oper-fc.{ext}"


def parse_ecmwf_index_lines(index_text: str) -> list[dict[str, Any]]:
    """Parse ECMWF NDJSON `.index` content into a list of entry dicts."""
    entries: list[dict[str, Any]] = []
    for raw_line in index_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        entries.append(json.loads(line))
    return entries


def match_ecmwf_sfc_params(
    entries: Sequence[dict[str, Any]],
    wanted_params: Sequence[str],
) -> dict[str, ByteRangeSpec]:
    """Match surface (`levtype == 'sfc'`) parameters in ECMWF `.index` entries -> `{param: ByteRangeSpec}`."""
    wanted = set(wanted_params)
    found: dict[str, ByteRangeSpec] = {}
    for e in entries:
        if e.get("levtype") != "sfc":
            continue
        param = str(e.get("param", ""))
        if param not in wanted:
            continue
        if param in found:
            raise ValueError(f"Ambiguous duplicate ECMWF .index entry for sfc param={param!r}")
        offset = int(e["_offset"])
        length = int(e["_length"])
        if offset < 0 or length <= 0:
            raise ValueError(f"Invalid ECMWF .index range for param={param!r}: offset={offset}, length={length}")
        found[param] = ByteRangeSpec(key=param, start_byte=offset, end_byte=offset + length - 1)
    return found


_S3_COOLDOWN_LOCK = threading.Lock()
_S3_COOLDOWN_UNTIL: float = 0.0


def _http_get_ecmwf_with_failover(
    rel_path: str,
    *,
    headers: dict[str, str] | None = None,
    prefer_gcs: bool = False,
) -> tuple[bytes | None, int, str, str, str | None, bool]:
    """Fetch object bytes from ECMWF AWS S3 primary with fast 503 failover to official GCS mirror.

    Returns `(content_or_None, status_code, source_tag, url_used, last_modified_header, used_gcs_failover)`.
    """
    global _S3_COOLDOWN_UNTIL
    sess = _get_session()
    now_m = time.monotonic()
    use_gcs_first = prefer_gcs or (now_m < _S3_COOLDOWN_UNTIL)
    mirrors = (
        [(ECMWF_GCS_BASE_URL, "GCS_ECMWF_OPEN_DATA"), (ECMWF_S3_BASE_URL, "AWS_ECMWF_S3")]
        if use_gcs_first
        else [(ECMWF_S3_BASE_URL, "AWS_ECMWF_S3"), (ECMWF_GCS_BASE_URL, "GCS_ECMWF_OPEN_DATA")]
    )
    last_status = 0
    last_url = f"{ECMWF_S3_BASE_URL}/{rel_path}"
    last_src = "AWS_ECMWF_S3"

    for mirror_idx, (base_url, src_tag) in enumerate(mirrors):
        url = f"{base_url}/{rel_path}"
        # Fast failover from S3 on 503 SlowDown (2 tries max, ~0.3s), patient on GCS (3 tries)
        max_attempts = 2 if src_tag == "AWS_ECMWF_S3" else 3
        for attempt in range(max_attempts):
            try:
                resp = http_get_with_semaphore(sess, url, headers=headers, timeout=(12.0, 35.0))
                status = int(resp.status_code)
                last_status = status
                last_url = url
                last_src = src_tag
                if status in (200, 206):
                    body = resp.content
                    if rel_path.endswith(".grib2") and body[:4] != b"GRIB":
                        raise ValueError(f"Non-GRIB payload from {url} (prefix={body[:32]!r})")
                    return (
                        body,
                        status,
                        src_tag,
                        url,
                        resp.headers.get("Last-Modified"),
                        src_tag == "GCS_ECMWF_OPEN_DATA",
                    )
                if status == 404:
                    break
                if status in (429, 500, 502, 503, 504):
                    if src_tag == "AWS_ECMWF_S3" and status == 503:
                        if attempt == 0:
                            time.sleep(0.25 + random.uniform(0.05, 0.20))
                            continue
                        with _S3_COOLDOWN_LOCK:
                            _S3_COOLDOWN_UNTIL = max(_S3_COOLDOWN_UNTIL, time.monotonic() + 120.0)
                        break  # Fail over immediately to official GCS mirror!
                    backoff = min(4.0, (0.4 * (2 ** attempt)) + random.uniform(0.05, 0.25))
                    time.sleep(backoff)
                    continue
                break
            except Exception:
                backoff = min(3.0, (0.3 * (2 ** attempt)) + random.uniform(0.05, 0.2))
                time.sleep(backoff)
                continue

    return None, last_status, last_src, last_url, None, False


def fetch_ecmwf_step_params_interpolated(
    model_family: str,
    init_ts: pd.Timestamp,
    lead_h: int,
    wanted_params: Sequence[str],
    station_lats: np.ndarray,
    station_lons: np.ndarray,
) -> dict[str, Any]:
    """Fetch `.index` + coalesced GRIB2 byte ranges for one ECMWF `(init, lead)` and interpolate to stations."""
    idx_rel = build_ecmwf_rel_path(model_family, init_ts, lead_h, "index")
    grib_rel = build_ecmwf_rel_path(model_family, init_ts, lead_h, "grib2")

    idx_bytes, idx_status, idx_src, idx_url, idx_lm, idx_gcs = _http_get_ecmwf_with_failover(idx_rel)
    if idx_bytes is None:
        return {
            "status": "404" if idx_status == 404 else "failed",
            "http_status": idx_status,
            "values": {},
            "source": idx_src,
            "source_url": f"{ECMWF_S3_BASE_URL}/{grib_rel}",
            "last_modified_utc": pd.NaT,
            "used_gcs": idx_gcs,
        }

    try:
        entries = parse_ecmwf_index_lines(idx_bytes.decode("utf-8"))
        matched = match_ecmwf_sfc_params(entries, wanted_params)
    except Exception as exc:
        return {
            "status": "failed",
            "http_status": idx_status,
            "error": str(exc),
            "values": {},
            "source": idx_src,
            "source_url": idx_url,
            "last_modified_utc": pd.NaT,
            "used_gcs": idx_gcs,
        }

    if not matched:
        return {
            "status": "missing_params",
            "http_status": idx_status,
            "values": {},
            "source": idx_src,
            "source_url": f"{ECMWF_S3_BASE_URL}/{grib_rel}",
            "last_modified_utc": parse_upstream_timestamp_utc(idx_lm, init_time_utc=init_ts),
            "used_gcs": idx_gcs,
        }

    groups = coalesce_byte_ranges(list(matched.values()))
    interp_values: dict[str, np.ndarray] = {}
    used_gcs = idx_gcs
    grib_src = idx_src
    grib_url = f"{ECMWF_S3_BASE_URL}/{grib_rel}"
    lm_candidates: list[pd.Timestamp] = []
    idx_lm_ts = parse_upstream_timestamp_utc(idx_lm, init_time_utc=init_ts)
    if pd.notna(idx_lm_ts):
        lm_candidates.append(idx_lm_ts)

    for start_b, end_b, specs in groups:
        assert end_b is not None
        expected_len = int(end_b - start_b + 1)
        range_hdr = {"Range": f"bytes={start_b}-{end_b}"}
        raw_buf, st_code, src_tag, url_used, lm_hdr, gcs_flag = _http_get_ecmwf_with_failover(
            grib_rel,
            headers=range_hdr,
            prefer_gcs=idx_gcs,
        )
        if raw_buf is None or len(raw_buf) != expected_len:
            return {
                "status": "404" if st_code == 404 else "failed",
                "http_status": st_code,
                "values": {},
                "source": src_tag,
                "source_url": url_used,
                "last_modified_utc": pd.NaT,
                "used_gcs": used_gcs or gcs_flag,
            }
        used_gcs = used_gcs or gcs_flag
        grib_src = src_tag
        grib_url = url_used
        lm_ts = parse_upstream_timestamp_utc(lm_hdr, init_time_utc=init_ts)
        if pd.notna(lm_ts):
            lm_candidates.append(lm_ts)

        try:
            frames = split_grib2_messages(raw_buf, expected_count=len(specs))
            for sp, frame in zip(specs, frames):
                lats, lons, grid, _meta = decode_regular_grib2_message(frame, expected_len=sp.length)
                interp_values[sp.key] = bilinear_interp_regular_grid(
                    lats, lons, grid, station_lats, station_lons
                )
        except Exception as exc:
            return {
                "status": "failed",
                "http_status": st_code,
                "error": str(exc),
                "values": {},
                "source": grib_src,
                "source_url": grib_url,
                "last_modified_utc": pd.NaT,
                "used_gcs": used_gcs,
            }

    lm_final = max(lm_candidates) if lm_candidates else pd.NaT
    return {
        "status": "ok",
        "http_status": 206,
        "values": interp_values,
        "source": grib_src,
        "source_url": grib_url,
        "last_modified_utc": lm_final,
        "used_gcs": used_gcs,
    }


def _interleave_by_second_dim(
    inits: Sequence[pd.Timestamp],
    leads: Sequence[int],
) -> list[tuple[pd.Timestamp, int]]:
    """Order `(init_ts, lead_h)` round-robin across dates to avoid S3 per-prefix 503 throttling."""
    tasks: list[tuple[pd.Timestamp, int]] = []
    for lead in leads:
        for init_ts in inits:
            tasks.append((init_ts, int(lead)))
    return tasks


def _cast_ecmwf_wind_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "station_id",
        "model_name",
        "forecast_init_time",
        "forecast_valid_time",
        "init_cycle_utc",
        "forecast_lead_hours",
        "fc_u10_ms",
        "fc_v10_ms",
        "fc_wind_ms",
        "elevation_adjusted",
        "provenance_class",
        "source",
        "source_url",
        "last_modified_utc",
        "fetch_utc",
    ]
    if df.empty:
        empty = pd.DataFrame(
            {
                "station_id": pd.Series(dtype="object"),
                "model_name": pd.Series(dtype="object"),
                "forecast_init_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "forecast_valid_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "init_cycle_utc": pd.Series(dtype="int8"),
                "forecast_lead_hours": pd.Series(dtype="int16"),
                "fc_u10_ms": pd.Series(dtype="float64"),
                "fc_v10_ms": pd.Series(dtype="float64"),
                "fc_wind_ms": pd.Series(dtype="float64"),
                "elevation_adjusted": pd.Series(dtype="bool"),
                "provenance_class": pd.Series(dtype="int8"),
                "source": pd.Series(dtype="object"),
                "source_url": pd.Series(dtype="object"),
                "last_modified_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                "fetch_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            }
        )
        return empty[cols]

    out = df[cols].copy()
    out["station_id"] = out["station_id"].astype(str)
    out["model_name"] = out["model_name"].astype(str)
    out["forecast_init_time"] = to_utc_ns(out["forecast_init_time"])
    out["forecast_valid_time"] = to_utc_ns(out["forecast_valid_time"])
    out["init_cycle_utc"] = out["init_cycle_utc"].astype("int8")
    out["forecast_lead_hours"] = out["forecast_lead_hours"].astype("int16")
    for c in ("fc_u10_ms", "fc_v10_ms", "fc_wind_ms"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out["elevation_adjusted"] = out["elevation_adjusted"].astype("bool")
    out["provenance_class"] = out["provenance_class"].astype("int8")
    out["source"] = out["source"].astype(str)
    out["source_url"] = out["source_url"].astype(str)
    out["last_modified_utc"] = to_utc_ns(out["last_modified_utc"])
    out["fetch_utc"] = to_utc_ns(out["fetch_utc"])
    return out


def run_ecmwf_12z_wind_backfill(
    *,
    model_name: str,
    model_family: str,
    out_path: Path,
    stations_df: pd.DataFrame | None = None,
    inits: Sequence[pd.Timestamp] | None = None,
    leads: Sequence[int] = WIND_12Z_LEADS,
    max_workers: int = 3,
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    deadline_mono: float | None = None,
) -> dict[str, Any]:
    """Backfill `ifs_12z_wind.parquet` or `aifs_12z_wind.parquet` with per-init checkpointing."""
    enforce_pure_cpu(max_threads=2)
    t0 = time.perf_counter()

    if stations_df is None:
        stations_df = load_operational_station_spine()
    if inits is None:
        spines = load_model_init_spines()
        raw_inits = spines[(model_name, 12)]
        if model_name == "ecmwf_ifs_hres":
            inits = [t for t in raw_inits if t >= ECMWF_IFS_S3_START_UTC]
        else:
            inits = list(raw_inits)

    stn_ids = stations_df["station_id"].astype(str).to_numpy()
    stn_lats = stations_df["latitude"].to_numpy(dtype=np.float64)
    stn_lons = stations_df["longitude"].to_numpy(dtype=np.float64)

    ckpt_root = (checkpoint_dir or default_checkpoint_root()) / out_path.stem
    ckpt_root.mkdir(parents=True, exist_ok=True)

    pending_inits: list[pd.Timestamp] = []
    cached_inits: list[pd.Timestamp] = []
    for init_ts in inits:
        tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
        p = ckpt_root / f"init_{tag}.parquet"
        m = ckpt_root / f"init_{tag}.meta.json"
        if resume and p.is_file() and m.is_file():
            cached_inits.append(init_ts)
        else:
            pending_inits.append(init_ts)

    tasks_attempted = len(inits) * len(leads)
    tasks_succeeded = 0
    tasks_404 = 0
    tasks_failed = 0
    gcs_failover_count = 0

    # Load stats from already-cached inits
    for init_ts in cached_inits:
        tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
        meta = json.loads((ckpt_root / f"init_{tag}.meta.json").read_text(encoding="utf-8"))
        tasks_succeeded += int(meta.get("tasks_succeeded", 0))
        tasks_404 += int(meta.get("tasks_404", 0))
        tasks_failed += int(meta.get("tasks_failed", 0))
        gcs_failover_count += int(meta.get("gcs_failover_count", 0))

    # Process pending inits in date-interleaved batches of 8 inits so checkpoints flush steadily
    batch_size = 8
    workers = max(1, min(int(max_workers), 4))
    timed_out = False

    for b_start in range(0, len(pending_inits), batch_size):
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            timed_out = True
            break
        batch_inits = pending_inits[b_start : b_start + batch_size]
        tasks = _interleave_by_second_dim(batch_inits, leads)
        init_frames: dict[pd.Timestamp, list[pd.DataFrame]] = {t: [] for t in batch_inits}
        init_stats: dict[pd.Timestamp, dict[str, int]] = {
            t: {"tasks_succeeded": 0, "tasks_404": 0, "tasks_failed": 0, "gcs_failover_count": 0}
            for t in batch_inits
        }

        def _worker(init_ts: pd.Timestamp, lead_h: int):
            res = fetch_ecmwf_step_params_interpolated(
                model_family, init_ts, lead_h, ("10u", "10v"), stn_lats, stn_lons
            )
            return init_ts, lead_h, res

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker, it, lh) for it, lh in tasks]
            for fut in as_completed(futs):
                init_ts, lead_h, res = fut.result()
                st = init_stats[init_ts]
                if res.get("used_gcs"):
                    st["gcs_failover_count"] += 1
                    gcs_failover_count += 1
                vals = res.get("values", {})
                if res["status"] == "ok" and "10u" in vals and "10v" in vals:
                    u10 = np.asarray(vals["10u"], dtype=np.float64)
                    v10 = np.asarray(vals["10v"], dtype=np.float64)
                    w10 = np.hypot(u10, v10)
                    # Physical sanity guard
                    if np.any(~np.isfinite(w10)) or float(np.nanmax(w10)) > 90.0 or float(np.nanmin(w10)) < 0.0:
                        st["tasks_failed"] += 1
                        tasks_failed += 1
                        continue
                    valid_ts = pd.Timestamp(init_ts).tz_convert("UTC") + pd.Timedelta(hours=int(lead_h))
                    now_ts = utc_now_ns()
                    df_step = pd.DataFrame(
                        {
                            "station_id": stn_ids,
                            "model_name": model_name,
                            "forecast_init_time": init_ts,
                            "forecast_valid_time": valid_ts,
                            "init_cycle_utc": np.int8(12),
                            "forecast_lead_hours": np.int16(lead_h),
                            "fc_u10_ms": u10,
                            "fc_v10_ms": v10,
                            "fc_wind_ms": w10,
                            "elevation_adjusted": False,
                            "provenance_class": np.int8(1),
                            "source": str(res["source"]),
                            "source_url": str(res["source_url"]),
                            "last_modified_utc": res["last_modified_utc"],
                            "fetch_utc": now_ts,
                        }
                    )
                    init_frames[init_ts].append(df_step)
                    st["tasks_succeeded"] += 1
                    tasks_succeeded += 1
                elif res["status"] == "404":
                    st["tasks_404"] += 1
                    tasks_404 += 1
                else:
                    st["tasks_failed"] += 1
                    tasks_failed += 1

        # Flush each completed init to checkpoint
        for init_ts in batch_inits:
            tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
            df_i = (
                _cast_ecmwf_wind_df(pd.concat(init_frames[init_ts], ignore_index=True))
                if init_frames[init_ts]
                else _cast_ecmwf_wind_df(pd.DataFrame())
            )
            write_checkpoint_parquet(df_i, ckpt_root / f"init_{tag}.parquet")
            write_checkpoint_json(init_stats[init_ts], ckpt_root / f"init_{tag}.meta.json")

        del init_frames
        gc.collect()
        done_inits = len(cached_inits) + min(b_start + batch_size, len(pending_inits))
        print(
            f"  [{out_path.stem}] inits={done_inits}/{len(inits)} ok={tasks_succeeded}/{tasks_attempted} "
            f"404={tasks_404} fail={tasks_failed} gcs={gcs_failover_count} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # Assemble final Parquet from per-init checkpoints
    parts: list[pd.DataFrame] = []
    for init_ts in inits:
        tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
        p = ckpt_root / f"init_{tag}.parquet"
        if p.is_file():
            part = pd.read_parquet(p)
            if not part.empty:
                parts.append(part)

    final_df = _cast_ecmwf_wind_df(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())
    if not final_df.empty:
        final_df = final_df.drop_duplicates(
            subset=["station_id", "forecast_init_time", "forecast_lead_hours"], keep="last"
        )
        final_df = final_df.sort_values(
            ["forecast_init_time", "forecast_lead_hours", "station_id"], kind="mergesort"
        ).reset_index(drop=True)
        # Validate exact invariants
        assert not final_df.duplicated(
            subset=["station_id", "forecast_init_time", "forecast_lead_hours"]
        ).any()
        assert float(final_df["fc_wind_ms"].min()) >= 0.0
        assert float(final_df["fc_wind_ms"].max()) <= 90.0
        assert (final_df["forecast_valid_time"] == final_df["forecast_init_time"] + pd.to_timedelta(final_df["forecast_lead_hours"], unit="h")).all()

    atomic_write_parquet(final_df, out_path, compression="zstd")
    wall_sec = round(time.perf_counter() - t0, 2)

    success_rate = float(tasks_succeeded / tasks_attempted) if tasks_attempted > 0 else 1.0
    return {
        "file": out_path.name,
        "bytes": int(out_path.stat().st_size),
        "rows": int(len(final_df)),
        "unique_stations": int(final_df["station_id"].nunique()) if not final_df.empty else 0,
        "unique_inits": int(final_df["forecast_init_time"].nunique()) if not final_df.empty else 0,
        "tasks_attempted": int(tasks_attempted),
        "tasks_succeeded": int(tasks_succeeded),
        "tasks_404": int(tasks_404),
        "tasks_failed": int(tasks_failed),
        "gcs_failover_count": int(gcs_failover_count),
        "success_rate": round(success_rate, 6),
        "provenance_class": 1,
        "date_min_utc": str(final_df["forecast_init_time"].min()) if not final_df.empty else None,
        "date_max_utc": str(final_df["forecast_init_time"].max()) if not final_df.empty else None,
        "degraded": bool(success_rate < 0.95),
        "completed": bool(not timed_out),
        "degradation_reason": (
            f"tasks_failed={tasks_failed}, tasks_404={tasks_404}" if success_rate < 0.95 else None
        ),
        "wall_sec": wall_sec,
    }


def _cast_aifs_6h_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "station_id",
        "model_name",
        "forecast_init_time",
        "forecast_valid_time",
        "init_cycle_utc",
        "forecast_lead_hours",
        "fc_t2m_c",
        "has_native_mx2t",
        "elevation_adjusted",
        "provenance_class",
        "source",
        "source_url",
        "last_modified_utc",
        "fetch_utc",
    ]
    if df.empty:
        return pd.DataFrame(
            {
                "station_id": pd.Series(dtype="object"),
                "model_name": pd.Series(dtype="object"),
                "forecast_init_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "forecast_valid_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "init_cycle_utc": pd.Series(dtype="int8"),
                "forecast_lead_hours": pd.Series(dtype="int16"),
                "fc_t2m_c": pd.Series(dtype="float64"),
                "has_native_mx2t": pd.Series(dtype="bool"),
                "elevation_adjusted": pd.Series(dtype="bool"),
                "provenance_class": pd.Series(dtype="int8"),
                "source": pd.Series(dtype="object"),
                "source_url": pd.Series(dtype="object"),
                "last_modified_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                "fetch_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            }
        )[cols]

    out = df[cols].copy()
    out["station_id"] = out["station_id"].astype(str)
    out["model_name"] = out["model_name"].astype(str)
    out["forecast_init_time"] = to_utc_ns(out["forecast_init_time"])
    out["forecast_valid_time"] = to_utc_ns(out["forecast_valid_time"])
    out["init_cycle_utc"] = out["init_cycle_utc"].astype("int8")
    out["forecast_lead_hours"] = out["forecast_lead_hours"].astype("int16")
    out["fc_t2m_c"] = pd.to_numeric(out["fc_t2m_c"], errors="coerce").astype("float64")
    out["has_native_mx2t"] = out["has_native_mx2t"].astype("bool")
    out["elevation_adjusted"] = out["elevation_adjusted"].astype("bool")
    out["provenance_class"] = out["provenance_class"].astype("int8")
    out["source"] = out["source"].astype(str)
    out["source_url"] = out["source_url"].astype(str)
    out["last_modified_utc"] = to_utc_ns(out["last_modified_utc"])
    out["fetch_utc"] = to_utc_ns(out["fetch_utc"])
    return out


def run_aifs_6h_d23_t2m_backfill(
    *,
    out_path: Path,
    stations_df: pd.DataFrame | None = None,
    inits_by_cycle: dict[int, Sequence[pd.Timestamp]] | None = None,
    max_workers: int = 3,
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    deadline_mono: float | None = None,
) -> dict[str, Any]:
    """Backfill `aifs_6h_d23_t2m.parquet` (`00Z: {6,18,30,42,54,66}h`, `12Z: {18,30,42,54,66,78,84}h`)."""
    enforce_pure_cpu(max_threads=2)
    t0 = time.perf_counter()

    if stations_df is None:
        stations_df = load_operational_station_spine()
    if inits_by_cycle is None:
        spines = load_model_init_spines()
        inits_by_cycle = {
            0: list(spines[("ecmwf_aifs_single", 0)]),
            12: list(spines[("ecmwf_aifs_single", 12)]),
        }

    stn_ids = stations_df["station_id"].astype(str).to_numpy()
    stn_lats = stations_df["latitude"].to_numpy(dtype=np.float64)
    stn_lons = stations_df["longitude"].to_numpy(dtype=np.float64)

    ckpt_root = (checkpoint_dir or default_checkpoint_root()) / out_path.stem
    ckpt_root.mkdir(parents=True, exist_ok=True)

    all_runs: list[tuple[pd.Timestamp, int, tuple[int, ...]]] = []
    for cyc in (0, 12):
        leads = AIFS_BACKFILL_6H_LEADS[cyc]
        for init_ts in inits_by_cycle.get(cyc, ()):
            all_runs.append((init_ts, cyc, leads))
    all_runs.sort(key=lambda x: x[0])

    pending_runs: list[tuple[pd.Timestamp, int, tuple[int, ...]]] = []
    cached_runs: list[tuple[pd.Timestamp, int, tuple[int, ...]]] = []
    for item in all_runs:
        tag = pd.Timestamp(item[0]).tz_convert("UTC").strftime("%Y%m%d_%H")
        if resume and (ckpt_root / f"run_{tag}.parquet").is_file() and (ckpt_root / f"run_{tag}.meta.json").is_file():
            cached_runs.append(item)
        else:
            pending_runs.append(item)

    tasks_attempted = sum(len(x[2]) for x in all_runs)
    tasks_succeeded = 0
    tasks_404 = 0
    tasks_failed = 0
    gcs_failover_count = 0

    for init_ts, _cyc, _leads in cached_runs:
        tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
        meta = json.loads((ckpt_root / f"run_{tag}.meta.json").read_text(encoding="utf-8"))
        tasks_succeeded += int(meta.get("tasks_succeeded", 0))
        tasks_404 += int(meta.get("tasks_404", 0))
        tasks_failed += int(meta.get("tasks_failed", 0))
        gcs_failover_count += int(meta.get("gcs_failover_count", 0))

    workers = max(1, min(int(max_workers), 4))
    batch_size = 12
    timed_out = False

    for b_start in range(0, len(pending_runs), batch_size):
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            timed_out = True
            break
        batch = pending_runs[b_start : b_start + batch_size]
        # Interleave across runs by step slot index
        max_steps = max(len(x[2]) for x in batch)
        step_tasks: list[tuple[pd.Timestamp, int, int]] = []
        for s_idx in range(max_steps):
            for init_ts, cyc, leads in batch:
                if s_idx < len(leads):
                    step_tasks.append((init_ts, cyc, int(leads[s_idx])))

        run_frames: dict[pd.Timestamp, list[pd.DataFrame]] = {x[0]: [] for x in batch}
        run_stats: dict[pd.Timestamp, dict[str, int]] = {
            x[0]: {"tasks_succeeded": 0, "tasks_404": 0, "tasks_failed": 0, "gcs_failover_count": 0}
            for x in batch
        }

        def _worker(init_ts: pd.Timestamp, cyc: int, lead_h: int):
            res = fetch_ecmwf_step_params_interpolated(
                "aifs-single", init_ts, lead_h, ("2t",), stn_lats, stn_lons
            )
            return init_ts, cyc, lead_h, res

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker, it, cyc, lh) for it, cyc, lh in step_tasks]
            for fut in as_completed(futs):
                init_ts, cyc, lead_h, res = fut.result()
                st = run_stats[init_ts]
                if res.get("used_gcs"):
                    st["gcs_failover_count"] += 1
                    gcs_failover_count += 1
                vals = res.get("values", {})
                if res["status"] == "ok" and "2t" in vals:
                    t2m_c = np.asarray(vals["2t"], dtype=np.float64) - 273.15
                    if np.any(~np.isfinite(t2m_c)) or float(np.nanmin(t2m_c)) < -75.0 or float(np.nanmax(t2m_c)) > 65.0:
                        st["tasks_failed"] += 1
                        tasks_failed += 1
                        continue
                    valid_ts = pd.Timestamp(init_ts).tz_convert("UTC") + pd.Timedelta(hours=int(lead_h))
                    now_ts = utc_now_ns()
                    df_step = pd.DataFrame(
                        {
                            "station_id": stn_ids,
                            "model_name": "ecmwf_aifs_single",
                            "forecast_init_time": init_ts,
                            "forecast_valid_time": valid_ts,
                            "init_cycle_utc": np.int8(cyc),
                            "forecast_lead_hours": np.int16(lead_h),
                            "fc_t2m_c": t2m_c,
                            "has_native_mx2t": False,
                            "elevation_adjusted": False,
                            "provenance_class": np.int8(1),
                            "source": str(res["source"]),
                            "source_url": str(res["source_url"]),
                            "last_modified_utc": res["last_modified_utc"],
                            "fetch_utc": now_ts,
                        }
                    )
                    run_frames[init_ts].append(df_step)
                    st["tasks_succeeded"] += 1
                    tasks_succeeded += 1
                elif res["status"] == "404":
                    st["tasks_404"] += 1
                    tasks_404 += 1
                else:
                    st["tasks_failed"] += 1
                    tasks_failed += 1

        for init_ts, _cyc, _leads in batch:
            tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
            df_r = (
                _cast_aifs_6h_df(pd.concat(run_frames[init_ts], ignore_index=True))
                if run_frames[init_ts]
                else _cast_aifs_6h_df(pd.DataFrame())
            )
            write_checkpoint_parquet(df_r, ckpt_root / f"run_{tag}.parquet")
            write_checkpoint_json(run_stats[init_ts], ckpt_root / f"run_{tag}.meta.json")

        del run_frames
        gc.collect()
        done_runs = len(cached_runs) + min(b_start + batch_size, len(pending_runs))
        print(
            f"  [{out_path.stem}] runs={done_runs}/{len(all_runs)} ok={tasks_succeeded}/{tasks_attempted} "
            f"404={tasks_404} fail={tasks_failed} gcs={gcs_failover_count} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    parts: list[pd.DataFrame] = []
    for init_ts, _cyc, _leads in all_runs:
        tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
        p = ckpt_root / f"run_{tag}.parquet"
        if p.is_file():
            part = pd.read_parquet(p)
            if not part.empty:
                parts.append(part)

    final_df = _cast_aifs_6h_df(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())
    if not final_df.empty:
        final_df = final_df.drop_duplicates(
            subset=["station_id", "forecast_init_time", "forecast_lead_hours"], keep="last"
        )
        final_df = final_df.sort_values(
            ["forecast_init_time", "forecast_lead_hours", "station_id"], kind="mergesort"
        ).reset_index(drop=True)
        assert not final_df.duplicated(
            subset=["station_id", "forecast_init_time", "forecast_lead_hours"]
        ).any()

    atomic_write_parquet(final_df, out_path, compression="zstd")
    wall_sec = round(time.perf_counter() - t0, 2)
    success_rate = float(tasks_succeeded / tasks_attempted) if tasks_attempted > 0 else 1.0

    return {
        "file": out_path.name,
        "bytes": int(out_path.stat().st_size),
        "rows": int(len(final_df)),
        "unique_stations": int(final_df["station_id"].nunique()) if not final_df.empty else 0,
        "unique_inits": int(final_df["forecast_init_time"].nunique()) if not final_df.empty else 0,
        "tasks_attempted": int(tasks_attempted),
        "tasks_succeeded": int(tasks_succeeded),
        "tasks_404": int(tasks_404),
        "tasks_failed": int(tasks_failed),
        "gcs_failover_count": int(gcs_failover_count),
        "success_rate": round(success_rate, 6),
        "provenance_class": 1,
        "has_native_mx2t": False,
        "date_min_utc": str(final_df["forecast_init_time"].min()) if not final_df.empty else None,
        "date_max_utc": str(final_df["forecast_init_time"].max()) if not final_df.empty else None,
        "degraded": bool(success_rate < 0.95),
        "completed": bool(not timed_out),
        "degradation_reason": (
            f"tasks_failed={tasks_failed}, tasks_404={tasks_404}" if success_rate < 0.95 else None
        ),
        "wall_sec": wall_sec,
    }


def _cast_ifs_daily_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "station_id",
        "model_name",
        "forecast_init_time",
        "init_cycle_utc",
        "forecast_day",
        "target_date_utc",
        "fc_tmax_c",
        "fc_tmin_c",
        "n_3h_blocks",
        "has_native_mx2t3",
        "fc_t2m_06z_c",
        "fc_t2m_12z_c",
        "fc_t2m_18z_c",
        "fc_t2m_24z_c",
        "fc_tmax4_c",
        "fc_tmin4_c",
        "n_6h_steps",
        "elevation_adjusted",
        "provenance_class",
        "source",
        "source_url",
        "last_modified_utc",
        "fetch_utc",
    ]
    if df.empty:
        return pd.DataFrame(
            {
                "station_id": pd.Series(dtype="object"),
                "model_name": pd.Series(dtype="object"),
                "forecast_init_time": pd.Series(dtype="datetime64[ns, UTC]"),
                "init_cycle_utc": pd.Series(dtype="int8"),
                "forecast_day": pd.Series(dtype="int8"),
                "target_date_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                "fc_tmax_c": pd.Series(dtype="float64"),
                "fc_tmin_c": pd.Series(dtype="float64"),
                "n_3h_blocks": pd.Series(dtype="int8"),
                "has_native_mx2t3": pd.Series(dtype="bool"),
                "fc_t2m_06z_c": pd.Series(dtype="float64"),
                "fc_t2m_12z_c": pd.Series(dtype="float64"),
                "fc_t2m_18z_c": pd.Series(dtype="float64"),
                "fc_t2m_24z_c": pd.Series(dtype="float64"),
                "fc_tmax4_c": pd.Series(dtype="float64"),
                "fc_tmin4_c": pd.Series(dtype="float64"),
                "n_6h_steps": pd.Series(dtype="int8"),
                "elevation_adjusted": pd.Series(dtype="bool"),
                "provenance_class": pd.Series(dtype="int8"),
                "source": pd.Series(dtype="object"),
                "source_url": pd.Series(dtype="object"),
                "last_modified_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                "fetch_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            }
        )[cols]

    out = df[cols].copy()
    out["station_id"] = out["station_id"].astype(str)
    out["model_name"] = out["model_name"].astype(str)
    out["forecast_init_time"] = to_utc_ns(out["forecast_init_time"])
    out["init_cycle_utc"] = out["init_cycle_utc"].astype("int8")
    out["forecast_day"] = out["forecast_day"].astype("int8")
    out["target_date_utc"] = to_utc_ns(out["target_date_utc"])
    for c in (
        "fc_tmax_c",
        "fc_tmin_c",
        "fc_t2m_06z_c",
        "fc_t2m_12z_c",
        "fc_t2m_18z_c",
        "fc_t2m_24z_c",
        "fc_tmax4_c",
        "fc_tmin4_c",
    ):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out["n_3h_blocks"] = out["n_3h_blocks"].astype("int8")
    out["has_native_mx2t3"] = out["has_native_mx2t3"].astype("bool")
    out["n_6h_steps"] = out["n_6h_steps"].astype("int8")
    out["elevation_adjusted"] = out["elevation_adjusted"].astype("bool")
    out["provenance_class"] = out["provenance_class"].astype("int8")
    out["source"] = out["source"].astype(str)
    out["source_url"] = out["source_url"].astype(str)
    out["last_modified_utc"] = to_utc_ns(out["last_modified_utc"])
    out["fetch_utc"] = to_utc_ns(out["fetch_utc"])
    return out


def _aggregate_ifs_run_to_daily(
    init_ts: pd.Timestamp,
    cyc: int,
    has_native: bool,
    step_results: dict[int, dict[str, Any]],
    stn_ids: np.ndarray,
) -> pd.DataFrame:
    """Aggregate interpolated 3h `mx2t3/mn2t3` & 6h `2t` arrays for one IFS run into 3 UTC calendar days."""
    n_stns = len(stn_ids)
    init_utc = pd.Timestamp(init_ts).tz_convert("UTC")
    init_day = init_utc.floor("D")
    now_ts = utc_now_ns()

    day_frames: list[pd.DataFrame] = []
    for fday in (1, 2, 3):
        day_offset = (fday - 1) if cyc == 0 else fday
        target_date = init_day + pd.Timedelta(days=day_offset)

        steps_3h = IFS_DAY_STEPS_3H[cyc][fday]
        steps_6h = SYNOPTIC_DAY_STEPS_6H[cyc][fday]

        # Native 3h mx2t3 / mn2t3
        mx_list: list[np.ndarray] = []
        mn_list: list[np.ndarray] = []
        lm_list: list[pd.Timestamp] = []
        sources_seen: list[str] = []
        rep_url: str | None = None

        if has_native:
            for sh in steps_3h:
                r = step_results.get(sh)
                if r is not None and r["status"] == "ok":
                    vals = r["values"]
                    if "mx2t3" in vals and "mn2t3" in vals:
                        mx_list.append(np.asarray(vals["mx2t3"], dtype=np.float64) - 273.15)
                        mn_list.append(np.asarray(vals["mn2t3"], dtype=np.float64) - 273.15)
                        sources_seen.append(str(r["source"]))
                        rep_url = str(r["source_url"])
                        if pd.notna(r.get("last_modified_utc")):
                            lm_list.append(r["last_modified_utc"])

        n_3h = len(mx_list)
        if has_native and n_3h == 8:
            fc_tmax_c = np.max(np.vstack(mx_list), axis=0)
            fc_tmin_c = np.min(np.vstack(mn_list), axis=0)
        else:
            fc_tmax_c = np.full(n_stns, np.nan, dtype=np.float64)
            fc_tmin_c = np.full(n_stns, np.nan, dtype=np.float64)

        # 6h synoptic 2t -> Tmax4 / Tmin4
        t6_arrays: list[np.ndarray] = []
        t6_valid_count = 0
        for sh in steps_6h:
            r = step_results.get(sh)
            if r is not None and r["status"] == "ok" and "2t" in r["values"]:
                arr_c = np.asarray(r["values"]["2t"], dtype=np.float64) - 273.15
                t6_arrays.append(arr_c)
                t6_valid_count += 1
                sources_seen.append(str(r["source"]))
                if rep_url is None:
                    rep_url = str(r["source_url"])
                if pd.notna(r.get("last_modified_utc")):
                    lm_list.append(r["last_modified_utc"])
            else:
                t6_arrays.append(np.full(n_stns, np.nan, dtype=np.float64))

        if t6_valid_count == 4:
            stack4 = np.vstack(t6_arrays)
            fc_tmax4_c = np.max(stack4, axis=0)
            fc_tmin4_c = np.min(stack4, axis=0)
        else:
            fc_tmax4_c = np.full(n_stns, np.nan, dtype=np.float64)
            fc_tmin4_c = np.full(n_stns, np.nan, dtype=np.float64)

        if t6_valid_count == 0 and n_3h == 0:
            continue

        if rep_url is None:
            rep_rel = build_ecmwf_rel_path("ifs", init_utc, steps_6h[-1], "grib2")
            rep_url = f"{ECMWF_S3_BASE_URL}/{rep_rel}"
        src_final = (
            "AWS_ECMWF_S3"
            if any(s == "AWS_ECMWF_S3" for s in sources_seen)
            else (sources_seen[0] if sources_seen else "AWS_ECMWF_S3")
        )
        lm_final = max(lm_list) if lm_list else pd.NaT

        day_frames.append(
            pd.DataFrame(
                {
                    "station_id": stn_ids,
                    "model_name": "ecmwf_ifs_hres",
                    "forecast_init_time": init_utc,
                    "init_cycle_utc": np.int8(cyc),
                    "forecast_day": np.int8(fday),
                    "target_date_utc": target_date,
                    "fc_tmax_c": fc_tmax_c,
                    "fc_tmin_c": fc_tmin_c,
                    "n_3h_blocks": np.int8(n_3h),
                    "has_native_mx2t3": bool(has_native and n_3h == 8),
                    "fc_t2m_06z_c": t6_arrays[0],
                    "fc_t2m_12z_c": t6_arrays[1],
                    "fc_t2m_18z_c": t6_arrays[2],
                    "fc_t2m_24z_c": t6_arrays[3],
                    "fc_tmax4_c": fc_tmax4_c,
                    "fc_tmin4_c": fc_tmin4_c,
                    "n_6h_steps": np.int8(t6_valid_count),
                    "elevation_adjusted": False,
                    "provenance_class": np.int8(1),
                    "source": src_final,
                    "source_url": rep_url,
                    "last_modified_utc": lm_final,
                    "fetch_utc": now_ts,
                }
            )
        )

    return _cast_ifs_daily_df(pd.concat(day_frames, ignore_index=True) if day_frames else pd.DataFrame())


def run_ifs_mx2t3_mn2t3_backfill(
    *,
    out_path: Path,
    stations_df: pd.DataFrame | None = None,
    inits_by_cycle: dict[int, Sequence[pd.Timestamp]] | None = None,
    max_workers: int = 3,
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    deadline_mono: float | None = None,
) -> dict[str, Any]:
    """Backfill `ifs_mx2t3_mn2t3.parquet` respecting exact Cycle 49r1 (`2024-11-12 12Z`) boundary."""
    enforce_pure_cpu(max_threads=2)
    t0 = time.perf_counter()

    if stations_df is None:
        stations_df = load_operational_station_spine()
    if inits_by_cycle is None:
        spines = load_model_init_spines()
        inits_by_cycle = {
            0: [t for t in spines[("ecmwf_ifs_hres", 0)] if t >= ECMWF_IFS_S3_START_UTC],
            12: [t for t in spines[("ecmwf_ifs_hres", 12)] if t >= ECMWF_IFS_S3_START_UTC],
        }

    stn_ids = stations_df["station_id"].astype(str).to_numpy()
    stn_lats = stations_df["latitude"].to_numpy(dtype=np.float64)
    stn_lons = stations_df["longitude"].to_numpy(dtype=np.float64)

    ckpt_root = (checkpoint_dir or default_checkpoint_root()) / out_path.stem
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # Build run list prioritizing test -> val -> train (newest native runs first!)
    all_runs: list[tuple[pd.Timestamp, int, bool]] = []
    for cyc in (0, 12):
        for init_ts in inits_by_cycle.get(cyc, ()):
            has_native = pd.Timestamp(init_ts).tz_convert("UTC") >= ECMWF_IFS_CYCLE49R1_START_UTC
            all_runs.append((init_ts, cyc, has_native))

    def _run_priority(item: tuple[pd.Timestamp, int, bool]) -> tuple[int, pd.Timestamp]:
        ts, _cyc, has_nat = item
        if ts >= pd.Timestamp("2025-07-01T00:00:00Z"):
            return (0, ts)
        if has_nat:
            return (1, ts)
        return (2, ts)

    all_runs.sort(key=_run_priority)

    pending_runs: list[tuple[pd.Timestamp, int, bool]] = []
    cached_runs: list[tuple[pd.Timestamp, int, bool]] = []
    for item in all_runs:
        tag = pd.Timestamp(item[0]).tz_convert("UTC").strftime("%Y%m%d_%H")
        if resume and (ckpt_root / f"run_{tag}.parquet").is_file() and (ckpt_root / f"run_{tag}.meta.json").is_file():
            cached_runs.append(item)
        else:
            pending_runs.append(item)

    def _steps_for_run(cyc: int, has_native: bool) -> list[tuple[int, tuple[str, ...]]]:
        steps_6h_set = {s for d in (1, 2, 3) for s in SYNOPTIC_DAY_STEPS_6H[cyc][d]}
        if has_native:
            steps_3h_all = [s for d in (1, 2, 3) for s in IFS_DAY_STEPS_3H[cyc][d]]
            return [
                (sh, ("mx2t3", "mn2t3", "2t") if sh in steps_6h_set else ("mx2t3", "mn2t3"))
                for sh in steps_3h_all
            ]
        return [(sh, ("2t",)) for sh in sorted(steps_6h_set)]

    tasks_attempted = sum(len(_steps_for_run(cyc, nat)) for _it, cyc, nat in all_runs)
    tasks_succeeded = 0
    tasks_404 = 0
    tasks_failed = 0
    gcs_failover_count = 0

    for init_ts, _cyc, _nat in cached_runs:
        tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
        meta = json.loads((ckpt_root / f"run_{tag}.meta.json").read_text(encoding="utf-8"))
        tasks_succeeded += int(meta.get("tasks_succeeded", 0))
        tasks_404 += int(meta.get("tasks_404", 0))
        tasks_failed += int(meta.get("tasks_failed", 0))
        gcs_failover_count += int(meta.get("gcs_failover_count", 0))

    workers = max(1, min(int(max_workers), 4))
    batch_size = 8  # 8 runs interleaved -> fast 30s checkpoints while avoiding date hot-prefix!
    timed_out = False

    for b_start in range(0, len(pending_runs), batch_size):
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            timed_out = True
            break
        batch = pending_runs[b_start : b_start + batch_size]
        run_step_plans = {it: _steps_for_run(cyc, nat) for it, cyc, nat in batch}
        max_len = max(len(v) for v in run_step_plans.values())
        interleaved_tasks: list[tuple[pd.Timestamp, int, tuple[str, ...]]] = []
        for idx in range(max_len):
            for it, _cyc, _nat in batch:
                plan = run_step_plans[it]
                if idx < len(plan):
                    sh, params = plan[idx]
                    interleaved_tasks.append((it, sh, params))

        step_results_by_run: dict[pd.Timestamp, dict[int, dict[str, Any]]] = {it: {} for it, _, _ in batch}
        run_stats: dict[pd.Timestamp, dict[str, int]] = {
            it: {"tasks_succeeded": 0, "tasks_404": 0, "tasks_failed": 0, "gcs_failover_count": 0}
            for it, _, _ in batch
        }

        def _worker(init_ts: pd.Timestamp, sh: int, params: tuple[str, ...]):
            res = fetch_ecmwf_step_params_interpolated("ifs", init_ts, sh, params, stn_lats, stn_lons)
            return init_ts, sh, params, res

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker, it, sh, params) for it, sh, params in interleaved_tasks]
            for fut in as_completed(futs):
                init_ts, sh, params, res = fut.result()
                st = run_stats[init_ts]
                if res.get("used_gcs"):
                    st["gcs_failover_count"] += 1
                    gcs_failover_count += 1
                step_results_by_run[init_ts][sh] = res
                if res["status"] == "ok" and all(p in res["values"] for p in params):
                    st["tasks_succeeded"] += 1
                    tasks_succeeded += 1
                elif res["status"] == "404":
                    st["tasks_404"] += 1
                    tasks_404 += 1
                else:
                    st["tasks_failed"] += 1
                    tasks_failed += 1

        for init_ts, cyc, has_native in batch:
            tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
            df_daily = _aggregate_ifs_run_to_daily(
                init_ts, cyc, has_native, step_results_by_run[init_ts], stn_ids
            )
            write_checkpoint_parquet(df_daily, ckpt_root / f"run_{tag}.parquet")
            write_checkpoint_json(run_stats[init_ts], ckpt_root / f"run_{tag}.meta.json")

        del step_results_by_run
        gc.collect()
        done_runs = len(cached_runs) + min(b_start + batch_size, len(pending_runs))
        print(
            f"  [{out_path.stem}] runs={done_runs}/{len(all_runs)} ok={tasks_succeeded}/{tasks_attempted} "
            f"404={tasks_404} fail={tasks_failed} gcs={gcs_failover_count} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    parts: list[pd.DataFrame] = []
    for init_ts, _cyc, _nat in sorted(all_runs, key=lambda x: x[0]):
        tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
        p = ckpt_root / f"run_{tag}.parquet"
        if p.is_file():
            part = pd.read_parquet(p)
            if not part.empty:
                parts.append(part)

    final_df = _cast_ifs_daily_df(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())
    if not final_df.empty:
        final_df = final_df.drop_duplicates(
            subset=["station_id", "forecast_init_time", "forecast_day"], keep="last"
        )
        final_df = final_df.sort_values(
            ["forecast_init_time", "forecast_day", "station_id"], kind="mergesort"
        ).reset_index(drop=True)
        assert not final_df.duplicated(
            subset=["station_id", "forecast_init_time", "forecast_day"]
        ).any()
        # Verify physical invariants on native complete rows
        nat_ok = final_df["has_native_mx2t3"] & (final_df["n_3h_blocks"] == 8)
        if bool(nat_ok.any()):
            sub = final_df.loc[nat_ok]
            assert (sub["fc_tmax_c"] >= sub["fc_tmin_c"] - 1e-9).all()
            both4 = sub["n_6h_steps"] == 4
            if bool(both4.any()):
                sub4 = sub.loc[both4]
                assert (sub4["fc_tmax_c"] >= sub4["fc_tmax4_c"] - 1.5).all()
                assert (sub4["fc_tmin_c"] <= sub4["fc_tmin4_c"] + 1.5).all()

    atomic_write_parquet(final_df, out_path, compression="zstd")
    wall_sec = round(time.perf_counter() - t0, 2)
    success_rate = float(tasks_succeeded / tasks_attempted) if tasks_attempted > 0 else 1.0
    n_native_runs = (
        int(final_df.loc[final_df["has_native_mx2t3"], "forecast_init_time"].nunique())
        if not final_df.empty
        else 0
    )

    return {
        "file": out_path.name,
        "bytes": int(out_path.stat().st_size),
        "rows": int(len(final_df)),
        "unique_stations": int(final_df["station_id"].nunique()) if not final_df.empty else 0,
        "unique_inits": int(final_df["forecast_init_time"].nunique()) if not final_df.empty else 0,
        "native_mx2t3_runs": n_native_runs,
        "tasks_attempted": int(tasks_attempted),
        "tasks_succeeded": int(tasks_succeeded),
        "tasks_404": int(tasks_404),
        "tasks_failed": int(tasks_failed),
        "gcs_failover_count": int(gcs_failover_count),
        "success_rate": round(success_rate, 6),
        "provenance_class": 1,
        "date_min_utc": str(final_df["forecast_init_time"].min()) if not final_df.empty else None,
        "date_max_utc": str(final_df["forecast_init_time"].max()) if not final_df.empty else None,
        "degraded": bool(success_rate < 0.95),
        "completed": bool(not timed_out),
        "degradation_reason": (
            f"tasks_failed={tasks_failed}, tasks_404={tasks_404}" if success_rate < 0.95 else None
        ),
        "wall_sec": wall_sec,
    }


__all__ = [
    "build_ecmwf_rel_path",
    "fetch_ecmwf_step_params_interpolated",
    "match_ecmwf_sfc_params",
    "parse_ecmwf_index_lines",
    "run_aifs_6h_d23_t2m_backfill",
    "run_ecmwf_12z_wind_backfill",
    "run_ifs_mx2t3_mn2t3_backfill",
]
