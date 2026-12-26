"""NOAA GFS AWS S3 (`noaa-gfs-bdp-pds`) Day 1–3 native `TMAX/TMIN` + 6h `TMP` Class-1 backfill for M3 F7.

Strict guarantees:
- Exact 1-to-1 `.idx` matcher rejecting any `3-6 hour` vs `0-6 hour` ambiguity or duplicate hits.
- Coalesces contiguous `TMAX+TMIN` (`#586/#587`) into 1 single HTTP Range GET (~1.72 MB), falling back to
  separate Range GETs if ever non-contiguous, and piggybacks `TMP:2 m above ground` for self-contained
  Secondary 4-step `Tmax4/Tmin4` across all 151 operational stations.
- Processes all 729 runs (`365` `00Z` + `364` `12Z`, `2021-12-25..2026-12-19`) in `test -> val -> train`
  priority order with resumable per-run checkpointing and global `<= 4` HTTP connection semaphore.
"""

from __future__ import annotations

import gc
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from tp07_eval.common.config import atomic_write_parquet, to_utc_ns
from tp07_eval.ext_vars.backfill_common import (
    ByteRangeSpec,
    NOAA_GFS_S3_BASE_URL,
    SYNOPTIC_DAY_STEPS_6H,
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
    sess = getattr(_THREAD_LOCAL, "gfs_session", None)
    if sess is None:
        sess = make_http_session(pool_maxsize=2)
        _THREAD_LOCAL.gfs_session = sess
    return sess


@dataclass(frozen=True)
class GfsIdxRecord:
    msg_num: str
    start_byte: int
    end_byte: int | None
    date_str: str
    var: str
    level: str
    fcst: str


def build_gfs_rel_path(init_ts: pd.Timestamp, lead_h: int, *, is_idx: bool = False) -> str:
    """Build NOAA GFS `0.25°` AWS S3 object key (`gfs.YYYYMMDD/CC/atmos/gfs.tCCz.pgrb2.0p25.fHHH[.idx]`)."""
    ts = pd.Timestamp(init_ts).tz_convert("UTC")
    ymd = ts.strftime("%Y%m%d")
    cc = ts.strftime("%H")
    suffix = ".idx" if is_idx else ""
    return f"gfs.{ymd}/{cc}/atmos/gfs.t{cc}z.pgrb2.0p25.f{int(lead_h):03d}{suffix}"


def parse_gfs_idx(idx_text: str) -> list[GfsIdxRecord]:
    """Parse NOAA GFS `.idx` text into exact byte-bounded `GfsIdxRecord` entries."""
    raw_rows: list[tuple[str, int, str, str, str, str]] = []
    for raw_line in idx_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 6:
            continue
        raw_rows.append(
            (
                parts[0].strip(),
                int(parts[1].strip()),
                parts[2].strip(),
                parts[3].strip(),
                parts[4].strip(),
                parts[5].strip(),
            )
        )

    records: list[GfsIdxRecord] = []
    for i, (msg_num, start_b, dstr, var, level, fcst) in enumerate(raw_rows):
        end_b = (raw_rows[i + 1][1] - 1) if (i + 1 < len(raw_rows)) else None
        if end_b is not None and end_b < start_b:
            raise ValueError(f"Corrupt GFS .idx byte order at msg {msg_num}: start={start_b}, end={end_b}")
        records.append(
            GfsIdxRecord(
                msg_num=msg_num,
                start_byte=start_b,
                end_byte=end_b,
                date_str=dstr,
                var=var,
                level=level,
                fcst=fcst,
            )
        )
    return records


def match_gfs_tmax_tmin_idx(
    idx_text: str,
    lead_h: int,
    *,
    include_tmp: bool = True,
) -> dict[str, ByteRangeSpec]:
    """Strict 1-to-1 `.idx` matcher for 6h-block `TMAX`, `TMIN`, and instantaneous `TMP` at 2m above ground."""
    h = int(lead_h)
    if h < 6 or h % 6 != 0:
        raise ValueError(f"GFS 6h block lead_h must be a positive multiple of 6, got {lead_h}")
    records = parse_gfs_idx(idx_text)

    wanted_specs: list[tuple[str, str, str, str]] = [
        ("TMAX", "TMAX", "2 m above ground", f"{h - 6}-{h} hour max fcst"),
        ("TMIN", "TMIN", "2 m above ground", f"{h - 6}-{h} hour min fcst"),
    ]
    if include_tmp:
        wanted_specs.append(("TMP", "TMP", "2 m above ground", f"{h} hour fcst"))

    matched: dict[str, ByteRangeSpec] = {}
    for key, var_name, level_name, fcst_exact in wanted_specs:
        hits = [
            r
            for r in records
            if r.var == var_name and r.level == level_name and r.fcst == fcst_exact
        ]
        if len(hits) != 1:
            raise ValueError(
                f"Expected exact 1 GFS .idx match for ({var_name!r}, {level_name!r}, {fcst_exact!r}), "
                f"got {len(hits)}"
            )
        rec = hits[0]
        matched[key] = ByteRangeSpec(key=key, start_byte=rec.start_byte, end_byte=rec.end_byte)

    return matched


def _http_get_gfs(
    rel_path: str,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[bytes | None, int, str, str | None]:
    sess = _get_session()
    url = f"{NOAA_GFS_S3_BASE_URL}/{rel_path}"
    last_status = 0
    for attempt in range(4):
        try:
            resp = http_get_with_semaphore(sess, url, headers=headers, timeout=(15.0, 45.0))
            status = int(resp.status_code)
            last_status = status
            if status in (200, 206):
                body = resp.content
                if not rel_path.endswith(".idx") and body[:4] != b"GRIB":
                    raise ValueError(f"Non-GRIB payload from {url}")
                return body, status, url, resp.headers.get("Last-Modified")
            if status == 404:
                return None, status, url, None
            if status in (429, 500, 502, 503, 504):
                time.sleep(min(10.0, 0.5 * (2 ** attempt) + random.uniform(0.1, 0.4)))
                continue
            return None, status, url, None
        except Exception:
            time.sleep(min(10.0, 0.5 * (2 ** attempt) + random.uniform(0.1, 0.4)))
            continue
    return None, last_status, url, None


def fetch_gfs_step_interpolated(
    init_ts: pd.Timestamp,
    lead_h: int,
    station_lats: np.ndarray,
    station_lons: np.ndarray,
) -> dict[str, Any]:
    """Fetch `.idx` + coalesced GRIB2 byte ranges (`TMAX+TMIN` single Range GET + `TMP`) for one GFS step."""
    idx_rel = build_gfs_rel_path(init_ts, lead_h, is_idx=True)
    grib_rel = build_gfs_rel_path(init_ts, lead_h, is_idx=False)

    idx_bytes, idx_status, idx_url, idx_lm = _http_get_gfs(idx_rel)
    if idx_bytes is None:
        return {
            "status": "404" if idx_status == 404 else "failed",
            "http_status": idx_status,
            "values": {},
            "source_url": f"{NOAA_GFS_S3_BASE_URL}/{grib_rel}",
            "last_modified_utc": pd.NaT,
        }

    try:
        matched = match_gfs_tmax_tmin_idx(idx_bytes.decode("utf-8"), lead_h, include_tmp=True)
    except Exception as exc:
        return {
            "status": "failed",
            "http_status": idx_status,
            "error": str(exc),
            "values": {},
            "source_url": idx_url,
            "last_modified_utc": pd.NaT,
        }

    groups = coalesce_byte_ranges(list(matched.values()))
    interp_values: dict[str, np.ndarray] = {}
    lm_candidates: list[pd.Timestamp] = []
    idx_lm_ts = parse_upstream_timestamp_utc(idx_lm, init_time_utc=init_ts)
    if pd.notna(idx_lm_ts):
        lm_candidates.append(idx_lm_ts)
    grib_url = f"{NOAA_GFS_S3_BASE_URL}/{grib_rel}"

    for start_b, end_b, specs in groups:
        range_val = f"bytes={start_b}-" if end_b is None else f"bytes={start_b}-{end_b}"
        expected_len = None if end_b is None else int(end_b - start_b + 1)
        raw_buf, st_code, url_used, lm_hdr = _http_get_gfs(grib_rel, headers={"Range": range_val})
        grib_url = url_used
        if raw_buf is None or (expected_len is not None and len(raw_buf) != expected_len):
            return {
                "status": "404" if st_code == 404 else "failed",
                "http_status": st_code,
                "values": {},
                "source_url": grib_url,
                "last_modified_utc": pd.NaT,
            }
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
                "source_url": grib_url,
                "last_modified_utc": pd.NaT,
            }

    lm_final = max(lm_candidates) if lm_candidates else pd.NaT
    return {
        "status": "ok",
        "http_status": 206,
        "values": interp_values,
        "source_url": grib_url,
        "last_modified_utc": lm_final,
    }


def _cast_gfs_daily_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "station_id",
        "model_name",
        "forecast_init_time",
        "init_cycle_utc",
        "forecast_day",
        "target_date_utc",
        "fc_tmax_c",
        "fc_tmin_c",
        "n_6h_blocks",
        "has_native_tmax_tmin",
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
                "n_6h_blocks": pd.Series(dtype="int8"),
                "has_native_tmax_tmin": pd.Series(dtype="bool"),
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
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float32")
    out["n_6h_blocks"] = out["n_6h_blocks"].astype("int8")
    out["has_native_tmax_tmin"] = out["has_native_tmax_tmin"].astype("bool")
    out["n_6h_steps"] = out["n_6h_steps"].astype("int8")
    out["elevation_adjusted"] = out["elevation_adjusted"].astype("bool")
    out["provenance_class"] = out["provenance_class"].astype("int8")
    out["source"] = out["source"].astype(str)
    out["source_url"] = out["source_url"].astype(str)
    out["last_modified_utc"] = to_utc_ns(out["last_modified_utc"])
    out["fetch_utc"] = to_utc_ns(out["fetch_utc"])
    return out


def _aggregate_gfs_run_to_daily(
    init_ts: pd.Timestamp,
    cyc: int,
    step_results: dict[int, dict[str, Any]],
    stn_ids: np.ndarray,
) -> pd.DataFrame:
    n_stns = len(stn_ids)
    init_utc = pd.Timestamp(init_ts).tz_convert("UTC")
    init_day = init_utc.floor("D")
    now_ts = utc_now_ns()

    day_frames: list[pd.DataFrame] = []
    for fday in (1, 2, 3):
        day_offset = (fday - 1) if cyc == 0 else fday
        target_date = init_day + pd.Timedelta(days=day_offset)
        steps_6h = SYNOPTIC_DAY_STEPS_6H[cyc][fday]

        mx_list: list[np.ndarray] = []
        mn_list: list[np.ndarray] = []
        t6_arrays: list[np.ndarray] = []
        t6_valid = 0
        lm_list: list[pd.Timestamp] = []
        rep_url: str | None = None

        for sh in steps_6h:
            r = step_results.get(sh)
            if r is not None and r["status"] == "ok":
                vals = r["values"]
                if "TMAX" in vals and "TMIN" in vals:
                    mx_list.append(np.asarray(vals["TMAX"], dtype=np.float64) - 273.15)
                    mn_list.append(np.asarray(vals["TMIN"], dtype=np.float64) - 273.15)
                    rep_url = str(r["source_url"])
                if "TMP" in vals:
                    t6_arrays.append(np.asarray(vals["TMP"], dtype=np.float64) - 273.15)
                    t6_valid += 1
                    if rep_url is None:
                        rep_url = str(r["source_url"])
                else:
                    t6_arrays.append(np.full(n_stns, np.nan, dtype=np.float64))
                if pd.notna(r.get("last_modified_utc")):
                    lm_list.append(r["last_modified_utc"])
            else:
                t6_arrays.append(np.full(n_stns, np.nan, dtype=np.float64))

        n_blocks = len(mx_list)
        if n_blocks == 0 and t6_valid == 0:
            continue

        if n_blocks == 4:
            fc_tmax_c = np.max(np.vstack(mx_list), axis=0)
            fc_tmin_c = np.min(np.vstack(mn_list), axis=0)
        else:
            fc_tmax_c = np.full(n_stns, np.nan, dtype=np.float64)
            fc_tmin_c = np.full(n_stns, np.nan, dtype=np.float64)

        if t6_valid == 4:
            stack4 = np.vstack(t6_arrays)
            fc_tmax4_c = np.max(stack4, axis=0)
            fc_tmin4_c = np.min(stack4, axis=0)
        else:
            fc_tmax4_c = np.full(n_stns, np.nan, dtype=np.float64)
            fc_tmin4_c = np.full(n_stns, np.nan, dtype=np.float64)

        if rep_url is None:
            rep_url = f"{NOAA_GFS_S3_BASE_URL}/{build_gfs_rel_path(init_utc, steps_6h[-1], is_idx=False)}"
        lm_final = max(lm_list) if lm_list else pd.NaT

        day_frames.append(
            pd.DataFrame(
                {
                    "station_id": stn_ids,
                    "model_name": "noaa_gfs",
                    "forecast_init_time": init_utc,
                    "init_cycle_utc": np.int8(cyc),
                    "forecast_day": np.int8(fday),
                    "target_date_utc": target_date,
                    "fc_tmax_c": fc_tmax_c,
                    "fc_tmin_c": fc_tmin_c,
                    "n_6h_blocks": np.int8(n_blocks),
                    "has_native_tmax_tmin": bool(n_blocks == 4),
                    "fc_t2m_06z_c": t6_arrays[0],
                    "fc_t2m_12z_c": t6_arrays[1],
                    "fc_t2m_18z_c": t6_arrays[2],
                    "fc_t2m_24z_c": t6_arrays[3],
                    "fc_tmax4_c": fc_tmax4_c,
                    "fc_tmin4_c": fc_tmin4_c,
                    "n_6h_steps": np.int8(t6_valid),
                    "elevation_adjusted": False,
                    "provenance_class": np.int8(1),
                    "source": "AWS_NOAA_GFS_S3",
                    "source_url": rep_url,
                    "last_modified_utc": lm_final,
                    "fetch_utc": now_ts,
                }
            )
        )

    return _cast_gfs_daily_df(pd.concat(day_frames, ignore_index=True) if day_frames else pd.DataFrame())


def run_gfs_tmax_tmin_backfill(
    *,
    out_path: Path,
    stations_df: pd.DataFrame | None = None,
    inits_by_cycle: dict[int, Sequence[pd.Timestamp]] | None = None,
    max_workers: int = 3,
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    deadline_mono: float | None = None,
) -> dict[str, Any]:
    """Backfill `gfs_tmax_tmin.parquet` across all 729 GFS runs (`test -> val -> train` priority)."""
    enforce_pure_cpu(max_threads=2)
    t0 = time.perf_counter()

    if stations_df is None:
        stations_df = load_operational_station_spine()
    if inits_by_cycle is None:
        spines = load_model_init_spines()
        inits_by_cycle = {
            0: list(spines[("noaa_gfs", 0)]),
            12: list(spines[("noaa_gfs", 12)]),
        }

    stn_ids = stations_df["station_id"].astype(str).to_numpy()
    stn_lats = stations_df["latitude"].to_numpy(dtype=np.float64)
    stn_lons = stations_df["longitude"].to_numpy(dtype=np.float64)

    ckpt_root = (checkpoint_dir or default_checkpoint_root()) / out_path.stem
    ckpt_root.mkdir(parents=True, exist_ok=True)

    all_runs: list[tuple[pd.Timestamp, int]] = []
    for cyc in (0, 12):
        for init_ts in inits_by_cycle.get(cyc, ()):
            all_runs.append((init_ts, cyc))

    def _priority(item: tuple[pd.Timestamp, int]) -> tuple[int, pd.Timestamp]:
        ts, _cyc = item
        if ts >= pd.Timestamp("2025-07-01T00:00:00Z"):
            return (0, ts)
        if ts >= pd.Timestamp("2024-07-01T00:00:00Z"):
            return (1, ts)
        return (2, ts)

    all_runs.sort(key=_priority)

    pending_runs: list[tuple[pd.Timestamp, int]] = []
    cached_runs: list[tuple[pd.Timestamp, int]] = []
    for item in all_runs:
        tag = pd.Timestamp(item[0]).tz_convert("UTC").strftime("%Y%m%d_%H")
        if resume and (ckpt_root / f"run_{tag}.parquet").is_file() and (ckpt_root / f"run_{tag}.meta.json").is_file():
            cached_runs.append(item)
        else:
            pending_runs.append(item)

    tasks_attempted = len(all_runs) * 12
    tasks_succeeded = 0
    tasks_404 = 0
    tasks_failed = 0

    for init_ts, _cyc in cached_runs:
        tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
        meta = json.loads((ckpt_root / f"run_{tag}.meta.json").read_text(encoding="utf-8"))
        tasks_succeeded += int(meta.get("tasks_succeeded", 0))
        tasks_404 += int(meta.get("tasks_404", 0))
        tasks_failed += int(meta.get("tasks_failed", 0))

    workers = max(1, min(int(max_workers), 4))
    batch_size = 10
    timed_out = False

    for b_start in range(0, len(pending_runs), batch_size):
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            timed_out = True
            break
        batch = pending_runs[b_start : b_start + batch_size]
        step_tasks: list[tuple[pd.Timestamp, int]] = []
        for s_idx in range(12):
            for init_ts, cyc in batch:
                steps_all = [s for d in (1, 2, 3) for s in SYNOPTIC_DAY_STEPS_6H[cyc][d]]
                step_tasks.append((init_ts, int(steps_all[s_idx])))

        step_results_by_run: dict[pd.Timestamp, dict[int, dict[str, Any]]] = {it: {} for it, _ in batch}
        run_stats: dict[pd.Timestamp, dict[str, int]] = {
            it: {"tasks_succeeded": 0, "tasks_404": 0, "tasks_failed": 0} for it, _ in batch
        }

        def _worker(init_ts: pd.Timestamp, sh: int):
            res = fetch_gfs_step_interpolated(init_ts, sh, stn_lats, stn_lons)
            return init_ts, sh, res

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker, it, sh) for it, sh in step_tasks]
            for fut in as_completed(futs):
                init_ts, sh, res = fut.result()
                st = run_stats[init_ts]
                step_results_by_run[init_ts][sh] = res
                if res["status"] == "ok" and all(k in res["values"] for k in ("TMAX", "TMIN", "TMP")):
                    st["tasks_succeeded"] += 1
                    tasks_succeeded += 1
                elif res["status"] == "404":
                    st["tasks_404"] += 1
                    tasks_404 += 1
                else:
                    st["tasks_failed"] += 1
                    tasks_failed += 1

        for init_ts, cyc in batch:
            tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
            df_daily = _aggregate_gfs_run_to_daily(
                init_ts, cyc, step_results_by_run[init_ts], stn_ids
            )
            write_checkpoint_parquet(df_daily, ckpt_root / f"run_{tag}.parquet")
            write_checkpoint_json(run_stats[init_ts], ckpt_root / f"run_{tag}.meta.json")

        del step_results_by_run
        gc.collect()
        done_runs = len(cached_runs) + min(b_start + batch_size, len(pending_runs))
        print(
            f"  [{out_path.stem}] runs={done_runs}/{len(all_runs)} ok={tasks_succeeded}/{tasks_attempted} "
            f"404={tasks_404} fail={tasks_failed} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    parts: list[pd.DataFrame] = []
    for init_ts, _cyc in sorted(all_runs, key=lambda x: x[0]):
        tag = pd.Timestamp(init_ts).tz_convert("UTC").strftime("%Y%m%d_%H")
        p = ckpt_root / f"run_{tag}.parquet"
        if p.is_file():
            part = pd.read_parquet(p)
            if not part.empty:
                parts.append(part)

    final_df = _cast_gfs_daily_df(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())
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
        nat_ok = final_df["has_native_tmax_tmin"] & (final_df["n_6h_blocks"] == 4)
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
        "gcs_failover_count": 0,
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
    "GfsIdxRecord",
    "build_gfs_rel_path",
    "fetch_gfs_step_interpolated",
    "match_gfs_tmax_tmin_idx",
    "parse_gfs_idx",
    "run_gfs_tmax_tmin_backfill",
]
