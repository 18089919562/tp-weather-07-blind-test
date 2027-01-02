"""Feature F13: Path C-Lite v2 Live Forecast Collectors (Reusing M4 Official PP + Standalone AI-GFS/ICON/CMA + Extrema Sub-Steps).

Directly imports and reuses M4's hardened `tp07_eval.official_pp` collectors:
- `fetch_dwd_mosmix`, `fetch_naefs_bc`, `fetch_ecmwf_ifs_0p1`, `fetch_ecmwf_aifs_ens`,
  `fetch_open_meteo_dem_ref`, `fetch_raw_nwp_comparators`, `build_http_session`,
  `validate_single_grib2_message`, `classify_availability_tier`.

Adds standalone collectors (100% guarded by `validate_single_grib2_message`):
- `fetch_noaa_aigfs`: NOMADS primary + AWS S3 (`noaa-nws-graphcastgfs-pds`) failover; maps NOMADS
  future-date `HTTP 403` cleanly to `"http_404_not_published"`.
- `fetch_dwd_icon_global`: Official DWD OpenData REST v1 (`T_2M/TD_2M/RELHUM_2M/U_10M/V_10M/CLCT/PS`)
  + Open-Meteo S3 (`dwd_icon_global_native`) `.om` failover.
- `fetch_cma_grapes_global`: Open-Meteo S3 (`cma_grapes_global`) `.om` reader, emitting
  `missing_reason="lead_unsupported"` for `lead_h > 120`.
- Bounded pre-cutoff polling (`poll_until_utc`, hard-stopping `120s` before `T_cut`) for GitHub Actions.
- Non-fatal `api.open-meteo.com` `HTTP 429` handling + optional read-only M4 cache import for
  retroactive audit (`2026-12-24..25`).
- Universal `clamp_wind_non_negative()` with clipping audit metadata.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import eccodes
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from tp07_eval.official_pp.collectors import (
    AIFS_ENS_EXPECTED_PF_MEMBERS, ENSEMBLE_MEMBER_COUNTS, IFS_0P1_ENS_EXPECTED_PF_MEMBERS, OPEN_METEO_DEFAULT_MODELS,
    PayloadArrival, fetch_dwd_mosmix, fetch_ecmwf_aifs_ens, fetch_ecmwf_ifs_0p1, fetch_naefs_bc,
    fetch_open_meteo_dem_ref, fetch_raw_nwp_comparators, group_timestamp_columns, match_stations_to_mosmix,
    parse_noaa_idx_ranges, payload_group_arrivals,
)
from tp07_eval.official_pp.http_utils import (
    MAX_HTTP_THREADS, build_http_session, decode_regular_ll_grib2_message, normalize_cloud_pct,
    parse_http_last_modified, request_with_retry, split_grib2_messages, utc_now, validate_single_grib2_message,
)
from path_clite_v2.cutoff import pair_mosmix_cycle_for_init
from path_clite_v2.extrema import clamp_wind_non_negative, fetch_gfs_extrema_blocks, fetch_ifs_extrema_steps, required_extrema_substeps_for_model
from path_clite_v2.schemas import (
    CANONICAL_MODEL_ALIASES, DEFAULT_EXTREMA_LEADS_V2, DEFAULT_LEADS_V2, FORECAST_FIELD_GROUPS,
    LIVE_FORECASTS_V2_PK, LIVE_FORECASTS_V2_SCHEMA, MOSMIX_24_EXACT_WMO_IDS, PathConfig,
    canonical_model_name, empty_df_for_schema, expected_native_extrema_window as _expected_native_extrema_window,
    format_utc_iso, load_v2_stations, normalize_live_forecasts_v2_df, resolve_paths, to_utc_ns,
    upsert_live_forecasts_v2, valid_native_extrema,
)

NOAA_AIGFS_MIRRORS: Final[tuple[tuple[str, str], ...]] = (
    ("NOAA_AIGFS_NOMADS", "https://nomads.ncep.noaa.gov/pub/data/nccf/com/aigfs/prod"),
    ("NOAA_AIGFS_AWS_S3", "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com"),
)
DWD_V1_BASE: Final[str] = "https://opendata.dwd.de/weather/nwp/v1/m"
OPEN_METEO_S3_HTTP_BASE: Final[str] = "https://openmeteo.s3.amazonaws.com"

WAVE_MODEL_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "mosmix": ("dwd_mosmix_l",),
    "wave1": ("dwd_icon_global", "noaa_gfs", "noaa_aigfs", "noaa_gefs_avg", "noaa_gefs_spr"),
    "wave1b": ("noaa_gfs", "noaa_gefs_avg", "noaa_aigfs"),
    "wave2": ("ecmwf_aifs_single",),
    "wave3": ("ecmwf_aifs_ens", "naefs_bc", "naefs_bc_gespr", "ecmwf_ifs_hres", "cma_grapes_global"),
    "wave3a": ("ecmwf_aifs_ens", "naefs_bc", "naefs_bc_gespr"),
    "wave3b": ("ecmwf_ifs_hres", "cma_grapes_global"),
    "wave4": ("cma_grapes_global", "ecmwf_ifs_0p1"),
    "all": ("dwd_mosmix_l", "dwd_icon_global", "noaa_gfs", "noaa_aigfs", "noaa_gefs_avg", "noaa_gefs_spr",
            "ecmwf_aifs_single", "ecmwf_aifs_ens", "naefs_bc", "naefs_bc_gespr", "ecmwf_ifs_hres", "cma_grapes_global", "ecmwf_ifs_0p1"),
}

_SPREAD_MODELS: Final[frozenset[str]] = frozenset({"noaa_gefs_spr", "naefs_bc_gespr"})

_ECMWF_AUTHORITATIVE_MODELS: Final[frozenset[str]] = frozenset({
    "ecmwf_aifs_single", "ecmwf_ifs_hres", "ecmwf_ifs_0p1_hres",
    "ecmwf_aifs_ens_mean", "ecmwf_aifs_ens_cf", "ecmwf_ifs_0p1_ens_mean",
})

# Module-level cache for DWD ICON unstructured grid nearest indices
_ICON_V1_GRID_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_ICON_OM_GRID_CACHE: dict[str, np.ndarray] = {}


def _station_coords_sha256(slats: np.ndarray, slons: np.ndarray) -> str:
    """Key the nearest-grid lookup by exact station coordinates in request order."""
    digest = hashlib.sha256()
    for coords in (slats, slons):
        values = np.asarray(coords, dtype="<f8")
        digest.update(values.size.to_bytes(8, "little"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def _nearest_unstructured_indices(
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    slats: np.ndarray,
    slons: np.ndarray,
) -> np.ndarray:
    """Fast 3D unit-sphere cKDTree nearest-neighbor lookup for unstructured icosahedral grids (DWD ICON)."""
    glat_r = np.deg2rad(np.asarray(grid_lats, dtype=np.float64))
    glon_r = np.deg2rad(np.asarray(grid_lons, dtype=np.float64))
    gx = np.cos(glat_r) * np.cos(glon_r)
    gy = np.cos(glat_r) * np.sin(glon_r)
    gz = np.sin(glat_r)
    tree = cKDTree(np.column_stack([gx, gy, gz]))

    slat_r = np.deg2rad(np.asarray(slats, dtype=np.float64))
    slon_r = np.deg2rad(np.asarray(slons, dtype=np.float64))
    sx = np.cos(slat_r) * np.cos(slon_r)
    sy = np.cos(slat_r) * np.sin(slon_r)
    sz = np.sin(slat_r)
    _, idx = tree.query(np.column_stack([sx, sy, sz]), k=1)
    return np.asarray(idx, dtype=np.int64)


def _decode_unstructured_grib2_safe(frame: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode unstructured GRIB2 message strictly after `validate_single_grib2_message`."""
    clean = validate_single_grib2_message(frame)
    gid = eccodes.codes_new_from_message(clean)
    try:
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
        meta: dict[str, Any] = {}
        for k in ("shortName", "units"):
            try:
                meta[k] = str(eccodes.codes_get(gid, k))
            except Exception:
                pass
        return vals, meta
    finally:
        eccodes.codes_release(gid)


def _build_rows_for_lead(
    *, stations_df: pd.DataFrame, model_name: str, model_short: str, provenance_class: str,
    init_ts: pd.Timestamp, lead_h: int, upstream_lm: Any, first_seen: pd.Timestamp, fetch_done: pd.Timestamp,
    missing_reason: str, source: str, source_url: str, t2m_c: np.ndarray | None = None,
    dpt_c: np.ndarray | None = None, rh_pct: np.ndarray | None = None, cloud_pct: np.ndarray | None = None,
    u10_ms: np.ndarray | None = None, v10_ms: np.ndarray | None = None, wind_ms: np.ndarray | None = None,
    sp_hpa: np.ndarray | None = None, grid_elev: np.ndarray | None = None, group_arrivals: Mapping[str, PayloadArrival] | None = None,
) -> pd.DataFrame:
    vts = pd.Timestamp(init_ts + pd.Timedelta(hours=int(lead_h))).as_unit("ns")
    stamps = group_timestamp_columns(group_arrivals or {})
    rows: list[dict[str, Any]] = []
    for i, (_, srow) in enumerate(stations_df.iterrows()):
        u = float(u10_ms[i]) if (u10_ms is not None and np.isfinite(u10_ms[i])) else np.nan
        v = float(v10_ms[i]) if (v10_ms is not None and np.isfinite(v10_ms[i])) else np.nan
        if wind_ms is not None and np.isfinite(wind_ms[i]):
            w_raw = float(wind_ms[i])
        elif np.isfinite(u) and np.isfinite(v):
            w_raw = float(math.hypot(u, v))
        else:
            w_raw = np.nan
        w_clamped = float(max(0.0, w_raw)) if np.isfinite(w_raw) else np.nan
        rows.append({
            "station_id": str(srow["station_id"]), "model_name": model_name, "model_short": model_short,
            "provenance_class": provenance_class, "provenance_class_code": 1, "is_official_agency": True,
            "elevation_adjusted": False, "is_spread": False, "forecast_init_time_utc": init_ts,
            "forecast_lead_hours": int(lead_h), "forecast_valid_time_utc": vts,
            "upstream_last_modified_utc": upstream_lm, "wall_clock_first_seen_utc": first_seen,
            "availability_tier": stamps["t2m_availability_tier"] if missing_reason == "ok" else "live_unavailable",
            **stamps, "collector_fetch_done_utc": fetch_done, "missing_reason": missing_reason,
            "forecast_t2m_c": float(t2m_c[i]) if (t2m_c is not None and np.isfinite(t2m_c[i])) else np.nan,
            "fc_wind_ms": w_clamped, "fc_wind_raw_ms": w_raw, "fc_u10_ms": u, "fc_v10_ms": v,
            "fc_dpt_c": float(dpt_c[i]) if (dpt_c is not None and np.isfinite(dpt_c[i])) else np.nan,
            "fc_rh_pct": float(rh_pct[i]) if (rh_pct is not None and np.isfinite(rh_pct[i])) else np.nan,
            "fc_cloud_pct": float(cloud_pct[i]) if (cloud_pct is not None and np.isfinite(cloud_pct[i])) else np.nan,
            "fc_sp_hpa": float(sp_hpa[i]) if (sp_hpa is not None and np.isfinite(sp_hpa[i])) else np.nan,
            "model_grid_elevation_m": float(grid_elev[i]) if (grid_elev is not None and np.isfinite(grid_elev[i])) else np.nan,
            "latitude": float(srow["latitude"]), "longitude": float(srow["longitude"]),
            "station_elev_m": float(srow["station_elev_m"]), "source": source, "source_url": source_url,
        })
    return normalize_live_forecasts_v2_df(pd.DataFrame(rows))

# 1. Standalone NOAA AI-GFS Collector (NOMADS Primary + AWS S3 Failover)


def fetch_noaa_aigfs(
    stations_df: pd.DataFrame,
    init_utc: pd.Timestamp | str,
    leads: Sequence[int],
    *,
    max_workers: int = MAX_HTTP_THREADS,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch NOAA AI-GFS 0.25° via NOMADS primary + AWS S3 failover (guarded by `validate_single_grib2_message`).

    Maps NOMADS future-date `HTTP 403` cleanly to `missing_reason = "http_404_not_published"`.
    """
    init_ts = to_utc_ns(init_utc)
    ymd = init_ts.strftime("%Y%m%d")
    cc = init_ts.strftime("%H")
    slats = stations_df["latitude"].to_numpy(dtype=np.float64)
    slons = stations_df["longitude"].to_numpy(dtype=np.float64)

    own_sess = session is None
    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS))
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=workers)

    def _collect_lead(lh: int) -> pd.DataFrame:
        hhh = f"{int(lh):03d}"
        rel_grib = f"aigfs.{ymd}/{cc}/model/atmos/grib2/aigfs.t{cc}z.sfc.f{hhh}.grib2"
        rel_idx = f"{rel_grib}.idx"
        _rows = lambda **kw: _build_rows_for_lead(stations_df=stations_df, model_name="noaa_aigfs", model_short="AI_GFS", provenance_class="official_raw_nwp", init_ts=init_ts, lead_h=lh, **kw)
        if not (0 <= lh <= 384 and lh % 6 == 0):
            now = utc_now()
            return _rows(upstream_lm=pd.NaT, first_seen=now, fetch_done=now, missing_reason="lead_unsupported", source=NOAA_AIGFS_MIRRORS[0][0], source_url=f"{NOAA_AIGFS_MIRRORS[0][1]}/{rel_grib}")

        idx_rec, (used_src, used_base), last_rec = None, NOAA_AIGFS_MIRRORS[0], None
        for src_tag, base in NOAA_AIGFS_MIRRORS:
            rec = request_with_retry(sess, "GET", f"{base}/{rel_idx}", timeout=(10.0, 25.0), max_attempts=2)
            last_rec = rec
            if rec.error_reason == "ok" and rec.content:
                idx_rec, used_src, used_base = rec, src_tag, base
                break

        if idx_rec is None:
            assert last_rec is not None
            # NOMADS returns HTTP 403 for future/unpublished date directories!
            reason = "http_404_not_published" if last_rec.error_reason == "http_403_forbidden" else last_rec.error_reason
            done = utc_now()
            return _rows(upstream_lm=pd.NaT, first_seen=done, fetch_done=done, missing_reason=reason, source=used_src, source_url=f"{used_base}/{rel_grib}")

        entries = parse_noaa_idx_ranges(idx_rec.content.decode("utf-8", errors="replace"))
        grib_url, times, interp = f"{used_base}/{rel_grib}", {}, {}
        var_specs = [("2t", "TMP", "2 m above ground", True), ("10u", "UGRD", "10 m above ground", False), ("10v", "VGRD", "10 m above ground", False), ("2d", "DPT", "2 m above ground", False), ("sp", "PRES", "surface", False)]
        fcst_want = f"{lh} hour fcst"
        for key, var, lvl, req in var_specs:
            ent = next((e for e in entries if e["var"] == var and e["level"] == lvl and e["fcst"] == fcst_want), None) or next((e for e in entries if e["var"] == var and e["level"] == lvl), None)
            if ent is None:
                if req: break
                continue
            rng = f"bytes={ent['start_byte']}-{ent['end_byte']}" if ent["end_byte"] is not None else f"bytes={ent['start_byte']}-"
            rec = request_with_retry(sess, "GET", grib_url, headers={"Range": rng}, timeout=(10.0, 35.0), max_attempts=2)
            if rec.error_reason != "ok" or not rec.content:
                if req: break
                continue
            frames = split_grib2_messages(rec.content)
            if not frames:
                if req: break
                continue
            try:
                vals_interp, _meta = decode_regular_ll_grib2_message(validate_single_grib2_message(frames[0]), slats, slons)
                interp[key] = vals_interp
                times[key] = parse_http_last_modified(rec.headers.get("Last-Modified")), rec.wall_clock_seen_utc
            except Exception:
                if req: break

        done = utc_now()
        lm_ts, first_seen = times.get("2t", (pd.NaT, done))
        if "2t" not in interp:
            return _rows(upstream_lm=lm_ts, first_seen=first_seen, fetch_done=done, missing_reason="decode_error", source=used_src, source_url=grib_url)
        return _rows(
            upstream_lm=lm_ts, first_seen=first_seen, fetch_done=done, missing_reason="ok", source=used_src, source_url=grib_url,
            group_arrivals=payload_group_arrivals(times), t2m_c=interp["2t"] - 273.15,
            dpt_c=(interp["2d"] - 273.15) if "2d" in interp else None, u10_ms=interp.get("10u"),
            v10_ms=interp.get("10v"), sp_hpa=(interp["sp"] / 100.0) if "sp" in interp else None,
        )

    try:
        clean_leads = sorted({int(x) for x in leads})
        with ThreadPoolExecutor(max_workers=workers) as ex:
            dfs = list(ex.map(_collect_lead, clean_leads))
        return pd.concat(dfs, axis=0, ignore_index=True) if dfs else empty_df_for_schema(LIVE_FORECASTS_V2_SCHEMA)
    finally:
        if own_sess:
            sess.close()


# 2. Open-Meteo S3 Anonymous `.om` Sparse Reader (CMA GRAPES + ICON Failover)


def _parse_om_bbox(crs_wkt: str) -> tuple[float, float, float, float]:
    m = re.search(r"BBOX\[\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\]", crs_wkt)
    if not m:
        return (-90.0, -180.0, 90.0, 180.0)
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))


def _read_openmeteo_s3_points(s3_key: str, *, iy: np.ndarray | None, ix: np.ndarray | None, icon_idx: np.ndarray | None, max_workers: int = MAX_HTTP_THREADS) -> np.ndarray:
    import fsspec
    from omfiles import OmFileReader

    n_pts = len(icon_idx) if icon_idx is not None else len(iy)  # type: ignore[arg-type]
    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS, max(1, n_pts)))
    chunks = [list(range(i, n_pts, workers)) for i in range(workers)]

    def _read_chunk(indices: list[int]) -> list[tuple[int, np.ndarray]]:
        if not indices:
            return []
        local_fs = fsspec.filesystem("s3", anon=True)
        rd = OmFileReader.from_fsspec(local_fs, f"openmeteo/{s3_key.lstrip('/')}")
        ndim = len(rd.shape)
        res: list[tuple[int, np.ndarray]] = []
        for k in indices:
            if icon_idx is not None:
                vec = rd[int(icon_idx[k]), :] if ndim == 2 else rd[0, int(icon_idx[k]), :]
            else:
                assert iy is not None and ix is not None
                vec = rd[int(iy[k]), int(ix[k]), :]
            res.append((k, np.asarray(vec, dtype=np.float64)))
        return res

    rows: list[np.ndarray | None] = [None] * n_pts
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_read_chunk, chunks):
            for k, vec in part:
                rows[k] = vec
    return np.vstack([r for r in rows if r is not None])


def _fetch_openmeteo_s3_model(
    stations_df: pd.DataFrame, init_ts: pd.Timestamp, leads: Sequence[int], *,
    model_name: str, model_short: str, s3_prefix: str, is_icon_native: bool, max_supported_lead: int,
    max_workers: int = MAX_HTTP_THREADS, session: requests.Session | None = None,
) -> pd.DataFrame:
    own_sess = session is None
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=max_workers)
    run_prefix = f"data_run/{s3_prefix}/{init_ts.year:04d}/{init_ts.month:02d}/{init_ts.day:02d}/{init_ts.hour:02d}00Z"
    meta_url, t2m_url = f"{OPEN_METEO_S3_HTTP_BASE}/{run_prefix}/meta.json", f"{OPEN_METEO_S3_HTTP_BASE}/{run_prefix}/temperature_2m.om"
    clean_leads = sorted({int(x) for x in leads})
    _om_rows = lambda lh, **kw: _build_rows_for_lead(stations_df=stations_df, model_name=model_name, model_short=model_short, provenance_class="official_raw_nwp", init_ts=init_ts, lead_h=lh, source="OPEN_METEO_S3_DATA_RUN", source_url=t2m_url, **kw)

    try:
        rec_meta = request_with_retry(sess, "GET", meta_url, timeout=(12.0, 25.0), max_attempts=2)
        if rec_meta.error_reason != "ok" or not rec_meta.content:
            done = utc_now()
            return pd.concat([_om_rows(lh, upstream_lm=pd.NaT, first_seen=rec_meta.wall_clock_seen_utc, fetch_done=done, missing_reason="lead_unsupported" if lh > max_supported_lead else rec_meta.error_reason) for lh in clean_leads], axis=0, ignore_index=True)

        rec_head = request_with_retry(sess, "HEAD", t2m_url, timeout=(12.0, 20.0), max_attempts=2)
        if rec_head.error_reason != "ok":
            done = utc_now()
            return pd.concat([_om_rows(lh, upstream_lm=pd.NaT, first_seen=rec_head.wall_clock_seen_utc, fetch_done=done, missing_reason="lead_unsupported" if lh > max_supported_lead else rec_head.error_reason) for lh in clean_leads], axis=0, ignore_index=True)

        meta = json.loads(rec_meta.content.decode("utf-8"))
        ref_ts, valid_times = to_utc_ns(meta["reference_time"]), pd.to_datetime(meta["valid_times"], utc=True)
        upstream_lm = parse_http_last_modified(rec_head.headers.get("Last-Modified"))

        step_by_lead: dict[int, int] = {}
        for ti, vt in enumerate(valid_times):
            lsec = (vt - ref_ts).total_seconds()
            if lsec >= 0 and lsec % 3600 == 0:
                step_by_lead[int(round(lsec / 3600.0))] = ti

        slats, slons = stations_df["latitude"].to_numpy(dtype=np.float64), stations_df["longitude"].to_numpy(dtype=np.float64)
        iy: np.ndarray | None = None
        ix: np.ndarray | None = None
        icon_idx: np.ndarray | None = None

        if is_icon_native:
            cache_k = _station_coords_sha256(slats, slons)
            if cache_k not in _ICON_OM_GRID_CACHE:
                from omfiles import OmFileReader
                r_coord = request_with_retry(sess, "GET", f"{OPEN_METEO_S3_HTTP_BASE}/data/dwd_icon_global_native/static/coordinates.om", timeout=(20.0, 90.0), max_attempts=2)
                if r_coord.error_reason != "ok" or not r_coord.content:
                    raise RuntimeError(f"ICON coordinates.om fetch failed: {r_coord.error_reason}")
                with tempfile.NamedTemporaryFile(suffix=".om", delete=True) as tf:
                    tf.write(r_coord.content); tf.flush()
                    rc = OmFileReader(tf.name)
                    lat_c = np.asarray(rc.get_child_by_index(0)[:], dtype=np.float64).ravel()
                    lon_c = np.asarray(rc.get_child_by_index(1)[:], dtype=np.float64).ravel()
                _ICON_OM_GRID_CACHE[cache_k] = _nearest_unstructured_indices(lat_c, lon_c, slats, slons)
            icon_idx = _ICON_OM_GRID_CACHE[cache_k]
        else:
            import fsspec
            from omfiles import OmFileReader
            lat_min, lon_min, lat_max, lon_max = _parse_om_bbox(str(meta.get("crs_wkt", "")))
            local_fs = fsspec.filesystem("s3", anon=True)
            rd_probe = OmFileReader.from_fsspec(local_fs, f"openmeteo/{run_prefix}/temperature_2m.om")
            nlat, nlon = int(rd_probe.shape[0]), int(rd_probe.shape[1])
            lats_asc, lons_asc = np.linspace(lat_min, lat_max, nlat), np.linspace(lon_min, lon_max, nlon)
            iy = np.argmin(np.abs(lats_asc[:, None] - slats[None, :]), axis=0)
            ix = np.argmin(np.abs(lons_asc[:, None] - slons[None, :]), axis=0)

        t2_mat = _read_openmeteo_s3_points(f"{run_prefix}/temperature_2m.om", iy=iy, ix=ix, icon_idx=icon_idx, max_workers=max_workers)
        first_seen = max(rec_meta.wall_clock_seen_utc, rec_head.wall_clock_seen_utc, utc_now())
        times: dict[str, PayloadArrival] = {"2t": (upstream_lm, first_seen)}
        aux_mats: dict[str, np.ndarray] = {}
        for aux_key, om_file in (("10u", "wind_u_component_10m.om"), ("10v", "wind_v_component_10m.om")):
            rh_head = request_with_retry(sess, "HEAD", f"{OPEN_METEO_S3_HTTP_BASE}/{run_prefix}/{om_file}", timeout=(10.0, 15.0), max_attempts=1)
            if rh_head.error_reason != "ok":
                continue
            try:
                aux_mats[aux_key] = _read_openmeteo_s3_points(f"{run_prefix}/{om_file}", iy=iy, ix=ix, icon_idx=icon_idx, max_workers=max_workers)
                times[aux_key] = (parse_http_last_modified(rh_head.headers.get("Last-Modified")), max(rh_head.wall_clock_seen_utc, utc_now()))
            except Exception:
                continue

        done = utc_now()
        dfs: list[pd.DataFrame] = []
        for lh in clean_leads:
            ti = step_by_lead.get(int(lh))
            if lh > max_supported_lead or ti is None or ti >= t2_mat.shape[1]:
                reason = "lead_unsupported" if lh > max_supported_lead else "http_404_not_published"
                dfs.append(_om_rows(lh, upstream_lm=upstream_lm, first_seen=first_seen, fetch_done=done, missing_reason=reason))
                continue
            available = {k: mat[:, ti] for k, mat in aux_mats.items() if ti < mat.shape[1]}
            lead_times = {k: t for k, t in times.items() if k == "2t" or k in available}
            t2v = t2_mat[:, ti]
            t2v = np.where((t2v >= -95.0) & (t2v <= 65.0), t2v, np.nan)
            dfs.append(_om_rows(lh, upstream_lm=upstream_lm, first_seen=first_seen, fetch_done=done, missing_reason="ok", group_arrivals=payload_group_arrivals(lead_times), t2m_c=t2v, u10_ms=available.get("10u"), v10_ms=available.get("10v")))
        return pd.concat(dfs, axis=0, ignore_index=True) if dfs else empty_df_for_schema(LIVE_FORECASTS_V2_SCHEMA)
    except Exception:
        done = utc_now()
        return pd.concat([_build_rows_for_lead(stations_df=stations_df, model_name=model_name, model_short=model_short, provenance_class="official_raw_nwp", init_ts=init_ts, lead_h=lh, upstream_lm=pd.NaT, first_seen=done, fetch_done=done, missing_reason="lead_unsupported" if lh > max_supported_lead else "decode_error", source="OPEN_METEO_S3_DATA_RUN", source_url=t2m_url) for lh in clean_leads], axis=0, ignore_index=True)
    finally:
        if own_sess:
            sess.close()


def fetch_cma_grapes_global(
    stations_df: pd.DataFrame, init_utc: pd.Timestamp | str, leads: Sequence[int], *,
    max_workers: int = MAX_HTTP_THREADS, session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch CMA GRAPES Global via anonymous Open-Meteo S3 `.om` (`lead_h > 120 -> lead_unsupported`)."""
    return _fetch_openmeteo_s3_model(stations_df, to_utc_ns(init_utc), leads, model_name="cma_grapes_global", model_short="CMA", s3_prefix="cma_grapes_global", is_icon_native=False, max_supported_lead=120, max_workers=max_workers, session=session)


def fetch_dwd_icon_global(
    stations_df: pd.DataFrame, init_utc: pd.Timestamp | str, leads: Sequence[int], *,
    max_workers: int = MAX_HTTP_THREADS, session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch DWD ICON Global via official DWD v1 REST (primary, ~24h retention) + Open-Meteo S3 `.om` failover."""
    init_ts = to_utc_ns(init_utc)
    run_iso = f"{init_ts.strftime('%Y-%m-%dT%H')}%3A00"
    own_sess = session is None
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=max_workers)
    clean_leads = sorted({int(x) for x in leads})
    _om_fb = lambda: _fetch_openmeteo_s3_model(stations_df, init_ts, clean_leads, model_name="dwd_icon_global", model_short="ICON", s3_prefix="dwd_icon_global_native", is_icon_native=True, max_supported_lead=180, max_workers=max_workers, session=sess)

    try:
        # Quick HEAD check on DWD v1 static CLAT to see if cycle is within DWD's ~24h retention window
        probe_url = f"{DWD_V1_BASE}/icon/p/T_2M/r/{run_iso}/s/PT{clean_leads[0]:03d}H00M.grib2"
        rec_p = request_with_retry(sess, "HEAD", probe_url, timeout=(10.0, 20.0), max_attempts=1)
        if rec_p.error_reason != "ok":
            # Fall back seamlessly to Open-Meteo S3 anonymous native archive (`2026-12-21..25`)
            return _om_fb()

        slats = stations_df["latitude"].to_numpy(dtype=np.float64)
        slons = stations_df["longitude"].to_numpy(dtype=np.float64)
        cache_key = f"{init_ts.strftime('%Y%m%d%H')}_{_station_coords_sha256(slats, slons)}"
        if cache_key not in _ICON_V1_GRID_CACHE:
            def _get_static(param: str) -> np.ndarray:
                u = f"{DWD_V1_BASE}/icon/p/{param}/r/{run_iso}/s/PT000H00M.grib2"
                r = request_with_retry(sess, "GET", u, timeout=(12.0, 60.0), max_attempts=2)
                if r.error_reason != "ok" or not r.content:
                    raise RuntimeError(f"ICON v1 static {param} failed: {r.error_reason}")
                return _decode_unstructured_grib2_safe(split_grib2_messages(r.content)[0])[0]
            clat, clon, hsurf = _get_static("CLAT"), _get_static("CLON"), _get_static("HSURF")
            idx = _nearest_unstructured_indices(clat, clon, slats, slons)
            _ICON_V1_GRID_CACHE[cache_key] = (idx, hsurf[idx])

        icon_idx, hsurf_stns = _ICON_V1_GRID_CACHE[cache_key]
        params_map = [("2t", "T_2M", True), ("10u", "U_10M", False), ("10v", "V_10M", False), ("rh", "RELHUM_2M", False)]
        _ic_rows = lambda lh, t2u, **kw: _build_rows_for_lead(stations_df=stations_df, model_name="dwd_icon_global", model_short="ICON", provenance_class="official_raw_nwp", init_ts=init_ts, lead_h=lh, source="DWD_OPENDATA_V1", source_url=t2u, grid_elev=hsurf_stns, **kw)
        dfs: list[pd.DataFrame] = []
        for lh in clean_leads:
            step_str = f"PT{int(lh):03d}H00M"
            t2_url = f"{DWD_V1_BASE}/icon/p/T_2M/r/{run_iso}/s/{step_str}.grib2"
            if not (0 <= lh <= 180 and (lh <= 78 or lh % 3 == 0)):
                now = utc_now()
                dfs.append(_ic_rows(lh, t2_url, upstream_lm=pd.NaT, first_seen=now, fetch_done=now, missing_reason="lead_unsupported"))
                continue
            vals_d, times, fail_reason = {}, {}, None
            for k, p_name, req in params_map:
                u = f"{DWD_V1_BASE}/icon/p/{p_name}/r/{run_iso}/s/{step_str}.grib2"
                r = request_with_retry(sess, "GET", u, timeout=(12.0, 60.0), max_attempts=2)
                if r.error_reason != "ok" or not r.content:
                    if req: fail_reason = r.error_reason; break
                    continue
                try:
                    arr, _meta = _decode_unstructured_grib2_safe(split_grib2_messages(r.content)[0])
                    vals_d[k] = arr[icon_idx]
                    times[k] = parse_http_last_modified(r.headers.get("Last-Modified")), r.wall_clock_seen_utc
                except Exception:
                    if req: fail_reason = "decode_error"; break
            done = utc_now()
            lm_ts, first_seen = times.get("2t", (pd.NaT, done))
            if fail_reason is not None or "2t" not in vals_d:
                dfs.append(_ic_rows(lh, t2_url, upstream_lm=lm_ts, first_seen=first_seen, fetch_done=done, missing_reason=fail_reason or "decode_error"))
            else:
                dfs.append(_ic_rows(lh, t2_url, upstream_lm=lm_ts, first_seen=first_seen, fetch_done=done, missing_reason="ok", group_arrivals=payload_group_arrivals(times), t2m_c=vals_d["2t"] - 273.15, rh_pct=np.clip(vals_d["rh"], 0.0, 100.0) if "rh" in vals_d else None, u10_ms=vals_d.get("10u"), v10_ms=vals_d.get("10v")))
        return pd.concat(dfs, axis=0, ignore_index=True) if dfs else empty_df_for_schema(LIVE_FORECASTS_V2_SCHEMA)
    except Exception:
        return _om_fb()
    finally:
        if own_sess:
            sess.close()


# 3. Unified Cycle Harvest Orchestrator (with Extrema Sub-Steps & Bounded Polling)


def import_m4_cached_forecasts(m4_parquet_path: Path | str, *, cycles_utc: Sequence[pd.Timestamp | str] | None = None, models_filter: Sequence[str] | None = None) -> pd.DataFrame:
    """Read-only import of M4 `live_official_pp_forecasts.parquet` (preserving exact original timestamps)."""
    p = Path(m4_parquet_path)
    if not p.is_file():
        return empty_df_for_schema(LIVE_FORECASTS_V2_SCHEMA)
    df = pd.read_parquet(p)
    df["forecast_init_time_utc"] = to_utc_ns(df["forecast_init_time_utc"])
    if cycles_utc is not None:
        cset = {to_utc_ns(c) for c in cycles_utc}
        # Also include paired causal MOSMIX cycles (init - 3h)
        mos_set = {pair_mosmix_cycle_for_init(c) for c in cset if c.hour in (0, 12)}
        df = df.loc[df["forecast_init_time_utc"].isin(cset | mos_set)].copy()
    if not df.empty and "model_name" in df.columns:
        cm = df["model_name"].map(canonical_model_name)
        lc = cm.eq("naefs_bc_geavg") & (
            (df["fc_t2m_spread_c"].notna() if "fc_t2m_spread_c" in df else False)
            | (df["fc_wind_err_est_ms"].notna() if "fc_wind_err_est_ms" in df else False)
        )
        if lc.any():
            pks = ["station_id", "forecast_init_time_utc", "forecast_lead_hours"]
            ex = df.loc[cm.eq("naefs_bc_gespr"), pks] if cm.eq("naefs_bc_gespr").any() else pd.DataFrame(columns=pks)
            exk = set(zip(ex["station_id"].astype(str), ex["forecast_init_time_utc"], pd.to_numeric(ex["forecast_lead_hours"], errors="coerce")))
            sr = df.loc[lc].copy()
            sr = sr.loc[[(str(s), t, float(h)) not in exk for s, t, h in zip(sr["station_id"], sr["forecast_init_time_utc"], pd.to_numeric(sr["forecast_lead_hours"], errors="coerce"))]].copy()
            if not sr.empty:
                sr["model_name"], sr["is_spread"] = "naefs_bc_gespr", True
                if "model_short" in sr: sr["model_short"] = "NAEFS_GESPR"
                spr_cols = {"fc_t2m_spread_c", "fc_wind_err_est_ms"}
                for gcols in FORECAST_FIELD_GROUPS.values():
                    for c in gcols:
                        if c not in spr_cols and c in sr:
                            sr[c] = None if c == "extrema_method" else (pd.NA if c == "fc_extrema_window_hours" else np.nan)
                for g in ("aux", "extrema"):
                    for s in ("upstream_lm_utc", "first_seen_utc", "effective_avail_utc"):
                        if f"{g}_{s}" in sr: sr[f"{g}_{s}"] = pd.NaT
                    if f"{g}_availability_tier" in sr: sr[f"{g}_availability_tier"] = None
                for g, sc_col in (("t2m", "fc_t2m_spread_c"), ("wind", "fc_wind_err_est_ms")):
                    miss = sr[sc_col].isna() if sc_col in sr else pd.Series(True, index=sr.index)
                    if miss.any():
                        for s in ("upstream_lm_utc", "first_seen_utc", "effective_avail_utc"):
                            if f"{g}_{s}" in sr: sr.loc[miss, f"{g}_{s}"] = pd.NaT
                        if f"{g}_availability_tier" in sr: sr.loc[miss, f"{g}_availability_tier"] = None
            for c in ("fc_t2m_spread_c", "fc_wind_err_est_ms"):
                if c in df: df.loc[lc, c] = np.nan
            if "is_spread" in df: df.loc[lc, "is_spread"] = False
            if not sr.empty: df = pd.concat([df, sr], axis=0, ignore_index=True)
    if models_filter is not None:
        df = df.loc[df["model_name"].map(canonical_model_name).isin({canonical_model_name(m) for m in models_filter})].copy()
    return normalize_live_forecasts_v2_df(df)


def collect_cycle_forecasts_v2(
    init_utc: pd.Timestamp | str, *, paths: PathConfig | None = None, stations_df: pd.DataFrame | None = None,
    leads: Sequence[int] = DEFAULT_LEADS_V2, extrema_leads: Sequence[int] = DEFAULT_EXTREMA_LEADS_V2,
    models: Sequence[str] | str = "all", include_open_meteo_class4: bool = False,
    import_m4_cache_if_available: bool = False, include_ifs_0p1_ens: bool = False, include_ens_wind: bool = False,
    poll_until_utc: pd.Timestamp | str | None = None, poll_interval_s: float = 90.0, max_poll_s: float | None = None,
    max_workers: int = MAX_HTTP_THREADS, resume: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Harvest forecasts for one `00Z`/`12Z` cycle across official PP + raw NWP + 24h extrema sub-steps.

    The report's `poll_deadline_utc` is the exclusive stop for starting fetches, 120s before
    the earlier of `poll_until_utc` and start + `max_poll_s`. An in-flight batch is always
    saved, even if it finishes inside that buffer. Without a deadline only one pass runs.
    """
    poll_deadline = to_utc_ns(poll_until_utc) if poll_until_utc is not None else None
    if max_poll_s is not None and float(max_poll_s) > 0:
        cap_dl = utc_now() + pd.Timedelta(seconds=float(max_poll_s))
        poll_deadline = cap_dl if poll_deadline is None else min(poll_deadline, cap_dl)
    if poll_deadline is not None:
        poll_deadline -= pd.Timedelta(seconds=120)

    cfg = paths or resolve_paths()
    stns = stations_df if stations_df is not None else load_v2_stations(cfg)
    init_ts = to_utc_ns(init_utc)
    lead_list = sorted({int(x) for x in leads})
    ext_lead_list = sorted({int(x) for x in extrema_leads if int(x) >= 24})

    if isinstance(models, str):
        model_group = list(WAVE_MODEL_GROUPS.get(models.lower(), (models,)))
    else:
        model_group = list(models)

    # Optionally import read-only M4 cache first (useful for retroactive 2026-12-24..25 Open-Meteo 429 avoidance)
    cached_imported_rows = 0
    if import_m4_cache_if_available and cfg.m4_live_forecasts_parquet is not None and cfg.m4_live_forecasts_parquet.is_file():
        m4_df = import_m4_cached_forecasts(cfg.m4_live_forecasts_parquet, cycles_utc=[init_ts])
        if len(m4_df) > 0:
            _, _ = upsert_live_forecasts_v2(m4_df, cfg.live_forecasts_path)
            cached_imported_rows = int(len(m4_df))

    station_ids = set(stns["station_id"].astype(str)) if "station_id" in stns else set()
    mos_ids = station_ids
    if "dwd_mosmix_l" in model_group and len(stns):
        if "is_mosmix_exact" in stns:
            mos_ids = set(stns.loc[stns["is_mosmix_exact"].fillna(False), "station_id"].astype(str))
        elif {"station_id", "latitude", "longitude"} <= set(stns):
            matched = match_stations_to_mosmix(stns, available_wmos=set(MOSMIX_24_EXACT_WMO_IDS))
            mos_ids = set(matched["station_id"].astype(str))

    # Read just the coverage columns once. Subsequent passes use the committed upsert result.
    current = None
    if resume and cfg.live_forecasts_path.is_file():
        import pyarrow.parquet as pq

        wanted_cols = [
            *LIVE_FORECASTS_V2_PK, "missing_reason", "forecast_t2m_c", "fc_t2m_spread_c", "is_spread",
            "fc_tmax_c", "fc_tmin_c",
            "fc_extrema_window_hours", "upstream_last_modified_utc", "t2m_upstream_lm_utc", "extrema_upstream_lm_utc",
            "extrema_first_seen_utc", "extrema_effective_avail_utc", "t2m_first_seen_utc", "wall_clock_first_seen_utc",
            "fc_wind_ms", "wind_first_seen_utc", "wind_upstream_lm_utc", "wind_effective_avail_utc",
            "wind_availability_tier", "availability_tier", "t2m_availability_tier", "extrema_availability_tier", "source", "n_members",
        ]
        avail_cols = set(pq.read_schema(cfg.live_forecasts_path).names)
        current = pd.read_parquet(cfg.live_forecasts_path, columns=[c for c in wanted_cols if c in avail_cols])
        if current["model_name"].isin(CANONICAL_MODEL_ALIASES).any():
            # Persist the migration even when no network work remains.
            current, _ = upsert_live_forecasts_v2(pd.DataFrame(), cfg.live_forecasts_path)
        current["forecast_init_time_utc"] = to_utc_ns(current["forecast_init_time_utc"])
        for ts_col in ("upstream_last_modified_utc", "t2m_upstream_lm_utc", "extrema_upstream_lm_utc"):
            if ts_col in current:
                current[ts_col] = to_utc_ns(current[ts_col])

    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS))
    sess = build_http_session(ipv4_only=False, pool_maxsize=workers)
    ipv4_sess = build_http_session(ipv4_only=True, pool_maxsize=2)

    attempt_num = 0
    last_valid_poll = last_successful_fetch = None
    stopped_reason = "deadline_reached"
    max_transient_retries = 3
    max_spread_transient_retries = 1
    max_spread_total_passes = max(2, len(lead_list) + max_spread_transient_retries)
    spread_deadline_safety_s = 10.0
    max_spread_pass_budget_s = 20.0
    transient_failures: dict[tuple[str, int], int] = {}
    deferred_spread_keys: set[tuple[str, int]] = set()
    spread_passes_used: dict[str, int] = {}
    spread_deferred_passes: dict[str, int] = {}
    pending_opt_spread_dfs: list[pd.DataFrame] = []

    def _is_deterministic_spread_error(
        reason: Any, *, http_status: int | None = None, deterministic_flag: bool | None = None
    ) -> bool:
        if deterministic_flag is not None:
            return bool(deterministic_flag)
        if http_status is not None:
            code = int(http_status)
            if 400 <= code < 500 and code not in (404, 408, 429):
                return True
            if code in (404, 408, 429) or code >= 500:
                return False
        r = str(reason or "").strip().lower()
        if r in {
            "decode_error",
            "invalid_coordinates",
            "http_400_bad_request",
            "http_401_unauthorized",
            "http_403_forbidden",
        }:
            return True
        if r.startswith("http_4") and not r.startswith(("http_404", "http_408", "http_429")):
            return True
        return False
    extrema_errors: list[dict[str, Any]] = []
    requested: dict[tuple[str, pd.Timestamp, bool], set[int]] = {}
    naefs_steps = {
        model: set(required_extrema_substeps_for_model(model, ext_lead_list))
        for model in ("naefs_bc_geavg", "naefs_bc_ge50pt")
    }
    all_wind_audits: list[dict[str, Any]] = []
    model_logs: dict[str, Any] = {}

    wind_required = {"ecmwf_aifs_ens_mean", "ecmwf_aifs_ens_cf"}
    if include_ens_wind:
        wind_required.add("ecmwf_ifs_0p1_ens_mean")

    def _wind_complete(frame: pd.DataFrame) -> pd.Series:
        if not {"fc_wind_ms", "wind_first_seen_utc"} <= set(frame):
            return pd.Series(False, index=frame.index)
        valid = np.isfinite(frame.fc_wind_ms) & frame.wind_first_seen_utc.notna()
        if poll_deadline is not None:
            for col in ("wind_upstream_lm_utc", "wind_effective_avail_utc"):
                if col not in frame:
                    return pd.Series(False, index=frame.index)
                valid &= frame[col].notna()
            if "wind_availability_tier" in frame:
                valid &= frame.wind_availability_tier.eq("live_wallclock_verified")
        return valid.fillna(False)

    def _buffered_spread_ok_leads(model_name: str, check_init: pd.Timestamp) -> set[int]:
        if not pending_opt_spread_dfs:
            return set()
        buf = pd.concat(pending_opt_spread_dfs, axis=0, ignore_index=True)
        if buf.empty or "fc_t2m_spread_c" not in buf:
            return set()
        mask = (
            buf["model_name"].eq(model_name)
            & to_utc_ns(buf["forecast_init_time_utc"]).eq(check_init)
            & buf["missing_reason"].eq("ok")
            & np.isfinite(pd.to_numeric(buf["fc_t2m_spread_c"], errors="coerce"))
        )
        if station_ids:
            mask &= buf["station_id"].astype(str).isin(station_ids)
        counts = buf.loc[mask].groupby("forecast_lead_hours")["station_id"].nunique()
        return {int(h) for h in counts.index[counts >= max(1, len(station_ids))]}

    def _existing_ok_leads(model_name: str, check_init: pd.Timestamp, *, require_extrema: bool = False) -> set[int]:
        buf_done = (
            _buffered_spread_ok_leads(model_name, check_init)
            if (not require_extrema and model_name in _SPREAD_MODELS)
            else set()
        )
        if current is None or current.empty:
            return buf_done
        mosmix = model_name == "dwd_mosmix_l"
        expected_ids = mos_ids if mosmix else station_ids
        expected_n = len(expected_ids)
        mask = (
            current["model_name"].eq(model_name)
            & current["forecast_init_time_utc"].eq(check_init)
            & current["missing_reason"].eq("ok")
        )
        if expected_ids:
            mask &= current["station_id"].isin(expected_ids)
        if require_extrema:
            mask &= valid_native_extrema(current.loc[mask]).reindex(current.index, fill_value=False)
        else:
            is_spread_model = model_name in _SPREAD_MODELS or (
                "is_spread" in current and bool(current.loc[mask, "is_spread"].fillna(False).astype(bool).any())
            )
            if is_spread_model:
                if "fc_t2m_spread_c" not in current:
                    return buf_done
                mask &= np.isfinite(current["fc_t2m_spread_c"])
            else:
                if "forecast_t2m_c" not in current:
                    return set()
                mask &= np.isfinite(current["forecast_t2m_c"])
            if model_name in wind_required:
                mask &= _wind_complete(current)
            if model_name in ENSEMBLE_MEMBER_COUNTS:
                if "n_members" not in current:
                    return set()
                mask &= current["n_members"].eq(ENSEMBLE_MEMBER_COUNTS[model_name]).fillna(False)
            if poll_deadline is not None and model_name in _ECMWF_AUTHORITATIVE_MODELS:
                lm_col = "t2m_upstream_lm_utc" if "t2m_upstream_lm_utc" in current else "upstream_last_modified_utc"
                if lm_col in current:
                    mask &= current[lm_col].notna()
                if "upstream_last_modified_utc" in current:
                    mask &= current["upstream_last_modified_utc"].notna()
        counts = current.loc[mask].groupby("forecast_lead_hours")["station_id"].nunique()
        return {int(h) for h in counts.index[counts >= max(1, expected_n)]} | buf_done

    def _deadline_exceeded(now: pd.Timestamp | None = None) -> bool:
        return poll_deadline is not None and (now if now is not None else utc_now()) >= poll_deadline

    def _pending_leads(
        model: str, leads: Sequence[int], *, require_extrema: bool = False, check_init: pd.Timestamp = init_ts,
    ) -> list[int]:
        if not leads or (model == "dwd_mosmix_l" and not mos_ids):
            return []
        requested[(model, check_init, require_extrema)] = set(leads)
        done = _existing_ok_leads(model, check_init, require_extrema=require_extrema) if resume else (
            _buffered_spread_ok_leads(model, check_init) if (not require_extrema and model in _SPREAD_MODELS) else set()
        )
        tf_key_prefix = f"{model}:extrema" if require_extrema else model
        is_spr = (not require_extrema) and (model in _SPREAD_MODELS)
        if is_spr and (
            spread_passes_used.get(model, 0) >= max_spread_total_passes
            or spread_deferred_passes.get(model, 0) >= max_spread_total_passes
        ):
            return []
        retry_cap = max_spread_transient_retries if is_spr else max_transient_retries
        pending = [
            lead for lead in leads
            if lead not in done and transient_failures.get((tf_key_prefix, lead), 0) <= retry_cap
        ]
        if is_spr and len(pending) > 1:
            # Prioritize previously deferred/unattempted leads ahead of attempted failures (B-03-R4-5).
            pending.sort(
                key=lambda h: (
                    0 if (model, int(h)) in deferred_spread_keys else 1,
                    transient_failures.get((model, int(h)), 0),
                    int(h),
                )
            )
        return pending

    def _record_response(
        frame: pd.DataFrame,
        points: Mapping[str, Sequence[int]],
        blocks: Mapping[str, Sequence[int]],
        batch_parts: list[pd.DataFrame],
        ext_step_errors: dict[tuple[str, int], str],
        missing_responses: set[tuple[str, int]],
        cycle: pd.Timestamp = init_ts,
    ) -> None:
        """Check every requested product, step and station, including omitted rows."""
        rows = normalize_live_forecasts_v2_df(frame)
        if not rows.empty:
            batch_parts.append(rows)
        groups = rows.loc[rows.forecast_init_time_utc.eq(cycle)].groupby(
            ["model_name", "forecast_lead_hours"], sort=False,
        )
        for model in dict.fromkeys([*points, *blocks]):
            ids = mos_ids if model == "dwd_mosmix_l" else station_ids
            main = set(points.get(model, ()))
            native = set(blocks.get(model, ()))
            for step in sorted(main | native):
                key = (model, step)
                block = groups.get_group(key) if key in groups.indices else rows.iloc[:0]
                block = block.loc[block.station_id.isin(ids)]
                missing = not ids.issubset(block.station_id)
                ok = block.missing_reason.eq("ok")
                is_spread_model = model in _SPREAD_MODELS or (
                    "is_spread" in block and bool(block["is_spread"].fillna(False).astype(bool).any())
                )
                val_series = block.fc_t2m_spread_c if is_spread_model else block.forecast_t2m_c
                if step in main and (
                    missing or (ok & ~np.isfinite(val_series)).any()
                    or block.missing_reason.isin({"decode_error", "incomplete_ensemble"}).any()
                    or (model in wind_required and (ok & ~_wind_complete(block)).any())
                    or (model in ENSEMBLE_MEMBER_COUNTS and
                        (ok & ~block.n_members.eq(ENSEMBLE_MEMBER_COUNTS[model]).fillna(False)).any())
                    or (model == "dwd_mosmix_l" and not ok.all())
                ):
                    missing_responses.add(key)

                if step not in native and model not in naefs_steps:
                    continue
                errors = frame.attrs.get("step_errors") or {}
                reason = errors.get(key, errors.get(step))
                valid = valid_native_extrema(block)
                pair = np.isfinite(block[["fc_tmax_c", "fc_tmin_c"]])
                evidence = pair.any(axis=1) | block.fc_extrema_window_hours.notna()
                if model in naefs_steps and (reason or (ok & evidence & ~valid).any()):
                    naefs_steps[model].add(step)
                    requested.setdefault((model, cycle, True), set()).add(step)
                    native.add(step)
                if step not in native:
                    continue
                if not reason and not ok.all():
                    reason = str(block.loc[~ok, "missing_reason"].iloc[0])
                if not reason and (missing or not pair.all().all()):
                    reason = "partial_extrema"
                if not reason and not valid.all():
                    expected = _expected_native_extrema_window(model, step)
                    reason = ("invalid_extrema_group" if block.fc_extrema_window_hours.eq(expected).fillna(False).all()
                              else "invalid_extrema_window")
                if reason:
                    ext_step_errors[key] = str(reason)

    def _collect_point_batch(
        batch_parts: list[pd.DataFrame], ext_step_errors: dict[tuple[str, int], str],
        missing_responses: set[tuple[str, int]],
    ) -> None:
        """Collect ALL requested point models (Steps 1–9) strictly BEFORE point persistence & optional SPR."""

        def record_response(
            frame: pd.DataFrame, points: Mapping[str, Sequence[int]],
            blocks: Mapping[str, Sequence[int]], cycle: pd.Timestamp = init_ts,
        ) -> None:
            _record_response(frame, points, blocks, batch_parts, ext_step_errors, missing_responses, cycle=cycle)

        # 1. DWD MOSMIX_L (causal cycle init - 3h; single <10KB KMZ per station covers all 247h incl. 12h TX/TN!)
        if "dwd_mosmix_l" in model_group and init_ts.hour in (0, 12):
            mos_cycle = pair_mosmix_cycle_for_init(init_ts)
            # MOSMIX leads are relative to the paired cycle three hours before init.
            anchors = {h for lead in ext_lead_list for h in (lead - 12, lead)}
            main_mos = _pending_leads("dwd_mosmix_l", [h + 3 for h in lead_list], check_init=mos_cycle)
            ext_mos = _pending_leads("dwd_mosmix_l", [h + 3 for h in anchors], check_init=mos_cycle, require_extrema=True)
            mos_valid_times = [mos_cycle + pd.Timedelta(hours=h) for h in sorted(set(main_mos) | set(ext_mos))]
            if mos_valid_times:
                if _deadline_exceeded(): return
                try:
                    df_mos = fetch_dwd_mosmix(stns, cycle_utc=mos_cycle, valid_times_utc=mos_valid_times, include_prefix_matches=False, available_wmos=MOSMIX_24_EXACT_WMO_IDS, max_workers=workers, session=sess)
                except Exception as exc:
                    model_logs["dwd_mosmix_l"] = {"error": str(exc)}
                    df_mos = pd.DataFrame()
                    reason = "timeout" if isinstance(exc, (TimeoutError, requests.Timeout)) else "network_error"
                    df_mos.attrs["step_errors"] = dict.fromkeys(ext_mos, reason)
                else:
                    model_logs["dwd_mosmix_l"] = {"rows": int(len(df_mos)), "mos_cycle": format_utc_iso(mos_cycle)}
                record_response(df_mos, {"dwd_mosmix_l": main_mos}, {"dwd_mosmix_l": ext_mos}, mos_cycle)

        # 2. Raw NWP point comparators. IFS and GFS have a second, independent extrema fetch.
        #    (Optional diagnostic `noaa_gefs_spr` runs strictly AFTER ALL point models persist to disk.)
        for rm in ("ecmwf_aifs_single", "ecmwf_ifs_hres", "noaa_gfs", "noaa_gefs_avg"):
            if rm not in model_group: continue
            sub_steps = required_extrema_substeps_for_model(rm, ext_lead_list)
            native = rm in ("ecmwf_ifs_hres", "noaa_gfs")
            main = lead_list if native else sorted(set(lead_list) | set(sub_steps))
            want_main = _pending_leads(rm, main)
            if want_main:
                if _deadline_exceeded(): return
                df_r = fetch_raw_nwp_comparators(stns, init_ts, want_main, models=(rm,), max_workers=workers, session=sess)
                if len(df_r) > 0: batch_parts.append(normalize_live_forecasts_v2_df(df_r))
            if not native:
                model_logs[rm] = {"leads_queried": want_main}; continue
            model_logs[rm] = {"main_queried": want_main}
            want_ext = _pending_leads(rm, sub_steps, require_extrema=True)
            if want_ext:
                if _deadline_exceeded(): return
                df_ext = fetch_ifs_extrema_steps(stns, init_ts, want_ext, resolution="0p25", max_workers=workers, session=sess) if rm == "ecmwf_ifs_hres" else fetch_gfs_extrema_blocks(stns, init_ts, want_ext, max_workers=workers, session=sess)
                record_response(df_ext, {}, {rm: want_ext})
            model_logs[rm]["extrema_steps_queried" if rm == "ecmwf_ifs_hres" else "extrema_blocks_queried"] = want_ext

        # 3–5. Standalone models include intermediate leads for discrete extrema.
        for model, fetch in (("noaa_aigfs", fetch_noaa_aigfs), ("dwd_icon_global", fetch_dwd_icon_global), ("cma_grapes_global", fetch_cma_grapes_global)):
            if model not in model_group: continue
            sub_steps = required_extrema_substeps_for_model(model, ext_lead_list)
            want_l = _pending_leads(model, sorted(set(lead_list) | set(sub_steps)))
            if want_l:
                if _deadline_exceeded(): return
                frame = fetch(stns, init_ts, want_l, max_workers=workers, session=sess)
                if len(frame) > 0: batch_parts.append(frame)
            model_logs[model] = {"leads_queried": want_l}

        # 6. NAEFS point products share a request batch, never a completion flag.
        # NOMADS and the archive name the median (gemed) ge50pt.
        if "naefs_bc" in model_group:
            pending, point_steps, native_steps = {}, {}, {}
            for model, steps in naefs_steps.items():
                native_steps[model] = set(_pending_leads(model, sorted(steps), require_extrema=True))
                point_steps[model] = set(_pending_leads(model, lead_list))
                pending[model] = point_steps[model] | native_steps[model]
            mean, median = pending["naefs_bc_geavg"], pending["naefs_bc_ge50pt"]
            # Optional `naefs_bc_gespr` is decoupled into Phase B so spread stalls/timestamps
            # can NEVER block or alter `naefs_bc_geavg` point availability provenance (B-03-R4-4).
            for leads_nf, stats in ((mean & median, ("geavg", "ge50pt")), (mean - median, ("geavg",)), (median - mean, ("ge50pt",))):
                if not leads_nf: continue
                if _deadline_exceeded(): return
                frame = fetch_naefs_bc(stns, init_ts, sorted(leads_nf), stats=stats, max_workers=workers, session=sess)
                record_response(frame, {m: sorted(w & leads_nf) for m, w in point_steps.items()}, {m: sorted(w & leads_nf) for m, w in native_steps.items()})
            model_logs["naefs_bc"] = {"leads_queried": sorted(mean | median)}

        # 7. Official High-Res: ECMWF IFS 0.1° HRES (+ optional 3h/6h extrema steps)
        if "ecmwf_ifs_0p1" in model_group:
            hres, ens = "ecmwf_ifs_0p1_hres", "ecmwf_ifs_0p1_ens_mean"
            want_main = _pending_leads(hres, lead_list)
            want_ens = _pending_leads(ens, lead_list) if include_ifs_0p1_ens else []
            query = sorted(set(want_main) | set(want_ens))
            if query:
                if _deadline_exceeded(): return
                df_i01 = fetch_ecmwf_ifs_0p1(stns, init_ts, query, include_ens=bool(want_ens), fetch_orography=False, expected_pf_members=IFS_0P1_ENS_EXPECTED_PF_MEMBERS, include_ens_wind=include_ens_wind, max_workers=workers, session=sess)
                record_response(df_i01, {hres: want_main, ens: want_ens}, {})
            model_logs["ecmwf_ifs_0p1"] = {"main_queried": want_main, "ens_queried": want_ens}
            # At the full cutoff (+10h), the 24h target includes already-valid 3/6/9h steps.
            # The 12Z 36h target starts at step 15 and is usable in full.
            i01_ext = [L for L in ext_lead_list if L >= 36]
            sub_s = required_extrema_substeps_for_model("ecmwf_ifs_0p1_hres", i01_ext) if i01_ext else []
            want_ext = _pending_leads("ecmwf_ifs_0p1_hres", sub_s, require_extrema=True)
            if want_ext:
                if _deadline_exceeded(): return
                df_i01x = fetch_ifs_extrema_steps(stns, init_ts, want_ext, resolution="0p1", max_workers=workers, session=sess)
                record_response(df_i01x, {}, {hres: want_ext})
            model_logs["ecmwf_ifs_0p1"]["extrema_steps_queried"] = want_ext

        # 8. Official AI Ensemble: ECMWF AIFS-ENS (51 members x 3 fields -> query canonical leads for fast CI budget)
        if "ecmwf_aifs_ens" in model_group:
            mean, control = "ecmwf_aifs_ens_mean", "ecmwf_aifs_ens_cf"
            want_mean, want_cf = _pending_leads(mean, lead_list), _pending_leads(control, lead_list)
            want_l = sorted(set(want_mean) | set(want_cf))
            if want_l:
                if _deadline_exceeded(): return
                df_ae = fetch_ecmwf_aifs_ens(stns, init_ts, want_l, fetch_orography=False, max_workers=workers, session=sess, expected_pf_members=AIFS_ENS_EXPECTED_PF_MEMBERS)
                record_response(df_ae, {mean: want_mean, control: want_cf}, {})
            model_logs["ecmwf_aifs_ens"] = {"leads_queried": want_l}

        # 9. Strictly Segregated Class-4 Open-Meteo DEM Ref (non-fatal on HTTP 429!)
        #    Runs inside the point batch strictly BEFORE optional `noaa_gefs_spr` (B-03-R3-2).
        if include_open_meteo_class4:
            by_leads: dict[tuple[int, ...], list[str]] = {}
            for name in OPEN_METEO_DEFAULT_MODELS:
                wanted = _pending_leads(f"open_meteo_dem_{name}", lead_list)
                if wanted: by_leads.setdefault(tuple(wanted), []).append(name)
            for leads_om, names in by_leads.items():
                if _deadline_exceeded(): return
                try: df_om = fetch_open_meteo_dem_ref(stns, init_ts, list(leads_om), models=names, session=ipv4_sess)
                except Exception as exc: model_logs["open_meteo_dem_ref"] = {"non_fatal_error": str(exc)}; df_om = pd.DataFrame()
                else: model_logs["open_meteo_dem_ref"] = {"rows": int(len(df_om)), "reasons": sorted(set(df_om["missing_reason"].astype(str))) if len(df_om) else []}
                record_response(df_om, {f"open_meteo_dem_{m}": leads_om for m in names}, {})

    def _collect_optional_spread_batch(
        spr_parts: list[pd.DataFrame],
        ext_step_errors: dict[tuple[str, int], str],
        missing_responses: set[tuple[str, int]],
        spr_http_statuses: dict[tuple[str, int], int],
        spr_det_flags: dict[tuple[str, int], bool],
        spr_deferred_this_pass: set[tuple[str, int]],
        *,
        next_point_poll_utc: pd.Timestamp | None = None,
        has_pending_point_work: bool = False,
    ) -> pd.Timestamp | None:
        """Step 10: Optional GEFS/NAEFS spread strictly after point persistence under fair, cancellable deadlines."""
        active = [m for m in ("noaa_gefs_spr", "naefs_bc_gespr") if m in model_group]
        if not active:
            return None
        pending_by_model = {rm: _pending_leads(rm, lead_list) for rm in active}
        pending_models = [rm for rm in active if pending_by_model[rm]]
        if not pending_models:
            for rm in active:
                model_logs[rm] = {"leads_queried": []}
            return None
        if _deadline_exceeded():
            return None
        spr_now = utc_now()
        if poll_deadline is not None:
            hard_cap = float((poll_deadline - spr_now).total_seconds()) - spread_deadline_safety_s
            if has_pending_point_work and next_point_poll_utc is not None:
                hard_cap = min(hard_cap, float((next_point_poll_utc - spr_now).total_seconds()))
            spr_budget_s = min(max_spread_pass_budget_s, hard_cap)
        else:
            spr_budget_s = max_spread_pass_budget_s
        if spr_budget_s < 0.001:
            for rm in active:
                model_logs[rm] = {"leads_queried": [], "skipped_reason": "deadline_safety_margin"}
            return None
        spr_deadline = spr_now + pd.Timedelta(seconds=spr_budget_s)

        # Rotate & balance model order so one stalling spread product never starves another (B-03-R5-5).
        rot = (attempt_num - 1) % len(pending_models)
        ordered_models = pending_models[rot:] + pending_models[:rot]
        ordered_models.sort(key=lambda m: spread_passes_used.get(m, 0))
        for rm in active:
            if rm not in pending_models:
                model_logs[rm] = {"leads_queried": []}

        for m_idx, rm in enumerate(ordered_models):
            want_spr = pending_by_model[rm]
            now_m = utc_now()
            rem_pass = float((spr_deadline - now_m).total_seconds())
            if rem_pass < 0.001:
                model_logs[rm] = {"leads_queried": [], "skipped_reason": "spread_budget_exhausted"}
                spr_deferred_this_pass.update((rm, int(s)) for s in want_spr)
                spread_deferred_passes[rm] = spread_deferred_passes.get(rm, 0) + 1
                continue
            rem_models = len(ordered_models) - m_idx
            model_budget_s = rem_pass / float(rem_models)
            model_deadline = now_m + pd.Timedelta(seconds=model_budget_s)
            try:
                # Pass session=None so optional workers manage private sessions without racing shared `sess.close()`.
                if rm == "noaa_gefs_spr":
                    df_spr = fetch_raw_nwp_comparators(
                        stns, init_ts, want_spr, models=(rm,), max_workers=workers, session=None, deadline_utc=model_deadline
                    )
                else:
                    df_spr = fetch_naefs_bc(
                        stns, init_ts, want_spr, stats=("gespr",), max_workers=workers, session=None, deadline_utc=model_deadline
                    )
                for k, v in (df_spr.attrs.get("lead_http_statuses") or {}).items():
                    if v is not None:
                        spr_http_statuses[(str(k[0]), int(k[1]))] = int(v)
                for k, v in (df_spr.attrs.get("lead_deterministic_error") or {}).items():
                    spr_det_flags[(str(k[0]), int(k[1]))] = bool(v)
                raw_def = {(str(k[0]), int(k[1])) for k in (df_spr.attrs.get("deferred_leads") or ())}
                spr_deferred_this_pass.update(raw_def)

                # Per-row late `"ok"` downgrade preserves timely sibling leads/models cleanly (R5-CHL2-P0-01).
                if not df_spr.empty:
                    eff_dl = min(model_deadline, spr_deadline)
                    if "wall_clock_first_seen_utc" in df_spr:
                        sc = to_utc_ns(df_spr["wall_clock_first_seen_utc"])
                        late_ok = df_spr["missing_reason"].eq("ok") & (sc.isna() | sc.gt(eff_dl) | (sc.ge(poll_deadline) if poll_deadline is not None else False))
                    else:
                        nc = utc_now()
                        late_ok = df_spr["missing_reason"].eq("ok") if (nc > eff_dl or (poll_deadline is not None and nc >= poll_deadline)) else pd.Series(False, index=df_spr.index)
                    if late_ok.any():
                        df_spr = df_spr.copy()
                        df_spr.loc[late_ok, ["missing_reason", "availability_tier"]] = ["timeout", "live_unavailable"]
                        for c in ("fc_t2m_spread_c", "fc_wind_err_est_ms"):
                            if c in df_spr: df_spr.loc[late_ok, c] = np.nan
                        for c in ("upstream_last_modified_utc", "t2m_upstream_lm_utc", "t2m_first_seen_utc"):
                            if c in df_spr: df_spr.loc[late_ok, c] = pd.NaT
                        if "t2m_availability_tier" in df_spr: df_spr.loc[late_ok, "t2m_availability_tier"] = None

                attempted = [h for h in want_spr if (rm, int(h)) not in raw_def]
                if attempted: spread_passes_used[rm] = spread_passes_used.get(rm, 0) + 1
                else: spread_deferred_passes[rm] = spread_deferred_passes.get(rm, 0) + 1
                df_keep = df_spr.loc[~df_spr["forecast_lead_hours"].astype(int).isin({h for _, h in raw_def})] if (not df_spr.empty and raw_def) else df_spr
                if attempted:
                    # O(1) raw-row inspection ONLY during polling; defer normalize/clamp/upsert post-loop (B-R6 P0-03).
                    if df_keep is None or df_keep.empty:
                        missing_responses.update((rm, int(s)) for s in attempted)
                    else:
                        spr_parts.append(df_keep)
                        mc = df_keep["model_name"].astype(str) if "model_name" in df_keep else pd.Series("", index=df_keep.index)
                        cc = to_utc_ns(df_keep["forecast_init_time_utc"]) if "forecast_init_time_utc" in df_keep else pd.Series(pd.NaT, index=df_keep.index)
                        lc2 = pd.to_numeric(df_keep["forecast_lead_hours"], errors="coerce") if "forecast_lead_hours" in df_keep else pd.Series(np.nan, index=df_keep.index)
                        sc2 = df_keep["station_id"].astype(str) if "station_id" in df_keep else pd.Series("", index=df_keep.index)
                        rc2 = df_keep["missing_reason"].astype(str) if "missing_reason" in df_keep else pd.Series("", index=df_keep.index)
                        vc2 = pd.to_numeric(df_keep["fc_t2m_spread_c"], errors="coerce") if "fc_t2m_spread_c" in df_keep else pd.Series(np.nan, index=df_keep.index)
                        bm = mc.eq(rm) & cc.eq(init_ts) & sc2.isin(station_ids)
                        for step in attempted:
                            km = bm & lc2.eq(int(step)); kr = rc2.loc[km]
                            if not station_ids.issubset(set(sc2.loc[km])) or (kr.eq("ok") & ~np.isfinite(vc2.loc[km])).any() or kr.isin({"decode_error", "incomplete_ensemble"}).any():
                                missing_responses.add((rm, int(step)))
            except Exception as exc:
                spread_passes_used[rm] = spread_passes_used.get(rm, 0) + 1
                model_logs[rm] = {"leads_queried": want_spr, "non_fatal_error": str(exc)}
                missing_responses.update((rm, int(s)) for s in want_spr)
            else:
                model_logs[rm] = {
                    "leads_queried": want_spr,
                    "deadline_utc": format_utc_iso(model_deadline),
                    "budget_seconds": round(model_budget_s, 3),
                }
        return spr_deadline

    try:
        while True:
            poll_started = utc_now()
            if _deadline_exceeded(poll_started):
                break
            attempt_num += 1
            last_valid_poll = poll_started
            requested.clear()
            point_parts: list[pd.DataFrame] = []
            spr_parts: list[pd.DataFrame] = []
            ext_step_errors: dict[tuple[str, int], str] = {}
            missing_responses: set[tuple[str, int]] = set()
            spr_http_statuses: dict[tuple[str, int], int] = {}
            spr_det_flags: dict[tuple[str, int], bool] = {}
            spr_deferred_this_pass: set[tuple[str, int]] = set()

            # Phase A: Collect ALL requested point models (Steps 1–9) and DURABLY PERSIST to disk
            # BEFORE running optional spread models (B-03-R3 / B-03-R4-4).
            _collect_point_batch(point_parts, ext_step_errors, missing_responses)

            still_missing_404 = False
            still_retryable_transient = False
            if point_parts:
                point_df = pd.concat(point_parts, axis=0, ignore_index=True)
                if point_df["missing_reason"].eq("ok").any():
                    last_successful_fetch = utc_now()
                point_df, w_audit = clamp_wind_non_negative(point_df)
                all_wind_audits.append(w_audit)
                current, _ = upsert_live_forecasts_v2(
                    point_df, cfg.live_forecasts_path, repair_windowless_extrema=True,
                )

                reasons = point_df["missing_reason"]
                still_missing_404 = bool(
                    (reasons.eq("http_404_not_published") & point_df.model_name.ne("dwd_mosmix_l")).any()
                )
                unverified_ecmwf_fallback = (
                    point_df["model_name"].isin(_ECMWF_AUTHORITATIVE_MODELS)
                    & point_df["missing_reason"].eq("ok")
                    & (
                        point_df["upstream_last_modified_utc"].isna()
                        | (point_df["forecast_t2m_c"].notna() & point_df["t2m_upstream_lm_utc"].isna())
                        | (point_df["fc_tmax_c"].notna() & point_df["extrema_upstream_lm_utc"].isna())
                    )
                )
                transient = reasons.isin({"timeout", "network_error", "http_429_rate_limited"}) | unverified_ecmwf_fallback
                # Budget retries per lead so a continuing 404 elsewhere cannot retry a timeout forever.
                failures = point_df.loc[transient, ["model_name", "forecast_lead_hours"]]
                missing_responses.update(failures.itertuples(index=False, name=None))

            for (m_name, step_h), err_reason in ext_step_errors.items():
                extrema_errors.append({"attempt": attempt_num, "model": m_name, "step": step_h, "reason": err_reason})
                if err_reason == "http_404_not_published" and m_name != "dwd_mosmix_l":
                    still_missing_404 = True
                elif m_name == "dwd_mosmix_l" or err_reason in {
                    "timeout", "network_error", "http_429_rate_limited", "partial_extrema",
                    "invalid_extrema_window", "invalid_extrema_group", "decode_error", "missing_extrema_param",
                }:
                    ekey = (f"{m_name}:extrema", int(step_h))
                    transient_failures[ekey] = transient_failures.get(ekey, 0) + 1
                    still_retryable_transient |= transient_failures[ekey] <= max_transient_retries

            # Reserve the next required point polling instant BEFORE optional Phase B starts (B-03-R4-2)!
            phase_a_done_utc = utc_now()
            point_sleep_s = float(poll_interval_s)
            if still_missing_404 and "ecmwf_aifs_single" in model_group and _existing_ok_leads("ecmwf_aifs_single", init_ts):
                point_sleep_s = min(point_sleep_s, 20.0)
            next_point_poll_utc = (phase_a_done_utc + pd.Timedelta(seconds=max(0.0, point_sleep_s))) if poll_deadline is not None else None
            point_requested_pre_b = {k: v for k, v in requested.items() if k[0] not in _SPREAD_MODELS}
            has_pending_point_work = bool(point_requested_pre_b) and not all(
                leads_needed <= _existing_ok_leads(model, cycle, require_extrema=ext)
                for (model, cycle, ext), leads_needed in point_requested_pre_b.items()
            )

            # Phase B: Collect optional diagnostic spread models under fair cancellable deadlines.
            # Buffer validated timely rows in memory and flush ONCE after required point polling exits
            # so slow optional upserts or persistence errors can NEVER delay or eliminate required point polls (B-03-R5-2)!
            _collect_optional_spread_batch(
                spr_parts, ext_step_errors, missing_responses, spr_http_statuses, spr_det_flags,
                spr_deferred_this_pass, next_point_poll_utc=next_point_poll_utc, has_pending_point_work=has_pending_point_work,
            )
            if spr_parts:
                spr_df = pd.concat(spr_parts, axis=0, ignore_index=True)
                if spr_df["missing_reason"].eq("ok").any():
                    last_successful_fetch = utc_now()
                pending_opt_spread_dfs.append(spr_df)
                spr_attempted_keys = {(str(sm), int(sl)) for sm, sl in spr_df[["model_name", "forecast_lead_hours"]].drop_duplicates().itertuples(index=False, name=None)}
                deferred_spread_keys.difference_update(spr_attempted_keys)
                spr_non_ok = spr_df.loc[~spr_df["missing_reason"].eq("ok"), ["model_name", "forecast_lead_hours", "missing_reason"]]
                for sm, sl, sr in spr_non_ok.itertuples(index=False, name=None):
                    skey = (str(sm), int(sl))
                    if skey in spr_deferred_this_pass:
                        missing_responses.discard(skey); continue
                    if _is_deterministic_spread_error(sr, http_status=spr_http_statuses.get(skey), deterministic_flag=spr_det_flags.get(skey)):
                        transient_failures[skey] = max_spread_transient_retries + 1
                        missing_responses.discard(skey)
                    else:
                        missing_responses.add(skey)

            # Deferred unattempted leads NEVER increment transient_failures (B-03-R4-5 / B-03-R5-5).
            if spr_deferred_this_pass:
                deferred_spread_keys.update(spr_deferred_this_pass)
                for dkey in spr_deferred_this_pass:
                    missing_responses.discard(dkey)

            point_requested = {k: v for k, v in requested.items() if k[0] not in _SPREAD_MODELS}
            for key in missing_responses:
                cap = max_spread_transient_retries if key[0] in _SPREAD_MODELS else max_transient_retries
                transient_failures[key] = transient_failures.get(key, 0) + 1
                if key[0] not in _SPREAD_MODELS or not point_requested:
                    still_retryable_transient |= transient_failures[key] <= cap

            if not point_requested and spr_deferred_this_pass:
                any_spread_budget_left = any(
                    spread_passes_used.get(m, 0) < max_spread_total_passes and spread_deferred_passes.get(m, 0) < max_spread_total_passes
                    for m in ("noaa_gefs_spr", "naefs_bc_gespr") if m in model_group
                )
                if any_spread_budget_left and attempt_num < max_spread_total_passes * max(1, sum(1 for m in ("noaa_gefs_spr", "naefs_bc_gespr") if m in model_group)):
                    still_retryable_transient = True

            if poll_deadline is None:
                stopped_reason = "single_pass"; break
            if _deadline_exceeded():
                break
            if all(leads_needed <= _existing_ok_leads(model, cycle, require_extrema=ext) for (model, cycle, ext), leads_needed in requested.items()):
                stopped_reason = "all_complete"; break
            if point_requested and all(leads_needed <= _existing_ok_leads(model, cycle, require_extrema=ext) for (model, cycle, ext), leads_needed in point_requested.items()):
                stopped_reason = "all_point_models_complete"; break
            if not still_missing_404 and not still_retryable_transient:
                exhausted = any(n > (max_spread_transient_retries if k[0] in _SPREAD_MODELS else max_transient_retries) for k, n in transient_failures.items())
                stopped_reason = "max_transient_retries_exhausted" if exhausted else "no_retryable_missing"
                break

            now_sleep = utc_now()
            remaining_s = (poll_deadline - now_sleep).total_seconds()
            if remaining_s <= 0:
                break
            sleep_s = max(0.0, (next_point_poll_utc - now_sleep).total_seconds()) if next_point_poll_utc is not None else point_sleep_s
            actual_sleep_s = min(sleep_s, remaining_s)
            if actual_sleep_s > 0.0:
                time.sleep(actual_sleep_s)

        # Normalize, clamp, and flush buffered optional spread rows ONCE strictly after required point polling exits (B-R6 P0-03).
        if pending_opt_spread_dfs:
            try:
                flush_df = normalize_live_forecasts_v2_df(pd.concat(pending_opt_spread_dfs, axis=0, ignore_index=True))
                flush_df, spr_w_audit = clamp_wind_non_negative(flush_df)
                all_wind_audits.append(spr_w_audit)
                current, _ = upsert_live_forecasts_v2(flush_df, cfg.live_forecasts_path, repair_windowless_extrema=True)
            except Exception as exc:
                model_logs["optional_spread_persistence_error"] = str(exc)
    finally:
        sess.close(); ipv4_sess.close()

    merged_all = pd.read_parquet(cfg.live_forecasts_path) if cfg.live_forecasts_path.is_file() else empty_df_for_schema(LIVE_FORECASTS_V2_SCHEMA)
    return merged_all, {
        "cycle_utc": format_utc_iso(init_ts), "models_requested": model_group, "leads_requested": lead_list,
        "extrema_leads_requested": ext_lead_list, "poll_attempts": attempt_num,
        "status": "missed_schedule_slot" if attempt_num == 0 else "polled", "extrema_step_errors": extrema_errors,
        "last_valid_poll_utc": format_utc_iso(last_valid_poll), "last_successful_fetch_utc": format_utc_iso(last_successful_fetch),
        "poll_deadline_utc": format_utc_iso(poll_deadline), "stopped_reason": stopped_reason,
        "m4_cached_imported_rows": cached_imported_rows,
        "wind_clipped_count": sum(int(a.get("wind_clipped_count", 0)) for a in all_wind_audits),
        "wind_audits": all_wind_audits, "model_logs": model_logs, "live_forecasts_total_rows": int(len(merged_all)),
    }
