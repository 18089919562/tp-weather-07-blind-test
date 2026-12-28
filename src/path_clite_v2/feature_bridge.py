"""Feature F13: Standalone Seed Bundle Exporter & Leak-Free Live/History Feature Bridge for Path C-Lite v2.

Provides:
- `export_standalone_seed_bundle(out_dir, paths=None)`: one-time read-only export from devbox `v1.1`
  + D6 tables into compact `<5 MB` standalone bundle (`m4_120_stations.parquet`, `d6_static_v2.parquet`,
  `pm_elev_v2.parquet`, `history_seed_v2.parquet` with **ZERO `HOLDOUT_9`, `RES_*`, `T22_*` obs**,
  plus `SEED_SHA256SUMS`).
- `load_seed_bundle(seed_dir)`: portable loader used identically on devbox and GitHub Actions!
- `build_causal_history_df(...)`: merges `history_seed_v2` + rolling past paired `live_forecasts_v2`
  against deduplicated `live_obs_v2` (`valid_time_utc <= min_query_init_utc`), joins 44 static `d6_*`
  in RAM, and hard-locks `HOLDOUT_9`, `RES_*`, `T22_*`.
- `build_live_scoring_wide(...)`: builds exact `TP06_MODEL_ORDER` wide slot table with `dz_*`,
  `model_elev_*`, prior-weighted geometry, GFS Block-A aux, 44 static D6 + V04/D100 terrain/horizon
  columns, and causal `D8_DETRENDED_4` across all 8 live TP06 models.
"""

from __future__ import annotations

import gc
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tp07.common.checksums import verify_bundle_sha256sums
from tp07.common.constants import (
    D6_STATIC_44_COLS,
    D8_DETRENDED_4,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp07_eval.official_pp.http_utils import haversine_km

from path_clite_v2.cutoff import mask_forecast_groups
from path_clite_v2.schemas import (
    LIVE_OBS_FORBIDDEN_LEAD_COLS,
    TS_UTC_NS,
    PathConfig,
    assert_safe_v2_output_path,
    atomic_write_text,
    compute_file_sha256,
    is_hard_cold_start_station,
    load_v2_stations,
    recompute_effective_avail_and_tier,
    resolve_paths,
    to_utc_ns,
)

# Strictly raw NWP / AI-NWP live models that map into TP06_MODEL_ORDER.
# NEVER include official PP (dwd_mosmix_l, naefs_bc_*, ecmwf_ifs_0p1_*) or Class-4 Open-Meteo here!
LIVE_RAW_TO_TP06_CODE: Final[dict[str, str]] = {
    "ecmwf_ifs_hres": "IFS",
    "ecmwf_aifs_single": "AIFS",
    "noaa_gfs": "GFS",
    "dwd_icon_global": "ICON",
    "cma_grapes_global": "CMA",
    "noaa_aigfs": "AI_GFS",
    "noaa_gefs_avg": "G_ENS",
    "ecmwf_aifs_ens_mean": "AENS",
}

LIVE_TP06_CODES: Final[tuple[str, ...]] = ("IFS", "AIFS", "GFS", "ICON", "CMA", "AI_GFS", "G_ENS", "AENS")

TP06_CODE_TO_PM_KEY: Final[dict[str, str]] = {
    "IFS": "ecmwf_ifs_hres",
    "AIFS": "ecmwf_aifs_single",
    "GFS": "noaa_gfs",
    "ICON": "dwd_icon_global",
    "CMA": "cma_grapes_global",
    "AI_GFS": "noaa_gfs",
    "G_ENS": "noaa_gfs",
    "AENS": "ecmwf_aifs_single",
    "JMA": "jma_gsm",
    "GEM": "eccc_gem_global",
    "ARPEGE": "mf_arpege_world",
    "UKMO": "ukmo_global_10km",
}

HORIZON_COLS_36: Final[tuple[str, ...]] = tuple(f"horizon_az{a:03d}_50km_deg" for a in range(0, 360, 10))
V04_EXTRA_STATIC_COLS: Final[tuple[str, ...]] = ("eastness_point", "northness_point", *HORIZON_COLS_36)


@dataclass
class SeedBundle:
    seed_dir: Path
    stations_df: pd.DataFrame
    d6_static_df: pd.DataFrame
    pm_elev_df: pd.DataFrame
    history_seed_df: pd.DataFrame
    sha256_map: dict[str, str]


def _extract_d6_static_table(
    station_terrain_parquet: Path,
    target22_terrain_parquet: Path,
) -> pd.DataFrame:
    """Build unified 380-station static D6 + V04 horizon table from read-only D6 parquets."""
    st_d6 = pd.read_parquet(station_terrain_parquet)
    t22_d6 = pd.read_parquet(target22_terrain_parquet)

    def _select(df: pd.DataFrame, key_col: str) -> pd.DataFrame:
        out = pd.DataFrame({"station_id": df[key_col].astype(str)})
        for d6_col in D6_STATIC_44_COLS:
            src_col = "slope_mean_1km_deg" if d6_col == "d6_slope_1km_deg" else d6_col[3:]
            out[d6_col] = pd.to_numeric(df[src_col], errors="coerce").astype(np.float64)
        for ex_col in V04_EXTRA_STATIC_COLS:
            if ex_col in df.columns:
                out[ex_col] = pd.to_numeric(df[ex_col], errors="coerce").astype(np.float32)
            else:
                out[ex_col] = np.float32(0.0)
        return out

    comb = pd.concat(
        [_select(st_d6, "station_id"), _select(t22_d6, "entity_id")],
        axis=0,
        ignore_index=True,
    ).drop_duplicates(subset=["station_id"], keep="first")
    return comb.sort_values("station_id", kind="mergesort").reset_index(drop=True)


def _is_forbidden_string_type(arrow_type: pa.DataType) -> bool:
    if pa.types.is_large_string(arrow_type):
        return True
    is_sv = getattr(pa.types, "is_string_view", None)
    return bool(is_sv is not None and is_sv(arrow_type))


def _write_strict_seed_parquet(
    df: pd.DataFrame,
    dest: Path | str,
    *,
    compression_level: int = 3,
) -> None:
    """Atomically write a seed Parquet with 100% `pa.string()` (zero `large_string`) & `TS_UTC_NS` timestamps."""
    safe_dest = assert_safe_v2_output_path(dest)
    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    raw_tbl = pa.Table.from_pandas(df, preserve_index=False)

    strict_arrays: list[pa.ChunkedArray | pa.Array] = []
    strict_fields: list[pa.Field] = []
    for idx, fld in enumerate(raw_tbl.schema):
        col = raw_tbl.column(idx)
        ftype = fld.type
        if _is_forbidden_string_type(ftype):
            col = col.cast(pa.string())
            strict_fields.append(pa.field(fld.name, pa.string(), nullable=fld.nullable))
        elif pa.types.is_timestamp(ftype):
            ts_s = to_utc_ns(df[fld.name])
            col = pa.Array.from_pandas(ts_s, type=TS_UTC_NS)
            strict_fields.append(pa.field(fld.name, TS_UTC_NS, nullable=fld.nullable))
        else:
            strict_fields.append(fld)
        strict_arrays.append(col)

    strict_tbl = pa.Table.from_arrays(strict_arrays, schema=pa.schema(strict_fields))

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=safe_dest.parent,
            prefix=f".{safe_dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        pq.write_table(
            strict_tbl,
            tmp_path,
            compression="zstd",
            compression_level=int(compression_level),
            use_dictionary=True,
            write_statistics=True,
        )
        with tmp_path.open("rb") as fh_sync:
            os.fsync(fh_sync.fileno())
        os.replace(tmp_path, safe_dest)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    # Immediate post-write Arrow schema contract assertion
    written_schema = pq.ParquetFile(safe_dest).schema_arrow
    bad_str = [f.name for f in written_schema if _is_forbidden_string_type(f.type)]
    if bad_str:
        raise AssertionError(f"{safe_dest}: forbidden large_string/string_view columns persisted: {bad_str}")
    bad_ts = [f.name for f in written_schema if pa.types.is_timestamp(f.type) and f.type != TS_UTC_NS]
    if bad_ts:
        raise AssertionError(f"{safe_dest}: non-UTC-ns timestamp columns persisted: {bad_ts}")


def export_standalone_seed_bundle(
    out_dir: Path | str,
    *,
    paths: PathConfig | None = None,
    core_days: int = 365,
    ext_days: int = 180,
) -> dict[str, Any]:
    """One-time read-only export from devbox `v1.1` + D6 tables into compact `<5 MB` standalone seed bundle.

    Hard-excludes 100% of `HOLDOUT_9`, `RES_*`, `T22_*`, `holdout_test`, and `research_aws` observations
    at the data layer so cold-start isolation is structurally guaranteed!
    """
    cfg = paths or resolve_paths()
    odir = assert_safe_v2_output_path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    # 1. Canonical M4_120 station universe (fresh build, 120/120 parity with M4)
    stns = load_v2_stations(cfg, prefer_seed=False)
    assert len(stns) == 120, f"Expected 120 stations in M4_120, got {len(stns)}"
    stns_p = odir / "m4_120_stations.parquet"
    _write_strict_seed_parquet(stns, stns_p, compression_level=3)

    # 2. Static D6 (44 cols) + V04 eastness/northness + 36 horizons (380 stations, ~0.2 MB)
    assert cfg.station_terrain_parquet is not None and cfg.target22_terrain_parquet is not None
    d6_df = _extract_d6_static_table(cfg.station_terrain_parquet, cfg.target22_terrain_parquet)
    d6_p = odir / "d6_static_v2.parquet"
    _write_strict_seed_parquet(d6_df, d6_p, compression_level=3)

    # 3. Per-model elevation diff table (~90 KB)
    assert cfg.per_model_elev_parquet is not None
    pm_df = pd.read_parquet(
        cfg.per_model_elev_parquet,
        columns=[
            "entity_id",
            "model_name",
            "model_grid_elevation_m",
            "grid_offset_km",
            "dem30_minus_model_elev_m",
        ],
    ).copy()
    pm_df["entity_id"] = pm_df["entity_id"].astype(str)
    pm_df["model_name"] = pm_df["model_name"].astype(str)
    pm_df = pm_df.drop_duplicates(subset=["entity_id", "model_name"], keep="first").sort_values(
        ["entity_id", "model_name"], kind="mergesort"
    ).reset_index(drop=True)
    pm_p = odir / "pm_elev_v2.parquet"
    _write_strict_seed_parquet(pm_df, pm_p, compression_level=3)

    # 4. Compact zero-holdout causal history seed from read-only v1.1 (`00Z+12Z`, 10 leads)
    from tp07_eval.ext_t2m.data_loader import EXT_INIT_CYCLES, EXT_LEADS, fast_load_operational_ext_wide

    wide_ext = fast_load_operational_ext_wide(
        init_cycles=EXT_INIT_CYCLES,
        leads=EXT_LEADS,
        include_d6=False,
        include_d8_detrended=True,
        keep_per_model_extras=False,
        max_threads=2,
    )
    wide_ext["forecast_init_time"] = to_utc_ns(wide_ext["forecast_init_time"])
    wide_ext["forecast_valid_time"] = to_utc_ns(wide_ext["forecast_valid_time"])

    # Hard-exclude ALL HOLDOUT_9, RES_*, T22_*, TARGET* and non-finite obs at the data layer!
    sids = wide_ext["station_id"].astype(str)
    is_locked = sids.map(is_hard_cold_start_station)
    if "split" in wide_ext.columns:
        is_locked = is_locked | wide_ext["split"].astype(str).isin(["holdout_test", "research_aws"])
    obs_fin = np.isfinite(pd.to_numeric(wide_ext["observation_value"], errors="coerce").to_numpy(dtype=np.float64))

    max_vt = wide_ext["forecast_valid_time"].max()
    core_cut = max_vt - pd.Timedelta(days=int(core_days))
    ext_cut = max_vt - pd.Timedelta(days=int(ext_days))
    core_lead_set = {12, 24, 36, 48, 72}
    lead_arr = pd.to_numeric(wide_ext["forecast_lead_hours"]).astype(int)
    in_window = ((lead_arr.isin(core_lead_set)) & (wide_ext["forecast_valid_time"] >= core_cut)) | (
        wide_ext["forecast_valid_time"] >= ext_cut
    )
    keep_mask = (~is_locked) & obs_fin & in_window
    hist_sub = wide_ext.loc[keep_mask].copy()
    del wide_ext
    gc.collect()

    # Drop static 44 D6 cols on disk (rejoined in RAM from d6_static_v2.parquet to keep seed < 4.5 MB!)
    keep_cols = [
        "station_id",
        "forecast_init_time",
        "forecast_valid_time",
        "forecast_lead_hours",
        "observation_value",
        "split",
        "station_elev_m",
        "latitude",
        "longitude",
        *[f"fc_{c}" for c in TP06_MODEL_ORDER],
        *[f"dz_{c}" for c in TP06_MODEL_ORDER],
        *[f"model_elev_{c}" for c in TP06_MODEL_ORDER],
        "mean_dz_wmean",
        "d6_grid_offset_km",
        "d6_dem30_minus_model_elev_m",
        "fc_rh_pct",
        "fc_cloud_pct",
        "fc_wind_ms",
        *D8_DETRENDED_4,
    ]
    keep_cols = [c for c in keep_cols if c in hist_sub.columns]
    hist_sub = hist_sub[keep_cols].copy()

    # Compact numeric precision safely (float32 for model cols, float64 for obs/coords)
    for c in hist_sub.columns:
        if c.startswith(("fc_", "dz_", "model_elev_", "d8_detrended_")) or c in (
            "mean_dz_wmean",
            "d6_grid_offset_km",
            "d6_dem30_minus_model_elev_m",
        ):
            hist_sub[c] = pd.to_numeric(hist_sub[c], errors="coerce").astype(np.float32)
        elif c in ("observation_value", "station_elev_m", "latitude", "longitude"):
            hist_sub[c] = pd.to_numeric(hist_sub[c], errors="coerce").astype(np.float64)
        elif c == "forecast_lead_hours":
            hist_sub[c] = pd.to_numeric(hist_sub[c]).astype(np.int16)

    hist_sub = hist_sub.sort_values(
        ["station_id", "forecast_init_time", "forecast_lead_hours"], kind="mergesort"
    ).reset_index(drop=True)

    # Hard assertion: ZERO holdout / RES_* / T22_* rows in exported seed!
    bad_sids = [s for s in hist_sub["station_id"].astype(str).unique() if is_hard_cold_start_station(s)]
    if bad_sids:
        raise AssertionError(f"Seed bundle leaked cold-start stations: {bad_sids}")

    hist_p = odir / "history_seed_v2.parquet"
    _write_strict_seed_parquet(hist_sub, hist_p, compression_level=6)

    # 5. Write SEED_SHA256SUMS
    files = [stns_p, d6_p, pm_p, hist_p]
    sha_map = {p.name: compute_file_sha256(p) for p in sorted(files, key=lambda x: x.name)}
    sums_lines = [f"{h}  {name}" for name, h in sorted(sha_map.items())]
    atomic_write_text("\n".join(sums_lines) + "\n", odir / "SEED_SHA256SUMS")

    total_bytes = sum(p.stat().st_size for p in files)
    return {
        "seed_dir": str(odir),
        "files": {p.name: {"bytes": int(p.stat().st_size), "sha256": sha_map[p.name]} for p in files},
        "total_bytes": int(total_bytes),
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "history_rows": int(len(hist_sub)),
        "history_stations": int(hist_sub["station_id"].nunique()),
        "history_valid_min_utc": str(hist_sub["forecast_valid_time"].min()),
        "history_valid_max_utc": str(hist_sub["forecast_valid_time"].max()),
        "holdout_rows_in_seed": 0,
    }


def load_seed_bundle(
    seed_dir: Path | str,
    *,
    verify_sha256: bool = True,
) -> SeedBundle:
    """Load and optionally SHA-256-verify the standalone seed bundle."""
    sdir = Path(seed_dir)
    sha_map: dict[str, str] = {}
    if verify_sha256:
        sha_map = verify_bundle_sha256sums(
            sdir,
            manifest="SEED_SHA256SUMS",
            required=(
                "m4_120_stations.parquet", "d6_static_v2.parquet",
                "pm_elev_v2.parquet", "history_seed_v2.parquet",
            ),
        )

    stns = pd.read_parquet(sdir / "m4_120_stations.parquet")
    d6_df = pd.read_parquet(sdir / "d6_static_v2.parquet")
    pm_df = pd.read_parquet(sdir / "pm_elev_v2.parquet")
    hist_df = pd.read_parquet(sdir / "history_seed_v2.parquet")
    hist_df["forecast_init_time"] = to_utc_ns(hist_df["forecast_init_time"])
    hist_df["forecast_valid_time"] = to_utc_ns(hist_df["forecast_valid_time"])
    return SeedBundle(
        seed_dir=sdir,
        stations_df=stns,
        d6_static_df=d6_df,
        pm_elev_df=pm_df,
        history_seed_df=hist_df,
        sha256_map=sha_map,
    )


def attach_static_d6_in_ram(
    df: pd.DataFrame,
    d6_static_df: pd.DataFrame,
    *,
    include_v04_extras: bool = False,
) -> pd.DataFrame:
    """Left-join static 44-col `D6_STATIC_44_COLS` (+ optional V04 extras) onto `df` in memory."""
    cols = ["station_id", *D6_STATIC_44_COLS]
    if include_v04_extras:
        cols.extend([c for c in V04_EXTRA_STATIC_COLS if c in d6_static_df.columns])
    d6_sub = d6_static_df[cols].drop_duplicates(subset=["station_id"], keep="first")
    drop_existing = [c for c in cols if c != "station_id" and c in df.columns]
    base = df.drop(columns=drop_existing) if drop_existing else df
    return base.merge(d6_sub, on="station_id", how="left")


def _elev_band_id(elev_m: np.ndarray) -> np.ndarray:
    arr = np.asarray(elev_m, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    out[fin & (arr < 2500.0)] = 0.0
    out[fin & (arr >= 2500.0) & (arr < 3500.0)] = 1.0
    out[fin & (arr >= 3500.0) & (arr < 4500.0)] = 2.0
    out[fin & (arr >= 4500.0)] = 3.0
    return out


def compute_causal_d8_detrended_v2(
    live_wide: pd.DataFrame,
    history_df: pd.DataFrame,
    station_coords: Mapping[str, tuple[float, float]],
    *,
    models: Sequence[str] = LIVE_TP06_CODES,
    k_neighbors: int = 5,
    min_band_samples: int = 5,
) -> pd.DataFrame:
    """Compute strictly causal (`h_valid <= t_init`), zero-holdout/AWS/T22 `D8_DETRENDED_4` across all live TP06 models."""
    n = len(live_wide)
    out = pd.DataFrame(index=live_wide.index)
    live_elev = pd.to_numeric(live_wide["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
    live_band = _elev_band_id(live_elev)
    out["d8_detrended_elev_band_id"] = live_band

    if n == 0 or history_df is None or len(history_df) == 0:
        for col in ("d8_detrended_bias_elev_band", "d8_detrended_neighbor_err_7d", "d8_detrended_neighbor_err_30d"):
            out[col] = np.nan
        return out

    h_sids = history_df["station_id"].astype(str)
    donor_ok = ~h_sids.map(is_hard_cold_start_station)
    donor_ok &= to_utc_ns(history_df["forecast_valid_time"]).notna()
    if "obs_first_seen_utc" in history_df:
        donor_ok &= to_utc_ns(history_df["obs_first_seen_utc"]).notna()
    if "split" in history_df.columns:
        donor_ok = donor_ok & (~history_df["split"].astype(str).isin(["holdout_test", "research_aws"]))
    h_obs = pd.to_numeric(history_df["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
    donor_ok = donor_ok & np.isfinite(h_obs)

    hist_sub = history_df.loc[donor_ok].copy()
    if len(hist_sub) == 0:
        for col in ("d8_detrended_bias_elev_band", "d8_detrended_neighbor_err_7d", "d8_detrended_neighbor_err_30d"):
            out[col] = np.nan
        return out

    h_valid_ns = to_utc_ns(hist_sub["forecast_valid_time"]).astype("int64").to_numpy()
    h_avail_ns = h_valid_ns
    if "obs_first_seen_utc" in hist_sub:
        h_avail_ns = np.maximum(h_valid_ns, to_utc_ns(hist_sub["obs_first_seen_utc"]).astype("int64").to_numpy())
    h_obs_arr = pd.to_numeric(hist_sub["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
    h_elev_arr = pd.to_numeric(hist_sub["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
    h_band_arr = _elev_band_id(h_elev_arr)
    h_sid_arr = hist_sub["station_id"].astype(str).to_numpy()

    err_by_model: dict[str, np.ndarray] = {}
    for code in models:
        fc_c, dz_c = f"fc_{code}", f"dz_{code}"
        if fc_c in hist_sub.columns and dz_c in hist_sub.columns:
            fc_v = pd.to_numeric(hist_sub[fc_c], errors="coerce").to_numpy(dtype=np.float64)
            dz_v = np.clip(
                np.nan_to_num(pd.to_numeric(hist_sub[dz_c], errors="coerce").to_numpy(dtype=np.float64), nan=0.0),
                -DZ_CLIP_M,
                DZ_CLIP_M,
            )
            err_by_model[code] = (fc_v + FIXED_LAPSE_GAMMA * dz_v) - h_obs_arr

    donor_coords = {sid: station_coords[sid] for sid in np.unique(h_sid_arr) if sid in station_coords}
    live_init_ns = to_utc_ns(live_wide["forecast_init_time"]).astype("int64").to_numpy()
    live_sids = live_wide["station_id"].astype(str).to_numpy()
    day_ns = int(24 * 3600 * 1_000_000_000)

    eb_per_m = {c: np.full(n, np.nan, dtype=np.float64) for c in models}
    n7_per_m = {c: np.full(n, np.nan, dtype=np.float64) for c in models}
    n30_per_m = {c: np.full(n, np.nan, dtype=np.float64) for c in models}

    for t_init in np.unique(live_init_ns):
        if t_init == pd.NaT.value:
            continue
        q_idx = np.flatnonzero(live_init_ns == t_init)
        w30_mask = (h_avail_ns <= t_init) & (h_valid_ns > int(t_init) - 30 * day_ns)
        w7_mask = (h_avail_ns <= t_init) & (h_valid_ns > int(t_init) - 7 * day_ns)

        for code in models:
            if code not in err_by_model:
                continue
            errs = err_by_model[code]
            m30 = w30_mask & np.isfinite(errs)
            m7 = w7_mask & np.isfinite(errs)

            sids_30 = h_sid_arr[m30]
            errs_30 = errs[m30]
            bands_30 = h_band_arr[m30]
            stn_mean_30 = pd.DataFrame({"s": sids_30, "e": errs_30}).groupby("s", sort=False)["e"].mean().to_dict() if errs_30.size else {}

            sids_7 = h_sid_arr[m7]
            errs_7 = errs[m7]
            stn_mean_7 = pd.DataFrame({"s": sids_7, "e": errs_7}).groupby("s", sort=False)["e"].mean().to_dict() if errs_7.size else {}

            avail_30 = [s for s in stn_mean_30 if s in donor_coords]
            avail_7 = [s for s in stn_mean_7 if s in donor_coords]
            lat30 = np.asarray([donor_coords[s][0] for s in avail_30], dtype=np.float64)
            lon30 = np.asarray([donor_coords[s][1] for s in avail_30], dtype=np.float64)
            val30 = np.asarray([stn_mean_30[s] for s in avail_30], dtype=np.float64)
            lat7 = np.asarray([donor_coords[s][0] for s in avail_7], dtype=np.float64)
            lon7 = np.asarray([donor_coords[s][1] for s in avail_7], dtype=np.float64)
            val7 = np.asarray([stn_mean_7[s] for s in avail_7], dtype=np.float64)

            for row_i in q_idx:
                q_sid = live_sids[row_i]
                q_band = live_band[row_i]
                if np.isfinite(q_band) and errs_30.size > 0:
                    b_mask = (bands_30 == q_band) & (sids_30 != q_sid)
                    if int(np.sum(b_mask)) >= min_band_samples:
                        eb_per_m[code][row_i] = float(np.mean(errs_30[b_mask]))

                if q_sid not in station_coords:
                    continue
                qlat, qlon = station_coords[q_sid]

                if avail_30:
                    ns = np.asarray([s != q_sid for s in avail_30], dtype=bool)
                    if np.any(ns):
                        dk = haversine_km(qlat, qlon, lat30[ns], lon30[ns])
                        vc = val30[ns]
                        order = np.argsort(dk)[:k_neighbors]
                        w = 1.0 / np.maximum(1.0, dk[order])
                        n30_per_m[code][row_i] = float(np.sum(w * vc[order]) / np.sum(w))

                if avail_7:
                    ns7 = np.asarray([s != q_sid for s in avail_7], dtype=bool)
                    if np.any(ns7):
                        dk7 = haversine_km(qlat, qlon, lat7[ns7], lon7[ns7])
                        vc7 = val7[ns7]
                        order7 = np.argsort(dk7)[:k_neighbors]
                        w7 = 1.0 / np.maximum(1.0, dk7[order7])
                        n7_per_m[code][row_i] = float(np.sum(w7 * vc7[order7]) / np.sum(w7))

    pw = np.asarray([float(TP06_PRIOR_WEIGHTS[c]) for c in models], dtype=np.float64)
    avail_live = np.column_stack(
        [
            np.isfinite(pd.to_numeric(live_wide[f"fc_{c}"], errors="coerce").to_numpy(dtype=np.float64))
            if f"fc_{c}" in live_wide.columns
            else np.zeros(n, dtype=bool)
            for c in models
        ]
    )

    def _combine(per_m: Mapping[str, np.ndarray]) -> np.ndarray:
        mat = np.column_stack([per_m[c] for c in models])
        fin = avail_live & np.isfinite(mat)
        w = pw[None, :] * fin
        ws = w.sum(axis=1)
        num = np.where(fin, mat * pw[None, :], 0.0).sum(axis=1)
        return np.where(ws > 0.0, num / np.where(ws > 0.0, ws, 1.0), np.nan)

    out["d8_detrended_bias_elev_band"] = _combine(eb_per_m)
    out["d8_detrended_neighbor_err_7d"] = _combine(n7_per_m)
    out["d8_detrended_neighbor_err_30d"] = _combine(n30_per_m)
    return out


def _pivot_live_raw_to_tp06_wide_core(
    raw_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    pm_elev_df: pd.DataFrame,
) -> pd.DataFrame:
    """Pivot cutoff-admitted raw live NWP rows into exact `TP06_MODEL_ORDER` wide matrix + geometry + GFS aux."""
    ok = raw_df.loc[
        (raw_df["missing_reason"].astype(str) == "ok")
        & (raw_df["model_name"].astype(str).isin(LIVE_RAW_TO_TP06_CODE.keys()))
    ].copy()
    if len(ok) == 0:
        return pd.DataFrame()

    ok["forecast_init_time"] = to_utc_ns(ok["forecast_init_time_utc"])
    ok["forecast_valid_time"] = to_utc_ns(ok["forecast_valid_time_utc"])
    ok["forecast_lead_hours"] = pd.to_numeric(ok["forecast_lead_hours"]).astype(np.int16)
    ok["_code"] = ok["model_name"].astype(str).map(LIVE_RAW_TO_TP06_CODE)

    slot_cols = ["station_id", "forecast_init_time", "forecast_lead_hours", "forecast_valid_time"]
    slots = ok[slot_cols].drop_duplicates().sort_values(slot_cols, kind="mergesort").reset_index(drop=True)

    stn_meta = stations_df[["station_id", "latitude", "longitude", "station_elev_m"]].drop_duplicates("station_id")
    wide = slots.merge(stn_meta, on="station_id", how="left")
    wide["observation_value"] = np.nan
    sids_str = wide["station_id"].astype(str)
    wide["split"] = np.where(
        sids_str.str.startswith("RES_"),
        "research_aws",
        np.where(sids_str.map(is_hard_cold_start_station), "holdout_test", "live_eval"),
    )

    piv_fc = ok.pivot_table(index=slot_cols, columns="_code", values="forecast_t2m_c", aggfunc="first")
    slot_idx = pd.MultiIndex.from_frame(wide[slot_cols])
    piv_fc = piv_fc.reindex(index=slot_idx, columns=list(TP06_MODEL_ORDER))
    fc_mat = piv_fc.to_numpy(dtype=np.float64)
    fc_avail = np.isfinite(fc_mat)

    # Include the GFS Block-A fields even when another model supplies the slot temperature.
    is_gfs = ok["_code"].eq("GFS")
    group_times = []
    for group, cols in (
        ("t2m", ["forecast_t2m_c"]),
        ("aux", ["fc_rh_pct", "fc_cloud_pct"]),
        ("wind", ["fc_wind_ms"]),
    ):
        times = ok.get(f"{group}_effective_avail_utc", ok.get("effective_avail_utc"))
        if times is not None:
            used = np.isfinite(ok.reindex(columns=cols).to_numpy(dtype=np.float64)).any(axis=1)
            if group != "t2m":
                used &= is_gfs.to_numpy(dtype=bool)
            group_times.append(to_utc_ns(times).where(used))
    if group_times:
        ok["_input_time"] = pd.concat(group_times, axis=1).max(axis=1)
        slot_max = ok.groupby(slot_cols, sort=False)["_input_time"].max()
        wide["_tp06_max_eff_avail_utc"] = slot_max.reindex(slot_idx).array
    else:
        wide["_tp06_max_eff_avail_utc"] = pd.NaT

    pm_lookup = pm_elev_df.set_index(["entity_id", "model_name"])
    sids_list = wide["station_id"].astype(str).tolist()
    stn_elev = pd.to_numeric(wide["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)

    dz_mat = np.full_like(fc_mat, np.nan, dtype=np.float64)
    go_mat = np.full_like(fc_mat, np.nan, dtype=np.float64)
    dm_mat = np.full_like(fc_mat, np.nan, dtype=np.float64)

    # Vectorized station x model lookup cache
    uniq_sids = sorted(set(sids_list))
    sid_to_pm: dict[tuple[str, str], tuple[float, float, float]] = {}
    for code, pm_key in TP06_CODE_TO_PM_KEY.items():
        for sid in uniq_sids:
            if (sid, pm_key) in pm_lookup.index:
                r = pm_lookup.loc[(sid, pm_key)]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                sid_to_pm[(sid, code)] = (
                    float(r["model_grid_elevation_m"]),
                    float(r["grid_offset_km"]),
                    float(r["dem30_minus_model_elev_m"]),
                )

    for j, code in enumerate(TP06_MODEL_ORDER):
        wide[f"fc_{code}"] = fc_mat[:, j]
        me_arr = np.full(len(wide), np.nan, dtype=np.float64)
        for i, sid in enumerate(sids_list):
            tup = sid_to_pm.get((sid, code))
            if tup is not None:
                me_arr[i] = tup[0]
                go_mat[i, j] = tup[1]
                dm_mat[i, j] = tup[2]
        dz_arr = me_arr - stn_elev
        dz_mat[:, j] = dz_arr
        wide[f"model_elev_{code}"] = me_arr.astype(np.float32)
        wide[f"dz_{code}"] = dz_arr.astype(np.float32)

    pw = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)

    def _pw_mean(mat: np.ndarray) -> np.ndarray:
        fin = fc_avail & np.isfinite(mat)
        w = pw[None, :] * fin
        ws = w.sum(axis=1)
        num = np.where(fin, mat * pw[None, :], 0.0).sum(axis=1)
        return np.where(ws > 0.0, num / np.where(ws > 0.0, ws, 1.0), np.nan)

    wide["mean_dz_wmean"] = _pw_mean(dz_mat)
    wide["d6_grid_offset_km"] = _pw_mean(go_mat)
    wide["d6_dem30_minus_model_elev_m"] = _pw_mean(dm_mat)

    # GFS Block-A aux (strictly from cutoff-admitted noaa_gfs rows!)
    gfs_sub = ok.loc[ok["model_name"].astype(str) == "noaa_gfs"].copy()
    if len(gfs_sub) > 0:
        gfs_aux = gfs_sub[[*slot_cols, "fc_rh_pct", "fc_cloud_pct", "fc_wind_ms"]].drop_duplicates(subset=slot_cols)
        gfs_aux["fc_wind_ms"] = np.maximum(0.0, pd.to_numeric(gfs_aux["fc_wind_ms"], errors="coerce"))
        gfs_aux["fc_cloud_pct"] = pd.to_numeric(gfs_aux["fc_cloud_pct"], errors="coerce").clip(0.0, 100.0)
        wide = wide.merge(gfs_aux, on=slot_cols, how="left")
    else:
        wide["fc_rh_pct"] = np.nan
        wide["fc_cloud_pct"] = np.nan
        wide["fc_wind_ms"] = np.nan

    return wide.reset_index(drop=True)


def build_causal_history_df(
    seed_bundle: SeedBundle,
    *,
    max_query_init_utc: pd.Timestamp | str,
    live_forecasts_df: pd.DataFrame | None = None,
    live_obs_df: pd.DataFrame | None = None,
    cutoff_mode: str = "prospective_strict",
    include_v04_extras: bool = False,
) -> pd.DataFrame:
    """Build strictly causal (`valid_time <= max_query_init_utc`), zero-holdout history panel with 44 D6 joined in RAM."""
    q_init = to_utc_ns(max_query_init_utc)
    hist_seed = seed_bundle.history_seed_df.copy()
    hist_seed["forecast_init_time"] = to_utc_ns(hist_seed["forecast_init_time"])
    hist_seed["forecast_valid_time"] = to_utc_ns(hist_seed["forecast_valid_time"])
    hist_seed = hist_seed.loc[hist_seed["forecast_valid_time"] <= q_init].copy()
    hist_seed["obs_first_seen_utc"] = hist_seed["forecast_valid_time"]

    parts: list[pd.DataFrame] = [hist_seed]

    # Append rolling live paired forecasts strictly with forecast_valid_time_utc <= q_init
    if (
        live_forecasts_df is not None
        and len(live_forecasts_df) > 0
        and live_obs_df is not None
        and len(live_obs_df) > 0
    ):
        bad_lead = LIVE_OBS_FORBIDDEN_LEAD_COLS.intersection(live_obs_df.columns)
        if bad_lead:
            raise ValueError(f"live_obs_df contains forbidden lead cols: {sorted(bad_lead)}")
        lf = live_forecasts_df.copy()
        lf["forecast_valid_time_utc"] = to_utc_ns(lf["forecast_valid_time_utc"])
        lf["forecast_init_time_utc"] = to_utc_ns(lf["forecast_init_time_utc"])
        lf = lf.loc[
            (lf["missing_reason"].astype(str) == "ok")
            & (lf["forecast_valid_time_utc"] <= q_init)
            & (lf["model_name"].astype(str).isin(LIVE_RAW_TO_TP06_CODE.keys()))
        ].copy()
        if str(cutoff_mode).lower() == "prospective_strict" and len(lf) > 0:
            lf = recompute_effective_avail_and_tier(lf)
            verified = lf["availability_tier"].eq("live_wallclock_verified")
            timely = lf["effective_avail_utc"] <= q_init
            surviving = mask_forecast_groups(lf, q_init, "prospective_strict")
            lf = lf.loc[verified & timely & surviving & lf["forecast_t2m_c"].notna()].copy()

        if len(lf) > 0:
            past_wide = _pivot_live_raw_to_tp06_wide_core(lf, seed_bundle.stations_df, seed_bundle.pm_elev_df)
            if len(past_wide) > 0:
                obs_clean = live_obs_df[["station_id", "valid_time_utc", "obs_t2m_c"]].copy()
                obs_clean["valid_time_utc"] = to_utc_ns(obs_clean["valid_time_utc"])
                if "obs_first_seen_utc" in live_obs_df:
                    obs_fs = to_utc_ns(live_obs_df["obs_first_seen_utc"])
                elif str(cutoff_mode).lower() == "prospective_strict":
                    obs_fs = pd.Series(pd.NaT, index=live_obs_df.index, dtype="datetime64[ns, UTC]")
                else:
                    obs_fs = obs_clean["valid_time_utc"]
                obs_clean["obs_first_seen_utc"] = obs_fs
                eligible = (obs_clean["valid_time_utc"] <= q_init) & obs_fs.notna() & (obs_fs <= q_init)
                obs_clean = obs_clean.loc[eligible].drop_duplicates(
                    subset=["station_id", "valid_time_utc"], keep="first"
                )
                past_wide = past_wide.merge(
                    obs_clean.rename(columns={"valid_time_utc": "forecast_valid_time"}),
                    on=["station_id", "forecast_valid_time"],
                    how="left",
                    validate="m:1",
                )
                past_wide["observation_value"] = pd.to_numeric(past_wide["obs_t2m_c"], errors="coerce")
                past_wide = past_wide.drop(columns=["obs_t2m_c", "_tp06_max_eff_avail_utc"], errors="ignore")
                past_wide = past_wide.loc[np.isfinite(past_wide["observation_value"].to_numpy(dtype=np.float64))].copy()
                if len(past_wide) > 0:
                    for c in D8_DETRENDED_4:
                        past_wide[c] = np.nan
                    parts.append(past_wide)

    comb = pd.concat(parts, axis=0, ignore_index=True)
    # Deduplicate (station_id, forecast_init_time, forecast_lead_hours) keeping latest
    comb = comb.drop_duplicates(
        subset=["station_id", "forecast_init_time", "forecast_lead_hours"], keep="last"
    ).reset_index(drop=True)

    # Hard-lock HOLDOUT_9, RES_*, T22_*, TARGET* & future rows (NEVER allow their obs!)
    sids = comb["station_id"].astype(str)
    hard_locked = sids.map(is_hard_cold_start_station).astype(bool) | (comb["forecast_valid_time"] > q_init)
    if "split" in comb.columns:
        hard_locked = hard_locked | comb["split"].astype(str).isin(["holdout_test", "research_aws"])
    comb = comb.loc[~hard_locked].copy().reset_index(drop=True)

    # Join static 44 D6 cols (+ optional V04 extras) in RAM!
    comb = attach_static_d6_in_ram(comb, seed_bundle.d6_static_df, include_v04_extras=include_v04_extras)
    return comb


def build_live_scoring_wide(
    admitted_raw_df: pd.DataFrame,
    seed_bundle: SeedBundle,
    history_df: pd.DataFrame,
    *,
    include_v04_extras: bool = True,
) -> pd.DataFrame:
    """Build complete `live_wide` query panel (TP06 15-model matrix + 44 D6 + V04 extras + causal D8_DETRENDED_4)."""
    wide = _pivot_live_raw_to_tp06_wide_core(admitted_raw_df, seed_bundle.stations_df, seed_bundle.pm_elev_df)
    if len(wide) == 0:
        return wide

    wide = attach_static_d6_in_ram(wide, seed_bundle.d6_static_df, include_v04_extras=include_v04_extras)

    # Station coordinate map for causal D8_DETRENDED_4
    coord_map: dict[str, tuple[float, float]] = {}
    for _, r in seed_bundle.stations_df.iterrows():
        if pd.notna(r["latitude"]) and pd.notna(r["longitude"]):
            coord_map[str(r["station_id"])] = (float(r["latitude"]), float(r["longitude"]))
    if history_df is not None and len(history_df) > 0:
        h_coords = history_df[["station_id", "latitude", "longitude"]].drop_duplicates("station_id")
        for _, r in h_coords.iterrows():
            sid = str(r["station_id"])
            if sid not in coord_map and pd.notna(r["latitude"]) and pd.notna(r["longitude"]):
                coord_map[sid] = (float(r["latitude"]), float(r["longitude"]))

    d8_df = compute_causal_d8_detrended_v2(wide, history_df, coord_map, models=LIVE_TP06_CODES)
    for col in D8_DETRENDED_4:
        wide[col] = d8_df[col].to_numpy(dtype=np.float64)

    # Query rows ALWAYS have observation_value = NaN!
    wide["observation_value"] = np.nan
    return wide.reset_index(drop=True)
