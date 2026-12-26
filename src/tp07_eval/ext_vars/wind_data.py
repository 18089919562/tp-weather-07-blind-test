"""Dataset assembly for M3 Feature F8 (`00Z + 12Z × 12..168h` 10m Wind & 2.0m Research AWS Appendix).

Responsibilities:
- Slim PyArrow load of `op_strict_v1.1` (`00Z+12Z × {12,24,36,48,60,72,96,120,144,168}h`) pivoting Big-3
  + secondary wind models (`IFS, AIFS, GFS, GRAPHCAST, AI_GFS`) into wide slot-level DataFrame.
- Exact `obs_time_utc == forecast_valid_time` (`minute == 0`, 0 duplicates) left join from
  `surface_obs_hourly.parquet` (`obs_wind_ms`, `obs_wind_dir_deg`, `obs_wind_source`, `obs_wind_qc_flag`).
- Merge `gfs_aux_backfill_v1.1.parquet` (`u10_GFS`, `v10_GFS`) and F7 `ifs_12z_wind.parquet` +
  `aifs_12z_wind.parquet` (`w_IFS`, `u10_IFS`, `v10_IFS`, `w_AIFS`, `u10_AIFS`, `v10_AIFS`) with clean
  degradation logging if any F7 file is partial.
- Strictly segregated loader for the 12 `2.0 m` Research AWS wind stations (`±30 min` `merge_asof`,
  `elevation_m`, zero mixing into 10m main leaderboard).
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp07_eval.common.config import (
    DEFAULT_STAGING_ROOT,
    DEFAULT_V11_ROOT,
    EXT_DATA_CACHE_DIR,
    OPERATIONAL_STRICT_V11_PATH,
    RESEARCH_AWS_PAIRS_V11_PATH,
    RESEARCH_AWS_STATIONS_V11_PATH,
    enforce_pure_cpu,
    to_utc_ns,
)

WIND_LEADS_ALL: tuple[int, ...] = (12, 24, 36, 48, 60, 72, 96, 120, 144, 168)
WIND_MODEL_ORDER: tuple[str, ...] = ("IFS", "AIFS", "GFS", "GRAPHCAST", "AI_GFS")
WIND_PRIOR_WEIGHTS: tuple[float, ...] = (20.0, 26.0, 6.0, 6.0, 11.0)
WIND_MODEL_NAME_TO_CODE: dict[str, str] = {
    "ecmwf_ifs_hres": "IFS",
    "ecmwf_aifs_single": "AIFS",
    "noaa_gfs": "GFS",
    "noaa_graphcastgfs": "GRAPHCAST",
    "noaa_aigfs": "AI_GFS",
}

WIND_D6_COLS: tuple[str, ...] = (
    "d6_dem_30m_elevation_m",
    "d6_svf",
    "d6_svf_5km",
    "d6_tpi_1km",
    "d6_tpi_5km",
    "d6_tpi_25km",
    "d6_slope_1km_deg",
    "d6_relief_5km",
    "d6_valley_depth_1km_m",
    "d6_valley_depth_5km_m",
    "d6_valley_depth_25km_m",
    "d6_ridge_dist_km",
    "d6_curv_profile_1km_m1",
    "d6_curv_plan_1km_m1",
    "d6_curv_mean_1km_m1",
    "d6_cap_potential_1km",
    "d6_cap_potential_5km",
    "d6_cap_sink_depth_m",
    "d6_horizon_loss_dec_sol_min",
    "d6_horizon_loss_jun_sol_min",
    "d6_glacier_dist_km",
    "d6_lake_dist_km",
    "d6_lc_forest_1km",
    "d6_lc_grass_1km",
    "d6_lc_bare_1km",
    "d6_lc_snow_ice_1km",
    "d6_lc_water_1km",
    "d6_lc_built_1km",
    "d6_grid_offset_km",
    "d6_dem30_minus_model_elev_m",
)

WIND_ATMOS_AUX_COLS: tuple[str, ...] = (
    "fc_rh_pct",
    "fc_cloud_pct",
    "d7_gfs_pblh_m",
    "d7_gfs_surface_pressure_hpa",
    "d7_gfs_n2_stability_s2",
    "d7_gfs_inv_strength_c",
    "d7_gfs_lapse_rate_c_km",
    "d7_gfs_ivt_mag",
    "d7_gfs_thermal_adv_k_day",
    "d7_jet_speed_200hpa_ms",
    "d7_jet_lat_200hpa_deg",
    "d5_ims_snow_binary",
)

GFS_AUX_BACKFILL_V11_PATH: Path = DEFAULT_V11_ROOT / "D4_gfs_aux_backfill" / "gfs_aux_backfill_v1.1.parquet"
SURFACE_OBS_HOURLY_PATH: Path = (
    DEFAULT_STAGING_ROOT / "D4_地面观测与历史业务预报" / "processed" / "surface_obs_hourly.parquet"
)
SURFACE_OBS_AWS_PATH: Path = (
    DEFAULT_STAGING_ROOT / "D4_地面观测与历史业务预报" / "processed" / "surface_obs_research_aws.parquet"
)

_SLOT_KEYS: list[str] = ["station_id", "forecast_init_time", "forecast_lead_hours"]


def load_wind_operational_wide(
    *,
    op_path: Path = OPERATIONAL_STRICT_V11_PATH,
    obs_hourly_path: Path = SURFACE_OBS_HOURLY_PATH,
    gfs_aux_path: Path = GFS_AUX_BACKFILL_V11_PATH,
    ext_cache_dir: Path = EXT_DATA_CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build full unfiltered wide slot panel (`00Z+12Z × 12..168h`) for 10m wind modeling & fair evaluation."""
    enforce_pure_cpu(max_threads=2)

    read_cols = [
        "station_id",
        "model_name",
        "forecast_init_time",
        "forecast_valid_time",
        "init_cycle_utc",
        "forecast_lead_hours",
        "split",
        "elevation",
        "model_grid_elevation_m",
        "dz_model_m",
        "fc_wind_ms",
        *WIND_ATMOS_AUX_COLS,
        *WIND_D6_COLS,
    ]
    raw = pq.read_table(
        op_path,
        columns=read_cols,
        filters=[
            ("init_cycle_utc", "in", [0, 12]),
            ("forecast_lead_hours", "in", list(WIND_LEADS_ALL)),
        ],
    ).to_pandas()

    raw["station_id"] = raw["station_id"].astype(str)
    raw["forecast_init_time"] = to_utc_ns(raw["forecast_init_time"])
    raw["forecast_valid_time"] = to_utc_ns(raw["forecast_valid_time"])
    raw["init_cycle_utc"] = pd.to_numeric(raw["init_cycle_utc"], errors="coerce").astype("int8")
    raw["forecast_lead_hours"] = pd.to_numeric(raw["forecast_lead_hours"], errors="coerce").astype("int16")
    raw["split"] = raw["split"].astype(str)
    raw["station_elev_m"] = pd.to_numeric(raw["elevation"], errors="coerce").combine_first(
        pd.to_numeric(raw["d6_dem_30m_elevation_m"], errors="coerce")
    )
    raw["dz_canon_m"] = pd.to_numeric(raw["model_grid_elevation_m"], errors="coerce") - raw["station_elev_m"]
    raw["dz_canon_m"] = raw["dz_canon_m"].combine_first(pd.to_numeric(raw["dz_model_m"], errors="coerce"))
    raw["d6_dem30_minus_station_elev_m"] = (
        pd.to_numeric(raw["d6_dem_30m_elevation_m"], errors="coerce") - raw["station_elev_m"]
    )
    raw["mcode"] = raw["model_name"].map(WIND_MODEL_NAME_TO_CODE)

    # Build canonical slot spine (1 row per unique station_id, forecast_init_time, forecast_lead_hours)
    # Prefer GFS row for GFS atmos aux columns (100% non-null on GFS)
    raw["is_gfs_rank"] = np.where(raw["model_name"] == "noaa_gfs", 0, 1).astype(np.int8)
    raw_sorted = raw.sort_values([*_SLOT_KEYS, "is_gfs_rank"], kind="mergesort")
    spine_cols = [
        *_SLOT_KEYS,
        "forecast_valid_time",
        "init_cycle_utc",
        "split",
        "station_elev_m",
        "d6_dem30_minus_station_elev_m",
        *WIND_ATMOS_AUX_COLS,
        *WIND_D6_COLS,
    ]
    wide = raw_sorted.drop_duplicates(subset=_SLOT_KEYS, keep="first")[spine_cols].reset_index(drop=True)
    del raw_sorted

    # Attach per-model raw wind & dz_m via fast key-aligned merges
    wind_long = raw[raw["mcode"].notna()][
        [*_SLOT_KEYS, "mcode", "fc_wind_ms", "dz_canon_m", "model_grid_elevation_m"]
    ].copy()
    del raw
    gc.collect()

    # Build static per-(station_id, mcode) dz lookup for slots where model exists in F7 backfill
    stn_model_dz: dict[str, dict[str, float]] = {}
    for code in WIND_MODEL_ORDER:
        sub_m = wind_long[wind_long["mcode"] == code].drop_duplicates(subset=_SLOT_KEYS, keep="first")
        if not sub_m.empty:
            stn_model_dz[code] = (
                sub_m.groupby("station_id", sort=False)["dz_canon_m"].median().to_dict()
            )
            wide = wide.merge(
                sub_m[[*_SLOT_KEYS, "fc_wind_ms", "dz_canon_m"]].rename(
                    columns={"fc_wind_ms": f"w_{code}", "dz_canon_m": f"dz_{code}"}
                ),
                on=_SLOT_KEYS,
                how="left",
            )
            wide[f"has_slot_{code}"] = wide[f"dz_{code}"].notna()
        else:
            stn_model_dz[code] = {}
            wide[f"w_{code}"] = np.nan
            wide[f"dz_{code}"] = np.nan
            wide[f"has_slot_{code}"] = False

    del wind_long
    gc.collect()

    # Merge GFS u10/v10 from gfs_aux_backfill_v1.1.parquet
    gfs_aux = pd.read_parquet(
        gfs_aux_path,
        columns=[*_SLOT_KEYS, "fc_u10_ms", "fc_v10_ms", "fc_wind_ms"],
    )
    gfs_aux["station_id"] = gfs_aux["station_id"].astype(str)
    gfs_aux["forecast_init_time"] = to_utc_ns(gfs_aux["forecast_init_time"])
    gfs_aux["forecast_lead_hours"] = pd.to_numeric(gfs_aux["forecast_lead_hours"], errors="coerce").astype("int16")
    gfs_aux = gfs_aux.drop_duplicates(subset=_SLOT_KEYS, keep="first")
    wide = wide.merge(
        gfs_aux[[*_SLOT_KEYS, "fc_u10_ms", "fc_v10_ms"]].rename(
            columns={"fc_u10_ms": "u10_GFS", "fc_v10_ms": "v10_GFS"}
        ),
        on=_SLOT_KEYS,
        how="left",
    )
    del gfs_aux

    # Merge F7 12Z wind caches (`ifs_12z_wind.parquet`, `aifs_12z_wind.parquet`) with graceful fallback
    cache_stats: dict[str, Any] = {}
    for code, fname in (("IFS", "ifs_12z_wind.parquet"), ("AIFS", "aifs_12z_wind.parquet")):
        fpath = ext_cache_dir / fname
        wide[f"u10_{code}"] = np.nan
        wide[f"v10_{code}"] = np.nan
        if fpath.is_file():
            cf = pd.read_parquet(
                fpath,
                columns=[*_SLOT_KEYS, "fc_u10_ms", "fc_v10_ms", "fc_wind_ms", "provenance_class", "source_url"],
            )
            cf["station_id"] = cf["station_id"].astype(str)
            cf["forecast_init_time"] = to_utc_ns(cf["forecast_init_time"])
            cf["forecast_lead_hours"] = pd.to_numeric(cf["forecast_lead_hours"], errors="coerce").astype("int16")
            if cf.duplicated(subset=_SLOT_KEYS).any():
                raise ValueError(f"Duplicate slot keys in F7 cache {fpath}")
            if "fc_wind_ms" not in cf.columns or cf["fc_wind_ms"].isna().any():
                cf["fc_wind_ms"] = cf["fc_wind_ms"].combine_first(
                    np.hypot(cf["fc_u10_ms"], cf["fc_v10_ms"])
                )
            wide = wide.merge(
                cf[[*_SLOT_KEYS, "fc_wind_ms", "fc_u10_ms", "fc_v10_ms"]].rename(
                    columns={
                        "fc_wind_ms": f"_f7_w_{code}",
                        "fc_u10_ms": f"_f7_u10_{code}",
                        "fc_v10_ms": f"_f7_v10_{code}",
                    }
                ),
                on=_SLOT_KEYS,
                how="left",
            )
            # Only fill on slots where model is structurally present OR 12Z init exists in cache
            before_nn = int(wide[f"w_{code}"].notna().sum())
            wide[f"w_{code}"] = wide[f"w_{code}"].combine_first(wide[f"_f7_w_{code}"])
            wide[f"u10_{code}"] = wide[f"_f7_u10_{code}"]
            wide[f"v10_{code}"] = wide[f"_f7_v10_{code}"]
            # Backfill dz_{code} from static station median dz if F7 added wind on a slot lacking dz
            missing_dz = wide[f"w_{code}"].notna() & wide[f"dz_{code}"].isna()
            if bool(missing_dz.any()) and stn_model_dz[code]:
                wide.loc[missing_dz, f"dz_{code}"] = wide.loc[missing_dz, "station_id"].map(stn_model_dz[code])
            after_nn = int(wide[f"w_{code}"].notna().sum())
            wide.drop(columns=[f"_f7_w_{code}", f"_f7_u10_{code}", f"_f7_v10_{code}"], inplace=True)
            cache_stats[fname] = {
                "present": True,
                "cache_rows": int(len(cf)),
                "cache_unique_inits": int(cf["forecast_init_time"].nunique()),
                "slots_filled": int(after_nn - before_nn),
                "total_non_null_wind_slots": after_nn,
            }
            del cf
        else:
            cache_stats[fname] = {
                "present": False,
                "cache_rows": 0,
                "slots_filled": 0,
                "total_non_null_wind_slots": int(wide[f"w_{code}"].notna().sum()),
            }

    # Exact `obs_time_utc == forecast_valid_time` (`minute == 0`, `hour in {0, 12}`) join from surface_obs_hourly
    obs = pd.read_parquet(
        obs_hourly_path,
        columns=["station_id", "obs_time_utc", "wind_speed_ms", "wind_dir_deg", "source", "tp_qc_flag"],
    )
    obs["obs_time_utc"] = to_utc_ns(obs["obs_time_utc"])
    obs = obs[
        (obs["obs_time_utc"] >= pd.Timestamp("2021-12-31T00:00:00Z"))
        & (obs["obs_time_utc"].dt.minute == 0)
        & (obs["obs_time_utc"].dt.hour.isin([0, 12]))
    ].copy()
    obs["station_id"] = obs["station_id"].astype(str)
    obs = obs.drop_duplicates(subset=["station_id", "obs_time_utc"], keep="first")
    obs = obs.rename(
        columns={
            "obs_time_utc": "forecast_valid_time",
            "wind_speed_ms": "obs_wind_ms",
            "wind_dir_deg": "obs_wind_dir_deg",
            "source": "obs_wind_source",
            "tp_qc_flag": "obs_wind_qc_flag",
        }
    )

    wide = wide.merge(obs, on=["station_id", "forecast_valid_time"], how="left")
    del obs
    gc.collect()

    # Validate zero duplicate slot keys and non-negative obs wind
    assert not wide.duplicated(subset=_SLOT_KEYS).any(), "Duplicate slot keys in wind operational wide panel!"
    obs_fin = wide["obs_wind_ms"].dropna()
    assert float(obs_fin.min()) >= 0.0, f"Negative obs_wind_ms detected: {obs_fin.min()}"

    # Audit missing obs in test split (for transparent summary reporting)
    test_mask = wide["split"] == "test"
    test_na_mask = test_mask & wide["obs_wind_ms"].isna()
    qc_blank_count = int(
        (test_na_mask & (wide["obs_wind_qc_flag"] == "pass_raw_qc_blank_post_20260402")).sum()
    )

    coverage_meta: dict[str, Any] = {
        "total_slots": int(len(wide)),
        "unique_stations": int(wide["station_id"].nunique()),
        "f7_caches": cache_stats,
        "test_total_slots": int(test_mask.sum()),
        "test_missing_obs_wind_slots": int(test_na_mask.sum()),
        "test_missing_obs_due_to_ghcnh_blank_qc": qc_blank_count,
        "obs_match_rule": "exact_obs_time_utc_eq_forecast_valid_time_min0",
    }
    return wide, coverage_meta


def load_wind_aws_2m_appendix(
    *,
    aws_pairs_path: Path = RESEARCH_AWS_PAIRS_V11_PATH,
    aws_stations_path: Path = RESEARCH_AWS_STATIONS_V11_PATH,
    aws_obs_path: Path = SURFACE_OBS_AWS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load strictly segregated `2.0 m` Research AWS wind dataset (`±30 min` `merge_asof`, zero 10m mixing).

    Returns `(aws_pairs_matched_df, aws_wide_slots_df, aws_meta)`.
    """
    enforce_pure_cpu(max_threads=2)
    aws_stns = pd.read_csv(aws_stations_path)
    aws_stns["station_id"] = aws_stns["station_id"].astype(str)

    # Load 2.0m AWS wind observations >= 2022
    ao = pd.read_parquet(
        aws_obs_path,
        columns=["station_id", "obs_time_utc", "wind_speed_ms", "wind_dir_deg", "tp_qc_flag"],
    )
    ao["obs_time_utc"] = to_utc_ns(ao["obs_time_utc"])
    ao["station_id"] = ao["station_id"].astype(str)
    ao = ao[
        (ao["obs_time_utc"] >= pd.Timestamp("2021-12-31T00:00:00Z"))
        & ao["wind_speed_ms"].notna()
        & (ao["wind_speed_ms"] >= 0.0)
    ].copy()
    wind_aws_ids = sorted(ao["station_id"].unique().tolist())

    # Verify 100% of wind AWS stations have sensor_height_m == 2.0
    stns_sub = aws_stns[aws_stns["station_id"].isin(wind_aws_ids)].copy()
    heights = stns_sub["sensor_height_m"].dropna().unique().tolist()
    if heights != [2.0]:
        raise ValueError(f"Expected all wind AWS stations sensor_height_m == 2.0, got {heights}")

    # Load forecast pairs for wind AWS stations with finite fc_wind_ms
    pairs = pd.read_parquet(aws_pairs_path)
    pairs["station_id"] = pairs["station_id"].astype(str)
    pairs["forecast_init_time"] = to_utc_ns(pairs["forecast_init_time"])
    pairs["forecast_valid_time"] = to_utc_ns(pairs["forecast_valid_time"])
    pairs["forecast_lead_hours"] = pd.to_numeric(pairs["forecast_lead_hours"], errors="coerce").astype("int16")
    pairs["init_cycle_utc"] = pd.to_numeric(pairs["init_cycle_utc"], errors="coerce").astype("int8")
    pairs = pairs[
        pairs["station_id"].isin(wind_aws_ids) & pairs["fc_wind_ms"].notna()
    ].copy()
    pairs["mcode"] = pairs["model_name"].map(WIND_MODEL_NAME_TO_CODE)
    pairs = pairs[pairs["mcode"].notna()].copy()

    # Match nearest ±30 min AWS observation per station_id (preserving :30 Zenodo sampling!)
    ao_sorted = ao.sort_values(["obs_time_utc", "station_id"], kind="mergesort").reset_index(drop=True)
    pairs_sorted = pairs.sort_values(["forecast_valid_time", "station_id"], kind="mergesort").reset_index(drop=True)

    matched = pd.merge_asof(
        pairs_sorted,
        ao_sorted[["station_id", "obs_time_utc", "wind_speed_ms", "wind_dir_deg"]].rename(
            columns={"wind_speed_ms": "obs_wind_2m_ms", "wind_dir_deg": "obs_wind_dir_deg"}
        ),
        left_on="forecast_valid_time",
        right_on="obs_time_utc",
        by="station_id",
        tolerance=pd.Timedelta("30min"),
        direction="nearest",
    )
    matched = matched[matched["obs_wind_2m_ms"].notna()].copy()
    matched["obs_offset_min_wind"] = (
        (matched["obs_time_utc"] - matched["forecast_valid_time"]).dt.total_seconds() / 60.0
    )

    # Join static D6 + elevation_m + sensor_height_m from research_aws_stations_v1.1.csv
    d6_avail = [c for c in WIND_D6_COLS if c in stns_sub.columns]
    stn_meta_cols = ["station_id", "elevation_m", "sensor_height_m", *d6_avail]
    matched = matched.merge(stns_sub[stn_meta_cols], on="station_id", how="left")
    matched["station_elev_m"] = pd.to_numeric(matched["elevation_m"], errors="coerce").combine_first(
        pd.to_numeric(matched["d6_dem_30m_elevation_m"], errors="coerce")
    )
    matched["dz_canon_m"] = pd.to_numeric(matched["dz_model_m"], errors="coerce").combine_first(
        pd.to_numeric(matched["model_elev_m"], errors="coerce") - matched["station_elev_m"]
    )
    matched["d6_dem30_minus_station_elev_m"] = (
        pd.to_numeric(matched["d6_dem_30m_elevation_m"], errors="coerce") - matched["station_elev_m"]
    )
    matched["d6_grid_offset_km"] = pd.to_numeric(matched.get("model_grid_offset_km"), errors="coerce")
    matched["d6_dem30_minus_model_elev_m"] = (
        pd.to_numeric(matched["d6_dem_30m_elevation_m"], errors="coerce")
        - pd.to_numeric(matched["model_elev_m"], errors="coerce")
    )
    matched["split"] = "research_aws"

    # Also build wide slot-level AWS DataFrame for multi-model (`IFS ∩ GFS`, `TP07-Ext-Wind10m` cold start)
    matched["is_gfs_rank"] = np.where(matched["mcode"] == "GFS", 0, 1).astype(np.int8)
    m_sorted = matched.sort_values([*_SLOT_KEYS, "is_gfs_rank"], kind="mergesort")
    wide_base_cols = [
        *_SLOT_KEYS,
        "forecast_valid_time",
        "init_cycle_utc",
        "split",
        "station_elev_m",
        "sensor_height_m",
        "obs_wind_2m_ms",
        "obs_wind_dir_deg",
        "d6_dem30_minus_station_elev_m",
        "d6_grid_offset_km",
        "d6_dem30_minus_model_elev_m",
        *[c for c in ("fc_rh_pct", "fc_cloud_pct") if c in matched.columns],
        *d6_avail,
    ]
    aws_wide = m_sorted.drop_duplicates(subset=_SLOT_KEYS, keep="first")[wide_base_cols].reset_index(drop=True)
    # Add missing D7/D5 cols as NaN so WindColdHead evaluates seamlessly with zero-history aux fallback
    for col in WIND_ATMOS_AUX_COLS:
        if col not in aws_wide.columns:
            aws_wide[col] = np.nan
    for code in WIND_MODEL_ORDER:
        sub_m = matched[matched["mcode"] == code].drop_duplicates(subset=_SLOT_KEYS, keep="first")
        if not sub_m.empty:
            aws_wide = aws_wide.merge(
                sub_m[[*_SLOT_KEYS, "fc_wind_ms", "dz_canon_m"]].rename(
                    columns={"fc_wind_ms": f"w_{code}", "dz_canon_m": f"dz_{code}"}
                ),
                on=_SLOT_KEYS,
                how="left",
            )
        else:
            aws_wide[f"w_{code}"] = np.nan
            aws_wide[f"dz_{code}"] = np.nan

    aws_meta = {
        "n_wind_aws_stations": int(len(wind_aws_ids)),
        "wind_aws_station_ids": wind_aws_ids,
        "sensor_height_m": 2.0,
        "forecast_height_m": 10.0,
        "match_rule": "merge_asof_nearest_pm30min",
        "total_matched_pairs": int(len(matched)),
        "total_unique_slots": int(len(aws_wide)),
        "per_model_pair_counts": {
            str(k): int(v) for k, v in matched.groupby("mcode").size().items()
        },
        "per_model_station_counts": {
            str(k): int(v) for k, v in matched.groupby("mcode")["station_id"].nunique().items()
        },
    }
    return matched, aws_wide, aws_meta


__all__ = [
    "GFS_AUX_BACKFILL_V11_PATH",
    "SURFACE_OBS_AWS_PATH",
    "SURFACE_OBS_HOURLY_PATH",
    "WIND_ATMOS_AUX_COLS",
    "WIND_D6_COLS",
    "WIND_LEADS_ALL",
    "WIND_MODEL_NAME_TO_CODE",
    "WIND_MODEL_ORDER",
    "WIND_PRIOR_WEIGHTS",
    "load_wind_aws_2m_appendix",
    "load_wind_operational_wide",
]
