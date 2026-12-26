"""Option A Day 1–3 alignment, Dual-Rubric ground truth (`SFLAG=2` cured), and wide daily panel loader for M3 F9.

Option A Full UTC Calendar Day Alignment:
- Every target UTC day `T` covers exact `(T 00:00Z, (T+1) 00:00Z]` with completion timestamp
  `obs_valid_end_utc = (T + 1 day) 00:00:00Z`.
- `00Z` init (`D 00:00Z`): Days 1/2/3 -> `D / D+1 / D+2`, `lead_h_end = 24 / 48 / 72h`,
  4-step `{6,12,18,24} / {30,36,42,48} / {54,60,66,72}h` (ZERO `f000` leakage!).
- `12Z` init (`D 12:00Z`): Days 1/2/3 -> `D+1 / D+2 / D+3`, `lead_h_end = 36 / 60 / 84h`,
  4-step `{18,24,30,36} / {42,48,54,60} / {66,72,78,84}h`.

Dual-Rubric Ground Truth:
1. Primary (`official_daily_extrema`): merges `surface_obs_daily.parquet` + F7 `ogimet_synop_333_backfill.parquet`.
   On `>= 2025-06-01`, `OGIMET_SYNOP` (`(D+1) 00Z` continuous 24h `333`) takes Rank 1 priority, curing BOTH
   post-`2025-08-24` missing stations AND NOAA `SFLAG=2` (`03..21Z` dawn-excluding) corruption!
2. Secondary (`synoptic_4step_tmax4_tmin4`): exact `minute == 0` `(00Z, 24Z]` = `{T 06Z, T 12Z, T 18Z, (T+1) 00Z}`
   requiring `n_steps == 4` from `surface_obs_hourly.parquet` supplemented per missing step by Ogimet Section 1
   `1snTTT` (`surface_obs_hourly > OGIMET_SYNOP_6H`).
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
    EXT_DATA_CACHE_DIR,
    HOLDOUT_9_IDS,
    OPERATIONAL_STRICT_V11_PATH,
    enforce_pure_cpu,
    to_utc_ns,
)
from tp07_eval.ext_vars.backfill_common import IFS_DAY_STEPS_3H, SYNOPTIC_DAY_STEPS_6H

SURFACE_OBS_DAILY_PATH: Path = (
    DEFAULT_STAGING_ROOT / "D4_地面观测与历史业务预报" / "processed" / "surface_obs_daily.parquet"
)
SURFACE_OBS_HOURLY_PATH: Path = (
    DEFAULT_STAGING_ROOT / "D4_地面观测与历史业务预报" / "processed" / "surface_obs_hourly.parquet"
)
D4_CLASS1_OP_PATH: Path = (
    DEFAULT_STAGING_ROOT / "D4_地面观测与历史业务预报" / "processed" / "forecast_obs_pairs_class1_operational.parquet"
)

# Exact split purge boundaries under Option A
DAILY_TRAIN_TARGET_MAX_UTC: pd.Timestamp = pd.Timestamp("2024-06-27T00:00:00Z")
DAILY_VAL_INIT_MIN_UTC: pd.Timestamp = pd.Timestamp("2024-07-12T00:00:00Z")
DAILY_VAL_TARGET_MIN_UTC: pd.Timestamp = pd.Timestamp("2024-07-15T00:00:00Z")
DAILY_VAL_TARGET_MAX_UTC: pd.Timestamp = pd.Timestamp("2025-06-30T00:00:00Z")
DAILY_TEST_INIT_MIN_UTC: pd.Timestamp = pd.Timestamp("2025-07-12T00:00:00Z")
DAILY_TEST_TARGET_MIN_UTC: pd.Timestamp = pd.Timestamp("2025-07-15T00:00:00Z")

EXTREMA_D6_44_COLS: tuple[str, ...] = (
    "d6_dem_30m_elevation_m",
    "d6_svf",
    "d6_svf_5km",
    "d6_slope_1km_deg",
    "d6_tpi_1km",
    "d6_tpi_5km",
    "d6_tpi_25km",
    "d6_relief_5km",
    "d6_valley_depth_1km_m",
    "d6_valley_depth_5km_m",
    "d6_valley_depth_25km_m",
    "d6_ridge_dist_km",
    "d6_curv_profile_1km_m1",
    "d6_curv_plan_1km_m1",
    "d6_curv_mean_1km_m1",
    "d6_glacier_dist_km",
    "d6_glacier_frac_5km",
    "d6_glacier_frac_25km",
    "d6_lake_dist_km",
    "d6_lake_frac_5km",
    "d6_nearest_lake_area_km2",
    "d6_cap_potential_500m",
    "d6_cap_potential_1km",
    "d6_cap_potential_5km",
    "d6_cap_potential_10km",
    "d6_cap_sink_depth_m",
    "d6_cap_sink_depth_15km_m",
    "d6_pot_rad_jun_sol_wm2",
    "d6_pot_rad_dec_sol_wm2",
    "d6_pot_rad_annual_wm2",
    "d6_insol_jun_sol_mj_m2_day",
    "d6_insol_dec_sol_mj_m2_day",
    "d6_topo_sunrise_utc_hr_jun_sol",
    "d6_topo_sunrise_utc_hr_dec_sol",
    "d6_topo_sunset_utc_hr_dec_sol",
    "d6_horizon_loss_jun_sol_min",
    "d6_horizon_loss_dec_sol_min",
    "d6_horizon_loss_annual_min",
    "d6_lc_forest_1km",
    "d6_lc_grass_1km",
    "d6_lc_bare_1km",
    "d6_lc_snow_ice_1km",
    "d6_lc_water_1km",
    "d6_lc_built_1km",
)


def map_option_a_slot(init_time_utc: pd.Timestamp | str, forecast_day: int) -> dict[str, Any]:
    """Map `(init_time_utc, forecast_day in {1,2,3})` to exact Option A UTC calendar day & lead metadata."""
    ts = pd.Timestamp(init_time_utc)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    cyc = int(ts.hour)
    if cyc not in (0, 12):
        raise ValueError(f"Option A only supports 00Z or 12Z init_cycle_utc, got {cyc} ({ts})")
    fday = int(forecast_day)
    if fday not in (1, 2, 3):
        raise ValueError(f"forecast_day must be in {{1, 2, 3}}, got {fday}")

    day_offset = (fday - 1) if cyc == 0 else fday
    target_date = ts.floor("D") + pd.Timedelta(days=day_offset)
    obs_valid_end = target_date + pd.Timedelta(days=1)
    steps_3h = IFS_DAY_STEPS_3H[cyc][fday]
    steps_6h = SYNOPTIC_DAY_STEPS_6H[cyc][fday]
    assert 0 not in steps_3h and 0 not in steps_6h, "f000 analysis step forbidden in Option A!"
    assert len(steps_3h) == 8 and len(steps_6h) == 4
    return {
        "init_cycle_utc": cyc,
        "forecast_day": fday,
        "target_date_utc": target_date.as_unit("ns"),
        "obs_valid_end_utc": obs_valid_end.as_unit("ns"),
        "lead_h_start": int(steps_6h[0] - 6),
        "lead_h_end": int(steps_6h[-1]),
        "ifs_steps_3h": steps_3h,
        "gfs_steps_6h": steps_6h,
        "synoptic_steps_6h": steps_6h,
    }


def assign_option_a_split(
    station_id: pd.Series,
    init_time_utc: pd.Series,
    target_date_utc: pd.Series,
) -> pd.Series:
    """Assign exact purge-gap-respecting splits (`train`, `val`, `test`, `holdout_test`, `purge`)."""
    stn = station_id.astype(str)
    its = to_utc_ns(init_time_utc)
    td = to_utc_ns(target_date_utc)
    is_h9 = stn.isin(HOLDOUT_9_IDS)

    out = np.full(len(stn), "purge", dtype=object)
    tr_m = (~is_h9) & (td <= DAILY_TRAIN_TARGET_MAX_UTC)
    va_m = (~is_h9) & (its >= DAILY_VAL_INIT_MIN_UTC) & (td >= DAILY_VAL_TARGET_MIN_UTC) & (td <= DAILY_VAL_TARGET_MAX_UTC)
    te_m = (~is_h9) & (its >= DAILY_TEST_INIT_MIN_UTC) & (td >= DAILY_TEST_TARGET_MIN_UTC)
    ho_m = is_h9 & (
        (td <= DAILY_TRAIN_TARGET_MAX_UTC)
        | ((its >= DAILY_VAL_INIT_MIN_UTC) & (td >= DAILY_VAL_TARGET_MIN_UTC) & (td <= DAILY_VAL_TARGET_MAX_UTC))
        | ((its >= DAILY_TEST_INIT_MIN_UTC) & (td >= DAILY_TEST_TARGET_MIN_UTC))
    )
    out[tr_m.to_numpy()] = "train"
    out[va_m.to_numpy()] = "val"
    out[te_m.to_numpy()] = "test"
    out[ho_m.to_numpy()] = "holdout_test"
    return pd.Series(out, index=station_id.index, dtype="object")


def _apply_physical_extrema_bounds(
    df: pd.DataFrame,
    tmax_col: str,
    tmin_col: str,
) -> tuple[pd.DataFrame, int]:
    """Enforce `-60 <= tmin <= tmax <= +50°C` and `tmax - tmin <= 45°C`, nullifying invalid pairs."""
    out = df.copy()
    tx = pd.to_numeric(out[tmax_col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    tn = pd.to_numeric(out[tmin_col], errors="coerce").to_numpy(dtype=np.float64, copy=True)

    bad_tx = np.isfinite(tx) & ((tx < -60.0) | (tx > 50.0))
    bad_tn = np.isfinite(tn) & ((tn < -60.0) | (tn > 50.0))
    both = np.isfinite(tx) & np.isfinite(tn)
    bad_pair = both & ((tx < tn) | ((tx - tn) > 45.0))

    n_dropped = int(np.sum(bad_tx | bad_tn | bad_pair))
    tx[bad_tx | bad_pair] = np.nan
    tn[bad_tn | bad_pair] = np.nan
    out[tmax_col] = tx
    out[tmin_col] = tn
    return out, n_dropped


def extrema_obs_availability(df: pd.DataFrame, variable: str) -> pd.Series:
    """Return the later of the daily window end, source report time, and observed arrival."""
    available = to_utc_ns(df["obs_valid_end_utc"])
    hour_col = f"{variable}_source_hour_utc"
    if hour_col in df:
        source_hour = pd.to_numeric(df[hour_col], errors="coerce")
        delay = (source_hour - 24.0).clip(lower=0).fillna(0.0)
        available = available + pd.to_timedelta(delay, unit="h")
    if "obs_first_seen_utc" in df:
        seen = to_utc_ns(df["obs_first_seen_utc"])
        available = available.mask(seen.isna() | (seen > available), seen)
    return available


def load_dual_rubric_ground_truth(
    *,
    obs_daily_path: Path = SURFACE_OBS_DAILY_PATH,
    obs_hourly_path: Path = SURFACE_OBS_HOURLY_PATH,
    ext_cache_dir: Path = EXT_DATA_CACHE_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build Primary Official Daily Extrema (`SFLAG=2`-cured) & Secondary 4-Step `Tmax4/Tmin4` `(00Z, 24Z]` obs."""
    enforce_pure_cpu(max_threads=2)

    # ---- 1. Load Ogimet 333 + Section 1 6h cache if present ----
    og_path = ext_cache_dir / "ogimet_synop_333_backfill.parquet"
    og_df = pd.DataFrame()
    if og_path.is_file():
        og_df = pd.read_parquet(og_path)
        if not og_df.empty:
            og_df["station_id"] = og_df["station_id"].astype(str)
            og_df["target_date_utc"] = to_utc_ns(og_df["target_date_utc"]).dt.floor("D")

    # ---- 2. Primary Official Daily Extrema (`surface_obs_daily` + Ogimet `333`) ----
    daily = pd.read_parquet(
        obs_daily_path,
        columns=["station_id", "obs_time_utc", "source", "tmax_c", "tmin_c", "raw_qc_flag", "tp_qc_flag"],
    )
    daily["station_id"] = daily["station_id"].astype(str)
    daily["target_date_utc"] = to_utc_ns(daily["obs_time_utc"]).dt.floor("D")
    daily = daily[daily["target_date_utc"] >= pd.Timestamp("2021-12-20T00:00:00Z")].copy()

    # Drop explicit fail/QFLAG suspect rows
    tp_qc = daily["tp_qc_flag"].astype(str)
    raw_qc = daily["raw_qc_flag"].astype(str)
    qflag_bad = tp_qc.str.startswith("fail") | raw_qc.str.contains("QFLAG=", na=False)
    n_qflag_dropped = int(qflag_bad.sum())
    daily = daily.loc[~qflag_bad].copy()

    daily["is_sflag2"] = (daily["source"] == "NOAA_GHCND") & (
        daily["raw_qc_flag"].astype(str).str.contains("SFLAG=2", na=False)
    )
    daily, n_daily_phys_dropped = _apply_physical_extrema_bounds(daily, "tmax_c", "tmin_c")
    daily = daily.drop_duplicates(subset=["station_id", "target_date_utc"], keep="first")

    sflag2_total_ge_202506 = int(
        (daily["is_sflag2"] & (daily["target_date_utc"] >= pd.Timestamp("2025-06-01T00:00:00Z"))).sum()
    )

    # Merge Ogimet onto daily with exact SFLAG=2-curing precedence:
    # - >= 2025-06-01: OGIMET_SYNOP > clean NOAA_GHCND > NOAA_GSOD > fallback SFLAG=2
    # - <  2025-06-01: clean NOAA_GHCND > NOAA_GSOD > OGIMET_SYNOP > SFLAG=2
    daily_slim = daily[
        ["station_id", "target_date_utc", "source", "tmax_c", "tmin_c", "is_sflag2"]
    ].rename(
        columns={
            "source": "noaa_source",
            "tmax_c": "noaa_tmax_c",
            "tmin_c": "noaa_tmin_c",
            "is_sflag2": "noaa_is_sflag2",
        }
    )

    if not og_df.empty:
        og_clean, n_og_phys_dropped = _apply_physical_extrema_bounds(
            og_df[[
                "station_id", "target_date_utc", "tmax_c", "tmin_c",
                "tmax_source_hour_utc", "tmin_source_hour_utc",
            ]].copy(),
            "tmax_c",
            "tmin_c",
        )
        og_slim = og_clean.rename(
            columns={
                "tmax_c": "og_tmax_c",
                "tmin_c": "og_tmin_c",
            }
        ).drop_duplicates(subset=["station_id", "target_date_utc"], keep="last")
        merged = daily_slim.merge(og_slim, on=["station_id", "target_date_utc"], how="outer")
    else:
        n_og_phys_dropped = 0
        merged = daily_slim.copy()
        merged["og_tmax_c"] = np.nan
        merged["og_tmin_c"] = np.nan
        merged["tmax_source_hour_utc"] = np.nan
        merged["tmin_source_hour_utc"] = np.nan

    post_jun25 = merged["target_date_utc"] >= pd.Timestamp("2025-06-01T00:00:00Z")
    noaa_s2 = merged["noaa_is_sflag2"].fillna(False).to_numpy(dtype=bool)
    og_tx = pd.to_numeric(merged["og_tmax_c"], errors="coerce").to_numpy(dtype=np.float64)
    og_tn = pd.to_numeric(merged["og_tmin_c"], errors="coerce").to_numpy(dtype=np.float64)
    no_tx = pd.to_numeric(merged["noaa_tmax_c"], errors="coerce").to_numpy(dtype=np.float64)
    no_tn = pd.to_numeric(merged["noaa_tmin_c"], errors="coerce").to_numpy(dtype=np.float64)
    no_src = merged["noaa_source"].fillna("").astype(str).to_numpy()
    pj_arr = post_jun25.to_numpy(dtype=bool)

    # Choose Tmax & Tmin independently with consistent precedence, then enforce tmax >= tmin
    use_og_tx = (pj_arr & np.isfinite(og_tx)) | ((~pj_arr) & (~np.isfinite(no_tx)) & np.isfinite(og_tx))
    use_og_tn = (pj_arr & np.isfinite(og_tn)) | ((~pj_arr) & (~np.isfinite(no_tn)) & np.isfinite(og_tn))

    obs_tmax = np.where(use_og_tx, og_tx, no_tx)
    obs_tmin = np.where(use_og_tn, og_tn, no_tn)
    src_tmax = np.where(use_og_tx, "OGIMET_SYNOP", np.where(np.isfinite(no_tx), no_src, ""))
    src_tmin = np.where(use_og_tn, "OGIMET_SYNOP", np.where(np.isfinite(no_tn), no_src, ""))
    used_sflag2_tx = (~use_og_tx) & noaa_s2 & np.isfinite(no_tx)
    used_sflag2_tn = (~use_og_tn) & noaa_s2 & np.isfinite(no_tn)

    official_df = pd.DataFrame(
        {
            "station_id": merged["station_id"].astype(str),
            "target_date_utc": to_utc_ns(merged["target_date_utc"]),
            "obs_tmax_official": obs_tmax,
            "obs_tmin_official": obs_tmin,
            "obs_tmax_source": src_tmax,
            "obs_tmin_source": src_tmin,
            "obs_used_sflag2_fallback": (used_sflag2_tx | used_sflag2_tn),
        }
    )
    official_df, n_merged_phys_dropped = _apply_physical_extrema_bounds(
        official_df, "obs_tmax_official", "obs_tmin_official"
    )
    for variable, use_og in (("tmax", use_og_tx), ("tmin", use_og_tn)):
        hour_col = f"{variable}_source_hour_utc"
        hour = pd.to_numeric(merged[hour_col], errors="coerce").where(use_og, 24.0)
        hour = hour.where(official_df[f"obs_{variable}_official"].notna())
        official_df[hour_col] = hour
        official_df[f"obs_{variable}_avail_utc"] = (
            official_df["target_date_utc"] + pd.to_timedelta(hour, unit="h")
        )
    official_df = official_df[
        official_df["obs_tmax_official"].notna() | official_df["obs_tmin_official"].notna()
    ].reset_index(drop=True)

    sflag2_replaced_tx = int(np.sum(pj_arr & noaa_s2 & use_og_tx))
    sflag2_remaining_post_jun25 = int(
        (official_df["obs_used_sflag2_fallback"] & (official_df["target_date_utc"] >= pd.Timestamp("2025-06-01T00:00:00Z"))).sum()
    )

    # ---- 3. Secondary 4-Synoptic-Step `Tmax4/Tmin4` (`(00Z, 24Z]` = `{06, 12, 18, 24}Z`, exact min==0) ----
    hourly = pd.read_parquet(
        obs_hourly_path,
        columns=["station_id", "obs_time_utc", "t2m_c", "tp_qc_flag"],
    )
    hourly["obs_time_utc"] = to_utc_ns(hourly["obs_time_utc"])
    hourly = hourly[
        (hourly["obs_time_utc"] >= pd.Timestamp("2021-12-20T00:00:00Z"))
        & (hourly["obs_time_utc"].dt.minute == 0)
        & (hourly["obs_time_utc"].dt.hour.isin([0, 6, 12, 18]))
        & (~hourly["tp_qc_flag"].astype(str).str.startswith("fail"))
        & hourly["t2m_c"].notna()
    ].copy()
    hourly["station_id"] = hourly["station_id"].astype(str)
    hourly = hourly.drop_duplicates(subset=["station_id", "obs_time_utc"], keep="first")

    # Map `(00Z, 24Z]` to target UTC day: `(obs_time_utc - 1h).floor('D')`
    hourly["target_date_utc"] = (hourly["obs_time_utc"] - pd.Timedelta(hours=1)).dt.floor("D")
    hr_raw = hourly["obs_time_utc"].dt.hour
    hourly["step_hr"] = np.where(hr_raw == 0, 24, hr_raw).astype(np.int8)

    piv4 = hourly.pivot(index=["station_id", "target_date_utc"], columns="step_hr", values="t2m_c")
    piv4.columns = [f"h_{int(c):02d}z" for c in piv4.columns]
    piv4 = piv4.reset_index()
    for col in ("h_06z", "h_12z", "h_18z", "h_24z"):
        if col not in piv4.columns:
            piv4[col] = np.nan
    del hourly
    gc.collect()

    n_4step_before_ogimet = int(piv4[["h_06z", "h_12z", "h_18z", "h_24z"]].notna().all(axis=1).sum())

    # Supplement missing 6h steps (`surface_obs_hourly > OGIMET_SYNOP_6H`) using Ogimet Section 1 `1snTTT`
    if not og_df.empty and "obs_t2m_06z_c" in og_df.columns:
        og6 = og_df[
            ["station_id", "target_date_utc", "obs_t2m_06z_c", "obs_t2m_12z_c", "obs_t2m_18z_c", "obs_t2m_24z_c"]
        ].drop_duplicates(subset=["station_id", "target_date_utc"], keep="last")
        piv4 = piv4.merge(og6, on=["station_id", "target_date_utc"], how="outer")
        piv4["obs4_used_ogimet_supplement"] = False
        for hcol, ocol in (
            ("h_06z", "obs_t2m_06z_c"),
            ("h_12z", "obs_t2m_12z_c"),
            ("h_18z", "obs_t2m_18z_c"),
            ("h_24z", "obs_t2m_24z_c"),
        ):
            filled = piv4[hcol].isna() & piv4[ocol].notna()
            piv4["obs4_used_ogimet_supplement"] |= filled
            piv4[hcol] = piv4[hcol].combine_first(piv4[ocol])
        piv4.drop(columns=["obs_t2m_06z_c", "obs_t2m_12z_c", "obs_t2m_18z_c", "obs_t2m_24z_c"], inplace=True)
    else:
        piv4["obs4_used_ogimet_supplement"] = False

    mat4 = piv4[["h_06z", "h_12z", "h_18z", "h_24z"]].to_numpy(dtype=np.float64)
    n_steps = np.sum(np.isfinite(mat4), axis=1)
    complete4 = n_steps == 4
    syn4_df = piv4.loc[complete4, ["station_id", "target_date_utc", "obs4_used_ogimet_supplement"]].copy()
    syn4_df["target_date_utc"] = to_utc_ns(syn4_df["target_date_utc"])
    syn4_df["obs_tmax4"] = np.max(mat4[complete4], axis=1)
    syn4_df["obs_tmin4"] = np.min(mat4[complete4], axis=1)
    syn4_df, n_syn4_phys_dropped = _apply_physical_extrema_bounds(syn4_df, "obs_tmax4", "obs_tmin4")
    syn4_df = syn4_df[syn4_df["obs_tmax4"].notna() & syn4_df["obs_tmin4"].notna()].reset_index(drop=True)

    gt_meta = {
        "ogimet_cache_present": bool(og_path.is_file() and not og_df.empty),
        "ogimet_cache_rows": int(len(og_df)),
        "ogimet_unique_stations": int(og_df["station_id"].nunique()) if not og_df.empty else 0,
        "daily_qflag_dropped": n_qflag_dropped,
        "daily_phys_dropped": n_daily_phys_dropped + n_og_phys_dropped + n_merged_phys_dropped,
        "sflag2_rows_ge_202506_in_raw_noaa": sflag2_total_ge_202506,
        "sflag2_rows_replaced_by_ogimet_ge_202506": sflag2_replaced_tx,
        "sflag2_rows_remaining_ge_202506": sflag2_remaining_post_jun25,
        "official_station_days_total": int(len(official_df)),
        "syn4_station_days_before_ogimet": n_4step_before_ogimet,
        "syn4_station_days_after_ogimet": int(len(syn4_df)),
        "syn4_phys_dropped": n_syn4_phys_dropped,
    }
    return official_df, syn4_df, gt_meta


def _build_aifs_and_legacy_ifs_4step(
    *,
    op_path: Path,
    d4_class1_path: Path,
    ext_cache_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble complete 4-step `Tmax4/Tmin4` for AIFS (`op_strict_v1.1` + `aifs_6h_d23_t2m`) & pre-2024 IFS (`d4_class1_op`)."""
    # 1. AIFS: combine op_strict_v1.1 {12,24,36,48,60,72}h + F7 aifs_6h_d23_t2m {6,18,30,42,54,66,78,84}h
    op_aifs = pq.read_table(
        op_path,
        columns=["station_id", "forecast_init_time", "init_cycle_utc", "forecast_lead_hours", "forecast_value"],
        filters=[
            ("model_name", "==", "ecmwf_aifs_single"),
            ("init_cycle_utc", "in", [0, 12]),
            ("forecast_lead_hours", "in", [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84]),
        ],
    ).to_pandas()
    op_aifs["station_id"] = op_aifs["station_id"].astype(str)
    op_aifs["forecast_init_time"] = to_utc_ns(op_aifs["forecast_init_time"])
    op_aifs["init_cycle_utc"] = pd.to_numeric(op_aifs["init_cycle_utc"], errors="coerce").astype("int8")
    op_aifs["forecast_lead_hours"] = pd.to_numeric(op_aifs["forecast_lead_hours"], errors="coerce").astype("int16")
    op_aifs = op_aifs.rename(columns={"forecast_value": "fc_t2m_c"})

    aifs_cache_p = ext_cache_dir / "aifs_6h_d23_t2m.parquet"
    frames_aifs = [op_aifs]
    if aifs_cache_p.is_file():
        cf = pd.read_parquet(
            aifs_cache_p,
            columns=["station_id", "forecast_init_time", "init_cycle_utc", "forecast_lead_hours", "fc_t2m_c"],
        )
        cf["station_id"] = cf["station_id"].astype(str)
        cf["forecast_init_time"] = to_utc_ns(cf["forecast_init_time"])
        cf["init_cycle_utc"] = cf["init_cycle_utc"].astype("int8")
        cf["forecast_lead_hours"] = cf["forecast_lead_hours"].astype("int16")
        frames_aifs.append(cf)

    # Also grab any {6,18}h from d4_class1_op if missing
    aifs_long = pd.concat(frames_aifs, ignore_index=True)
    aifs_long = aifs_long.drop_duplicates(
        subset=["station_id", "forecast_init_time", "forecast_lead_hours"], keep="last"
    )

    def _agg_long_to_4step(long_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        if long_df.empty:
            return pd.DataFrame(
                columns=[
                    "station_id",
                    "forecast_init_time",
                    "forecast_day",
                    f"fc_tmax4_{prefix}",
                    f"fc_tmin4_{prefix}",
                ]
            )
        rows_out: list[pd.DataFrame] = []
        for cyc in (0, 12):
            sub_c = long_df[long_df["init_cycle_utc"] == cyc]
            if sub_c.empty:
                continue
            for fday in (1, 2, 3):
                steps = SYNOPTIC_DAY_STEPS_6H[cyc][fday]
                sd = sub_c[sub_c["forecast_lead_hours"].isin(steps)]
                if sd.empty:
                    continue
                grp = sd.groupby(["station_id", "forecast_init_time"], sort=False)["fc_t2m_c"].agg(
                    cnt="count", mx="max", mn="min"
                )
                grp = grp[grp["cnt"] == 4].reset_index()
                if grp.empty:
                    continue
                grp["forecast_day"] = np.int8(fday)
                grp = grp.rename(columns={"mx": f"fc_tmax4_{prefix}", "mn": f"fc_tmin4_{prefix}"})
                rows_out.append(
                    grp[["station_id", "forecast_init_time", "forecast_day", f"fc_tmax4_{prefix}", f"fc_tmin4_{prefix}"]]
                )
        if not rows_out:
            return pd.DataFrame(
                columns=[
                    "station_id",
                    "forecast_init_time",
                    "forecast_day",
                    f"fc_tmax4_{prefix}",
                    f"fc_tmin4_{prefix}",
                ]
            )
        return pd.concat(rows_out, ignore_index=True)

    aifs_4step = _agg_long_to_4step(aifs_long, "AIFS")
    del op_aifs, aifs_long

    # 2. Pre-S3 IFS Day-1 4-step (`2022` WB2 in d4_class1_op has {6,12,18,24}h on 00Z!)
    ifs_legacy_4step = pd.DataFrame(
        columns=["station_id", "forecast_init_time", "forecast_day", "fc_tmax4_IFS_leg", "fc_tmin4_IFS_leg"]
    )
    if d4_class1_path.is_file():
        d4_ifs = pq.read_table(
            d4_class1_path,
            columns=["station_id", "forecast_init_time", "init_cycle_utc", "forecast_lead_hours", "forecast_value"],
            filters=[
                ("model_name", "==", "ecmwf_ifs_hres"),
                ("init_cycle_utc", "==", 0),
                ("forecast_lead_hours", "in", [6, 12, 18, 24]),
            ],
        ).to_pandas()
        d4_ifs["forecast_init_time"] = to_utc_ns(d4_ifs["forecast_init_time"])
        d4_ifs = d4_ifs[
            (d4_ifs["forecast_init_time"] >= pd.Timestamp("2021-12-25T00:00:00Z"))
            & (d4_ifs["forecast_init_time"] < pd.Timestamp("2024-02-29T00:00:00Z"))
        ].copy()
        d4_ifs["station_id"] = d4_ifs["station_id"].astype(str)
        d4_ifs["init_cycle_utc"] = d4_ifs["init_cycle_utc"].astype("int8")
        d4_ifs["forecast_lead_hours"] = d4_ifs["forecast_lead_hours"].astype("int16")
        d4_ifs = d4_ifs.rename(columns={"forecast_value": "fc_t2m_c"}).drop_duplicates(
            subset=["station_id", "forecast_init_time", "forecast_lead_hours"], keep="last"
        )
        ifs_legacy_4step = _agg_long_to_4step(d4_ifs, "IFS_leg")
        del d4_ifs

    gc.collect()
    return aifs_4step, ifs_legacy_4step


def load_tmax_tmin_daily_panel(
    *,
    op_path: Path = OPERATIONAL_STRICT_V11_PATH,
    ext_cache_dir: Path = EXT_DATA_CACHE_DIR,
    obs_daily_path: Path = SURFACE_OBS_DAILY_PATH,
    obs_hourly_path: Path = SURFACE_OBS_HOURLY_PATH,
    d4_class1_path: Path = D4_CLASS1_OP_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build full unfiltered Option A Day 1–3 (`00Z` & `12Z`) daily panel for F9 `Tmax` & `Tmin`."""
    enforce_pure_cpu(max_threads=2)

    # 1. Load static station D6 metadata + per-model dz_m + GFS 00Z/12Z aux from op_strict_v1.1
    stns_raw = pq.read_table(
        op_path,
        columns=[
            "station_id",
            "model_name",
            "elevation",
            "model_grid_elevation_m",
            "dz_model_m",
            "d6_grid_offset_km",
            "d6_dem30_minus_model_elev_m",
            *EXTREMA_D6_44_COLS,
        ],
        filters=[("model_name", "in", ["noaa_gfs", "ecmwf_ifs_hres", "ecmwf_aifs_single"])],
    ).to_pandas()
    stns_raw["station_id"] = stns_raw["station_id"].astype(str)
    stns_raw["station_elev_m"] = pd.to_numeric(stns_raw["elevation"], errors="coerce").combine_first(
        pd.to_numeric(stns_raw["d6_dem_30m_elevation_m"], errors="coerce")
    )
    stns_raw["dz_canon_m"] = pd.to_numeric(stns_raw["model_grid_elevation_m"], errors="coerce") - stns_raw["station_elev_m"]
    stns_raw["dz_canon_m"] = stns_raw["dz_canon_m"].combine_first(pd.to_numeric(stns_raw["dz_model_m"], errors="coerce"))
    stns_raw["d6_dem30_minus_station_elev_m"] = (
        pd.to_numeric(stns_raw["d6_dem_30m_elevation_m"], errors="coerce") - stns_raw["station_elev_m"]
    )

    stn_static = (
        stns_raw.sort_values(["station_id", "model_name"], kind="mergesort")
        .drop_duplicates(subset=["station_id"], keep="first")[
            ["station_id", "station_elev_m", "d6_dem30_minus_station_elev_m", *EXTREMA_D6_44_COLS]
        ]
        .reset_index(drop=True)
    )

    # Per-(station_id, model) static grid elevation difference & offset
    for m_name, m_code in (
        ("ecmwf_ifs_hres", "IFS"),
        ("ecmwf_aifs_single", "AIFS"),
        ("noaa_gfs", "GFS"),
    ):
        sub_m = stns_raw[stns_raw["model_name"] == m_name]
        dz_map = sub_m.groupby("station_id", sort=False)["dz_canon_m"].median()
        stn_static[f"dz_{m_code}"] = stn_static["station_id"].map(dz_map)
        if m_code == "GFS":
            go_map = sub_m.groupby("station_id", sort=False)["d6_grid_offset_km"].median()
            dm_map = sub_m.groupby("station_id", sort=False)["d6_dem30_minus_model_elev_m"].median()
            stn_static["d6_grid_offset_km"] = stn_static["station_id"].map(go_map)
            stn_static["d6_dem30_minus_model_elev_m"] = stn_static["station_id"].map(dm_map)
    del stns_raw
    gc.collect()

    # 2. Load GFS 12..72h surface aux (wind, cloud, RH) from op_strict_v1.1 for 00Z/12Z radiative/CAP modulation
    gfs_aux_op = pq.read_table(
        op_path,
        columns=[
            "station_id",
            "forecast_init_time",
            "init_cycle_utc",
            "forecast_lead_hours",
            "fc_wind_ms",
            "fc_cloud_pct",
            "fc_rh_pct",
        ],
        filters=[
            ("model_name", "==", "noaa_gfs"),
            ("init_cycle_utc", "in", [0, 12]),
            ("forecast_lead_hours", "in", [12, 24, 36, 48, 60, 72]),
        ],
    ).to_pandas()
    gfs_aux_op["station_id"] = gfs_aux_op["station_id"].astype(str)
    gfs_aux_op["forecast_init_time"] = to_utc_ns(gfs_aux_op["forecast_init_time"])
    gfs_aux_op["init_cycle_utc"] = gfs_aux_op["init_cycle_utc"].astype("int8")
    gfs_aux_op["forecast_lead_hours"] = gfs_aux_op["forecast_lead_hours"].astype("int16")
    gfs_aux_op = gfs_aux_op.drop_duplicates(
        subset=["station_id", "forecast_init_time", "forecast_lead_hours"], keep="first"
    )

    # Map GFS aux leads to Option A (forecast_day, 12z_slice / 00z_slice)
    # 00Z Day 1/2/3: 12Z slice = {12, 36, 60}h, 00Z slice = {24, 48, 72}h
    # 12Z Day 1/2/3: 12Z slice = {24, 48, 72}h, 00Z slice = {36, 60, 60}h (for Day 3, 60h = T 00:00Z morning!)
    aux_day_parts: list[pd.DataFrame] = []
    for cyc, map12, map00 in (
        (0, {1: 12, 2: 36, 3: 60}, {1: 24, 2: 48, 3: 72}),
        (12, {1: 24, 2: 48, 3: 72}, {1: 36, 2: 60, 3: 60}),
    ):
        sub_c = gfs_aux_op[gfs_aux_op["init_cycle_utc"] == cyc]
        for fday in (1, 2, 3):
            a12 = sub_c[sub_c["forecast_lead_hours"] == map12[fday]][
                ["station_id", "forecast_init_time", "fc_wind_ms", "fc_cloud_pct", "fc_rh_pct"]
            ].rename(
                columns={
                    "fc_wind_ms": "gfs_wind_12z",
                    "fc_cloud_pct": "gfs_cloud_12z",
                    "fc_rh_pct": "gfs_rh_12z",
                }
            )
            a00 = sub_c[sub_c["forecast_lead_hours"] == map00[fday]][
                ["station_id", "forecast_init_time", "fc_wind_ms", "fc_cloud_pct", "fc_rh_pct"]
            ].rename(
                columns={
                    "fc_wind_ms": "gfs_wind_00z",
                    "fc_cloud_pct": "gfs_cloud_00z",
                    "fc_rh_pct": "gfs_rh_00z",
                }
            )
            m_day = a12.merge(a00, on=["station_id", "forecast_init_time"], how="outer")
            m_day["forecast_day"] = np.int8(fday)
            aux_day_parts.append(m_day)
    gfs_aux_daily = pd.concat(aux_day_parts, ignore_index=True)
    del gfs_aux_op, aux_day_parts

    # 3. Load F7 daily forecast caches (`gfs_tmax_tmin.parquet`, `ifs_mx2t3_mn2t3.parquet`, AIFS 4-step)
    gfs_p = ext_cache_dir / "gfs_tmax_tmin.parquet"
    ifs_p = ext_cache_dir / "ifs_mx2t3_mn2t3.parquet"

    gfs_df = pd.read_parquet(
        gfs_p,
        columns=[
            "station_id",
            "forecast_init_time",
            "init_cycle_utc",
            "forecast_day",
            "target_date_utc",
            "fc_tmax_c",
            "fc_tmin_c",
            "fc_tmax4_c",
            "fc_tmin4_c",
            "has_native_tmax_tmin",
        ],
    )
    gfs_df["station_id"] = gfs_df["station_id"].astype(str)
    gfs_df["forecast_init_time"] = to_utc_ns(gfs_df["forecast_init_time"])
    gfs_df["target_date_utc"] = to_utc_ns(gfs_df["target_date_utc"]).dt.floor("D")
    gfs_df["init_cycle_utc"] = gfs_df["init_cycle_utc"].astype("int8")
    gfs_df["forecast_day"] = gfs_df["forecast_day"].astype("int8")
    gfs_df = gfs_df.rename(
        columns={
            "fc_tmax_c": "fc_tmax_GFS",
            "fc_tmin_c": "fc_tmin_GFS",
            "fc_tmax4_c": "fc_tmax4_GFS",
            "fc_tmin4_c": "fc_tmin4_GFS",
        }
    )

    ifs_df = pd.read_parquet(
        ifs_p,
        columns=[
            "station_id",
            "forecast_init_time",
            "init_cycle_utc",
            "forecast_day",
            "target_date_utc",
            "fc_tmax_c",
            "fc_tmin_c",
            "fc_tmax4_c",
            "fc_tmin4_c",
            "has_native_mx2t3",
        ],
    )
    ifs_df["station_id"] = ifs_df["station_id"].astype(str)
    ifs_df["forecast_init_time"] = to_utc_ns(ifs_df["forecast_init_time"])
    ifs_df["target_date_utc"] = to_utc_ns(ifs_df["target_date_utc"]).dt.floor("D")
    ifs_df["init_cycle_utc"] = ifs_df["init_cycle_utc"].astype("int8")
    ifs_df["forecast_day"] = ifs_df["forecast_day"].astype("int8")
    ifs_df = ifs_df.rename(
        columns={
            "fc_tmax_c": "fc_tmax_IFS",
            "fc_tmin_c": "fc_tmin_IFS",
            "fc_tmax4_c": "fc_tmax4_IFS",
            "fc_tmin4_c": "fc_tmin4_IFS",
        }
    )

    aifs_4step, ifs_leg_4step = _build_aifs_and_legacy_ifs_4step(
        op_path=op_path, d4_class1_path=d4_class1_path, ext_cache_dir=ext_cache_dir
    )

    # Outer-join daily spine across GFS + IFS (GFS covers all 729 inits x 3 days x 151 stns!)
    key_cols = ["station_id", "forecast_init_time", "forecast_day"]
    panel = gfs_df[
        [*key_cols, "init_cycle_utc", "target_date_utc", "fc_tmax_GFS", "fc_tmin_GFS", "fc_tmax4_GFS", "fc_tmin4_GFS"]
    ].merge(
        ifs_df[[*key_cols, "fc_tmax_IFS", "fc_tmin_IFS", "fc_tmax4_IFS", "fc_tmin4_IFS", "has_native_mx2t3"]],
        on=key_cols,
        how="outer",
    )
    panel = panel.merge(aifs_4step, on=key_cols, how="left")
    if not ifs_leg_4step.empty:
        panel = panel.merge(ifs_leg_4step, on=key_cols, how="left")
        panel["fc_tmax4_IFS"] = panel["fc_tmax4_IFS"].combine_first(panel["fc_tmax4_IFS_leg"])
        panel["fc_tmin4_IFS"] = panel["fc_tmin4_IFS"].combine_first(panel["fc_tmin4_IFS_leg"])
        panel.drop(columns=["fc_tmax4_IFS_leg", "fc_tmin4_IFS_leg"], inplace=True)

    # Fill init_cycle_utc & target_date_utc for any rows coming only from IFS
    panel["forecast_init_time"] = to_utc_ns(panel["forecast_init_time"])
    panel["init_cycle_utc"] = panel["forecast_init_time"].dt.hour.astype("int8")
    panel["forecast_day"] = panel["forecast_day"].astype("int8")
    day_off = np.where(panel["init_cycle_utc"] == 0, panel["forecast_day"] - 1, panel["forecast_day"])
    panel["target_date_utc"] = (
        panel["forecast_init_time"].dt.floor("D") + pd.to_timedelta(day_off, unit="D")
    )
    panel["obs_valid_end_utc"] = panel["target_date_utc"] + pd.Timedelta(days=1)
    panel["lead_h_end"] = np.where(
        panel["init_cycle_utc"] == 0, panel["forecast_day"] * 24, panel["forecast_day"] * 24 + 12
    ).astype("int16")
    panel["has_native_mx2t3"] = panel["has_native_mx2t3"].fillna(False).astype("bool")

    # AIFS lacks native mx2t/mn2t -> Primary uses 6h proxy explicitly flagged!
    panel["fc_tmax_AIFS"] = panel["fc_tmax4_AIFS"]
    panel["fc_tmin_AIFS"] = panel["fc_tmin4_AIFS"]

    # Attach exact Option A purge-gap split
    panel["split"] = assign_option_a_split(
        panel["station_id"], panel["forecast_init_time"], panel["target_date_utc"]
    )
    # Drop purge-gap rows so split boundaries remain crystal clean
    panel = panel[panel["split"] != "purge"].reset_index(drop=True)

    # Merge static station D6 + per-model dz + GFS aux
    panel = panel.merge(stn_static, on="station_id", how="left")
    panel = panel.merge(gfs_aux_daily, on=key_cols, how="left")
    panel["gfs_wind_mean"] = panel[["gfs_wind_00z", "gfs_wind_12z"]].mean(axis=1)
    panel["gfs_cloud_mean"] = panel[["gfs_cloud_00z", "gfs_cloud_12z"]].mean(axis=1)
    panel["gfs_rh_mean"] = panel[["gfs_rh_00z", "gfs_rh_12z"]].mean(axis=1)
    panel["gfs_clear_calm_00z"] = (1.0 - np.clip(panel["gfs_cloud_00z"], 0.0, 100.0) / 100.0) * np.exp(
        -np.clip(panel["gfs_wind_00z"], 0.0, 40.0) / 3.0
    )
    panel["gfs_clear_day_12z"] = 1.0 - np.clip(panel["gfs_cloud_12z"], 0.0, 100.0) / 100.0

    # Merge Dual-Rubric ground truth (Primary Official + Secondary 4-step)
    official_gt, syn4_gt, gt_meta = load_dual_rubric_ground_truth(
        obs_daily_path=obs_daily_path,
        obs_hourly_path=obs_hourly_path,
        ext_cache_dir=ext_cache_dir,
    )
    panel = panel.merge(official_gt, on=["station_id", "target_date_utc"], how="left")
    panel = panel.merge(syn4_gt, on=["station_id", "target_date_utc"], how="left")

    assert not panel.duplicated(subset=key_cols).any(), "Duplicate keys in daily Tmax/Tmin panel!"
    panel = panel.sort_values(["forecast_init_time", "forecast_day", "station_id"], kind="mergesort").reset_index(drop=True)

    meta = {
        "panel_rows": int(len(panel)),
        "unique_stations": int(panel["station_id"].nunique()),
        "unique_inits": int(panel["forecast_init_time"].nunique()),
        "ifs_mx2t3_start_utc": "2024-11-12T12:00:00Z",
        "aifs_6h_only_limitation": (
            "ECMWF AIFS-Single publishes 6-hourly instantaneous 2t only (no native mx2t/mn2t); "
            "Primary Official rubric flags AIFS as proxy_6h_sampling and also reports pure-NWP debiased "
            "T4b_debias6h & native-only T4_native(IFS,GFS), while Secondary Tmax4/Tmin4 is 100% symmetric across Big-3."
        ),
        "ground_truth": gt_meta,
    }
    return panel, meta


__all__ = [
    "DAILY_TEST_INIT_MIN_UTC",
    "DAILY_TEST_TARGET_MIN_UTC",
    "DAILY_TRAIN_TARGET_MAX_UTC",
    "DAILY_VAL_INIT_MIN_UTC",
    "DAILY_VAL_TARGET_MAX_UTC",
    "DAILY_VAL_TARGET_MIN_UTC",
    "EXTREMA_D6_44_COLS",
    "SURFACE_OBS_DAILY_PATH",
    "assign_option_a_split",
    "load_dual_rubric_ground_truth",
    "load_tmax_tmin_daily_panel",
    "map_option_a_slot",
]
