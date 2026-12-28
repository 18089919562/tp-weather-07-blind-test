"""Clean read-only data loaders for TP-0.8 extended variables (`Tmax/Tmin` & `10m Wind`).

Implements `JOINT_DESIGN_AUDIT.md §3.2, §3.3, §5.2, §5.3`:
- 100% read-only reuse of M3 cache `/home/antigravity/tp_weather_07_eval/artifacts/ext_data_cache/`
  and v1.1 parquet tables (ZERO external network downloads, ZERO mutations to legacy directories).
- Enforces explicit `TRAIN_END_EXCLUSIVE = 2024-06-28T00:00:00Z` on `split == 'train'` (fixing
  v1.1's `2024-06-30` train leakage bug).
- Strips the 3 disguised UTC longitude proxy columns (`GLOBAL_GEO_PROXY_DENYLIST`) at load time.
- Fixes M3 `12Z Day 3` aux lead bug (`tmax_tmin_data.py:605`): sets unavailable `84h` 00Z aux
  to explicit `NaN` with `aux_00z_missing = 1.0` instead of silently duplicating `60h`.
- Attaches 4-step temperature trajectories (`06Z/12Z/18Z/24Z`) & `native_minus_syn4` directly
  from local `ext_data_cache/` for `E05`.
- Attaches exact causal availability timestamps (`obs_tmax_avail_utc`, `obs_tmin_avail_utc`,
  `obs_syn4_avail_utc`, `obs_wind_avail_utc`) accounting for Ogimet `(D+1) 03:00Z` (`27h`) fallback
  reports (`#88 P0-01`) plus full NOAA/OGIMET observation audit columns.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp07_eval.ext_vars.backfill_common import SYNOPTIC_DAY_STEPS_6H
from tp07_eval.ext_vars.tmax_tmin_data import (
    DAILY_TEST_INIT_MIN_UTC,
    DAILY_TEST_TARGET_MIN_UTC,
    DAILY_TRAIN_TARGET_MAX_UTC,
    DAILY_VAL_INIT_MIN_UTC,
    DAILY_VAL_TARGET_MAX_UTC,
    DAILY_VAL_TARGET_MIN_UTC,
    load_tmax_tmin_daily_panel,
)
from tp07_eval.ext_vars.wind_data import (
    WIND_ATMOS_AUX_COLS,
    WIND_D6_COLS,
    WIND_LEADS_ALL,
    WIND_MODEL_ORDER,
    WIND_PRIOR_WEIGHTS,
    load_wind_aws_2m_appendix,
    load_wind_operational_wide,
)
from tp08_extvars.anti_leakage import (
    CLEAN_EXTREMA_D6_41_COLS,
    FORBIDDEN_UTC_LON_PROXY_COLS,
    assert_no_holdout_aws_or_test_in_dev,
    assert_no_utc_longitude_proxies,
)
from tp08_extvars.config import (
    EXT_DATA_CACHE_DIR,
    OPERATIONAL_STRICT_V11_PATH,
    enforce_pure_cpu,
    to_utc_ns,
)

# Unified strict train boundary (`JOINT_DESIGN_AUDIT.md §3.2`)
TRAIN_END_EXCLUSIVE: pd.Timestamp = pd.Timestamp("2024-06-28T00:00:00Z")

# Extra strictly causal physical GFS/D7/D5 daily columns for Tmax/Tmin (ZERO *_age / *_avail_time)
EXTREMA_EXTRA_AUX_RAW_COLS: tuple[str, ...] = (
    "d7_gfs_pblh_m",
    "d7_gfs_inv_strength_c",
    "d7_gfs_lapse_rate_c_km",
    "d7_gfs_surface_pressure_hpa",
    "d5_ims_snow_binary",
    "d5_modis_surface_albedo",
    "d5_modis_albedo_freshness_w",
    "d7_tp_thermal_skt_minus_t2m_raw_k",
)


def _strip_forbidden_lon_proxies(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    present = [c for c in FORBIDDEN_UTC_LON_PROXY_COLS if c in df.columns]
    if present:
        df = df.drop(columns=present)
    assert_no_utc_longitude_proxies(df.columns)
    return df, present


def _attach_exact_daily_obs_availability(
    panel: pd.DataFrame,
    *,
    ext_cache_dir: Path = EXT_DATA_CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach exact causal availability timestamps & NOAA/OGIMET audit fields (`#88 P0-01` & `#97 P0-01`).

    - NOAA_GSOD rows inherit real `earliest_avail_time_utc` from `surface_obs_daily.parquet` (`(D+1) 12:00Z`).
    - OGIMET_SYNOP rows use exact reported hour (`tmax_source_hour_utc`, `tmin_source_hour_utc`, shifting
      27h fallback reports to `(D+1) 03:00Z`) plus 2h GTS ingestion latency (`obs_time + 2h` matching hourly).
    - Synoptic4 (`obs_tmax4`/`obs_tmin4`) finishes at `(D+1) 00:00Z` hourly obs -> `earliest_avail = (D+1) 02:00Z`.
    """
    from tp07_eval.ext_vars.tmax_tmin_data import SURFACE_OBS_DAILY_PATH

    out = panel.copy()
    base_avail = to_utc_ns(out["obs_valid_end_utc"])
    out["obs_window_start_utc"] = to_utc_ns(out["target_date_utc"])
    out["obs_window_end_utc"] = base_avail
    # Default conservative +2h synoptic latency for hourly/4-step & Ogimet reports
    out["obs_tmax_avail_utc"] = base_avail + pd.Timedelta(hours=2)
    out["obs_tmin_avail_utc"] = base_avail + pd.Timedelta(hours=2)
    out["obs_syn4_avail_utc"] = base_avail + pd.Timedelta(hours=2)
    out["obs_tmax_fallback_hour"] = np.float32(24.0)
    out["obs_tmin_fallback_hour"] = np.float32(24.0)

    # 1. Propagate real `earliest_avail_time_utc` from `surface_obs_daily.parquet` for NOAA rows!
    n_noaa_avail_applied = 0
    if SURFACE_OBS_DAILY_PATH.is_file():
        sd = pd.read_parquet(
            SURFACE_OBS_DAILY_PATH,
            columns=["station_id", "obs_time_utc", "earliest_avail_time_utc"],
        )
        sd["station_id"] = sd["station_id"].astype(str)
        sd["target_date_utc"] = to_utc_ns(sd["obs_time_utc"]).dt.floor("D")
        sd["earliest_avail_time_utc"] = to_utc_ns(sd["earliest_avail_time_utc"])
        sd = (
            sd.groupby(["station_id", "target_date_utc"], sort=False)["earliest_avail_time_utc"]
            .max()
            .reset_index()
        )
        m_sd = out[["station_id", "target_date_utc"]].merge(sd, on=["station_id", "target_date_utc"], how="left")
        noaa_ea = to_utc_ns(m_sd["earliest_avail_time_utc"])
        is_noaa_tx = (out["obs_tmax_source"].astype(str) != "OGIMET_SYNOP").to_numpy() & noaa_ea.notna().to_numpy()
        is_noaa_tn = (out["obs_tmin_source"].astype(str) != "OGIMET_SYNOP").to_numpy() & noaa_ea.notna().to_numpy()
        if is_noaa_tx.any():
            out["obs_tmax_avail_utc"] = pd.Series(
                np.where(is_noaa_tx, np.maximum(out["obs_tmax_avail_utc"].to_numpy(), noaa_ea.to_numpy()), out["obs_tmax_avail_utc"].to_numpy()),
                index=out.index,
            )
            out["obs_tmax_avail_utc"] = to_utc_ns(out["obs_tmax_avail_utc"])
        if is_noaa_tn.any():
            out["obs_tmin_avail_utc"] = pd.Series(
                np.where(is_noaa_tn, np.maximum(out["obs_tmin_avail_utc"].to_numpy(), noaa_ea.to_numpy()), out["obs_tmin_avail_utc"].to_numpy()),
                index=out.index,
            )
            out["obs_tmin_avail_utc"] = to_utc_ns(out["obs_tmin_avail_utc"])
        n_noaa_avail_applied = int(np.sum(is_noaa_tx | is_noaa_tn))

    # 1b. Propagate real `earliest_avail_time_utc` from `surface_obs_hourly.parquet` into `obs_syn4_avail_utc`!
    from tp07_eval.ext_vars.wind_data import SURFACE_OBS_HOURLY_PATH
    n_syn4_hourly_avail_applied = 0
    if SURFACE_OBS_HOURLY_PATH.is_file():
        stns_syn = sorted(out["station_id"].astype(str).unique().tolist())
        sh_s4 = pq.read_table(
            SURFACE_OBS_HOURLY_PATH,
            columns=["station_id", "obs_time_utc", "earliest_avail_time_utc"],
            filters=[
                ("station_id", "in", stns_syn),
                ("obs_time_utc", ">=", pd.Timestamp("2021-12-01T00:00:00Z")),
            ],
        ).to_pandas()
        sh_s4["station_id"] = sh_s4["station_id"].astype(str)
        sh_s4["obs_valid_end_utc"] = to_utc_ns(sh_s4["obs_time_utc"])
        sh_s4 = sh_s4[(sh_s4["obs_valid_end_utc"].dt.hour == 0) & (sh_s4["obs_valid_end_utc"].dt.minute == 0)]
        sh_s4["earliest_avail_time_utc"] = to_utc_ns(sh_s4["earliest_avail_time_utc"])
        sh_s4 = (
            sh_s4.groupby(["station_id", "obs_valid_end_utc"], sort=False)["earliest_avail_time_utc"]
            .max()
            .reset_index()
        )
        m_s4 = out[["station_id", "obs_valid_end_utc"]].merge(
            sh_s4, on=["station_id", "obs_valid_end_utc"], how="left"
        )
        s4_ea = to_utc_ns(m_s4["earliest_avail_time_utc"])
        has_s4 = s4_ea.notna().to_numpy()
        if has_s4.any():
            out["obs_syn4_avail_utc"] = to_utc_ns(
                pd.Series(
                    np.where(has_s4, np.maximum(out["obs_syn4_avail_utc"].to_numpy(), s4_ea.to_numpy()), out["obs_syn4_avail_utc"].to_numpy()),
                    index=out.index,
                )
            )
            n_syn4_hourly_avail_applied = int(np.sum(has_s4))
        del sh_s4, m_s4
        gc.collect()

    # 2. Propagate exact Ogimet fallback hours (27h -> (D+1) 03:00Z + 2h GTS = (D+1) 05:00Z)
    og_path = ext_cache_dir / "ogimet_synop_333_backfill.parquet"
    n_tmin_27h_shifted = 0
    n_tmax_gt24h_shifted = 0
    if og_path.is_file():
        og = pd.read_parquet(
            og_path,
            columns=["station_id", "target_date_utc", "tmax_source_hour_utc", "tmin_source_hour_utc"],
        )
        og["station_id"] = og["station_id"].astype(str)
        og["target_date_utc"] = to_utc_ns(og["target_date_utc"]).dt.floor("D")
        og = og.drop_duplicates(subset=["station_id", "target_date_utc"], keep="last")

        key_df = out[["station_id", "target_date_utc"]].merge(
            og, on=["station_id", "target_date_utc"], how="left"
        )
        tx_hr = pd.to_numeric(key_df["tmax_source_hour_utc"], errors="coerce").to_numpy(dtype=np.float64)
        tn_hr = pd.to_numeric(key_df["tmin_source_hour_utc"], errors="coerce").to_numpy(dtype=np.float64)

        is_og_tx = out["obs_tmax_source"].astype(str).to_numpy() == "OGIMET_SYNOP"
        is_og_tn = out["obs_tmin_source"].astype(str).to_numpy() == "OGIMET_SYNOP"

        out["obs_tmax_fallback_hour"] = np.where(is_og_tx & np.isfinite(tx_hr), tx_hr, 24.0).astype(np.float32)
        out["obs_tmin_fallback_hour"] = np.where(is_og_tn & np.isfinite(tn_hr), tn_hr, 24.0).astype(np.float32)

        shift_tx = is_og_tx & np.isfinite(tx_hr) & (tx_hr > 24.0)
        shift_tn = is_og_tn & np.isfinite(tn_hr) & (tn_hr > 24.0)
        n_tmax_gt24h_shifted = int(np.sum(shift_tx))
        n_tmin_27h_shifted = int(np.sum(shift_tn))

        if n_tmax_gt24h_shifted > 0:
            extra_tx = np.where(shift_tx, tx_hr - 24.0, 0.0)
            out["obs_tmax_avail_utc"] = out["obs_tmax_avail_utc"] + pd.to_timedelta(extra_tx, unit="h")
        if n_tmin_27h_shifted > 0:
            extra_tn = np.where(shift_tn, tn_hr - 24.0, 0.0)
            out["obs_tmin_avail_utc"] = out["obs_tmin_avail_utc"] + pd.to_timedelta(extra_tn, unit="h")

    stats = {
        "n_noaa_earliest_avail_applied": n_noaa_avail_applied,
        "n_tmax_avail_shifted_gt24h": n_tmax_gt24h_shifted,
        "n_tmin_avail_shifted_gt24h": n_tmin_27h_shifted,
    }
    return out, stats


def _fix_12z_day3_aux_bug(panel: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Fix M3 `tmax_tmin_data.py:605` bug where `12Z Day 3` silently reused `60h` for `84h` 00Z aux."""
    out = panel.copy()
    bug_mask = (
        (pd.to_numeric(out["init_cycle_utc"], errors="coerce") == 12)
        & (pd.to_numeric(out["forecast_day"], errors="coerce") == 3)
    ).to_numpy(dtype=bool)
    n_fixed = int(np.sum(bug_mask))
    for col in ("gfs_wind_00z", "gfs_cloud_00z", "gfs_rh_00z"):
        if col in out.columns and n_fixed > 0:
            out.loc[bug_mask, col] = np.nan
    out["aux_00z_missing"] = (
        out["gfs_wind_00z"].isna() & out["gfs_cloud_00z"].isna() & out["gfs_rh_00z"].isna()
    ).astype(np.float32)
    out["aux_12z_missing"] = (
        out["gfs_wind_12z"].isna() & out["gfs_cloud_12z"].isna() & out["gfs_rh_12z"].isna()
    ).astype(np.float32)

    # Recompute derived means & clear_calm honestly after nulling bogus 12Z Day3 00Z slice
    out["gfs_wind_mean"] = out[["gfs_wind_00z", "gfs_wind_12z"]].mean(axis=1)
    out["gfs_cloud_mean"] = out[["gfs_cloud_00z", "gfs_cloud_12z"]].mean(axis=1)
    out["gfs_rh_mean"] = out[["gfs_rh_00z", "gfs_rh_12z"]].mean(axis=1)
    out["gfs_clear_calm_00z"] = (1.0 - np.clip(out["gfs_cloud_00z"], 0.0, 100.0) / 100.0) * np.exp(
        -np.clip(out["gfs_wind_00z"], 0.0, 40.0) / 3.0
    )
    out["gfs_clear_day_12z"] = 1.0 - np.clip(out["gfs_cloud_12z"], 0.0, 100.0) / 100.0
    return out, n_fixed


def _attach_4step_trajectories(
    panel: pd.DataFrame,
    *,
    ext_cache_dir: Path = EXT_DATA_CACHE_DIR,
    op_path: Path = OPERATIONAL_STRICT_V11_PATH,
) -> pd.DataFrame:
    """Attach 4-step 6h diurnal trajectories (`06Z/12Z/18Z/24Z`) for GFS, IFS, and AIFS from local cache."""
    key_cols = ["station_id", "forecast_init_time", "forecast_day"]
    step_cols = ["fc_t2m_06z_c", "fc_t2m_12z_c", "fc_t2m_18z_c", "fc_t2m_24z_c"]
    out = panel

    # 1. GFS & IFS 4-step temperatures straight from ext_data_cache parquets
    for m_code, fname in (("GFS", "gfs_tmax_tmin.parquet"), ("IFS", "ifs_mx2t3_mn2t3.parquet")):
        fpath = ext_cache_dir / fname
        if not fpath.is_file():
            continue
        df_m = pd.read_parquet(fpath, columns=[*key_cols, *step_cols])
        df_m["station_id"] = df_m["station_id"].astype(str)
        df_m["forecast_init_time"] = to_utc_ns(df_m["forecast_init_time"])
        df_m["forecast_day"] = pd.to_numeric(df_m["forecast_day"], errors="coerce").astype("int8")
        df_m = df_m.drop_duplicates(subset=key_cols, keep="last").rename(
            columns={c: f"{c.replace('_c', '')}_{m_code}" for c in step_cols}
        )
        out = out.merge(df_m, on=key_cols, how="left")
        del df_m

    # 2. AIFS 4-step temperatures (`op_strict_v1.1` + `aifs_6h_d23_t2m.parquet`)
    aifs_cache_p = ext_cache_dir / "aifs_6h_d23_t2m.parquet"
    if aifs_cache_p.is_file():
        op_aifs = pq.read_table(
            op_path,
            columns=["station_id", "forecast_init_time", "init_cycle_utc", "forecast_lead_hours", "forecast_value"],
            filters=[
                ("model_name", "==", "ecmwf_aifs_single"),
                ("init_cycle_utc", "in", [0, 12]),
                ("forecast_lead_hours", "in", [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84]),
            ],
        ).to_pandas().rename(columns={"forecast_value": "fc_t2m_c"})
        cf = pd.read_parquet(
            aifs_cache_p,
            columns=["station_id", "forecast_init_time", "init_cycle_utc", "forecast_lead_hours", "fc_t2m_c"],
        )
        a_long = pd.concat([op_aifs, cf], ignore_index=True)
        a_long["station_id"] = a_long["station_id"].astype(str)
        a_long["forecast_init_time"] = to_utc_ns(a_long["forecast_init_time"])
        a_long["init_cycle_utc"] = pd.to_numeric(a_long["init_cycle_utc"], errors="coerce").astype("int8")
        a_long["forecast_lead_hours"] = pd.to_numeric(a_long["forecast_lead_hours"], errors="coerce").astype("int16")
        a_long = a_long.drop_duplicates(subset=["station_id", "forecast_init_time", "forecast_lead_hours"], keep="last")
        del op_aifs, cf

        a_parts: list[pd.DataFrame] = []
        for cyc in (0, 12):
            sub_c = a_long[a_long["init_cycle_utc"] == cyc]
            if sub_c.empty:
                continue
            for fday in (1, 2, 3):
                steps = SYNOPTIC_DAY_STEPS_6H[cyc][fday]
                sd = sub_c[sub_c["forecast_lead_hours"].isin(steps)].copy()
                if sd.empty:
                    continue
                step_map = {steps[0]: "fc_t2m_06z_AIFS", steps[1]: "fc_t2m_12z_AIFS", steps[2]: "fc_t2m_18z_AIFS", steps[3]: "fc_t2m_24z_AIFS"}
                sd["step_name"] = sd["forecast_lead_hours"].map(step_map)
                piv = sd.pivot(index=["station_id", "forecast_init_time"], columns="step_name", values="fc_t2m_c").reset_index()
                for c in ("fc_t2m_06z_AIFS", "fc_t2m_12z_AIFS", "fc_t2m_18z_AIFS", "fc_t2m_24z_AIFS"):
                    if c not in piv.columns:
                        piv[c] = np.nan
                piv["forecast_day"] = np.int8(fday)
                a_parts.append(piv[[*key_cols, "fc_t2m_06z_AIFS", "fc_t2m_12z_AIFS", "fc_t2m_18z_AIFS", "fc_t2m_24z_AIFS"]])
        if a_parts:
            a_traj = pd.concat(a_parts, ignore_index=True).drop_duplicates(subset=key_cols, keep="last")
            out = out.merge(a_traj, on=key_cols, how="left")
            del a_traj
        del a_long, a_parts

    # Ensure all 12 trajectory columns exist even if a cache were absent
    for m_code in ("GFS", "IFS", "AIFS"):
        for hh in ("06z", "12z", "18z", "24z"):
            col = f"fc_t2m_{hh}_{m_code}"
            if col not in out.columns:
                out[col] = np.nan

    # Native minus 4-step sampling gap features (pure NWP, zero obs!)
    out["native_minus_syn4_tmax_GFS"] = (
        pd.to_numeric(out["fc_tmax_GFS"], errors="coerce") - pd.to_numeric(out["fc_tmax4_GFS"], errors="coerce")
    )
    out["native_minus_syn4_tmin_GFS"] = (
        pd.to_numeric(out["fc_tmin_GFS"], errors="coerce") - pd.to_numeric(out["fc_tmin4_GFS"], errors="coerce")
    )
    out["native_minus_syn4_tmax_IFS"] = (
        pd.to_numeric(out["fc_tmax_IFS"], errors="coerce") - pd.to_numeric(out["fc_tmax4_IFS"], errors="coerce")
    )
    out["native_minus_syn4_tmin_IFS"] = (
        pd.to_numeric(out["fc_tmin_IFS"], errors="coerce") - pd.to_numeric(out["fc_tmin4_IFS"], errors="coerce")
    )
    gc.collect()
    return out


def _attach_extrema_extra_aux(
    panel: pd.DataFrame,
    *,
    op_path: Path = OPERATIONAL_STRICT_V11_PATH,
) -> pd.DataFrame:
    """Attach strictly causal GFS/D7/D5 daily physical aux (`lead_00z=lead_h_end`, `lead_12z=lead_h_end-12`)."""
    avail_schema = set(pq.read_schema(op_path).names)
    use_cols = [c for c in EXTREMA_EXTRA_AUX_RAW_COLS if c in avail_schema]
    if not use_cols:
        return panel

    gfs_aux = pq.read_table(
        op_path,
        columns=[
            "station_id",
            "forecast_init_time",
            "init_cycle_utc",
            "forecast_lead_hours",
            *use_cols,
        ],
        filters=[
            ("model_name", "==", "noaa_gfs"),
            ("init_cycle_utc", "in", [0, 12]),
            ("forecast_lead_hours", "in", [12, 24, 36, 48, 60, 72, 84]),
        ],
    ).to_pandas()
    gfs_aux["station_id"] = gfs_aux["station_id"].astype(str)
    gfs_aux["forecast_init_time"] = to_utc_ns(gfs_aux["forecast_init_time"])
    gfs_aux["init_cycle_utc"] = pd.to_numeric(gfs_aux["init_cycle_utc"], errors="coerce").astype("int8")
    gfs_aux["forecast_lead_hours"] = pd.to_numeric(gfs_aux["forecast_lead_hours"], errors="coerce").astype("int16")
    gfs_aux = gfs_aux.drop_duplicates(
        subset=["station_id", "forecast_init_time", "forecast_lead_hours"], keep="first"
    )

    # Exact §5.2 Option A lead mapping (NO 60h duplication onto 12Z Day 3 84h!)
    parts: list[pd.DataFrame] = []
    diurnal_cols = [c for c in ("d7_gfs_pblh_m", "d7_gfs_inv_strength_c", "d7_gfs_lapse_rate_c_km", "d7_gfs_surface_pressure_hpa") if c in use_cols]
    static_init_cols = [c for c in ("d5_ims_snow_binary", "d5_modis_surface_albedo", "d5_modis_albedo_freshness_w", "d7_tp_thermal_skt_minus_t2m_raw_k") if c in use_cols]

    for cyc, map12, map00 in (
        (0, {1: 12, 2: 36, 3: 60}, {1: 24, 2: 48, 3: 72}),
        (12, {1: 24, 2: 48, 3: 72}, {1: 36, 2: 60, 3: 84}),
    ):
        sub_c = gfs_aux[gfs_aux["init_cycle_utc"] == cyc]
        for fday in (1, 2, 3):
            a12 = sub_c[sub_c["forecast_lead_hours"] == map12[fday]][
                ["station_id", "forecast_init_time", *diurnal_cols, *static_init_cols]
            ].rename(columns={c: f"{c}_12z" for c in diurnal_cols})
            a00 = sub_c[sub_c["forecast_lead_hours"] == map00[fday]][
                ["station_id", "forecast_init_time", *diurnal_cols]
            ].rename(columns={c: f"{c}_00z" for c in diurnal_cols})
            m_day = a12.merge(a00, on=["station_id", "forecast_init_time"], how="outer")
            m_day["forecast_day"] = np.int8(fday)
            parts.append(m_day)

    extra_daily = pd.concat(parts, ignore_index=True)
    del gfs_aux, parts
    gc.collect()

    out = panel.merge(
        extra_daily,
        on=["station_id", "forecast_init_time", "forecast_day"],
        how="left",
    )
    del extra_daily
    gc.collect()
    return out


def filter_dev_panel(panel: pd.DataFrame, *, allow_val: bool = True) -> pd.DataFrame:
    """Strictly remove `test`, `holdout_test`, and `research_aws` rows for zero-leakage CV/tuning."""
    allowed_splits = ["train", "val"] if allow_val else ["train"]
    dev = panel[panel["split"].astype(str).isin(allowed_splits)].reset_index(drop=True)
    assert_no_holdout_aws_or_test_in_dev(dev, allow_val=allow_val, context="filter_dev_panel")
    return dev


def load_clean_tmax_tmin_panel(
    *,
    include_extra_aux: bool = True,
    include_trajectories: bool = True,
    dev_only: bool = False,
    allow_val: bool = True,
    ext_cache_dir: Path = EXT_DATA_CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load clean Option A Day 1–3 Tmax/Tmin panel adhering to `JOINT_DESIGN_AUDIT.md §3 & §5.2`."""
    enforce_pure_cpu(max_threads=2)
    panel, meta = load_tmax_tmin_daily_panel(ext_cache_dir=ext_cache_dir)
    panel, dropped = _strip_forbidden_lon_proxies(panel)

    # Explicit TRAIN_END_EXCLUSIVE guard (§3.2)
    is_tr = panel["split"].astype(str) == "train"
    bad_tr = is_tr & (
        (to_utc_ns(panel["target_date_utc"]) > DAILY_TRAIN_TARGET_MAX_UTC)
        | (to_utc_ns(panel["obs_valid_end_utc"]) > TRAIN_END_EXCLUSIVE)
    )
    n_train_trimmed = int(bad_tr.sum())
    if n_train_trimmed > 0:
        panel = panel.loc[~bad_tr].reset_index(drop=True)

    panel, avail_stats = _attach_exact_daily_obs_availability(panel, ext_cache_dir=ext_cache_dir)
    panel, n_12z_d3_fixed = _fix_12z_day3_aux_bug(panel)
    if include_trajectories:
        panel = _attach_4step_trajectories(panel, ext_cache_dir=ext_cache_dir)
    if include_extra_aux:
        panel = _attach_extrema_extra_aux(panel)
    if dev_only:
        panel = filter_dev_panel(panel, allow_val=allow_val)

    meta = dict(meta)
    meta["dropped_utc_lon_proxy_cols"] = dropped
    meta["n_train_trimmed_past_20240627"] = n_train_trimmed
    meta["n_12z_day3_aux_84h_fixed"] = n_12z_d3_fixed
    meta["exact_obs_availability"] = avail_stats
    meta["dev_only"] = bool(dev_only)
    meta["include_extra_aux"] = bool(include_extra_aux)
    meta["include_trajectories"] = bool(include_trajectories)
    return panel, meta


def load_clean_wind10m_panel(
    *,
    dev_only: bool = False,
    allow_val: bool = True,
    ext_cache_dir: Path = EXT_DATA_CACHE_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load clean `00Z + 12Z × 12..168h` 10m wind wide panel adhering to `JOINT_DESIGN_AUDIT.md §3 & §5.3`."""
    enforce_pure_cpu(max_threads=2)
    panel, meta = load_wind_operational_wide(ext_cache_dir=ext_cache_dir)
    panel, dropped = _strip_forbidden_lon_proxies(panel)

    # Explicit §3.2 fix: remove v1.1 train rows whose forecast_valid_time >= 2024-06-28T00:00:00Z!
    is_tr = panel["split"].astype(str) == "train"
    bad_tr = is_tr & (to_utc_ns(panel["forecast_valid_time"]) >= TRAIN_END_EXCLUSIVE)
    n_train_trimmed = int(bad_tr.sum())
    if n_train_trimmed > 0:
        panel = panel.loc[~bad_tr].reset_index(drop=True)

    vts = to_utc_ns(panel["forecast_valid_time"])
    obs_avail = vts + pd.Timedelta(hours=3)
    obs_qc = pd.Series(["OK"] * len(panel), index=panel.index, dtype="object")
    from tp07_eval.ext_vars.wind_data import SURFACE_OBS_HOURLY_PATH
    if SURFACE_OBS_HOURLY_PATH.is_file():
        stns_needed = sorted(panel["station_id"].astype(str).unique().tolist())
        sh = pq.read_table(
            SURFACE_OBS_HOURLY_PATH,
            columns=["station_id", "obs_time_utc", "earliest_avail_time_utc", "tp_qc_flag"],
            filters=[
                ("station_id", "in", stns_needed),
                ("obs_time_utc", ">=", pd.Timestamp("2021-12-01T00:00:00Z")),
            ],
        ).to_pandas()
        sh["station_id"] = sh["station_id"].astype(str)
        sh["forecast_valid_time"] = to_utc_ns(sh["obs_time_utc"])
        sh = sh[sh["forecast_valid_time"].dt.hour.isin([0, 12]) & (sh["forecast_valid_time"].dt.minute == 0)]
        sh["earliest_avail_time_utc"] = to_utc_ns(sh["earliest_avail_time_utc"])
        sh["tp_qc_flag"] = sh["tp_qc_flag"].fillna("OK").astype(str)
        # Keep worst/non-OK QC flag if multiple rows share (station_id, forecast_valid_time)
        sh["_is_non_ok"] = (sh["tp_qc_flag"] != "OK").astype(np.int8)
        sh = sh.sort_values(["station_id", "forecast_valid_time", "_is_non_ok", "earliest_avail_time_utc"])
        sh_agg = sh.groupby(["station_id", "forecast_valid_time"], sort=False).agg(
            earliest_avail_time_utc=("earliest_avail_time_utc", "max"),
            tp_qc_flag=("tp_qc_flag", "last"),
        ).reset_index()
        m_sh = panel[["station_id", "forecast_valid_time"]].merge(
            sh_agg, on=["station_id", "forecast_valid_time"], how="left"
        )
        ea = to_utc_ns(m_sh["earliest_avail_time_utc"])
        has_ea = ea.notna().to_numpy()
        if has_ea.any():
            obs_avail = to_utc_ns(
                pd.Series(np.where(has_ea, np.maximum(obs_avail.to_numpy(), ea.to_numpy()), obs_avail.to_numpy()), index=panel.index)
            )
        has_qc = m_sh["tp_qc_flag"].notna().to_numpy()
        if has_qc.any():
            obs_qc = pd.Series(
                np.where(has_qc, m_sh["tp_qc_flag"].astype(str).to_numpy(), "OK"),
                index=panel.index,
                dtype="object",
            )
        del sh, sh_agg, m_sh
        gc.collect()
    panel["obs_wind_avail_utc"] = obs_avail
    panel["obs_wind_qc_flag"] = obs_qc
    if dev_only:
        panel = filter_dev_panel(panel, allow_val=allow_val)

    meta = dict(meta)
    meta["dropped_utc_lon_proxy_cols"] = dropped
    meta["n_train_trimmed_ge_20240628"] = n_train_trimmed
    meta["dev_only"] = bool(dev_only)
    return panel, meta


__all__ = [
    "CLEAN_EXTREMA_D6_41_COLS",
    "DAILY_TEST_INIT_MIN_UTC",
    "DAILY_TEST_TARGET_MIN_UTC",
    "DAILY_TRAIN_TARGET_MAX_UTC",
    "DAILY_VAL_INIT_MIN_UTC",
    "DAILY_VAL_TARGET_MAX_UTC",
    "DAILY_VAL_TARGET_MIN_UTC",
    "EXTREMA_EXTRA_AUX_RAW_COLS",
    "TRAIN_END_EXCLUSIVE",
    "WIND_ATMOS_AUX_COLS",
    "WIND_D6_COLS",
    "WIND_LEADS_ALL",
    "WIND_MODEL_ORDER",
    "WIND_PRIOR_WEIGHTS",
    "filter_dev_panel",
    "load_clean_tmax_tmin_panel",
    "load_clean_wind10m_panel",
    "load_wind_aws_2m_appendix",
]
