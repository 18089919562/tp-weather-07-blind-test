"""Strictly gated Read-Only Research AWS Final-Evaluation Loader (`allow_final_eval=True` required).

HARD SCIENTIFIC RED LINE:
- NEVER called during CV, feature selection, hyperparameter tuning, or threshold calibration!
- Requires explicit `allow_final_eval=True` flag so any accidental call in CV immediately fails closed.
- Loads all 30 Research AWS stations (`research_aws_forecast_pairs_v1.1.parquet`, 108,034 all-lead slots /
  6,668 Gate-1 slots) with exact static D6 parity + causal D5 snow/albedo + causal D7 GFS/cache
  (`skt-t2m`, `inv_sfc`, `500hPa`, `pblh`, `inv_strength`, `lapse_rate`, `thermal_adv`) +
  strictly non-holdout, non-AWS D8 detrended spatial neighbor residuals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp08_t2m.cache_enrichment import enrich_wide_with_local_v11_cache
from tp08_t2m.constants import (
    BLOCK1_AUX_COLS,
    D6_STATIC_44_COLS,
    DEFAULT_DATA_ROOT,
    DEFAULT_V11_ROOT,
    OPERATIONAL_STRICT,
    RESEARCH_AWS_30_IDS,
    RESEARCH_AWS_GE4500_18_IDS,
    RESEARCH_AWS_GE5000_9_IDS,
    RESEARCH_AWS_PAIRS_V11_PATH,
    RESEARCH_AWS_STATIONS_V11_PATH,
)
from tp08_t2m.d8_fold_rebuild import rebuild_fold_isolated_d8_detrended
from tp08_t2m.data_loader import fast_pivot_long_to_wide
from tp08_t2m.runtime import to_utc_ns


def _causal_asof_enrich_aws_d5_d7(
    wide: pd.DataFrame,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    v11_root: Path = DEFAULT_V11_ROOT,
) -> pd.DataFrame:
    out = wide.copy()
    stns = sorted(out["station_id"].astype(str).unique().tolist())
    keys = (
        out[["station_id", "forecast_init_time"]]
        .drop_duplicates()
        .assign(
            station_id=lambda x: x["station_id"].astype(str),
            forecast_init_time=lambda x: to_utc_ns(x["forecast_init_time"]),
        )
        .sort_values(["forecast_init_time", "station_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    # 1. Causal D7 GFS derived (including pblh, inv_strength, lapse_rate, thermal_adv, surface_pressure)
    d7_p = v11_root / "D7_gfs_aligned" / "d7_pressure_levels_derived_gfs_v1.1.parquet"
    if d7_p.is_file():
        d7 = pq.read_table(
            d7_p,
            columns=[
                "station_id",
                "earliest_avail_time_utc",
                "operational_tier",
                "provenance_class",
                "surface_pressure_hpa",
                "pblh_m",
                "n2_stability_s2",
                "inv_strength_c",
                "lapse_rate_c_km",
                "ivt_mag",
                "thermal_adv_k_day",
            ],
            filters=[("station_id", "in", stns)],
        ).to_pandas()
        d7 = d7[
            (d7["operational_tier"].astype(str) == OPERATIONAL_STRICT)
            & (pd.to_numeric(d7["provenance_class"], errors="coerce") == 1)
        ].copy()
        d7["station_id"] = d7["station_id"].astype(str)
        d7["_av"] = to_utc_ns(d7["earliest_avail_time_utc"])
        d7 = d7.dropna(subset=["_av"]).sort_values(["_av", "station_id"], kind="mergesort")
        d7 = d7.drop_duplicates(["station_id", "_av"], keep="last")
        ren = {
            "surface_pressure_hpa": "d7_gfs_surface_pressure_hpa",
            "pblh_m": "d7_gfs_pblh_m",
            "n2_stability_s2": "d7_gfs_n2_stability_s2",
            "inv_strength_c": "d7_gfs_inv_strength_c",
            "lapse_rate_c_km": "d7_gfs_lapse_rate_c_km",
            "ivt_mag": "d7_gfs_ivt_mag",
            "thermal_adv_k_day": "d7_gfs_thermal_adv_k_day",
        }
        d7_use = d7[["station_id", "_av", *ren.keys()]].rename(columns=ren)
        j7 = pd.merge_asof(
            keys, d7_use, left_on="forecast_init_time", right_on="_av",
            by="station_id", direction="backward", tolerance=pd.Timedelta(hours=48.0),
        )
        ok_av = j7["_av"].notna()
        if bool((j7.loc[ok_av, "_av"] > j7.loc[ok_av, "forecast_init_time"]).any()):
            raise AssertionError("AWS D7 causality violation")
        out = out.merge(j7.drop(columns=["_av"]), on=["station_id", "forecast_init_time"], how="left")

    # 2. Causal D5 IMS snow
    ims_p = data_root / "D5_卫星遥感与地表状态" / "snow" / "d5_snow_ims_operational.parquet"
    if ims_p.is_file():
        ims = pq.read_table(
            ims_p,
            columns=[
                "station_id",
                "earliest_avail_time_utc",
                "operational_tier",
                "ims_snow_binary",
                "snow_cover_frac",
                "snow_duration_days",
                "snow_days_30d",
                "snow_change_rate_3d",
            ],
            filters=[("station_id", "in", stns)],
        ).to_pandas()
        ims = ims[ims["operational_tier"].astype(str) == OPERATIONAL_STRICT].copy()
        ims["station_id"] = ims["station_id"].astype(str)
        ims["_av"] = to_utc_ns(ims["earliest_avail_time_utc"])
        ims = ims.dropna(subset=["_av"]).sort_values(["_av", "station_id"], kind="mergesort")
        ims = ims.drop_duplicates(["station_id", "_av"], keep="last")
        ims_use = ims[["station_id", "_av", "ims_snow_binary", "snow_cover_frac", "snow_duration_days", "snow_days_30d", "snow_change_rate_3d"]].rename(
            columns={
                "ims_snow_binary": "d5_ims_snow_binary",
                "snow_cover_frac": "d5_ims_snow_cover_frac_5km",
                "snow_duration_days": "d5_ims_snow_duration_days",
                "snow_days_30d": "d5_ims_snow_days_30d",
                "snow_change_rate_3d": "d5_ims_snow_change_rate_3d",
            }
        )
        j5 = pd.merge_asof(
            keys, ims_use, left_on="forecast_init_time", right_on="_av",
            by="station_id", direction="backward", tolerance=pd.Timedelta(hours=168.0),
        )
        out = out.merge(j5.drop(columns=["_av"]), on=["station_id", "forecast_init_time"], how="left")

    # 3. Causal D5 MODIS surface albedo
    mod_p = v11_root / "D5_modis_uniform" / "d5_snow_modis_v1.1.parquet"
    if mod_p.is_file():
        mod = pq.read_table(
            mod_p,
            columns=["station_id", "earliest_avail_time_utc", "operational_tier", "surface_albedo"],
            filters=[("station_id", "in", stns)],
        ).to_pandas()
        mod = mod[mod["operational_tier"].astype(str) == OPERATIONAL_STRICT].copy()
        mod["station_id"] = mod["station_id"].astype(str)
        mod["_av"] = to_utc_ns(mod["earliest_avail_time_utc"])
        mod = mod.dropna(subset=["_av", "surface_albedo"]).sort_values(["_av", "station_id"], kind="mergesort")
        mod = mod.drop_duplicates(["station_id", "_av"], keep="last")
        mod_use = mod[["station_id", "_av", "surface_albedo"]].rename(columns={"surface_albedo": "d5_modis_surface_albedo"})
        jm = pd.merge_asof(
            keys, mod_use, left_on="forecast_init_time", right_on="_av",
            by="station_id", direction="backward", tolerance=pd.Timedelta(hours=720.0),
        )
        age_h = (jm["forecast_init_time"] - jm["_av"]).dt.total_seconds() / 3600.0
        jm["d5_modis_albedo_freshness_w"] = np.where(jm["_av"].notna(), np.exp(-np.maximum(age_h, 0.0) / 240.0), 0.0).astype("float32")
        out = out.merge(jm.drop(columns=["_av"]), on=["station_id", "forecast_init_time"], how="left")

    # 4. Local cache extra physics (`skt-t2m`, `inv_sfc`, `u500/v500/omega500`)
    out = enrich_wide_with_local_v11_cache(out)
    return out


def load_research_aws_final_eval(
    *,
    allow_final_eval: bool = False,
    init_cycles: Sequence[int] | None = None,
    leads: Sequence[int] | None = None,
    donor_wide_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load 30-station Research AWS wide panel strictly for ONE-SHOT final locked evaluation."""
    if not allow_final_eval:
        raise PermissionError(
            "Research AWS loader is LOCKED during development/CV! Pass allow_final_eval=True ONLY in one-shot final eval."
        )

    filters = []
    if init_cycles is not None:
        filters.append(("init_cycle_utc", "in", [int(c) for c in init_cycles]))
    if leads is not None:
        filters.append(("forecast_lead_hours", "in", [int(h) for h in leads]))
    df = pq.read_table(RESEARCH_AWS_PAIRS_V11_PATH, filters=filters if filters else None).to_pandas()
    if "model_grid_offset_km" in df.columns:
        df = df.rename(columns={"model_grid_offset_km": "d6_grid_offset_km"})
    df["station_id"] = df["station_id"].astype(str)
    df["operational_tier"] = OPERATIONAL_STRICT
    df["split"] = "research_aws"
    df["forecast_init_time"] = to_utc_ns(df["forecast_init_time"])
    df["forecast_valid_time"] = to_utc_ns(df["forecast_valid_time"])
    df["forecast_lead_hours"] = pd.to_numeric(df["forecast_lead_hours"]).astype("int16")
    df["init_cycle_utc"] = pd.to_numeric(df["init_cycle_utc"]).astype("int8")

    stns = pd.read_csv(RESEARCH_AWS_STATIONS_V11_PATH)
    stns["station_id"] = stns["station_id"].astype(str)
    keep_stn = ["station_id", "region", "is_tp_core", *D6_STATIC_44_COLS]
    df = df.merge(stns[keep_stn].drop_duplicates("station_id", keep="first"), on="station_id", how="left")

    elev = pd.to_numeric(df["elevation"], errors="coerce").astype("float64")
    dem30 = pd.to_numeric(df["d6_dem_30m_elevation_m"], errors="coerce").astype("float64")
    df["station_elev_m"] = elev.fillna(dem30)
    me = pd.to_numeric(df["model_grid_elevation_m"], errors="coerce").astype("float64")
    df["dz_model_m"] = (me - df["station_elev_m"]).astype("float32")
    df["d6_dem30_minus_model_elev_m"] = (dem30 - me).astype("float32")
    df["is_research_aws"] = True
    df["is_holdout_9"] = False

    wide = fast_pivot_long_to_wide(df, include_d8_detrended=False)
    wide = _causal_asof_enrich_aws_d5_d7(wide)

    if donor_wide_df is not None:
        d8 = rebuild_fold_isolated_d8_detrended(wide, donor_wide_df)
        for c in d8.columns:
            wide[c] = d8[c].to_numpy()
    return wide


def aws_stratum_masks(wide_aws: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return canonical Research AWS strata masks (all, ge4500, ge5000, djf, djf_ridge, djf_valley, g1_*)."""
    stns = wide_aws["station_id"].astype(str)
    valid_ts = to_utc_ns(wide_aws["forecast_valid_time"])
    init_c = pd.to_numeric(wide_aws["init_cycle_utc"], errors="coerce").to_numpy()
    leads = pd.to_numeric(wide_aws["forecast_lead_hours"], errors="coerce").to_numpy()
    djf = valid_ts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
    dz = pd.to_numeric(wide_aws["mean_dz_wmean"], errors="coerce").to_numpy(dtype=np.float64)
    ridge = dz <= 0.0
    valley = dz > 0.0
    g1 = (init_c == 0) & np.isin(leads, (24, 48, 72)) & (valid_ts.dt.hour.to_numpy() == 0)
    ge45 = stns.isin(RESEARCH_AWS_GE4500_18_IDS).to_numpy(dtype=bool)
    ge50 = stns.isin(RESEARCH_AWS_GE5000_9_IDS).to_numpy(dtype=bool)
    all_m = stns.isin(RESEARCH_AWS_30_IDS).to_numpy(dtype=bool)
    return {
        "aws_all": all_m,
        "aws_all_ge4500": all_m & ge45,
        "aws_all_ge5000": all_m & ge50,
        "aws_all_djf": all_m & djf,
        "aws_all_djf_ridge": all_m & djf & ridge,
        "aws_all_djf_valley": all_m & djf & valley,
        "aws_g1": all_m & g1,
        "aws_g1_ge4500": all_m & g1 & ge45,
        "aws_g1_ge5000": all_m & g1 & ge50,
        "aws_g1_djf": all_m & g1 & djf,
        "aws_g1_djf_ridge": all_m & g1 & djf & ridge,
        "aws_g1_djf_valley": all_m & g1 & djf & valley,
    }
