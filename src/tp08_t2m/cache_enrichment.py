"""Strictly causal read-only local cache enrichment for TP-0.8 T2m (zero external downloads).

Enriches any operational or AWS wide panel with high-value un-merged physical variables
already present in `D4_D8_v1.1`:
1. `D7_gfs_aligned/d7_pressure_levels_derived_gfs_v1.1.parquet` (causal `asof` backward join
   on `earliest_avail_time_utc <= forecast_init_time` within `48h` tolerance):
   - `d7_gfs_skt_minus_t2m_c` (`skt_grid_c - t2m_grid_c`, direct surface radiative inversion)
   - `d7_gfs_inv_strength_sfc_c`, `d7_gfs_inv_strength_max_c`
   - `d7_gfs_lapse_rate_sfc_low_c_km`
   - `d7_gfs_wspd500_ms` (`hypot(u500_ms, v500_ms)`), `d7_gfs_u500_ms`, `d7_gfs_v500_ms`
   - `d7_gfs_omega500_pas`, `d7_gfs_rh500_pct`
2. `D4_gfs_aux_backfill/gfs_aux_backfill_v1.1.parquet` (exact `(station_id, forecast_init_time, forecast_lead_hours)` join):
   - `fc_u10_ms`, `fc_v10_ms`, `fc_sp_hpa`
   - `gfs_sp_tendency_hpa` (`fc_sp_hpa - d7_gfs_surface_pressure_hpa`, forecasted synoptic pressure tendency!)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp08_t2m.constants import DEFAULT_V11_ROOT, OPERATIONAL_STRICT
from tp08_t2m.runtime import to_utc_ns

D7_DERIVED_GFS_PATH: Path = (
    DEFAULT_V11_ROOT / "D7_gfs_aligned" / "d7_pressure_levels_derived_gfs_v1.1.parquet"
)
GFS_AUX_BACKFILL_PATH: Path = (
    DEFAULT_V11_ROOT / "D4_gfs_aux_backfill" / "gfs_aux_backfill_v1.1.parquet"
)

D7_CACHE_EXTRA_COLS: tuple[str, ...] = (
    "d7_gfs_skt_minus_t2m_c",
    "d7_gfs_inv_strength_sfc_c",
    "d7_gfs_inv_strength_max_c",
    "d7_gfs_lapse_rate_sfc_low_c_km",
    "d7_gfs_u500_ms",
    "d7_gfs_v500_ms",
    "d7_gfs_wspd500_ms",
    "d7_gfs_omega500_pas",
    "d7_gfs_rh500_pct",
)

D4_AUX_EXTRA_COLS: tuple[str, ...] = (
    "fc_u10_ms",
    "fc_v10_ms",
    "fc_sp_hpa",
    "gfs_sp_tendency_hpa",
)


def enrich_wide_with_local_v11_cache(
    wide: pd.DataFrame,
    *,
    d7_path: Path = D7_DERIVED_GFS_PATH,
    aux_path: Path = GFS_AUX_BACKFILL_PATH,
    tolerance_hours: float = 48.0,
) -> pd.DataFrame:
    """Attach strictly causal local v1.1 cache physics fields to a wide slot DataFrame."""
    if wide.empty:
        return wide.copy()

    out = wide.copy()
    stns = sorted(out["station_id"].astype(str).unique().tolist())

    # 1. Strictly causal backward asof join on D7 GFS derived cache (earliest_avail_time_utc <= forecast_init_time)
    if d7_path.is_file():
        d7_read = [
            "station_id",
            "earliest_avail_time_utc",
            "operational_tier",
            "provenance_class",
            "surface_pressure_hpa",
            "t2m_grid_c",
            "skt_grid_c",
            "inv_strength_sfc_c",
            "inv_strength_max_c",
            "lapse_rate_sfc_low_c_km",
            "u500_ms",
            "v500_ms",
            "omega500_pas",
            "rh500_pct",
        ]
        d7 = pq.read_table(d7_path, columns=d7_read, filters=[("station_id", "in", stns)]).to_pandas()
        if not d7.empty:
            d7 = d7[
                (d7["operational_tier"].astype(str) == OPERATIONAL_STRICT)
                & (pd.to_numeric(d7["provenance_class"], errors="coerce") == 1)
            ].copy()
            d7["station_id"] = d7["station_id"].astype(str)
            d7["earliest_avail_time_utc"] = to_utc_ns(d7["earliest_avail_time_utc"])
            d7 = d7.dropna(subset=["earliest_avail_time_utc"])
            d7 = (
                d7.sort_values(["earliest_avail_time_utc", "station_id"], kind="mergesort")
                .drop_duplicates(subset=["station_id", "earliest_avail_time_utc"], keep="last")
                .reset_index(drop=True)
            )
            skt = pd.to_numeric(d7["skt_grid_c"], errors="coerce").to_numpy(dtype=np.float64)
            t2m = pd.to_numeric(d7["t2m_grid_c"], errors="coerce").to_numpy(dtype=np.float64)
            u5 = pd.to_numeric(d7["u500_ms"], errors="coerce").to_numpy(dtype=np.float64)
            v5 = pd.to_numeric(d7["v500_ms"], errors="coerce").to_numpy(dtype=np.float64)
            d7_feat = pd.DataFrame(
                {
                    "station_id": d7["station_id"].to_numpy(),
                    "_d7_avail_ns": d7["earliest_avail_time_utc"].to_numpy(),
                    "_d7_sp_hpa_cache": pd.to_numeric(d7["surface_pressure_hpa"], errors="coerce").astype("float32").to_numpy(),
                    "d7_gfs_skt_minus_t2m_c": (skt - t2m).astype("float32"),
                    "d7_gfs_inv_strength_sfc_c": pd.to_numeric(d7["inv_strength_sfc_c"], errors="coerce").astype("float32").to_numpy(),
                    "d7_gfs_inv_strength_max_c": pd.to_numeric(d7["inv_strength_max_c"], errors="coerce").astype("float32").to_numpy(),
                    "d7_gfs_lapse_rate_sfc_low_c_km": pd.to_numeric(d7["lapse_rate_sfc_low_c_km"], errors="coerce").astype("float32").to_numpy(),
                    "d7_gfs_u500_ms": u5.astype("float32"),
                    "d7_gfs_v500_ms": v5.astype("float32"),
                    "d7_gfs_wspd500_ms": np.hypot(u5, v5).astype("float32"),
                    "d7_gfs_omega500_pas": pd.to_numeric(d7["omega500_pas"], errors="coerce").astype("float32").to_numpy(),
                    "d7_gfs_rh500_pct": pd.to_numeric(d7["rh500_pct"], errors="coerce").astype("float32").to_numpy(),
                }
            )
            # Deduplicate unique (station_id, forecast_init_time) keys before merge_asof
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
            d7_feat = d7_feat.sort_values(["_d7_avail_ns", "station_id"], kind="mergesort").reset_index(drop=True)
            joined = pd.merge_asof(
                keys,
                d7_feat,
                left_on="forecast_init_time",
                right_on="_d7_avail_ns",
                by="station_id",
                direction="backward",
                tolerance=pd.Timedelta(hours=float(tolerance_hours)),
            )
            # Hard causality check: _d7_avail_ns <= forecast_init_time everywhere finite
            ok_av = joined["_d7_avail_ns"].notna()
            if bool((joined.loc[ok_av, "_d7_avail_ns"] > joined.loc[ok_av, "forecast_init_time"]).any()):
                raise AssertionError("Causality violation in D7 cache merge_asof")
            joined = joined.drop(columns=["_d7_avail_ns"])

            drop_existing = [c for c in (*D7_CACHE_EXTRA_COLS, "_d7_sp_hpa_cache") if c in out.columns]
            if drop_existing:
                out = out.drop(columns=drop_existing)
            out = out.merge(joined, on=["station_id", "forecast_init_time"], how="left")

    # 2. Target-valid-time GFS surface wind vector & pressure from gfs_aux_backfill_v1.1.parquet
    if aux_path.is_file():
        leads = sorted(int(h) for h in pd.to_numeric(out["forecast_lead_hours"]).dropna().unique())
        aux = pq.read_table(
            aux_path,
            columns=[
                "station_id",
                "forecast_init_time",
                "forecast_lead_hours",
                "provenance_class",
                "fc_u10_ms",
                "fc_v10_ms",
                "fc_sp_hpa",
            ],
            filters=[
                ("station_id", "in", stns),
                ("forecast_lead_hours", "in", leads),
            ],
        ).to_pandas()
        if not aux.empty:
            aux = aux[pd.to_numeric(aux["provenance_class"], errors="coerce") == 1].copy()
            aux["station_id"] = aux["station_id"].astype(str)
            aux["forecast_init_time"] = to_utc_ns(aux["forecast_init_time"])
            aux["forecast_lead_hours"] = pd.to_numeric(aux["forecast_lead_hours"]).astype("int16")
            aux = aux.drop_duplicates(subset=["station_id", "forecast_init_time", "forecast_lead_hours"], keep="last")
            aux = aux[["station_id", "forecast_init_time", "forecast_lead_hours", "fc_u10_ms", "fc_v10_ms", "fc_sp_hpa"]]
            for c in ("fc_u10_ms", "fc_v10_ms", "fc_sp_hpa"):
                aux[c] = pd.to_numeric(aux[c], errors="coerce").astype("float32")
            drop_ex = [c for c in ("fc_u10_ms", "fc_v10_ms", "fc_sp_hpa", "gfs_sp_tendency_hpa") if c in out.columns]
            if drop_ex:
                out = out.drop(columns=drop_ex)
            out = out.merge(aux, on=["station_id", "forecast_init_time", "forecast_lead_hours"], how="left")

    # Compute forecasted synoptic surface pressure tendency (target fc_sp_hpa - init d7_gfs_surface_pressure_hpa)
    sp_init = None
    if "d7_gfs_surface_pressure_hpa" in out.columns:
        sp_init = pd.to_numeric(out["d7_gfs_surface_pressure_hpa"], errors="coerce").to_numpy(dtype=np.float64)
    if "_d7_sp_hpa_cache" in out.columns:
        sp_c = pd.to_numeric(out["_d7_sp_hpa_cache"], errors="coerce").to_numpy(dtype=np.float64)
        sp_init = sp_c if sp_init is None else np.where(np.isfinite(sp_init), sp_init, sp_c)
        out = out.drop(columns=["_d7_sp_hpa_cache"])
    if sp_init is not None and "fc_sp_hpa" in out.columns:
        sp_fc = pd.to_numeric(out["fc_sp_hpa"], errors="coerce").to_numpy(dtype=np.float64)
        tend = np.where(np.isfinite(sp_fc) & np.isfinite(sp_init), np.clip(sp_fc - sp_init, -40.0, 40.0), np.nan)
        out["gfs_sp_tendency_hpa"] = tend.astype("float32")
    else:
        out["gfs_sp_tendency_hpa"] = np.float32(np.nan)

    for c in (*D7_CACHE_EXTRA_COLS, *D4_AUX_EXTRA_COLS):
        if c not in out.columns:
            out[c] = np.float32(np.nan)

    return out


def enrich_wide_with_full_causal_d5_d7(
    wide: pd.DataFrame,
    *,
    v11_root: Path = DEFAULT_V11_ROOT,
) -> pd.DataFrame:
    """Attach causal D7 core (pblh/inv/n2/lapse/adv) + D5 IMS snow/albedo + local cache to panels lacking them (e.g. 6/18h)."""
    if wide.empty:
        return wide.copy()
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

    if "d7_gfs_pblh_m" not in out.columns and D7_DERIVED_GFS_PATH.is_file():
        d7 = pq.read_table(
            D7_DERIVED_GFS_PATH,
            columns=[
                "station_id", "earliest_avail_time_utc", "operational_tier", "provenance_class",
                "surface_pressure_hpa", "pblh_m", "n2_stability_s2", "inv_strength_c",
                "lapse_rate_c_km", "ivt_mag", "thermal_adv_k_day",
            ],
            filters=[("station_id", "in", stns)],
        ).to_pandas()
        d7 = d7[(d7["operational_tier"].astype(str) == OPERATIONAL_STRICT) & (pd.to_numeric(d7["provenance_class"], errors="coerce") == 1)].copy()
        d7["station_id"] = d7["station_id"].astype(str)
        d7["_av"] = to_utc_ns(d7["earliest_avail_time_utc"])
        d7 = d7.dropna(subset=["_av"]).sort_values(["_av", "station_id"], kind="mergesort").drop_duplicates(["station_id", "_av"], keep="last")
        ren = {
            "surface_pressure_hpa": "d7_gfs_surface_pressure_hpa",
            "pblh_m": "d7_gfs_pblh_m",
            "n2_stability_s2": "d7_gfs_n2_stability_s2",
            "inv_strength_c": "d7_gfs_inv_strength_c",
            "lapse_rate_c_km": "d7_gfs_lapse_rate_c_km",
            "ivt_mag": "d7_gfs_ivt_mag",
            "thermal_adv_k_day": "d7_gfs_thermal_adv_k_day",
        }
        j7 = pd.merge_asof(
            keys, d7[["station_id", "_av", *ren.keys()]].rename(columns=ren),
            left_on="forecast_init_time", right_on="_av", by="station_id", direction="backward", tolerance=pd.Timedelta(hours=48.0),
        )
        out = out.merge(j7.drop(columns=["_av"]), on=["station_id", "forecast_init_time"], how="left")

    ims_p = v11_root.parent / "D5_卫星遥感与地表状态" / "snow" / "d5_snow_ims_operational.parquet"
    if "d5_ims_snow_binary" not in out.columns and ims_p.is_file():
        ims = pq.read_table(
            ims_p,
            columns=["station_id", "earliest_avail_time_utc", "operational_tier", "ims_snow_binary", "snow_cover_frac", "snow_duration_days", "snow_days_30d", "snow_change_rate_3d"],
            filters=[("station_id", "in", stns)],
        ).to_pandas()
        ims = ims[ims["operational_tier"].astype(str) == OPERATIONAL_STRICT].copy()
        ims["station_id"] = ims["station_id"].astype(str)
        ims["_av"] = to_utc_ns(ims["earliest_avail_time_utc"])
        ims = ims.dropna(subset=["_av"]).sort_values(["_av", "station_id"], kind="mergesort").drop_duplicates(["station_id", "_av"], keep="last")
        ren5 = {
            "ims_snow_binary": "d5_ims_snow_binary",
            "snow_cover_frac": "d5_ims_snow_cover_frac_5km",
            "snow_duration_days": "d5_ims_snow_duration_days",
            "snow_days_30d": "d5_ims_snow_days_30d",
            "snow_change_rate_3d": "d5_ims_snow_change_rate_3d",
        }
        j5 = pd.merge_asof(
            keys, ims[["station_id", "_av", *ren5.keys()]].rename(columns=ren5),
            left_on="forecast_init_time", right_on="_av", by="station_id", direction="backward", tolerance=pd.Timedelta(hours=168.0),
        )
        out = out.merge(j5.drop(columns=["_av"]), on=["station_id", "forecast_init_time"], how="left")

    mod_p = v11_root / "D5_modis_uniform" / "d5_snow_modis_v1.1.parquet"
    if "d5_modis_surface_albedo" not in out.columns and mod_p.is_file():
        mod = pq.read_table(
            mod_p,
            columns=["station_id", "earliest_avail_time_utc", "operational_tier", "surface_albedo"],
            filters=[("station_id", "in", stns)],
        ).to_pandas()
        mod = mod[mod["operational_tier"].astype(str) == OPERATIONAL_STRICT].copy()
        mod["station_id"] = mod["station_id"].astype(str)
        mod["_av"] = to_utc_ns(mod["earliest_avail_time_utc"])
        mod = mod.dropna(subset=["_av", "surface_albedo"]).sort_values(["_av", "station_id"], kind="mergesort").drop_duplicates(["station_id", "_av"], keep="last")
        jm = pd.merge_asof(
            keys, mod[["station_id", "_av", "surface_albedo"]].rename(columns={"surface_albedo": "d5_modis_surface_albedo"}),
            left_on="forecast_init_time", right_on="_av", by="station_id", direction="backward", tolerance=pd.Timedelta(hours=720.0),
        )
        age_h = (jm["forecast_init_time"] - jm["_av"]).dt.total_seconds() / 3600.0
        jm["d5_modis_albedo_freshness_w"] = np.where(jm["_av"].notna(), np.exp(-np.maximum(age_h, 0.0) / 240.0), 0.0).astype("float32")
        out = out.merge(jm.drop(columns=["_av"]), on=["station_id", "forecast_init_time"], how="left")

    return enrich_wide_with_local_v11_cache(out)
