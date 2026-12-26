"""Research AWS 30-station zero-history parity bridge (strictly causal, in-memory enrichment).

Loads `research_aws_forecast_pairs_v1.1.parquet` (`159,186 × 32`) + `research_aws_stations_v1.1.csv`
(`30 × 84`, `44/44` D6 cols), enforces identical elevation/sign/geometry conventions as `loader.py`,
applies strictly causal nanosecond-exact D5 (IMS + MODIS uniform stride, `d5_lst_night_minus_t2m_c=NaN`),
D7 (GFS aligned + 19 operational circulation + 49 non-holdout IGRA + optional IFS), and non-holdout
D8 elevation-detrended spatial residuals (from the 142 non-holdout operational donors ONLY — ZERO
holdout-9 and ZERO `RES_*` AWS labels), and pivots via shared `_pivot_long_to_wide()`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp07.common.constants import (
    D6_STATIC_44_COLS,
    DEFAULT_DATA_ROOT,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    GATE1_INIT_CYCLES,
    GATE1_LEADS,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    MIN_VALID_AVAIL_UTC,
    OP_CIRC_INDEX_MAP,
    OP_STRICT_TOLERANCES_HOURS,
    OPERATIONAL_STRICT,
)
from tp07.common.runtime import to_utc_ns
from tp07.data.loader import _pivot_long_to_wide, enforce_operational_invariants

_MIN_VALID_AVAIL_TS = pd.Timestamp(MIN_VALID_AVAIL_UTC)
_EARTH_RADIUS_KM = 6371.0088
_AWS_DROP_EXTRAS: tuple[str, ...] = (
    "model_elev_m",
    "obs_time_offset_min",
    "fc_dpt_c",
    "fc_sp_hpa",
    "fc_ens_spread_c",
)


# ---------------------------------------------------------------------------
# Pure In-Memory Causal Asof, Freshness & Geometry Kernels
# ---------------------------------------------------------------------------
def haversine_matrix_km(
    lat_a: np.ndarray,
    lon_a: np.ndarray,
    lat_b: np.ndarray | None = None,
    lon_b: np.ndarray | None = None,
) -> np.ndarray:
    """Compute pairwise Haversine distance matrix (km) between `(lat_a, lon_a)` and `(lat_b, lon_b)`."""
    la1 = np.radians(np.asarray(lat_a, dtype=np.float64))[:, None]
    lo1 = np.radians(np.asarray(lon_a, dtype=np.float64))[:, None]
    if lat_b is None or lon_b is None:
        la2 = la1.T
        lo2 = lo1.T
    else:
        la2 = np.radians(np.asarray(lat_b, dtype=np.float64))[None, :]
        lo2 = np.radians(np.asarray(lon_b, dtype=np.float64))[None, :]
    dlat = la2 - la1
    dlon = lo2 - lo1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute_freshness_weight(
    init_ns: pd.Series,
    avail_ns: pd.Series,
    tau_hours: float,
) -> pd.Series:
    """Bounded freshness weight `exp(-age_h / tau_hours) in [0, 1]`, strictly 0.0 when missing."""
    age_h = (to_utc_ns(init_ns) - to_utc_ns(avail_ns)).dt.total_seconds() / 3600.0
    age_arr = age_h.to_numpy(dtype=np.float64)
    w = np.where(np.isfinite(age_arr) & (age_arr >= 0.0), np.exp(-age_arr / float(tau_hours)), 0.0)
    return pd.Series(w.astype(np.float32), index=init_ns.index)


def collapse_max_avail_ns(df: pd.DataFrame, avail_cols: Sequence[str]) -> pd.Series:
    """Row-wise max across UTC nanosecond availability columns (ignoring NaT, zero 1970 bug)."""
    if not avail_cols:
        return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    inat = np.iinfo(np.int64).min
    arrs = [to_utc_ns(df[c]).astype("int64").to_numpy() for c in avail_cols]
    av_max = np.max(np.vstack(arrs), axis=0)
    out = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    ok = av_max != inat
    if np.any(ok):
        out.iloc[np.flatnonzero(ok)] = pd.to_datetime(av_max[ok], unit="ns", utc=True).as_unit("ns")
    return out


def verify_single_avail_column(
    df: pd.DataFrame,
    avail_col: str,
    tolerance: pd.Timedelta,
) -> None:
    """Assert `datetime64[ns, UTC]`, `>= 2019-01-01`, and `0 <= init - avail <= tolerance`."""
    av = df[avail_col]
    if str(av.dtype) != "datetime64[ns, UTC]":
        raise AssertionError(f"{avail_col} dtype must be datetime64[ns, UTC], got {av.dtype}")
    m = av.notna()
    if not bool(m.any()):
        return
    av_nn = av.loc[m]
    init_nn = to_utc_ns(df.loc[m, "forecast_init_time"])
    n_pre2019 = int((av_nn < _MIN_VALID_AVAIL_TS).sum())
    if n_pre2019 > 0:
        raise AssertionError(
            f"{avail_col} has {n_pre2019} timestamps < 2019-01-01 (min={av_nn.min()})!"
        )
    diff = init_nn - av_nn
    n_future = int((diff < pd.Timedelta(0)).sum())
    if n_future > 0:
        raise AssertionError(
            f"Causality violation in {avail_col}: {n_future} rows avail > forecast_init_time"
        )
    n_stale = int((diff > tolerance).sum())
    if n_stale > 0:
        max_h = float(diff.max().total_seconds() / 3600.0)
        tol_h = float(tolerance.total_seconds() / 3600.0)
        raise AssertionError(
            f"Tolerance violation in {avail_col}: {n_stale} rows exceed {tol_h:.2f}h (max={max_h:.2f}h)"
        )


def verify_all_avail_columns(
    df: pd.DataFrame,
    tolerances_hours: dict[str, float] = OP_STRICT_TOLERANCES_HOURS,
) -> dict[str, dict[str, Any]]:
    """Verify every present `*_avail_time_utc` column and return summary stats."""
    stats: dict[str, dict[str, Any]] = {}
    for col, tol_h in tolerances_hours.items():
        if col not in df.columns:
            continue
        tol = pd.Timedelta(hours=float(tol_h))
        verify_single_avail_column(df, col, tol)
        m = df[col].notna()
        if bool(m.any()):
            age_h = (
                to_utc_ns(df.loc[m, "forecast_init_time"]) - df.loc[m, col]
            ).dt.total_seconds() / 3600.0
            stats[col] = {
                "non_null": int(m.sum()),
                "coverage_pct": round(float(m.mean() * 100.0), 3),
                "configured_tolerance_h": float(tol_h),
                "min_age_h": round(float(age_h.min()), 4),
                "max_age_h": round(float(age_h.max()), 4),
            }
        else:
            stats[col] = {
                "non_null": 0,
                "coverage_pct": 0.0,
                "configured_tolerance_h": float(tol_h),
            }
    return stats


def causal_asof_by_station_ns(
    base_keys: pd.DataFrame,
    right_df: pd.DataFrame,
    *,
    right_time_col: str,
    value_rename: dict[str, str],
    avail_out_col: str,
    tolerance: pd.Timedelta,
    require_non_null_cols: Sequence[str] | None = None,
    freshness_out_col: str | None = None,
    freshness_tau_hours: float | None = None,
) -> pd.DataFrame:
    """Nanosecond-exact backward causal `merge_asof` on `(station_id, right_time <= forecast_init_time)`."""
    tol_ns = int(pd.Timedelta(tolerance).as_unit("ns").value)
    src_val_cols = list(value_rename.keys())
    avail_src_cols = [c for c in src_val_cols if c in right_df.columns]
    missing_src_cols = [c for c in src_val_cols if c not in right_df.columns]

    left = base_keys[["station_id", "forecast_init_time"]].copy()
    left["station_id"] = left["station_id"].astype(str)
    left["forecast_init_time"] = to_utc_ns(left["forecast_init_time"])
    left["_t_ns"] = left["forecast_init_time"].astype("int64")
    left = left.sort_values(["_t_ns", "station_id"], kind="mergesort").reset_index(drop=True)

    r = right_df[["station_id", right_time_col, *avail_src_cols]].copy()
    r["station_id"] = r["station_id"].astype(str)
    r[right_time_col] = to_utc_ns(r[right_time_col])
    r = r[r[right_time_col].notna()].copy()
    if require_non_null_cols:
        req = [c for c in require_non_null_cols if c in r.columns]
        if req:
            r = r[r[req].notna().any(axis=1)].copy()

    if r.empty:
        out = left[["station_id", "forecast_init_time"]].copy()
        out[avail_out_col] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        for out_c in value_rename.values():
            out[out_c] = np.nan
        if freshness_out_col is not None:
            out[freshness_out_col] = np.float32(0.0)
        return out

    r = r.sort_values([right_time_col, "station_id"], kind="mergesort")
    r = r.drop_duplicates(subset=["station_id", right_time_col], keep="last")
    r = r.rename(columns={right_time_col: avail_out_col, **{k: value_rename[k] for k in avail_src_cols}})
    r[avail_out_col] = to_utc_ns(r[avail_out_col])
    r["_r_ns"] = r[avail_out_col].astype("int64")
    r = r.sort_values(["_r_ns", "station_id"], kind="mergesort").reset_index(drop=True)

    merged = pd.merge_asof(
        left,
        r,
        left_on="_t_ns",
        right_on="_r_ns",
        by="station_id",
        direction="backward",
        tolerance=tol_ns,
    ).drop(columns=["_t_ns", "_r_ns"])

    for mc in missing_src_cols:
        merged[value_rename[mc]] = np.nan

    merged[avail_out_col] = to_utc_ns(merged[avail_out_col])
    verify_single_avail_column(merged, avail_out_col, tolerance)

    if freshness_out_col is not None:
        if freshness_tau_hours is None or freshness_tau_hours <= 0:
            raise ValueError(f"freshness_tau_hours must be > 0 for {freshness_out_col}")
        merged[freshness_out_col] = compute_freshness_weight(
            merged["forecast_init_time"], merged[avail_out_col], freshness_tau_hours
        )
    return merged


def causal_asof_global_ns(
    unique_inits: pd.DataFrame,
    right_df: pd.DataFrame,
    *,
    right_time_col: str,
    value_cols: Sequence[str],
    avail_out_col: str,
    tolerance: pd.Timedelta,
) -> pd.DataFrame:
    """Nanosecond-exact global backward causal `merge_asof` (`right_time <= forecast_init_time`)."""
    tol_ns = int(pd.Timedelta(tolerance).as_unit("ns").value)
    vcols = list(value_cols)

    left = unique_inits[["forecast_init_time"]].copy()
    left["forecast_init_time"] = to_utc_ns(left["forecast_init_time"])
    left["_t_ns"] = left["forecast_init_time"].astype("int64")
    left = left.sort_values("_t_ns", kind="mergesort").reset_index(drop=True)

    r = right_df[[right_time_col, *vcols]].copy()
    r[right_time_col] = to_utc_ns(r[right_time_col])
    r = r[r[right_time_col].notna() & r[vcols].notna().any(axis=1)].copy()
    if r.empty:
        out = left[["forecast_init_time"]].copy()
        out[avail_out_col] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        for c in vcols:
            out[c] = np.nan
        return out

    r = r.sort_values(right_time_col, kind="mergesort").drop_duplicates(subset=[right_time_col], keep="last")
    r = r.rename(columns={right_time_col: avail_out_col})
    r[avail_out_col] = to_utc_ns(r[avail_out_col])
    r["_r_ns"] = r[avail_out_col].astype("int64")
    r = r.sort_values("_r_ns", kind="mergesort").reset_index(drop=True)

    merged = pd.merge_asof(
        left,
        r,
        left_on="_t_ns",
        right_on="_r_ns",
        direction="backward",
        tolerance=tol_ns,
    ).drop(columns=["_t_ns", "_r_ns"])

    merged[avail_out_col] = to_utc_ns(merged[avail_out_col])
    verify_single_avail_column(merged, avail_out_col, tolerance)
    return merged


# ---------------------------------------------------------------------------
# Pure In-Memory D5, D7 & Non-Holdout Detrended D8 Enrichment Helpers
# ---------------------------------------------------------------------------
def enrich_aws_d5_from_frames(
    st_init_keys: pd.DataFrame,
    *,
    ims_df: pd.DataFrame | None = None,
    snow_modis_df: pd.DataFrame | None = None,
    lst_modis_df: pd.DataFrame | None = None,
    veg_df: pd.DataFrame | None = None,
    himawari_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Enrich `(station_id, forecast_init_time)` keys with strictly causal D5 features in-memory.

    Strictly filters MODIS snow & LST to `sampling_regime == "uniform_stride"` and forces
    `d5_lst_night_minus_t2m_c = NaN` (zero AWS surface T2m leakage).
    """
    out = st_init_keys[["station_id", "forecast_init_time"]].drop_duplicates().copy()
    out["station_id"] = out["station_id"].astype(str)
    out["forecast_init_time"] = to_utc_ns(out["forecast_init_time"])
    out = out.reset_index(drop=True)

    if ims_df is not None:
        ims_op = (
            ims_df[ims_df["operational_tier"] == OPERATIONAL_STRICT]
            if "operational_tier" in ims_df.columns
            else ims_df
        )
        ims_j = causal_asof_by_station_ns(
            out,
            ims_op,
            right_time_col="earliest_avail_time_utc",
            value_rename={
                "ims_snow_binary": "d5_ims_snow_binary",
                "snow_cover_frac": "d5_ims_snow_cover_frac_5km",
                "snow_duration_days": "d5_ims_snow_duration_days",
                "snow_days_30d": "d5_ims_snow_days_30d",
                "snow_change_rate": "d5_ims_snow_change_rate_1d",
                "snow_change_rate_3d": "d5_ims_snow_change_rate_3d",
                "snow_change_rate_7d": "d5_ims_snow_change_rate_7d",
                "snowmelt_state": "d5_ims_snowmelt_state",
            },
            avail_out_col="d5_ims_avail_time_utc",
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d5_ims_avail_time_utc"]),
            require_non_null_cols=["ims_snow_binary"],
            freshness_out_col="d5_ims_freshness_w",
            freshness_tau_hours=72.0,
        )
        out = out.merge(ims_j, on=["station_id", "forecast_init_time"], how="left")

    if snow_modis_df is not None:
        s_op = (
            snow_modis_df[snow_modis_df["operational_tier"] == OPERATIONAL_STRICT]
            if "operational_tier" in snow_modis_df.columns
            else snow_modis_df
        )
        if "sampling_regime" in s_op.columns:
            s_op = s_op[s_op["sampling_regime"] == "uniform_stride"]
        mod10_j = causal_asof_by_station_ns(
            out[["station_id", "forecast_init_time"]],
            s_op,
            right_time_col="earliest_avail_time_utc",
            value_rename={"snow_cover_frac": "d5_mod10_snow_cover_frac"},
            avail_out_col="d5_mod10_avail_time_utc",
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d5_mod10_avail_time_utc"]),
            require_non_null_cols=["snow_cover_frac"],
            freshness_out_col="d5_mod10_freshness_w",
            freshness_tau_hours=72.0,
        )
        alb_j = causal_asof_by_station_ns(
            out[["station_id", "forecast_init_time"]],
            s_op,
            right_time_col="earliest_avail_time_utc",
            value_rename={"surface_albedo": "d5_modis_surface_albedo"},
            avail_out_col="d5_modis_albedo_avail_time_utc",
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d5_modis_albedo_avail_time_utc"]),
            require_non_null_cols=["surface_albedo"],
            freshness_out_col="d5_modis_albedo_freshness_w",
            freshness_tau_hours=168.0,
        )
        out = out.merge(mod10_j, on=["station_id", "forecast_init_time"], how="left")
        out = out.merge(alb_j, on=["station_id", "forecast_init_time"], how="left")

    if lst_modis_df is not None:
        l_op = (
            lst_modis_df[lst_modis_df["operational_tier"] == OPERATIONAL_STRICT]
            if "operational_tier" in lst_modis_df.columns
            else lst_modis_df
        )
        if "sampling_regime" in l_op.columns:
            l_op = l_op[l_op["sampling_regime"] == "uniform_stride"]
        lst_day_j = causal_asof_by_station_ns(
            out[["station_id", "forecast_init_time"]],
            l_op,
            right_time_col="earliest_avail_time_utc",
            value_rename={"lst_day_c": "d5_lst_day_c"},
            avail_out_col="d5_lst_day_avail_time_utc",
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d5_lst_day_avail_time_utc"]),
            require_non_null_cols=["lst_day_c"],
            freshness_out_col="d5_lst_day_freshness_w",
            freshness_tau_hours=72.0,
        )
        # Never join lst_night_minus_t2m_c on Research AWS; force NaN explicitly
        lst_night_j = causal_asof_by_station_ns(
            out[["station_id", "forecast_init_time"]],
            l_op,
            right_time_col="earliest_avail_time_utc",
            value_rename={
                "lst_night_c": "d5_lst_night_c",
                "lst_thermal_anomaly_c": "d5_lst_thermal_anomaly_c",
            },
            avail_out_col="d5_lst_night_avail_time_utc",
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d5_lst_night_avail_time_utc"]),
            require_non_null_cols=["lst_night_c"],
            freshness_out_col="d5_lst_night_freshness_w",
            freshness_tau_hours=72.0,
        )
        lst_night_j["d5_lst_night_minus_t2m_c"] = np.float32(np.nan)
        out = out.merge(lst_day_j, on=["station_id", "forecast_init_time"], how="left")
        out = out.merge(lst_night_j, on=["station_id", "forecast_init_time"], how="left")
        out["d5_lst_avail_time_utc"] = collapse_max_avail_ns(
            out, ["d5_lst_day_avail_time_utc", "d5_lst_night_avail_time_utc"]
        )
        verify_single_avail_column(
            out,
            "d5_lst_avail_time_utc",
            pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d5_lst_avail_time_utc"]),
        )

    if veg_df is not None:
        v_op = (
            veg_df[veg_df["operational_tier"] == OPERATIONAL_STRICT]
            if "operational_tier" in veg_df.columns
            else veg_df
        )
        veg_j = causal_asof_by_station_ns(
            out[["station_id", "forecast_init_time"]],
            v_op,
            right_time_col="earliest_avail_time_utc",
            value_rename={"ndvi": "d5_modis_ndvi", "evi": "d5_modis_evi"},
            avail_out_col="d5_modis_veg_avail_time_utc",
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d5_modis_veg_avail_time_utc"]),
            require_non_null_cols=["ndvi"],
            freshness_out_col="d5_modis_veg_freshness_w",
            freshness_tau_hours=720.0,
        )
        out = out.merge(veg_j, on=["station_id", "forecast_init_time"], how="left")

    if himawari_df is not None:
        h_op = (
            himawari_df[himawari_df["operational_tier"] == OPERATIONAL_STRICT]
            if "operational_tier" in himawari_df.columns
            else himawari_df
        )
        him_j = causal_asof_by_station_ns(
            out[["station_id", "forecast_init_time"]],
            h_op,
            right_time_col="earliest_avail_time_utc",
            value_rename={
                "total_cloud_cover_pct": "d5_himawari_cloud_pct",
                "cloud_top_temp_c": "d5_himawari_ctt_c",
            },
            avail_out_col="d5_himawari_avail_time_utc",
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d5_himawari_avail_time_utc"]),
            require_non_null_cols=["total_cloud_cover_pct"],
            freshness_out_col="d5_himawari_freshness_w",
            freshness_tau_hours=12.0,
        )
        out = out.merge(him_j, on=["station_id", "forecast_init_time"], how="left")

    return out


def _build_igra_sounding_summary(igra_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize non-holdout operational IGRA v2 profiles into per-(station, avail_time) thermodynamics."""
    df = igra_df.copy()
    if "operational_tier" in df.columns:
        df = df[df["operational_tier"] == OPERATIONAL_STRICT]
    if "is_holdout_9" in df.columns:
        df = df[~df["is_holdout_9"].fillna(False).astype(bool)]
    wmo5 = df["station_id"].astype(str).str.extract(r"(\d{5})")[0]
    df = df[~wmo5.isin(HOLDOUT_9_WMOS)]
    if "is_above_ground" in df.columns:
        df = df[df["is_above_ground"].fillna(False).astype(bool)]
    df = df[df["t_c"].notna() & df["earliest_avail_time_utc"].notna()].copy()
    if df.empty:
        return pd.DataFrame(
            columns=[
                "igra_station_id",
                "earliest_avail_time_utc",
                "t500_c",
                "t300_c",
                "rh500_pct",
                "lapse_500_300_c_km",
                "low_inv_c",
            ]
        )

    df["station_id"] = df["station_id"].astype(str)
    df["earliest_avail_time_utc"] = to_utc_ns(df["earliest_avail_time_utc"])
    df["level_hpa"] = pd.to_numeric(df["level_hpa"], errors="coerce")
    df["t_c"] = pd.to_numeric(df["t_c"], errors="coerce")
    df["gh_m"] = pd.to_numeric(df["gh_m"], errors="coerce")
    df["rh_pct"] = pd.to_numeric(df["rh_pct"], errors="coerce")

    l500 = (
        df[df["level_hpa"] == 500.0]
        .groupby(["station_id", "earliest_avail_time_utc"], as_index=False)
        .agg(t500_c=("t_c", "first"), gh500_m=("gh_m", "first"), rh500_pct=("rh_pct", "first"))
    )
    l300 = (
        df[df["level_hpa"] == 300.0]
        .groupby(["station_id", "earliest_avail_time_utc"], as_index=False)
        .agg(t300_c=("t_c", "first"), gh300_m=("gh_m", "first"))
    )

    df_s = df.sort_values(
        ["station_id", "earliest_avail_time_utc", "level_hpa"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    first_rows = df_s.drop_duplicates(
        subset=["station_id", "earliest_avail_time_utc"], keep="first"
    )[["station_id", "earliest_avail_time_utc", "level_hpa", "t_c"]].rename(
        columns={"level_hpa": "_p0", "t_c": "_t0"}
    )
    df_lo = df_s[["station_id", "earliest_avail_time_utc", "level_hpa", "t_c"]].merge(
        first_rows, on=["station_id", "earliest_avail_time_utc"], how="inner"
    )
    dp = df_lo["_p0"] - df_lo["level_hpa"]
    df_up = df_lo[(dp >= 20.0) & (dp <= 200.0)].drop_duplicates(
        subset=["station_id", "earliest_avail_time_utc"], keep="first"
    )
    df_up["low_inv_c"] = (df_up["t_c"] - df_up["_t0"]).astype(np.float32)
    inv_df = df_up[["station_id", "earliest_avail_time_utc", "low_inv_c"]]

    base = (
        first_rows[["station_id", "earliest_avail_time_utc"]]
        .merge(l500, on=["station_id", "earliest_avail_time_utc"], how="left")
        .merge(l300, on=["station_id", "earliest_avail_time_utc"], how="left")
        .merge(inv_df, on=["station_id", "earliest_avail_time_utc"], how="left")
    )
    dz_km = (base["gh300_m"] - base["gh500_m"]) / 1000.0
    valid_lr = dz_km.notna() & (dz_km > 1.0) & base["t500_c"].notna() & base["t300_c"].notna()
    base["lapse_500_300_c_km"] = np.where(
        valid_lr,
        -(base["t300_c"] - base["t500_c"]) / np.where(valid_lr, dz_km, 1.0),
        np.nan,
    ).astype(np.float32)

    return base.rename(columns={"station_id": "igra_station_id"})[
        [
            "igra_station_id",
            "earliest_avail_time_utc",
            "t500_c",
            "t300_c",
            "rh500_pct",
            "lapse_500_300_c_km",
            "low_inv_c",
        ]
    ].reset_index(drop=True)


def _join_d7_igra_nearest_ns(
    st_init_keys: pd.DataFrame,
    station_coords_df: pd.DataFrame,
    igra_summary_df: pd.DataFrame,
    *,
    tolerance: pd.Timedelta = pd.Timedelta(hours=24),
    freshness_tau_hours: float = 12.0,
) -> pd.DataFrame:
    """Match each `(station_id, forecast_init_time)` to nearest active non-holdout IGRA sounding."""
    tol_ns = int(pd.Timedelta(tolerance).as_unit("ns").value)
    left = st_init_keys[["station_id", "forecast_init_time"]].copy()
    left["station_id"] = left["station_id"].astype(str)
    left["forecast_init_time"] = to_utc_ns(left["forecast_init_time"])

    val_cols = ["t500_c", "t300_c", "rh500_pct", "lapse_500_300_c_km", "low_inv_c"]
    out_val_cols = [
        "d7_igra_t500_c",
        "d7_igra_t300_c",
        "d7_igra_rh500_pct",
        "d7_igra_lapse_500_300_c_km",
        "d7_igra_low_inv_c",
    ]
    if igra_summary_df.empty or left.empty:
        out = left.copy()
        out["d7_igra_avail_time_utc"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        out["d7_igra_dist_km"] = np.nan
        out["d7_igra_freshness_w"] = np.float32(0.0)
        for oc in out_val_cols:
            out[oc] = np.nan
        return out

    coords = station_coords_df[["station_id", "latitude", "longitude"]].copy()
    coords["station_id"] = coords["station_id"].astype(str)
    coords = coords.drop_duplicates(subset=["station_id"], keep="first").set_index("station_id")

    igra_sids = sorted(set(igra_summary_df["igra_station_id"].astype(str).unique()) & set(coords.index))
    target_sids = sorted(left["station_id"].unique().tolist())
    if not igra_sids:
        out = left.copy()
        out["d7_igra_avail_time_utc"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        out["d7_igra_dist_km"] = np.nan
        out["d7_igra_freshness_w"] = np.float32(0.0)
        for oc in out_val_cols:
            out[oc] = np.nan
        return out

    t_lat = coords.loc[target_sids, "latitude"].to_numpy(dtype=np.float64)
    t_lon = coords.loc[target_sids, "longitude"].to_numpy(dtype=np.float64)
    i_lat = coords.loc[igra_sids, "latitude"].to_numpy(dtype=np.float64)
    i_lon = coords.loc[igra_sids, "longitude"].to_numpy(dtype=np.float64)
    dist_ti = haversine_matrix_km(t_lat, t_lon, i_lat, i_lon)
    order_ti = np.argsort(dist_ti, axis=1, kind="mergesort")
    t_sid_to_row = {s: i for i, s in enumerate(target_sids)}

    u_inits_ns = np.sort(left["forecast_init_time"].astype("int64").unique())
    n_u = len(u_inits_ns)
    n_i = len(igra_sids)
    inat = np.iinfo(np.int64).min

    igra_av_mat = np.full((n_u, n_i), inat, dtype=np.int64)
    igra_val_mats = np.full((len(val_cols), n_u, n_i), np.nan, dtype=np.float32)

    igs = igra_summary_df.copy()
    igs["igra_station_id"] = igs["igra_station_id"].astype(str)
    igs["_av_ns"] = to_utc_ns(igs["earliest_avail_time_utc"]).astype("int64")
    igs = igs.sort_values(["igra_station_id", "_av_ns"], kind="mergesort").drop_duplicates(
        subset=["igra_station_id", "_av_ns"], keep="last"
    )
    i_sid_to_col = {s: j for j, s in enumerate(igra_sids)}

    for isid, g in igs.groupby("igra_station_id", sort=False):
        j = i_sid_to_col.get(str(isid))
        if j is None:
            continue
        av_arr = g["_av_ns"].to_numpy(dtype=np.int64)
        pos = np.searchsorted(av_arr, u_inits_ns, side="right") - 1
        valid = pos >= 0
        if not np.any(valid):
            continue
        matched_av = av_arr[np.maximum(pos, 0)]
        delta_ns = u_inits_ns - matched_av
        within = valid & (delta_ns <= tol_ns) & (delta_ns >= 0)
        if not np.any(within):
            continue
        idx_u = np.flatnonzero(within)
        idx_g = pos[within]
        igra_av_mat[idx_u, j] = av_arr[idx_g]
        for vi, vc in enumerate(val_cols):
            igra_val_mats[vi, idx_u, j] = g[vc].to_numpy(dtype=np.float32)[idx_g]

    n_rows = len(left)
    row_t = np.array([t_sid_to_row[s] for s in left["station_id"].tolist()], dtype=np.int32)
    row_u = np.searchsorted(u_inits_ns, left["forecast_init_time"].astype("int64").to_numpy())

    out_av_ns = np.full(n_rows, inat, dtype=np.int64)
    out_dist = np.full(n_rows, np.nan, dtype=np.float32)
    out_vals = np.full((len(val_cols), n_rows), np.nan, dtype=np.float32)

    active_mat = igra_av_mat != inat
    chunk = 100_000
    for start in range(0, n_rows, chunk):
        end = min(start + chunk, n_rows)
        rt = row_t[start:end]
        ru = row_u[start:end]
        ord_sub = order_ti[rt]
        act_sub = active_mat[ru[:, None], ord_sub]
        has_any = np.any(act_sub, axis=1)
        if not np.any(has_any):
            continue
        first_rank = np.argmax(act_sub[has_any], axis=1)
        hit_local = np.flatnonzero(has_any)
        hit_global = start + hit_local
        chosen_i = ord_sub[hit_local, first_rank]
        chosen_u = ru[hit_local]
        chosen_t = rt[hit_local]
        out_av_ns[hit_global] = igra_av_mat[chosen_u, chosen_i]
        out_dist[hit_global] = dist_ti[chosen_t, chosen_i].astype(np.float32)
        for vi in range(len(val_cols)):
            out_vals[vi, hit_global] = igra_val_mats[vi, chosen_u, chosen_i]

    out = left.copy()
    av_ser = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    ok = out_av_ns != inat
    if np.any(ok):
        av_ser.iloc[np.flatnonzero(ok)] = pd.to_datetime(out_av_ns[ok], unit="ns", utc=True).as_unit("ns")
    out["d7_igra_avail_time_utc"] = av_ser
    out["d7_igra_dist_km"] = out_dist
    out["d7_igra_freshness_w"] = compute_freshness_weight(
        out["forecast_init_time"], out["d7_igra_avail_time_utc"], freshness_tau_hours
    )
    for vi, oc in enumerate(out_val_cols):
        out[oc] = out_vals[vi]
    verify_single_avail_column(out, "d7_igra_avail_time_utc", tolerance)
    return out


def enrich_aws_d7_from_frames(
    st_init_keys: pd.DataFrame,
    *,
    gfs_df: pd.DataFrame | None = None,
    circ_df: pd.DataFrame | None = None,
    igra_df: pd.DataFrame | None = None,
    station_coords_df: pd.DataFrame | None = None,
    ifs_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Enrich `(station_id, forecast_init_time)` keys with strictly causal D7 features in-memory."""
    out = st_init_keys[["station_id", "forecast_init_time"]].drop_duplicates().copy()
    out["station_id"] = out["station_id"].astype(str)
    out["forecast_init_time"] = to_utc_ns(out["forecast_init_time"])
    out = out.reset_index(drop=True)

    if gfs_df is not None:
        g_op = (
            gfs_df[gfs_df["operational_tier"] == OPERATIONAL_STRICT]
            if "operational_tier" in gfs_df.columns
            else gfs_df
        )
        if "source" in g_op.columns:
            g_op = g_op[g_op["source"].astype(str).str.contains("GFS", case=False, na=False)]
        gfs_j = causal_asof_by_station_ns(
            out[["station_id", "forecast_init_time"]],
            g_op,
            right_time_col="earliest_avail_time_utc",
            value_rename={
                "surface_pressure_hpa": "d7_gfs_surface_pressure_hpa",
                "pblh_m": "d7_gfs_pblh_m",
                "n2_stability_s2": "d7_gfs_n2_stability_s2",
                "inv_strength_c": "d7_gfs_inv_strength_c",
                "lapse_rate_c_km": "d7_gfs_lapse_rate_c_km",
                "ivt_mag": "d7_gfs_ivt_mag",
                "thermal_adv_k_day": "d7_gfs_thermal_adv_k_day",
            },
            avail_out_col="d7_gfs_avail_time_utc",
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d7_gfs_avail_time_utc"]),
            require_non_null_cols=["inv_strength_c", "pblh_m", "lapse_rate_c_km"],
            freshness_out_col="d7_gfs_freshness_w",
            freshness_tau_hours=24.0,
        )
        out = out.merge(gfs_j, on=["station_id", "forecast_init_time"], how="left")

    if ifs_df is not None:
        i_op = (
            ifs_df[ifs_df["operational_tier"] == OPERATIONAL_STRICT]
            if "operational_tier" in ifs_df.columns
            else ifs_df
        )
        if "source" in i_op.columns:
            i_op = i_op[i_op["source"] == "ECMWF_IFS_0P25_GCS"]
        ifs_j = causal_asof_by_station_ns(
            out[["station_id", "forecast_init_time"]],
            i_op,
            right_time_col="earliest_avail_time_utc",
            value_rename={
                "surface_pressure_hpa": "d7_ifs_surface_pressure_hpa",
                "n2_stability_s2": "d7_ifs_n2_stability_s2",
                "inv_strength_c": "d7_ifs_inv_strength_c",
                "lapse_rate_c_km": "d7_ifs_lapse_rate_c_km",
                "ivt_mag": "d7_ifs_ivt_mag",
                "thermal_adv_k_day": "d7_ifs_thermal_adv_k_day",
            },
            avail_out_col="d7_ifs_avail_time_utc",
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d7_ifs_avail_time_utc"]),
            require_non_null_cols=["inv_strength_c", "lapse_rate_c_km"],
            freshness_out_col="d7_ifs_freshness_w",
            freshness_tau_hours=24.0,
        )
        out = out.merge(ifs_j, on=["station_id", "forecast_init_time"], how="left")

    if circ_df is not None:
        c_op = circ_df[
            (circ_df["operational_tier"] == OPERATIONAL_STRICT)
            & circ_df["index_name"].isin(OP_CIRC_INDEX_MAP.keys())
        ].copy()
        c_op["earliest_avail_time_utc"] = to_utc_ns(c_op["earliest_avail_time_utc"])
        init_keys = out[["forecast_init_time"]].drop_duplicates().reset_index(drop=True)
        tol = pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d7_circ_avail_time_utc"])
        avail_list: list[str] = []
        circ_merged = init_keys.copy()
        for idx_name, col_out in OP_CIRC_INDEX_MAP.items():
            sub = c_op[c_op["index_name"] == idx_name][["earliest_avail_time_utc", "value"]].rename(
                columns={"value": col_out}
            )
            av_col = f"_av_{col_out}"
            cj = causal_asof_global_ns(
                init_keys,
                sub,
                right_time_col="earliest_avail_time_utc",
                value_cols=[col_out],
                avail_out_col=av_col,
                tolerance=tol,
            )
            circ_merged = circ_merged.merge(cj, on="forecast_init_time", how="left")
            avail_list.append(av_col)
        circ_merged["d7_circ_avail_time_utc"] = collapse_max_avail_ns(circ_merged, avail_list)
        circ_merged = circ_merged.drop(columns=avail_list)
        verify_single_avail_column(circ_merged, "d7_circ_avail_time_utc", tol)
        out = out.merge(circ_merged, on="forecast_init_time", how="left")

    if igra_df is not None:
        if station_coords_df is None:
            raise ValueError("station_coords_df is required when igra_df is provided")
        igra_sum = _build_igra_sounding_summary(igra_df)
        igra_j = _join_d7_igra_nearest_ns(
            out[["station_id", "forecast_init_time"]],
            station_coords_df,
            igra_sum,
            tolerance=pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d7_igra_avail_time_utc"]),
            freshness_tau_hours=12.0,
        )
        out = out.merge(igra_j, on=["station_id", "forecast_init_time"], how="left")

    return out


def compute_detrended_spatial_for_targets(
    target_df: pd.DataFrame,
    donor_df: pd.DataFrame,
    *,
    k_neighbors: int = 5,
    elev_band_min_samples: int = 5,
    obs_lag_hours: float = 2.0,
) -> pd.DataFrame:
    """Compute strictly causal, non-holdout elevation-detrended D8 spatial residuals for target rows.

    Donor pool is hard-filtered to exclude ALL holdout-9 stations (`split == "holdout_test"`,
    `HOLDOUT_9_IDS`, `HOLDOUT_9_WMOS`) and ALL `RES_*` Research AWS stations, guaranteeing zero
    holdout or AWS label leakage (`+9999 C` mutation on holdout/AWS labels yields exact `0.0` diff).
    """
    n_tgt = len(target_df)
    key_cols = ["station_id", "model_name", "forecast_init_time", "forecast_lead_hours"]
    out = target_df[key_cols].copy()
    out["station_id"] = out["station_id"].astype(str)
    out["model_name"] = out["model_name"].astype(str)
    out["forecast_init_time"] = to_utc_ns(out["forecast_init_time"])
    out["forecast_lead_hours"] = pd.to_numeric(out["forecast_lead_hours"]).astype("int16")

    t_elev = pd.to_numeric(target_df["elevation"], errors="coerce").astype("float64")
    if "d6_dem_30m_elevation_m" in target_df.columns:
        t_elev = t_elev.fillna(
            pd.to_numeric(target_df["d6_dem_30m_elevation_m"], errors="coerce").astype("float64")
        )
    t_band = np.digitize(t_elev.to_numpy(dtype=np.float64), [2500.0, 3500.0, 4500.0], right=False).astype(
        np.int8
    )

    out_eb = np.full(n_tgt, np.nan, dtype=np.float32)
    out_n7 = np.full(n_tgt, np.nan, dtype=np.float32)
    out_n30 = np.full(n_tgt, np.nan, dtype=np.float32)
    inat = np.iinfo(np.int64).min
    out_av_ns = np.full(n_tgt, inat, dtype=np.int64)

    if n_tgt == 0 or donor_df.empty:
        out["d8_detrended_avail_time_utc"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        out["d8_detrended_elev_band_id"] = t_band
        out["d8_detrended_bias_elev_band"] = out_eb
        out["d8_detrended_neighbor_err_7d"] = out_n7
        out["d8_detrended_neighbor_err_30d"] = out_n30
        return out

    # Hard belt-and-suspenders non-holdout, non-AWS donor pool filter
    d = donor_df.copy()
    d["station_id"] = d["station_id"].astype(str)
    if "split" in d.columns:
        d = d[d["split"].astype(str) != "holdout_test"]
    d = d[~d["station_id"].isin(HOLDOUT_9_IDS)]
    wmo5 = d["station_id"].str.extract(r"(\d{5})")[0]
    d = d[~wmo5.isin(HOLDOUT_9_WMOS)]
    d = d[~d["station_id"].str.startswith("RES_")]
    d = d[d["forecast_value"].notna() & d["observation_value"].notna()].copy().reset_index(drop=True)

    if d.empty:
        out["d8_detrended_avail_time_utc"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        out["d8_detrended_elev_band_id"] = t_band
        out["d8_detrended_bias_elev_band"] = out_eb
        out["d8_detrended_neighbor_err_7d"] = out_n7
        out["d8_detrended_neighbor_err_30d"] = out_n30
        return out

    # Compute exact detrended donor error & causal visibility timestamp (ns)
    d_elev = pd.to_numeric(d["elevation"], errors="coerce").astype("float64")
    if "d6_dem_30m_elevation_m" in d.columns:
        d_elev = d_elev.fillna(
            pd.to_numeric(d["d6_dem_30m_elevation_m"], errors="coerce").astype("float64")
        )
    d_melev = pd.to_numeric(d["model_grid_elevation_m"], errors="coerce").astype("float64")
    d_dz = np.clip(d_melev.to_numpy() - d_elev.to_numpy(), -DZ_CLIP_M, DZ_CLIP_M)
    d_fc = pd.to_numeric(d["forecast_value"], errors="coerce").to_numpy(dtype=np.float64)
    d_obs = pd.to_numeric(d["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
    d["_err_det"] = (d_fc + FIXED_LAPSE_GAMMA * d_dz) - d_obs
    d["_elev"] = d_elev.to_numpy(dtype=np.float64)
    d = d[np.isfinite(d["_err_det"])].copy().reset_index(drop=True)

    d["model_name"] = d["model_name"].astype(str)
    d["forecast_lead_hours"] = pd.to_numeric(d["forecast_lead_hours"]).astype("int16")
    d_valid_ns = to_utc_ns(d["forecast_valid_time"]).astype("int64").to_numpy()
    obs_lag_ns = int(round(obs_lag_hours * 3600.0 * 1e9))
    obs_avail_ns = d_valid_ns + obs_lag_ns
    if "actual_available_time" in d.columns:
        fc_av = to_utc_ns(d["actual_available_time"]).astype("int64").to_numpy()
        fc_avail_ns = np.where(fc_av != inat, fc_av, d_valid_ns)
    else:
        fc_avail_ns = d_valid_ns
    d["_valid_ns"] = d_valid_ns
    d["_vis_ns"] = np.maximum(np.maximum(d_valid_ns, obs_avail_ns), fc_avail_ns)

    # Static station metadata tables for Haversine neighbor matrix & elevation bands
    t_meta = (
        target_df[["station_id", "latitude", "longitude"]]
        .assign(station_id=lambda x: x["station_id"].astype(str))
        .drop_duplicates(subset=["station_id"], keep="first")
        .set_index("station_id")
    )
    d_meta = (
        d[["station_id", "latitude", "longitude", "_elev"]]
        .drop_duplicates(subset=["station_id"], keep="first")
        .set_index("station_id")
    )
    t_sids = sorted(t_meta.index.tolist())
    d_sids = sorted(d_meta.index.tolist())
    t_sid_to_idx = {s: i for i, s in enumerate(t_sids)}
    d_sid_to_idx = {s: i for i, s in enumerate(d_sids)}

    d_band_by_sid = np.digitize(
        d_meta.loc[d_sids, "_elev"].to_numpy(dtype=np.float64),
        [2500.0, 3500.0, 4500.0],
        right=False,
    ).astype(np.int8)

    dist_td = haversine_matrix_km(
        t_meta.loc[t_sids, "latitude"].to_numpy(dtype=np.float64),
        t_meta.loc[t_sids, "longitude"].to_numpy(dtype=np.float64),
        d_meta.loc[d_sids, "latitude"].to_numpy(dtype=np.float64),
        d_meta.loc[d_sids, "longitude"].to_numpy(dtype=np.float64),
    )
    # Exclude self-match if a target station ever appeared in donors (cannot happen for RES_*, defensive guard)
    for ti, tsid in enumerate(t_sids):
        di = d_sid_to_idx.get(tsid)
        if di is not None:
            dist_td[ti, di] = np.inf
    order_td = np.argsort(dist_td, axis=1, kind="mergesort")
    w_td = 1.0 / np.maximum(1.0, dist_td)
    w_td = np.where(np.isfinite(dist_td), w_td, 0.0)
    n_donors = len(d_sids)

    d["_d_idx"] = d["station_id"].map(d_sid_to_idx).to_numpy(dtype=np.int32)
    d["_d_band"] = d_band_by_sid[d["_d_idx"].to_numpy()]

    t_init_ns_all = out["forecast_init_time"].astype("int64").to_numpy()
    t_sidx_all = out["station_id"].map(t_sid_to_idx).to_numpy(dtype=np.int32)

    w7_ns = int(pd.Timedelta(days=7).as_unit("ns").value)
    w30_ns = int(pd.Timedelta(days=30).as_unit("ns").value)

    donor_groups = {
        key: grp.sort_values("_valid_ns", kind="mergesort")
        for key, grp in d.groupby(["model_name", "forecast_lead_hours"], sort=False)
    }

    for (mdl, lead), t_idx in out.groupby(["model_name", "forecast_lead_hours"], sort=False).indices.items():
        dg = donor_groups.get((mdl, lead))
        if dg is None or dg.empty:
            continue

        dv = dg["_valid_ns"].to_numpy(dtype=np.int64)
        dvis = dg["_vis_ns"].to_numpy(dtype=np.int64)
        derr = dg["_err_det"].to_numpy(dtype=np.float64)
        ddidx = dg["_d_idx"].to_numpy(dtype=np.int32)
        dband = dg["_d_band"].to_numpy(dtype=np.int8)

        # Group target rows in this (model, lead) by unique init timestamp
        sub_inits = t_init_ns_all[t_idx]
        uniq_inits, inv = np.unique(sub_inits, return_inverse=True)
        inv_order = np.argsort(inv, kind="mergesort")
        inv_sorted = inv[inv_order]
        starts = np.searchsorted(inv_sorted, np.arange(len(uniq_inits)), side="left")
        ends = np.searchsorted(inv_sorted, np.arange(len(uniq_inits)), side="right")

        lo30_arr = np.searchsorted(dv, uniq_inits - w30_ns, side="right")
        hi_arr = np.searchsorted(dv, uniq_inits, side="right")

        for ui, t0_ns in enumerate(uniq_inits):
            l30 = int(lo30_arr[ui])
            h = int(hi_arr[ui])
            if h <= l30:
                continue

            # Filter strictly causal visible rows inside (t0 - 30d, t0]
            vis_slice = dvis[l30:h]
            ok30 = vis_slice <= t0_ns
            if not np.any(ok30):
                continue

            v30 = dv[l30:h][ok30]
            vis30 = vis_slice[ok30]
            err30 = derr[l30:h][ok30]
            didx30 = ddidx[l30:h][ok30]
            band30 = dband[l30:h][ok30]

            # 30d elevation band unweighted means (requiring cnt >= elev_band_min_samples)
            b_cnt = np.bincount(band30, minlength=4)
            b_sum = np.bincount(band30, weights=err30, minlength=4)
            b_mean = np.where(b_cnt >= elev_band_min_samples, b_sum / np.maximum(1, b_cnt), np.nan)
            b_max_vis = np.full(4, inat, dtype=np.int64)
            for b_id in range(4):
                if b_cnt[b_id] >= elev_band_min_samples:
                    b_max_vis[b_id] = int(vis30[band30 == b_id].max())

            # 30d per-donor means & max vis
            d30_cnt = np.bincount(didx30, minlength=n_donors)
            d30_sum = np.bincount(didx30, weights=err30, minlength=n_donors)
            d30_act = d30_cnt > 0
            d30_mean = np.where(d30_act, d30_sum / np.maximum(1, d30_cnt), np.nan)
            d30_vis = np.full(n_donors, inat, dtype=np.int64)
            np.maximum.at(d30_vis, didx30, vis30)

            # 7d subset within 30d causal slice
            ok7 = v30 > (t0_ns - w7_ns)
            if np.any(ok7):
                didx7 = didx30[ok7]
                err7 = err30[ok7]
                vis7 = vis30[ok7]
                d7_cnt = np.bincount(didx7, minlength=n_donors)
                d7_sum = np.bincount(didx7, weights=err7, minlength=n_donors)
                d7_act = d7_cnt > 0
                d7_mean = np.where(d7_act, d7_sum / np.maximum(1, d7_cnt), np.nan)
                d7_vis = np.full(n_donors, inat, dtype=np.int64)
                np.maximum.at(d7_vis, didx7, vis7)
            else:
                d7_act = np.zeros(n_donors, dtype=bool)
                d7_mean = np.full(n_donors, np.nan, dtype=np.float64)
                d7_vis = np.full(n_donors, inat, dtype=np.int64)

            row_slice = t_idx[inv_order[starts[ui] : ends[ui]]]
            for r_global in row_slice:
                ti = int(t_sidx_all[r_global])
                tb = int(t_band[r_global])
                av_max = inat

                if np.isfinite(b_mean[tb]):
                    out_eb[r_global] = np.float32(b_mean[tb])
                    if b_max_vis[tb] > av_max:
                        av_max = int(b_max_vis[tb])

                ord_d = order_td[ti]
                # K nearest active donors for 30d
                act30_ord = ord_d[d30_act[ord_d]]
                if len(act30_ord) > 0:
                    top30 = act30_ord[:k_neighbors]
                    wt30 = w_td[ti, top30]
                    wsum30 = wt30.sum()
                    if wsum30 > 0.0:
                        out_n30[r_global] = np.float32(np.dot(wt30, d30_mean[top30]) / wsum30)
                        vmax30 = int(d30_vis[top30].max())
                        if vmax30 > av_max:
                            av_max = vmax30

                # K nearest active donors for 7d
                if np.any(d7_act):
                    act7_ord = ord_d[d7_act[ord_d]]
                    if len(act7_ord) > 0:
                        top7 = act7_ord[:k_neighbors]
                        wt7 = w_td[ti, top7]
                        wsum7 = wt7.sum()
                        if wsum7 > 0.0:
                            out_n7[r_global] = np.float32(np.dot(wt7, d7_mean[top7]) / wsum7)
                            vmax7 = int(d7_vis[top7].max())
                            if vmax7 > av_max:
                                av_max = vmax7

                out_av_ns[r_global] = av_max

    av_ser = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    ok_av = out_av_ns != inat
    if np.any(ok_av):
        av_ser.iloc[np.flatnonzero(ok_av)] = pd.to_datetime(
            out_av_ns[ok_av], unit="ns", utc=True
        ).as_unit("ns")
    out["d8_detrended_avail_time_utc"] = av_ser
    out["d8_detrended_elev_band_id"] = t_band
    out["d8_detrended_bias_elev_band"] = out_eb
    out["d8_detrended_neighbor_err_7d"] = out_n7
    out["d8_detrended_neighbor_err_30d"] = out_n30
    verify_single_avail_column(
        out,
        "d8_detrended_avail_time_utc",
        pd.Timedelta(hours=OP_STRICT_TOLERANCES_HOURS["d8_detrended_avail_time_utc"]),
    )
    return out


# ---------------------------------------------------------------------------
# End-to-End Research AWS Long & Wide Parity Loaders
# ---------------------------------------------------------------------------
def load_research_aws_long(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    init_cycles: Sequence[int] | None = None,
    leads: Sequence[int] | None = None,
    enrich_d5: bool = True,
    enrich_d5_optional_sparse: bool = False,
    enrich_d7_gfs_circ: bool = True,
    enrich_d7_igra: bool = True,
    enrich_d7_ifs: bool = False,
    enrich_d8_detrended: bool = True,
    keep_avail_timestamps: bool = False,
) -> pd.DataFrame:
    """Load 30-station Research AWS pairs with D6 geometry parity and causal on-the-fly enrichment."""
    root = Path(data_root)
    v11 = root / "D4_D8_v1.1"
    pairs_path = v11 / "D4_research_aws_pairs/research_aws_forecast_pairs_v1.1.parquet"
    stn_path = v11 / "D4_research_aws_pairs/research_aws_stations_v1.1.csv"

    filters: list[tuple[str, str, Any]] = []
    if init_cycles is not None:
        filters.append(("init_cycle_utc", "in", [int(c) for c in init_cycles]))
    if leads is not None:
        filters.append(("forecast_lead_hours", "in", [int(h) for h in leads]))

    df = pq.read_table(pairs_path, filters=filters if filters else None).to_pandas()
    if df.empty:
        return df

    # Direct schema parity transformations
    drop_present = [c for c in _AWS_DROP_EXTRAS if c in df.columns]
    if drop_present:
        df = df.drop(columns=drop_present)
    if "model_grid_offset_km" in df.columns:
        df = df.rename(columns={"model_grid_offset_km": "d6_grid_offset_km"})
        df["d6_grid_offset_km"] = pd.to_numeric(df["d6_grid_offset_km"], errors="coerce").astype("float32")

    df["operational_tier"] = OPERATIONAL_STRICT
    df["station_id"] = df["station_id"].astype(str)

    # Merge 44/44 static D6 microclimate cols + region/core flags from research_aws_stations_v1.1.csv
    stns = pd.read_csv(stn_path)
    stns["station_id"] = stns["station_id"].astype(str)
    stn_keep = ["station_id", "region", "is_tp_core", *D6_STATIC_44_COLS]
    stns_sub = stns[stn_keep].drop_duplicates(subset=["station_id"], keep="first").copy()
    stns_sub["region"] = stns_sub["region"].fillna("").astype(str)
    stns_sub["is_tp_core"] = stns_sub["is_tp_core"].fillna(True).astype(bool)
    stns_sub["is_holdout_9"] = False
    stns_sub["is_tibet"] = stns_sub["region"].str.startswith("西藏")

    df = df.merge(stns_sub, on="station_id", how="left")
    df["is_research_aws"] = True
    # Tag split unambiguously as 'research_aws' (never confused with operational train!)
    df["split"] = "research_aws"

    # Enforce identical operational provenance, UTC ns, and elevation/sign contracts
    df = enforce_operational_invariants(df, allow_research_aws=True)

    res_ids = sorted(df["station_id"].unique().tolist())
    st_init_keys = df[["station_id", "forecast_init_time"]].drop_duplicates().reset_index(drop=True)

    # Causal D5 enrichment (filtered strictly to RES_* stations via PyArrow predicate pushdown)
    if enrich_d5:
        d5_dir = root / "D5_卫星遥感与地表状态"
        ims_df = pq.read_table(
            d5_dir / "snow/d5_snow_ims_operational.parquet",
            columns=[
                "station_id",
                "earliest_avail_time_utc",
                "operational_tier",
                "ims_snow_binary",
                "snow_cover_frac",
                "snow_duration_days",
                "snow_days_30d",
                "snow_change_rate",
                "snow_change_rate_3d",
                "snow_change_rate_7d",
                "snowmelt_state",
            ],
            filters=[("station_id", "in", res_ids)],
        ).to_pandas()
        snow_modis_df = pq.read_table(
            v11 / "D5_modis_uniform/d5_snow_modis_v1.1.parquet",
            columns=[
                "station_id",
                "earliest_avail_time_utc",
                "operational_tier",
                "sampling_regime",
                "snow_cover_frac",
                "surface_albedo",
            ],
            filters=[("station_id", "in", res_ids)],
        ).to_pandas()
        lst_modis_df = pq.read_table(
            v11 / "D5_modis_uniform/d5_lst_modis_v1.1.parquet",
            columns=[
                "station_id",
                "earliest_avail_time_utc",
                "operational_tier",
                "sampling_regime",
                "lst_day_c",
                "lst_night_c",
                "lst_thermal_anomaly_c",
            ],
            filters=[("station_id", "in", res_ids)],
        ).to_pandas()

        veg_df = None
        him_df = None
        if enrich_d5_optional_sparse:
            veg_df = pq.read_table(
                d5_dir / "soil/d5_vegetation_modis_operational.parquet",
                columns=["station_id", "earliest_avail_time_utc", "operational_tier", "ndvi", "evi"],
                filters=[("station_id", "in", res_ids)],
            ).to_pandas()
            him_df = pq.read_table(
                d5_dir / "cloud_radiation/d5_cloud_himawari_operational.parquet",
                columns=[
                    "station_id",
                    "earliest_avail_time_utc",
                    "operational_tier",
                    "total_cloud_cover_pct",
                    "cloud_top_temp_c",
                ],
                filters=[("station_id", "in", res_ids)],
            ).to_pandas()

        d5_j = enrich_aws_d5_from_frames(
            st_init_keys,
            ims_df=ims_df,
            snow_modis_df=snow_modis_df,
            lst_modis_df=lst_modis_df,
            veg_df=veg_df,
            himawari_df=him_df,
        )
        df = df.merge(d5_j, on=["station_id", "forecast_init_time"], how="left")

    # Causal D7 enrichment (GFS aligned + 19 operational circulation + 49 non-holdout IGRA + optional IFS)
    if enrich_d7_gfs_circ or enrich_d7_igra or enrich_d7_ifs:
        d7_dir = root / "D7_高空气象与环流"
        gfs_df = None
        circ_df = None
        igra_df = None
        station_coords_df = None
        ifs_df = None

        if enrich_d7_gfs_circ:
            gfs_df = pq.read_table(
                v11 / "D7_gfs_aligned/d7_pressure_levels_derived_gfs_v1.1.parquet",
                columns=[
                    "station_id",
                    "source",
                    "earliest_avail_time_utc",
                    "operational_tier",
                    "surface_pressure_hpa",
                    "pblh_m",
                    "n2_stability_s2",
                    "inv_strength_c",
                    "lapse_rate_c_km",
                    "ivt_mag",
                    "thermal_adv_k_day",
                ],
                filters=[("station_id", "in", res_ids)],
            ).to_pandas()
            circ_df = pq.read_table(
                v11 / "D7_gfs_aligned/circulation_indices_v1.1.parquet",
                columns=["index_name", "value", "earliest_avail_time_utc", "operational_tier"],
            ).to_pandas()

        if enrich_d7_ifs:
            ifs_df = pq.read_table(
                d7_dir / "pressure_levels/d7_pressure_levels_derived_summary.parquet",
                columns=[
                    "station_id",
                    "source",
                    "earliest_avail_time_utc",
                    "operational_tier",
                    "surface_pressure_hpa",
                    "n2_stability_s2",
                    "inv_strength_c",
                    "lapse_rate_c_km",
                    "ivt_mag",
                    "thermal_adv_k_day",
                ],
                filters=[("station_id", "in", res_ids)],
            ).to_pandas()

        if enrich_d7_igra:
            min_t = df["forecast_init_time"].min() - pd.Timedelta(days=3)
            max_t = df["forecast_init_time"].max() + pd.Timedelta(days=1)
            igra_raw = pq.read_table(
                d7_dir / "radiosonde/igra_radiosonde_profiles.parquet",
                columns=[
                    "station_id",
                    "time_utc",
                    "earliest_avail_time_utc",
                    "operational_tier",
                    "level_hpa",
                    "is_above_ground",
                    "t_c",
                    "gh_m",
                    "rh_pct",
                    "is_holdout_9",
                ],
            ).to_pandas()
            igra_t = to_utc_ns(igra_raw["time_utc"])
            igra_df = igra_raw[(igra_t >= min_t) & (igra_t <= max_t)].copy()

            ms_coords = pd.read_csv(
                root / "D4_地面观测与历史业务预报/station_metadata/master_stations.csv",
                usecols=["station_id", "latitude", "longitude"],
            )
            aws_coords = stns[["station_id", "latitude", "longitude"]].copy()
            station_coords_df = pd.concat([ms_coords, aws_coords], ignore_index=True).drop_duplicates(
                subset=["station_id"], keep="first"
            )

        d7_j = enrich_aws_d7_from_frames(
            st_init_keys,
            gfs_df=gfs_df,
            circ_df=circ_df,
            igra_df=igra_df,
            station_coords_df=station_coords_df,
            ifs_df=ifs_df,
        )
        df = df.merge(d7_j, on=["station_id", "forecast_init_time"], how="left")

    # Causal non-holdout D8 elevation-detrended spatial residuals (142 non-holdout operational donors ONLY)
    if enrich_d8_detrended:
        aws_models = sorted(df["model_name"].unique().tolist())
        aws_leads = sorted(int(h) for h in df["forecast_lead_hours"].unique().tolist())
        max_valid = df["forecast_valid_time"].max() + pd.Timedelta(days=1)
        donor_cols = [
            "station_id",
            "model_name",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "actual_available_time",
            "split",
            "latitude",
            "longitude",
            "elevation",
            "d6_dem_30m_elevation_m",
            "model_grid_elevation_m",
            "forecast_value",
            "observation_value",
        ]
        donor_df = pq.read_table(
            v11 / "Integrated_Dataset/operational_strict_dataset_v1.1.parquet",
            columns=donor_cols,
            filters=[
                ("model_name", "in", aws_models),
                ("forecast_lead_hours", "in", aws_leads),
                ("split", "!=", "holdout_test"),
                ("forecast_valid_time", "<=", max_valid),
            ],
        ).to_pandas()
        d8_det_j = compute_detrended_spatial_for_targets(df, donor_df)
        df = df.merge(
            d8_det_j,
            on=["station_id", "model_name", "forecast_init_time", "forecast_lead_hours"],
            how="left",
        )

    # Final hard causality audit on ALL present *_avail_time_utc columns
    verify_all_avail_columns(df, OP_STRICT_TOLERANCES_HOURS)

    if not keep_avail_timestamps:
        drop_av = [c for c in OP_STRICT_TOLERANCES_HOURS if c in df.columns]
        if drop_av:
            df = df.drop(columns=drop_av)

    return df


def load_research_aws_wide(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    init_cycles: Sequence[int] | None = GATE1_INIT_CYCLES,
    leads: Sequence[int] | None = GATE1_LEADS,
    enrich_d5: bool = True,
    enrich_d5_optional_sparse: bool = False,
    enrich_d7_gfs_circ: bool = True,
    enrich_d7_igra: bool = True,
    enrich_d7_ifs: bool = False,
    enrich_d8_detrended: bool = True,
    keep_avail_timestamps: bool = False,
) -> pd.DataFrame:
    """Load 30-station Research AWS pairs, causally enrich, and pivot to exact wide slot schema."""
    df_long = load_research_aws_long(
        data_root,
        init_cycles=init_cycles,
        leads=leads,
        enrich_d5=enrich_d5,
        enrich_d5_optional_sparse=enrich_d5_optional_sparse,
        enrich_d7_gfs_circ=enrich_d7_gfs_circ,
        enrich_d7_igra=enrich_d7_igra,
        enrich_d7_ifs=enrich_d7_ifs,
        enrich_d8_detrended=enrich_d8_detrended,
        keep_avail_timestamps=keep_avail_timestamps,
    )
    return _pivot_long_to_wide(
        df_long,
        include_d8_detrended=enrich_d8_detrended,
        include_tp06_d8_legacy=False,
        keep_avail_timestamps=keep_avail_timestamps,
    )
