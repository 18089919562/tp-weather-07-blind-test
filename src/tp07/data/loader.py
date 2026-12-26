"""Zero-copy D4_D8_v1.1 operational data loader, elevation/sign lock, and wide-slot pivot.

Reads ONLY `operational_strict_dataset_v1.1.parquet` (never `research_candidate_dataset_v1.1.parquet`
or any ERA5 / Class-2 file), enforces `station_elev_m = COALESCE(elevation, d6_dem_30m_elevation_m)`,
canonical `dz_model_m = model_grid_elevation_m - station_elev_m`, consistent
`d6_dem30_minus_model_elev_m = d6_dem_30m_elevation_m - model_grid_elevation_m`, anchors Block 1
surface aux (`fc_rh_pct`, `fc_cloud_pct`, `fc_wind_ms`) strictly on `noaa_gfs` rows via LEFT JOIN
(preserving all 371 non-GFS multi-cycle slots), and shares `_pivot_long_to_wide()` and
`compute_multimodel_spread()` with `tp07.data.research_aws`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp07.common.constants import (
    BLOCK1_AUX_COLS,
    D6_STATIC_44_COLS,
    D8_DETRENDED_4,
    D8_MULTIMODEL_SPREAD_5,
    D8_OWN_HISTORY_21,
    D8_RAW_SPATIAL_3,
    DEFAULT_DATA_ROOT,
    FORBIDDEN_NON_OP_REGEX,
    GATE1_INIT_CYCLES,
    GATE1_LEADS,
    MODEL_NAME_TO_SHORT,
    OP_AVAIL_TIME_14,
    OP_CIRC_INDEX_MAP,
    OPERATIONAL_STRICT,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp07.common.runtime import to_utc_ns

SLOT_KEY: list[str] = ["station_id", "forecast_init_time", "forecast_lead_hours"]
PRIMARY_KEY: list[str] = ["station_id", "model_name", "forecast_init_time", "forecast_lead_hours"]

CORE_SPINE_COLS: tuple[str, ...] = (
    "station_id",
    "model_name",
    "model_version",
    "forecast_init_time",
    "forecast_valid_time",
    "forecast_valid_bjt",
    "forecast_lead_hours",
    "init_cycle_utc",
    "actual_available_time",
    "availability_tier",
    "latitude",
    "longitude",
    "elevation",
    "model_grid_elevation_m",
    "forecast_value",
    "observation_value",
    "source",
    "quality_flag",
    "provenance_class",
    "elevation_adjusted",
    "target_group_id",
    "split",
    "fc_rh_pct",
    "fc_cloud_pct",
    "fc_wind_ms",
    "operational_tier",
    "dz_model_m",
)

D5_FEATURE_COLS: tuple[str, ...] = (
    "d5_ims_snow_binary",
    "d5_ims_snow_cover_frac_5km",
    "d5_ims_snow_duration_days",
    "d5_ims_snow_days_30d",
    "d5_ims_snow_change_rate_1d",
    "d5_ims_snow_change_rate_3d",
    "d5_ims_snow_change_rate_7d",
    "d5_ims_snowmelt_state",
    "d5_ims_freshness_w",
    "d5_mod10_snow_cover_frac",
    "d5_mod10_freshness_w",
    "d5_modis_surface_albedo",
    "d5_modis_albedo_freshness_w",
    "d5_lst_day_c",
    "d5_lst_day_freshness_w",
    "d5_lst_night_c",
    "d5_lst_thermal_anomaly_c",
    "d5_lst_night_minus_t2m_c",
    "d5_lst_night_freshness_w",
    "d5_modis_ndvi",
    "d5_modis_evi",
    "d5_modis_veg_freshness_w",
    "d5_himawari_cloud_pct",
    "d5_himawari_ctt_c",
    "d5_himawari_freshness_w",
)

D5_AVAIL_COLS: tuple[str, ...] = (
    "d5_ims_avail_time_utc",
    "d5_mod10_avail_time_utc",
    "d5_modis_albedo_avail_time_utc",
    "d5_lst_day_avail_time_utc",
    "d5_lst_night_avail_time_utc",
    "d5_lst_avail_time_utc",
    "d5_modis_veg_avail_time_utc",
    "d5_himawari_avail_time_utc",
)

D7_GFS_FEATURE_COLS: tuple[str, ...] = (
    "d7_gfs_surface_pressure_hpa",
    "d7_gfs_pblh_m",
    "d7_gfs_n2_stability_s2",
    "d7_gfs_inv_strength_c",
    "d7_gfs_lapse_rate_c_km",
    "d7_gfs_ivt_mag",
    "d7_gfs_thermal_adv_k_day",
    "d7_gfs_freshness_w",
)

D7_IFS_FEATURE_COLS: tuple[str, ...] = (
    "d7_ifs_surface_pressure_hpa",
    "d7_ifs_n2_stability_s2",
    "d7_ifs_inv_strength_c",
    "d7_ifs_lapse_rate_c_km",
    "d7_ifs_ivt_mag",
    "d7_ifs_thermal_adv_k_day",
    "d7_ifs_freshness_w",
)

D7_IGRA_FEATURE_COLS: tuple[str, ...] = (
    "d7_igra_dist_km",
    "d7_igra_freshness_w",
    "d7_igra_t500_c",
    "d7_igra_t300_c",
    "d7_igra_rh500_pct",
    "d7_igra_lapse_500_300_c_km",
    "d7_igra_low_inv_c",
)

D7_CIRC_19_COLS: tuple[str, ...] = tuple(OP_CIRC_INDEX_MAP.values())

D7_FEATURE_COLS: tuple[str, ...] = (
    *D7_GFS_FEATURE_COLS,
    *D7_IFS_FEATURE_COLS,
    *D7_IGRA_FEATURE_COLS,
    *D7_CIRC_19_COLS,
)

D7_AVAIL_COLS: tuple[str, ...] = (
    "d7_gfs_avail_time_utc",
    "d7_ifs_avail_time_utc",
    "d7_igra_avail_time_utc",
    "d7_circ_avail_time_utc",
)

D6_PER_MODEL_COLS: tuple[str, ...] = ("d6_grid_offset_km", "d6_dem30_minus_model_elev_m")

# Model-varying columns excluded from slot spine and pivoted per model instead
_MODEL_VARYING_COLS: frozenset[str] = frozenset(
    {
        "model_name",
        "model_version",
        "actual_available_time",
        "availability_tier",
        "source",
        "quality_flag",
        "forecast_value",
        "model_grid_elevation_m",
        "dz_model_m",
        "d6_grid_offset_km",
        "d6_dem30_minus_model_elev_m",
        *BLOCK1_AUX_COLS,
        *D8_OWN_HISTORY_21,
        *D8_RAW_SPATIAL_3,
        "d8_detrended_bias_elev_band",
        "d8_detrended_neighbor_err_7d",
        "d8_detrended_neighbor_err_30d",
        "d8_avail_time_utc",
        "d8_detrended_avail_time_utc",
        *D8_MULTIMODEL_SPREAD_5,
    }
)


def compute_multimodel_spread(
    fc_matrix: np.ndarray,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
) -> dict[str, np.ndarray]:
    """Compute exact multi-model spread & pairwise diffs shared by operational & research_aws.

    Matches stored `d8_model_spread_*` in `operational_strict_dataset_v1.1.parquet`:
      - `n_models_avail` = count of finite models per slot (`int16`)
      - `d8_model_spread_std` = population std (`ddof=0`), `NaN` when `n_models_avail < 2`
      - `d8_model_spread_iqr` = `Q75 - Q25` (`nanpercentile`), `NaN` when `n_models_avail < 2`
      - `d8_model_diff_ifs_gfs` = `fc_IFS - fc_GFS`
      - `d8_model_diff_ifs_aifs` = `fc_IFS - fc_AIFS`
    """
    arr = np.asarray(fc_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(model_order):
        raise ValueError(f"Expected (N, {len(model_order)}) matrix, got {arr.shape}")

    n_rows = arr.shape[0]
    fin = np.isfinite(arr)
    n_models = fin.sum(axis=1).astype(np.int16)

    spread_std = np.full(n_rows, np.nan, dtype=np.float32)
    spread_iqr = np.full(n_rows, np.nan, dtype=np.float32)
    ge2 = n_models >= 2
    if np.any(ge2):
        sub = arr[ge2]
        spread_std[ge2] = np.nanstd(sub, axis=1, ddof=0).astype(np.float32)
        q75, q25 = np.nanpercentile(sub, [75.0, 25.0], axis=1)
        spread_iqr[ge2] = (q75 - q25).astype(np.float32)

    idx_map = {code: i for i, code in enumerate(model_order)}
    diff_ifs_gfs = (arr[:, idx_map["IFS"]] - arr[:, idx_map["GFS"]]).astype(np.float32)
    diff_ifs_aifs = (arr[:, idx_map["IFS"]] - arr[:, idx_map["AIFS"]]).astype(np.float32)

    return {
        "n_models_avail": n_models,
        "d8_n_models_avail": n_models,
        "d8_model_spread_std": spread_std,
        "d8_model_spread_iqr": spread_iqr,
        "d8_model_diff_ifs_gfs": diff_ifs_gfs,
        "d8_model_diff_ifs_aifs": diff_ifs_aifs,
    }


def _prior_weighted_composite(
    val_mat: np.ndarray,
    fc_avail_mat: np.ndarray,
    prior_weights: np.ndarray,
) -> np.ndarray:
    """Compute prior-weighted mean across models that have both finite forecast and finite feature."""
    valid = fc_avail_mat & np.isfinite(val_mat)
    w = np.where(valid, prior_weights[None, :], 0.0)
    w_sum = w.sum(axis=1)
    has = w_sum > 0.0
    num = np.where(valid, val_mat * prior_weights[None, :], 0.0).sum(axis=1)
    out = np.full(val_mat.shape[0], np.nan, dtype=np.float32)
    out[has] = (num[has] / w_sum[has]).astype(np.float32)
    return out


def enforce_operational_invariants(
    df: pd.DataFrame,
    *,
    allow_research_aws: bool = False,
) -> pd.DataFrame:
    """Enforce operational_strict provenance, zero non-op contamination, UTC ns, and elevation lock."""
    out = df.copy()

    if "operational_tier" in out.columns:
        bad_tier = out["operational_tier"].astype(str) != OPERATIONAL_STRICT
        if bool(bad_tier.any()):
            bad_vals = out.loc[bad_tier, "operational_tier"].unique().tolist()
            raise ValueError(f"Non-operational tier detected: {bad_vals}")

    if "provenance_class" in out.columns:
        bad_prov = pd.to_numeric(out["provenance_class"], errors="coerce") != 1
        if bool(bad_prov.any()):
            bad_vals = out.loc[bad_prov, "provenance_class"].unique().tolist()
            raise ValueError(f"Non-Class-1 provenance_class detected: {bad_vals}")

    if "elevation_adjusted" in out.columns:
        bad_adj = out["elevation_adjusted"].fillna(False).astype(bool)
        if bool(bad_adj.any()):
            raise ValueError(f"Found {int(bad_adj.sum())} elevation_adjusted=True rows!")

    bad_cols = [c for c in out.columns if FORBIDDEN_NON_OP_REGEX.search(str(c))]
    if bad_cols:
        raise ValueError(f"Forbidden non-operational columns detected: {bad_cols}")

    for vcol in ("source", "model_name"):
        if vcol in out.columns:
            uniq = out[vcol].dropna().astype(str).unique().tolist()
            bad_vals = [v for v in uniq if FORBIDDEN_NON_OP_REGEX.search(v)]
            if bad_vals:
                raise ValueError(f"Forbidden non-operational {vcol} values detected: {bad_vals}")

    if not allow_research_aws and "station_id" in out.columns:
        res_mask = out["station_id"].astype(str).str.startswith("RES_")
        if bool(res_mask.any()):
            raise ValueError(
                f"Research AWS stations found in operational loader ({int(res_mask.sum())} rows)"
            )

    # Normalize string keys and all UTC timestamps to nanosecond precision
    for scol in ("station_id", "model_name", "split"):
        if scol in out.columns:
            out[scol] = out[scol].astype(str)

    ts_cols = [
        c
        for c in ("forecast_init_time", "forecast_valid_time", "actual_available_time", *OP_AVAIL_TIME_14)
        if c in out.columns
    ]
    for tc in ts_cols:
        out[tc] = to_utc_ns(out[tc])

    if "forecast_lead_hours" in out.columns:
        out["forecast_lead_hours"] = pd.to_numeric(out["forecast_lead_hours"]).astype("int16")
    if "init_cycle_utc" in out.columns:
        out["init_cycle_utc"] = pd.to_numeric(out["init_cycle_utc"]).astype("int8")

    if all(k in out.columns for k in PRIMARY_KEY):
        n_dup = int(out.duplicated(subset=PRIMARY_KEY).sum())
        if n_dup > 0:
            raise ValueError(f"Primary key {PRIMARY_KEY} has {n_dup} duplicate rows!")

    # Canonical elevation & sign lock:
    #   station_elev_m = COALESCE(elevation, d6_dem_30m_elevation_m)
    #   dz_model_m = model_grid_elevation_m - station_elev_m
    #   d6_dem30_minus_model_elev_m = d6_dem_30m_elevation_m - model_grid_elevation_m
    elev_raw = pd.to_numeric(out["elevation"], errors="coerce").astype("float64")
    if "d6_dem_30m_elevation_m" in out.columns:
        dem30 = pd.to_numeric(out["d6_dem_30m_elevation_m"], errors="coerce").astype("float64")
        station_elev = elev_raw.fillna(dem30)
    else:
        dem30 = None
        station_elev = elev_raw

    if bool(station_elev.isna().any()):
        n_nan = int(station_elev.isna().sum())
        raise ValueError(f"station_elev_m still has {n_nan} NaNs after DEM30 coalesce!")
    out["station_elev_m"] = station_elev.astype("float64")

    model_elev = pd.to_numeric(out["model_grid_elevation_m"], errors="coerce").astype("float64")
    out["dz_model_m"] = (model_elev - station_elev).astype("float32")
    if dem30 is not None:
        out["d6_dem30_minus_model_elev_m"] = (dem30 - model_elev).astype("float32")

    return out


def _select_operational_columns(
    available_cols: Sequence[str],
    *,
    include_d5: bool,
    include_d7: bool,
    include_d6: bool,
    include_d8_detrended: bool,
    include_tp06_d8_legacy: bool,
    keep_avail_timestamps: bool,
) -> list[str]:
    """Build exact zero-copy PyArrow projection column list respecting feature governance."""
    avail = set(available_cols)
    cols: list[str] = list(CORE_SPINE_COLS)
    # Always include d6_dem_30m_elevation_m for COALESCE elevation lock even if include_d6=False
    if "d6_dem_30m_elevation_m" in avail:
        cols.append("d6_dem_30m_elevation_m")
    if include_d6:
        cols.extend(D6_STATIC_44_COLS)
        cols.extend(D6_PER_MODEL_COLS)
    else:
        for c in D6_PER_MODEL_COLS:
            if c in avail:
                cols.append(c)
    if include_d5:
        cols.extend(D5_FEATURE_COLS)
        if keep_avail_timestamps:
            cols.extend(D5_AVAIL_COLS)
    if include_d7:
        cols.extend(D7_FEATURE_COLS)
        if keep_avail_timestamps:
            cols.extend(D7_AVAIL_COLS)
    if include_d8_detrended:
        cols.extend(D8_DETRENDED_4)
        if keep_avail_timestamps:
            cols.append("d8_detrended_avail_time_utc")
    if include_tp06_d8_legacy:
        cols.extend(["d8_err_30d", "d8_mae_30d"])
        if keep_avail_timestamps:
            cols.append("d8_avail_time_utc")

    # Never read the 3 globally forbidden raw spatial D8 columns
    forbidden_raw = set(D8_RAW_SPATIAL_3)
    seen: set[str] = set()
    ordered: list[str] = []
    for c in cols:
        if c in avail and c not in seen and c not in forbidden_raw:
            seen.add(c)
            ordered.append(c)
    return ordered


def _load_master_station_flags(data_root: Path) -> pd.DataFrame:
    """Load canonical station flags (`is_tp_core`, `is_holdout_9`, `region`) from master_stations.csv."""
    ms_path = Path(data_root) / "D4_地面观测与历史业务预报/station_metadata/master_stations.csv"
    ms = pd.read_csv(
        ms_path,
        usecols=["station_id", "is_tp_core", "is_holdout_9", "region"],
    )
    ms["station_id"] = ms["station_id"].astype(str)
    ms["is_tp_core"] = ms["is_tp_core"].fillna(False).astype(bool)
    ms["is_holdout_9"] = ms["is_holdout_9"].fillna(False).astype(bool)
    ms["region"] = ms["region"].fillna("").astype(str)
    ms["is_tibet"] = ms["region"].str.startswith("西藏")
    return ms.drop_duplicates(subset=["station_id"], keep="first")


def load_operational_long(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    init_cycles: Sequence[int] | None = None,
    leads: Sequence[int] | None = None,
    splits: Sequence[str] | None = None,
    include_d5: bool = True,
    include_d7: bool = True,
    include_d6: bool = True,
    include_d8_detrended: bool = True,
    include_tp06_d8_legacy: bool = False,
    keep_avail_timestamps: bool = False,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Zero-copy read of `operational_strict_dataset_v1.1.parquet` with canonical elevation/sign lock."""
    root = Path(data_root)
    pq_path = root / "D4_D8_v1.1/Integrated_Dataset/operational_strict_dataset_v1.1.parquet"
    if not pq_path.is_file():
        raise FileNotFoundError(f"Missing operational strict v1.1 parquet: {pq_path}")

    schema_names = pq.ParquetFile(pq_path).schema_arrow.names
    if columns is not None:
        # Ensure mandatory invariant columns are always loaded
        req = {
            "station_id",
            "model_name",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "elevation",
            "d6_dem_30m_elevation_m",
            "model_grid_elevation_m",
            "operational_tier",
            "provenance_class",
            "elevation_adjusted",
            "source",
        }
        proj = [c for c in dict.fromkeys([*columns, *req]) if c in schema_names]
    else:
        proj = _select_operational_columns(
            schema_names,
            include_d5=include_d5,
            include_d7=include_d7,
            include_d6=include_d6,
            include_d8_detrended=include_d8_detrended,
            include_tp06_d8_legacy=include_tp06_d8_legacy,
            keep_avail_timestamps=keep_avail_timestamps,
        )

    filters: list[tuple[str, str, Any]] = []
    if init_cycles is not None:
        filters.append(("init_cycle_utc", "in", [int(c) for c in init_cycles]))
    if leads is not None:
        filters.append(("forecast_lead_hours", "in", [int(h) for h in leads]))
    if splits is not None:
        filters.append(("split", "in", [str(s) for s in splits]))

    table = pq.read_table(pq_path, columns=proj, filters=filters if filters else None)
    df = table.to_pandas()
    df = enforce_operational_invariants(df, allow_research_aws=False)

    ms = _load_master_station_flags(root)
    df = df.merge(ms, on="station_id", how="left")
    if bool(df["is_tp_core"].isna().any()):
        n_miss = int(df["is_tp_core"].isna().sum())
        raise ValueError(f"{n_miss} rows failed to join master_stations.csv!")
    df["is_tp_core"] = df["is_tp_core"].astype(bool)
    df["is_holdout_9"] = df["is_holdout_9"].astype(bool)
    df["is_tibet"] = df["is_tibet"].astype(bool)
    df["is_research_aws"] = False
    return df


def _pivot_long_to_wide(
    df_long: pd.DataFrame,
    *,
    include_d8_detrended: bool = True,
    include_tp06_d8_legacy: bool = False,
    keep_avail_timestamps: bool = False,
) -> pd.DataFrame:
    """Shared long-to-wide slot pivot used identically by `loader.py` and `research_aws.py`.

    Preserves 100% of unique `(station_id, forecast_init_time, forecast_lead_hours)` slots
    (including non-GFS multi-cycle slots), anchors Block 1 surface aux strictly on `noaa_gfs`
    rows via LEFT JOIN, pivots all 15 canonical models in fixed `TP06_MODEL_ORDER`, and computes
    prior-weighted active-model composites plus exact `compute_multimodel_spread()` columns.
    """
    if df_long.empty:
        return pd.DataFrame(columns=SLOT_KEY)

    df = df_long.copy()
    df["station_id"] = df["station_id"].astype(str)
    df["model_name"] = df["model_name"].astype(str)
    df["forecast_init_time"] = to_utc_ns(df["forecast_init_time"])
    df["forecast_valid_time"] = to_utc_ns(df["forecast_valid_time"])
    df["forecast_lead_hours"] = pd.to_numeric(df["forecast_lead_hours"]).astype("int16")

    unknown_models = sorted(set(df["model_name"].unique()) - set(MODEL_NAME_TO_SHORT.keys()))
    if unknown_models:
        raise ValueError(f"Unmapped model_name values in long table: {unknown_models}")

    # 1. Build unique slot spine (NEVER filter to noaa_gfs first!)
    avail_set = set(OP_AVAIL_TIME_14)
    spine_cols: list[str] = []
    for c in df.columns:
        if c in SLOT_KEY:
            continue
        if c in _MODEL_VARYING_COLS:
            continue
        if (c in avail_set) and (not keep_avail_timestamps):
            continue
        spine_cols.append(c)

    wide = df.drop_duplicates(subset=SLOT_KEY, keep="first")[SLOT_KEY + spine_cols].copy()
    wide = wide.sort_values(
        ["station_id", "forecast_valid_time", "forecast_lead_hours", "forecast_init_time"],
        kind="mergesort",
    ).reset_index(drop=True)
    wide_idx = pd.MultiIndex.from_frame(wide[SLOT_KEY])

    # 2. Anchor Block 1 aux (`fc_rh_pct`, `fc_cloud_pct`, `fc_wind_ms`) strictly on `noaa_gfs`
    present_aux = [c for c in BLOCK1_AUX_COLS if c in df.columns]
    if present_aux:
        gfs_aux = (
            df.loc[df["model_name"] == "noaa_gfs", SLOT_KEY + present_aux]
            .drop_duplicates(subset=SLOT_KEY, keep="first")
        )
        wide = wide.merge(gfs_aux, on=SLOT_KEY, how="left")
    else:
        for c in BLOCK1_AUX_COLS:
            wide[c] = np.nan

    # 3. Map models to canonical 15 short codes and pivot model-varying columns
    df["_short"] = df["model_name"].map(MODEL_NAME_TO_SHORT)
    model_order = list(TP06_MODEL_ORDER)
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)

    def _pivot_matrix(col: str, dtype: Any) -> np.ndarray:
        piv = df.pivot(index=SLOT_KEY, columns="_short", values=col)
        piv = piv.reindex(index=wide_idx, columns=model_order)
        return piv.to_numpy(dtype=dtype, copy=True)

    fc_mat = _pivot_matrix("forecast_value", np.float64)
    dz_mat = _pivot_matrix("dz_model_m", np.float32)
    me_mat = _pivot_matrix("model_grid_elevation_m", np.float32)

    fc_avail = np.isfinite(fc_mat)
    extra_cols: dict[str, np.ndarray] = {}

    for j, code in enumerate(model_order):
        extra_cols[f"fc_{code}"] = fc_mat[:, j]
    for j, code in enumerate(model_order):
        extra_cols[f"dz_{code}"] = dz_mat[:, j]
    for j, code in enumerate(model_order):
        extra_cols[f"model_elev_{code}"] = me_mat[:, j]

    extra_cols["mean_dz_wmean"] = _prior_weighted_composite(dz_mat.astype(np.float64), fc_avail, prior_w)

    if "d6_grid_offset_km" in df.columns:
        go_mat = _pivot_matrix("d6_grid_offset_km", np.float32)
        for j, code in enumerate(model_order):
            extra_cols[f"grid_offset_{code}"] = go_mat[:, j]
        extra_cols["d6_grid_offset_km"] = _prior_weighted_composite(
            go_mat.astype(np.float64), fc_avail, prior_w
        )

    if "d6_dem30_minus_model_elev_m" in df.columns:
        dm_mat = _pivot_matrix("d6_dem30_minus_model_elev_m", np.float32)
        for j, code in enumerate(model_order):
            extra_cols[f"dem30_minus_model_{code}"] = dm_mat[:, j]
        extra_cols["d6_dem30_minus_model_elev_m"] = _prior_weighted_composite(
            dm_mat.astype(np.float64), fc_avail, prior_w
        )

    if include_d8_detrended:
        for src_col, prefix in (
            ("d8_detrended_bias_elev_band", "d8_det_eb"),
            ("d8_detrended_neighbor_err_7d", "d8_det_n7"),
            ("d8_detrended_neighbor_err_30d", "d8_det_n30"),
        ):
            if src_col in df.columns:
                mat = _pivot_matrix(src_col, np.float32)
                for j, code in enumerate(model_order):
                    extra_cols[f"{prefix}_{code}"] = mat[:, j]
                extra_cols[src_col] = _prior_weighted_composite(
                    mat.astype(np.float64), fc_avail, prior_w
                )

    if include_tp06_d8_legacy:
        for src_col, prefix in (("d8_err_30d", "d8_err30"), ("d8_mae_30d", "d8_mae30")):
            if src_col in df.columns:
                mat = _pivot_matrix(src_col, np.float32)
                for j, code in enumerate(model_order):
                    extra_cols[f"{prefix}_{code}"] = mat[:, j]

    # Slot-wise max for model-varying D8 availability timestamps when auditing causality
    if keep_avail_timestamps:
        for av_c in ("d8_detrended_avail_time_utc", "d8_avail_time_utc"):
            if av_c in df.columns:
                av_max = (
                    df.groupby(SLOT_KEY, sort=False)[av_c]
                    .max()
                    .reindex(wide_idx)
                    .reset_index(drop=True)
                )
                extra_cols[av_c] = pd.Series(
                    to_utc_ns(av_max).to_numpy(copy=False),
                    index=wide.index,
                    dtype="datetime64[ns, UTC]",
                )

    spread = compute_multimodel_spread(fc_mat, model_order=model_order)
    extra_cols.update(spread)

    extra_df = pd.DataFrame(extra_cols, index=wide.index)
    wide = pd.concat([wide, extra_df], axis=1)
    return wide


def load_operational_wide(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    init_cycles: Sequence[int] | None = GATE1_INIT_CYCLES,
    leads: Sequence[int] | None = GATE1_LEADS,
    splits: Sequence[str] | None = None,
    include_d5: bool = True,
    include_d7: bool = True,
    include_d6: bool = True,
    include_d8_detrended: bool = True,
    include_tp06_d8_legacy: bool = False,
    keep_avail_timestamps: bool = False,
) -> pd.DataFrame:
    """Load `operational_strict_dataset_v1.1.parquet` and pivot to canonical wide slot schema.

    Defaults to Gate-1 (`00Z × {24, 48, 72}h` → `108,858` slots across `140` stations).
    For multi-cycle loads (`init_cycles=(0, 6, 12, 18)` or `None`), chunks by `init_cycle_utc`
    to bound peak RAM while preserving all `909,377` unique slots (including `371` non-GFS slots).
    """
    cycles = list(init_cycles) if init_cycles is not None else [0, 6, 12, 18]
    if len(cycles) > 1:
        parts: list[pd.DataFrame] = []
        for cyc in cycles:
            df_long = load_operational_long(
                data_root,
                init_cycles=(cyc,),
                leads=leads,
                splits=splits,
                include_d5=include_d5,
                include_d7=include_d7,
                include_d6=include_d6,
                include_d8_detrended=include_d8_detrended,
                include_tp06_d8_legacy=include_tp06_d8_legacy,
                keep_avail_timestamps=keep_avail_timestamps,
            )
            if not df_long.empty:
                parts.append(
                    _pivot_long_to_wide(
                        df_long,
                        include_d8_detrended=include_d8_detrended,
                        include_tp06_d8_legacy=include_tp06_d8_legacy,
                        keep_avail_timestamps=keep_avail_timestamps,
                    )
                )
        if not parts:
            return pd.DataFrame(columns=SLOT_KEY)
        wide = pd.concat(parts, ignore_index=True)
        wide = wide.sort_values(
            ["station_id", "forecast_valid_time", "forecast_lead_hours", "forecast_init_time"],
            kind="mergesort",
        ).reset_index(drop=True)
        return wide

    df_long = load_operational_long(
        data_root,
        init_cycles=cycles,
        leads=leads,
        splits=splits,
        include_d5=include_d5,
        include_d7=include_d7,
        include_d6=include_d6,
        include_d8_detrended=include_d8_detrended,
        include_tp06_d8_legacy=include_tp06_d8_legacy,
        keep_avail_timestamps=keep_avail_timestamps,
    )
    return _pivot_long_to_wide(
        df_long,
        include_d8_detrended=include_d8_detrended,
        include_tp06_d8_legacy=include_tp06_d8_legacy,
        keep_avail_timestamps=keep_avail_timestamps,
    )
