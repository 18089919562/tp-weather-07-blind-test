"""Clean, RAM-safe, strictly read-only data loaders for TP-0.8 T2m (Gate-1, Extended 12-168h, 6/18h, AWS).

Reads ONLY immutable parquets/CSVs from `D4_D8_v1.1` and `D4_地面观测与历史业务预报/processed/`
(NEVER writes outside `/home/antigravity/tp_weather_08/t2m/`, NEVER reads ERA5 or research_candidate).
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp08_t2m.constants import (
    APPENDIX_618_LEADS,
    APPENDIX_618_VALID_HOURS,
    BLOCK1_AUX_COLS,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    D4_CLASS1_OP_PATH,
    D5_FEATURE_COLS,
    D6_STATIC_44_COLS,
    D7_CIRC_19_COLS,
    D7_GFS_FEATURE_COLS,
    D7_IGRA_FEATURE_COLS,
    D8_DETRENDED_DYNAMIC_3,
    D8_MULTIMODEL_SPREAD_5,
    D8_OWN_HISTORY_21,
    D8_RAW_SPATIAL_3,
    DEFAULT_DATA_ROOT,
    EXT_INIT_CYCLES,
    EXT_LEADS,
    FORBIDDEN_NON_OP_REGEX,
    GATE1_INIT_CYCLES,
    GATE1_LEADS,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    MASTER_STATIONS_CSV_PATH,
    MODEL_IDX,
    MODEL_NAME_TO_SHORT,
    OP_AVAIL_TIME_14,
    OPERATIONAL_STRICT_V11_PATH,
    RESEARCH_AWS_30_IDS,
    TEST_VALID_MIN_UTC,
    TIBET_14_IDS,
    TIBET_WINTER_4_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
    TRAIN_VALID_MAX_UTC,
    WINTER_2526_END_UTC,
    WINTER_2526_START_UTC,
)
from tp08_t2m.runtime import DEFAULT_MAX_THREADS, enforce_pure_cpu, to_utc_ns

SLOT_KEY: list[str] = ["station_id", "forecast_init_time", "forecast_lead_hours"]
PRIMARY_KEY: list[str] = ["station_id", "model_name", "forecast_init_time", "forecast_lead_hours"]

_MODEL_NAME_TO_IDX: dict[str, int] = {
    name: MODEL_IDX[short] for name, short in MODEL_NAME_TO_SHORT.items()
}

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
        *D8_DETRENDED_DYNAMIC_3,
        "d8_avail_time_utc",
        "d8_detrended_avail_time_utc",
        *D8_MULTIMODEL_SPREAD_5,
    }
)


def _prior_weighted_composite(
    val_mat: np.ndarray,
    fc_avail_mat: np.ndarray,
    prior_weights: np.ndarray,
) -> np.ndarray:
    valid = fc_avail_mat & np.isfinite(val_mat)
    w = np.where(valid, prior_weights[None, :], 0.0)
    w_sum = w.sum(axis=1)
    has = w_sum > 0.0
    num = np.where(valid, val_mat * prior_weights[None, :], 0.0).sum(axis=1)
    out = np.full(val_mat.shape[0], np.nan, dtype=np.float32)
    out[has] = (num[has] / w_sum[has]).astype(np.float32)
    return out


def _fast_multimodel_spread(
    fc_matrix: np.ndarray,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
) -> dict[str, np.ndarray]:
    arr = np.asarray(fc_matrix, dtype=np.float64)
    n_rows = arr.shape[0]
    fin = np.isfinite(arr)
    n_models = fin.sum(axis=1).astype(np.int16)

    spread_std = np.full(n_rows, np.nan, dtype=np.float32)
    spread_iqr = np.full(n_rows, np.nan, dtype=np.float32)
    ge2 = n_models >= 2
    if np.any(ge2):
        fin_sub = fin[ge2]
        sub = np.where(fin_sub, arr[ge2], np.nan)
        c = n_models[ge2].astype(np.int64)
        s0 = np.where(fin_sub, sub, 0.0)
        mean = s0.sum(axis=1) / c
        diff = np.where(fin_sub, sub - mean[:, None], 0.0)
        spread_std[ge2] = np.sqrt(np.maximum(0.0, (diff * diff).sum(axis=1) / c)).astype(np.float32)

        srt = np.sort(sub, axis=1)
        rows = np.arange(len(c))
        p25 = 0.25 * (c - 1)
        lo25, hi25 = np.floor(p25).astype(np.int64), np.ceil(p25).astype(np.int64)
        q25 = srt[rows, lo25] + (p25 - lo25) * (srt[rows, hi25] - srt[rows, lo25])
        p75 = 0.75 * (c - 1)
        lo75, hi75 = np.floor(p75).astype(np.int64), np.ceil(p75).astype(np.int64)
        q75 = srt[rows, lo75] + (p75 - lo75) * (srt[rows, hi75] - srt[rows, lo75])
        spread_iqr[ge2] = (q75 - q25).astype(np.float32)

    idx_map = {code: i for i, code in enumerate(model_order)}
    return {
        "n_models_avail": n_models,
        "d8_n_models_avail": n_models,
        "d8_model_spread_std": spread_std,
        "d8_model_spread_iqr": spread_iqr,
        "d8_model_diff_ifs_gfs": (arr[:, idx_map["IFS"]] - arr[:, idx_map["GFS"]]).astype(np.float32),
        "d8_model_diff_ifs_aifs": (arr[:, idx_map["IFS"]] - arr[:, idx_map["AIFS"]]).astype(np.float32),
    }


def _load_master_station_flags(master_csv: Path = MASTER_STATIONS_CSV_PATH) -> pd.DataFrame:
    ms = pd.read_csv(master_csv, usecols=["station_id", "is_tp_core", "is_holdout_9", "region"])
    ms["station_id"] = ms["station_id"].astype(str)
    ms["is_tp_core"] = ms["is_tp_core"].fillna(False).astype(bool)
    ms["is_holdout_9"] = ms["is_holdout_9"].fillna(False).astype(bool)
    ms["region"] = ms["region"].fillna("").astype(str)
    ms["is_tibet"] = ms["region"].str.startswith("西藏")
    return ms.drop_duplicates(subset=["station_id"], keep="first")


def fast_pivot_long_to_wide(
    df_long: pd.DataFrame,
    *,
    include_d8_detrended: bool = True,
) -> pd.DataFrame:
    """Vectorized NumPy scatter pivot preserving 100% of unique slots & exact TP-0.7 parity."""
    if df_long.empty:
        return pd.DataFrame(columns=SLOT_KEY)

    stn_arr = df_long["station_id"].astype(str)
    mname_arr = df_long["model_name"].astype(str)
    init_ns = to_utc_ns(df_long["forecast_init_time"])
    valid_ns = to_utc_ns(df_long["forecast_valid_time"])
    lead_i16 = pd.to_numeric(df_long["forecast_lead_hours"]).astype("int16")

    unknown = sorted(set(mname_arr.unique()) - set(_MODEL_NAME_TO_IDX.keys()))
    if unknown:
        raise ValueError(f"Unmapped model_name values: {unknown}")
    model_idx = mname_arr.map(_MODEL_NAME_TO_IDX).to_numpy(dtype=np.int16)

    avail_set = set(OP_AVAIL_TIME_14)
    spine_cols = [
        c for c in df_long.columns if c not in SLOT_KEY and c not in _MODEL_VARYING_COLS and c not in avail_set
    ]

    key_df = pd.DataFrame(
        {
            "station_id": stn_arr.to_numpy(),
            "forecast_init_time": init_ns.to_numpy(),
            "forecast_lead_hours": lead_i16.to_numpy(),
        },
        index=df_long.index,
    )
    first_pos = np.flatnonzero(~key_df.duplicated(subset=SLOT_KEY, keep="first").to_numpy(dtype=bool))
    wide = df_long.iloc[first_pos][SLOT_KEY + spine_cols].copy()
    wide["station_id"] = stn_arr.iloc[first_pos].to_numpy()
    wide["forecast_init_time"] = init_ns.iloc[first_pos].to_numpy()
    wide["forecast_valid_time"] = valid_ns.iloc[first_pos].to_numpy()
    wide["forecast_lead_hours"] = lead_i16.iloc[first_pos].to_numpy()
    wide = wide.sort_values(
        ["station_id", "forecast_valid_time", "forecast_lead_hours", "forecast_init_time"],
        kind="mergesort",
    ).reset_index(drop=True)
    n_slots = len(wide)

    wide_mi = pd.MultiIndex.from_arrays(
        [
            wide["station_id"].to_numpy(),
            wide["forecast_init_time"].astype("int64").to_numpy(),
            wide["forecast_lead_hours"].to_numpy(dtype=np.int16),
        ]
    )
    long_mi = pd.MultiIndex.from_arrays(
        [stn_arr.to_numpy(), init_ns.astype("int64").to_numpy(), lead_i16.to_numpy(dtype=np.int16)]
    )
    slot_idx = wide_mi.get_indexer(long_mi)
    if np.any(slot_idx < 0):
        raise RuntimeError(f"Slot indexer failed on {int(np.sum(slot_idx < 0))} rows")

    n_models = len(TP06_MODEL_ORDER)
    pair_codes = slot_idx.astype(np.int64) * n_models + model_idx.astype(np.int64)
    if len(np.unique(pair_codes)) != len(pair_codes):
        raise ValueError("Duplicate (slot, model) rows detected")
    del pair_codes, wide_mi, long_mi, key_df

    gfs_mask = (mname_arr == "noaa_gfs").to_numpy(dtype=bool)
    gfs_slots = slot_idx[gfs_mask]
    extra_cols: dict[str, np.ndarray] = {}
    for c in BLOCK1_AUX_COLS:
        arr_out = np.full(n_slots, np.nan, dtype=np.float64)
        if c in df_long.columns and np.any(gfs_mask):
            vals = pd.to_numeric(df_long[c], errors="coerce").to_numpy(dtype=np.float64)
            arr_out[gfs_slots] = vals[gfs_mask]
        extra_cols[c] = arr_out

    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    fc_mat = np.full((n_slots, n_models), np.nan, dtype=np.float64)
    fc_mat[slot_idx, model_idx] = pd.to_numeric(df_long["forecast_value"], errors="coerce").to_numpy(dtype=np.float64)
    fc_avail = np.isfinite(fc_mat)

    dz_mat = np.full((n_slots, n_models), np.nan, dtype=np.float32)
    dz_mat[slot_idx, model_idx] = pd.to_numeric(df_long["dz_model_m"], errors="coerce").to_numpy(dtype=np.float32)

    for j, code in enumerate(TP06_MODEL_ORDER):
        extra_cols[f"fc_{code}"] = fc_mat[:, j]
    for j, code in enumerate(TP06_MODEL_ORDER):
        extra_cols[f"dz_{code}"] = dz_mat[:, j]
    extra_cols["mean_dz_wmean"] = _prior_weighted_composite(dz_mat.astype(np.float64), fc_avail, prior_w)

    def _scatter_comp(src_col: str) -> None:
        if src_col not in df_long.columns:
            return
        mat = np.full((n_slots, n_models), np.nan, dtype=np.float32)
        mat[slot_idx, model_idx] = pd.to_numeric(df_long[src_col], errors="coerce").to_numpy(dtype=np.float32)
        extra_cols[src_col] = _prior_weighted_composite(mat.astype(np.float64), fc_avail, prior_w)

    _scatter_comp("d6_grid_offset_km")
    _scatter_comp("d6_dem30_minus_model_elev_m")
    if include_d8_detrended:
        for sc in D8_DETRENDED_DYNAMIC_3:
            _scatter_comp(sc)

    extra_cols.update(_fast_multimodel_spread(fc_mat))
    wide = pd.concat([wide, pd.DataFrame(extra_cols, index=wide.index)], axis=1)
    wide["forecast_init_time"] = to_utc_ns(wide["forecast_init_time"])
    wide["forecast_valid_time"] = to_utc_ns(wide["forecast_valid_time"])
    return wide


def load_operational_wide(
    *,
    init_cycles: Sequence[int] = GATE1_INIT_CYCLES,
    leads: Sequence[int] = GATE1_LEADS,
    splits: Sequence[str] | None = None,
    include_d6: bool = True,
    include_d8_detrended: bool = True,
    include_d7_gfs: bool = True,
    include_d5_snow_lst: bool = True,
    include_d7_circ_igra: bool = False,
    pq_path: Path = OPERATIONAL_STRICT_V11_PATH,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> pd.DataFrame:
    """Load `operational_strict_dataset_v1.1.parquet` into wide slot schema with strict operational invariants."""
    enforce_pure_cpu(max_threads=max_threads)
    if not pq_path.is_file():
        raise FileNotFoundError(f"Missing operational strict v1.1 parquet: {pq_path}")

    req_cols: list[str] = [
        "station_id",
        "model_name",
        "forecast_init_time",
        "forecast_valid_time",
        "forecast_lead_hours",
        "init_cycle_utc",
        "latitude",
        "longitude",
        "elevation",
        "model_grid_elevation_m",
        "forecast_value",
        "observation_value",
        "source",
        "provenance_class",
        "elevation_adjusted",
        "target_group_id",
        "split",
        "operational_tier",
        *BLOCK1_AUX_COLS,
        "d6_dem_30m_elevation_m",
        "d6_grid_offset_km",
    ]
    if include_d6:
        req_cols.extend(D6_STATIC_44_COLS)
    if include_d8_detrended:
        req_cols.extend(["d8_detrended_elev_band_id", *D8_DETRENDED_DYNAMIC_3])
    if include_d7_gfs:
        req_cols.extend(D7_GFS_FEATURE_COLS)
    if include_d7_circ_igra:
        req_cols.extend(D7_CIRC_19_COLS)
        req_cols.extend(D7_IGRA_FEATURE_COLS)
    if include_d5_snow_lst:
        # Exclude d5_lst_night_minus_t2m_c (banned on cold start / 100% NaN on holdout)
        req_cols.extend([c for c in D5_FEATURE_COLS if c != "d5_lst_night_minus_t2m_c"])

    schema_names = set(pq.ParquetFile(pq_path).schema_arrow.names)
    proj = [c for c in dict.fromkeys(req_cols) if c in schema_names]

    parts: list[pd.DataFrame] = []
    for cyc in [int(c) for c in init_cycles]:
        filters: list[tuple[str, str, Any]] = [
            ("init_cycle_utc", "==", cyc),
            ("forecast_lead_hours", "in", [int(h) for h in leads]),
        ]
        if splits is not None:
            filters.append(("split", "in", [str(s) for s in splits]))
        df = pq.read_table(pq_path, columns=proj, filters=filters).to_pandas()
        if df.empty:
            continue

        # Enforce Class-1 operational_strict invariants
        if any(v != "operational_strict" for v in df["operational_tier"].dropna().astype(str).unique()):
            raise ValueError("Non-operational tier detected")
        if bool((pd.to_numeric(df["provenance_class"], errors="coerce") != 1).any()):
            raise ValueError("Non-Class-1 provenance detected")
        if bool(df["elevation_adjusted"].fillna(False).astype(bool).any()):
            raise ValueError("elevation_adjusted=True detected")
        for vc in ("source", "model_name"):
            bad = [v for v in df[vc].dropna().astype(str).unique() if FORBIDDEN_NON_OP_REGEX.search(v)]
            if bad:
                raise ValueError(f"Forbidden {vc}: {bad}")
        if any(str(s).startswith("RES_") for s in df["station_id"].unique()):
            raise ValueError("RES_* station found in operational loader")

        df["forecast_init_time"] = to_utc_ns(df["forecast_init_time"])
        df["forecast_valid_time"] = to_utc_ns(df["forecast_valid_time"])
        df["forecast_lead_hours"] = pd.to_numeric(df["forecast_lead_hours"]).astype("int16")
        df["init_cycle_utc"] = pd.to_numeric(df["init_cycle_utc"]).astype("int8")

        elev_raw = pd.to_numeric(df["elevation"], errors="coerce").astype("float64")
        dem30 = pd.to_numeric(df["d6_dem_30m_elevation_m"], errors="coerce").astype("float64")
        station_elev = elev_raw.fillna(dem30)
        if bool(station_elev.isna().any()):
            raise ValueError("station_elev_m still has NaNs after DEM30 coalesce")
        df["station_elev_m"] = station_elev
        me = pd.to_numeric(df["model_grid_elevation_m"], errors="coerce").astype("float64")
        df["dz_model_m"] = (me - station_elev).astype("float32")
        df["d6_dem30_minus_model_elev_m"] = (dem30 - me).astype("float32")

        parts.append(fast_pivot_long_to_wide(df, include_d8_detrended=include_d8_detrended))
        del df
        gc.collect()

    if not parts:
        return pd.DataFrame(columns=SLOT_KEY)

    wide = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    del parts
    gc.collect()

    ms = _load_master_station_flags()
    wide = wide.merge(ms, on="station_id", how="left")
    wide["is_tp_core"] = wide["is_tp_core"].fillna(False).astype(bool)
    wide["is_holdout_9"] = wide["is_holdout_9"].fillna(False).astype(bool)
    wide["is_tibet"] = wide["is_tibet"].fillna(False).astype(bool)
    wide["is_research_aws"] = False

    wide = wide.sort_values(
        ["station_id", "forecast_valid_time", "forecast_lead_hours", "forecast_init_time"],
        kind="mergesort",
    ).reset_index(drop=True)
    return wide


def extract_static_d6_lookup(
    pq_path: Path = OPERATIONAL_STRICT_V11_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream `op_strict_v1.1` row groups to extract static station D6 & per-(station,model) grid offset."""
    pf = pq.ParquetFile(pq_path)
    stn_cols = ["station_id", "d8_detrended_elev_band_id", *D6_STATIC_44_COLS]
    pair_cols = ["station_id", "model_name", "d6_grid_offset_km"]
    read_cols = list(dict.fromkeys([*stn_cols, *pair_cols]))
    stn_chunks, pair_chunks, seen = [], [], set()
    for rg in range(pf.num_row_groups):
        chunk = pf.read_row_group(rg, columns=read_cols).to_pandas()
        chunk["station_id"] = chunk["station_id"].astype(str)
        chunk["model_name"] = chunk["model_name"].astype(str)
        new_stns = set(chunk["station_id"].unique()) - seen
        if new_stns:
            stn_chunks.append(
                chunk.loc[chunk["station_id"].isin(new_stns), stn_cols].drop_duplicates("station_id", keep="first")
            )
            seen.update(new_stns)
        pair_chunks.append(chunk[pair_cols].drop_duplicates(["station_id", "model_name"], keep="first"))
    station_static = (
        pd.concat(stn_chunks, ignore_index=True)
        .drop_duplicates("station_id", keep="first")
        .sort_values("station_id", kind="mergesort")
        .reset_index(drop=True)
    )
    pair_offset = (
        pd.concat(pair_chunks, ignore_index=True)
        .drop_duplicates(["station_id", "model_name"], keep="first")
        .sort_values(["station_id", "model_name"], kind="mergesort")
        .reset_index(drop=True)
    )
    return station_static, pair_offset


def load_appendix_6_18h_wide(
    *,
    include_all_inits_for_ewma: bool = True,
    splits: Sequence[str] | None = None,
    pq_path: Path = D4_CLASS1_OP_PATH,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> pd.DataFrame:
    """Load `06Z/18Z` (`valid_hour ∈ {6, 18}`) Class-1 panel from `d4_class1_op` with static D6 join."""
    enforce_pure_cpu(max_threads=max_threads)
    station_static, pair_offset = extract_static_d6_lookup()
    ms_flags = _load_master_station_flags()

    read_cols = [
        "station_id",
        "model_name",
        "forecast_init_time",
        "forecast_valid_time",
        "forecast_lead_hours",
        "init_cycle_utc",
        "latitude",
        "longitude",
        "elevation",
        "model_grid_elevation_m",
        "forecast_value",
        "observation_value",
        "source",
        "provenance_class",
        "elevation_adjusted",
        "target_group_id",
        "split",
        *BLOCK1_AUX_COLS,
    ]
    min_valid_ts = pd.Timestamp("2022-01-01T00:00:00Z")
    pf = pq.ParquetFile(pq_path)
    chunks = []
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=read_cols).to_pandas()
        sp_s = df["split"].astype(str)
        m = sp_s != "purge"
        if splits is not None:
            m &= sp_s.isin([str(s) for s in splits])
        if not bool(m.any()):
            continue
        df = df.loc[m].copy()
        df["forecast_valid_time"] = to_utc_ns(df["forecast_valid_time"])
        m_v = (df["forecast_valid_time"] >= min_valid_ts) & df["forecast_valid_time"].dt.hour.isin(
            APPENDIX_618_VALID_HOURS
        )
        if not include_all_inits_for_ewma:
            m_v &= (
                pd.to_numeric(df["init_cycle_utc"], errors="coerce").isin(EXT_INIT_CYCLES)
                & pd.to_numeric(df["forecast_lead_hours"], errors="coerce").isin(APPENDIX_618_LEADS)
            )
        if bool(m_v.any()):
            chunks.append(df.loc[m_v].copy())

    if not chunks:
        return pd.DataFrame(columns=SLOT_KEY)
    df_all = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    df_all["station_id"] = df_all["station_id"].astype(str)
    df_all["model_name"] = df_all["model_name"].astype(str)
    df_all["split"] = df_all["split"].astype(str)
    df_all["forecast_init_time"] = to_utc_ns(df_all["forecast_init_time"])
    df_all["forecast_valid_time"] = to_utc_ns(df_all["forecast_valid_time"])
    df_all["forecast_lead_hours"] = pd.to_numeric(df_all["forecast_lead_hours"]).astype("int16")
    df_all["init_cycle_utc"] = pd.to_numeric(df_all["init_cycle_utc"]).astype("int8")

    df_all = df_all.merge(station_static, on="station_id", how="left")
    df_all = df_all.merge(pair_offset, on=["station_id", "model_name"], how="left")
    df_all = df_all.merge(ms_flags, on="station_id", how="left")
    df_all["is_tp_core"] = df_all["is_tp_core"].fillna(False).astype(bool)
    df_all["is_holdout_9"] = df_all["is_holdout_9"].fillna(False).astype(bool)
    df_all["is_tibet"] = df_all["is_tibet"].fillna(False).astype(bool)
    df_all["is_research_aws"] = False

    elev_raw = pd.to_numeric(df_all["elevation"], errors="coerce").astype("float64")
    dem30 = pd.to_numeric(df_all["d6_dem_30m_elevation_m"], errors="coerce").astype("float64")
    station_elev = elev_raw.fillna(dem30)
    df_all["station_elev_m"] = station_elev
    me = pd.to_numeric(df_all["model_grid_elevation_m"], errors="coerce").astype("float64")
    df_all["dz_model_m"] = (me - station_elev).astype("float32")
    df_all["d6_dem30_minus_model_elev_m"] = (dem30 - me).astype("float32")

    parts = []
    for cyc in sorted(int(c) for c in df_all["init_cycle_utc"].unique()):
        sub_c = df_all.loc[df_all["init_cycle_utc"] == cyc]
        if not sub_c.empty:
            parts.append(fast_pivot_long_to_wide(sub_c, include_d8_detrended=False))
    del df_all
    gc.collect()

    wide = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    for c in D8_DETRENDED_DYNAMIC_3:
        wide[c] = np.float32(np.nan)
    wide = wide.sort_values(
        ["station_id", "forecast_valid_time", "forecast_lead_hours", "forecast_init_time"],
        kind="mergesort",
    ).reset_index(drop=True)
    return wide


def operational_cohort_masks(
    df: pd.DataFrame,
    *,
    panel_scope: str = "gate1",
    min_models: int = 3,
) -> dict[str, np.ndarray]:
    """Build exact boolean cohort masks for `gate1`, `main_12_168h`, or `appendix_6_18h`."""
    stns = df["station_id"].astype(str)
    wmo5 = stns.str.extract(r"(\d{5})")[0]
    splits = df["split"].astype(str).to_numpy()
    valid_ts = to_utc_ns(df["forecast_valid_time"])
    vh = valid_ts.dt.hour.to_numpy(dtype=np.int16)
    init_c = pd.to_numeric(df["init_cycle_utc"], errors="coerce").to_numpy(dtype=np.int16)
    leads = pd.to_numeric(df["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.int16)
    n_mod = pd.to_numeric(df["n_models_avail"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    obs_ok = np.isfinite(pd.to_numeric(df["observation_value"], errors="coerce").to_numpy(dtype=np.float64))

    if panel_scope == "gate1":
        scope = (init_c == 0) & np.isin(leads, GATE1_LEADS) & (vh == 0)
    elif panel_scope == "main_12_168h":
        scope = np.isin(init_c, EXT_INIT_CYCLES) & np.isin(leads, EXT_LEADS) & np.isin(vh, (0, 12))
    elif panel_scope == "appendix_6_18h":
        scope = (
            np.isin(init_c, EXT_INIT_CYCLES)
            & np.isin(leads, APPENDIX_618_LEADS)
            & np.isin(vh, APPENDIX_618_VALID_HOURS)
        )
    else:
        raise ValueError(f"Unknown panel_scope={panel_scope!r}")

    elig = scope & (n_mod >= int(min_models)) & obs_ok
    is_holdout = stns.isin(HOLDOUT_9_IDS).to_numpy(dtype=bool) | wmo5.isin(HOLDOUT_9_WMOS).to_numpy(dtype=bool)
    is_aws = stns.isin(RESEARCH_AWS_30_IDS).to_numpy(dtype=bool) | stns.str.startswith("RES_").to_numpy(dtype=bool)
    is_core53 = stns.isin(CORE_53_IDS).to_numpy(dtype=bool)
    is_core27 = stns.isin(CORE_27_YR_IDS).to_numpy(dtype=bool)
    is_core26 = stns.isin(CORE_26_SHORT_IDS).to_numpy(dtype=bool)
    is_tibet4 = stns.isin(TIBET_WINTER_4_IDS).to_numpy(dtype=bool)
    is_tibet14 = stns.isin(TIBET_14_IDS).to_numpy(dtype=bool)

    in_djf = valid_ts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
    in_win2526 = (
        (valid_ts >= pd.Timestamp(WINTER_2526_START_UTC)) & (valid_ts <= pd.Timestamp(WINTER_2526_END_UTC))
    ).to_numpy(dtype=bool)

    train_end_excl = pd.Timestamp("2024-06-28T00:00:00Z")
    val_valid_min = pd.Timestamp("2024-07-15T00:00:00Z")
    val_valid_max = pd.Timestamp("2025-06-30T00:00:00Z")
    test_init_min = pd.Timestamp("2025-07-12T00:00:00Z")
    test_valid_min = pd.Timestamp("2025-07-15T00:00:00Z")
    init_ts = to_utc_ns(df["forecast_init_time"])

    train_fit = elig & (splits == "train") & (valid_ts < train_end_excl).to_numpy(dtype=bool) & (~is_holdout) & (~is_aws)
    train_all_ge1 = scope & obs_ok & (splits == "train") & (valid_ts < train_end_excl).to_numpy(dtype=bool) & (~is_holdout) & (~is_aws)
    val_all = (
        elig
        & (splits == "val")
        & (valid_ts >= val_valid_min).to_numpy(dtype=bool)
        & (valid_ts <= val_valid_max).to_numpy(dtype=bool)
        & (~is_holdout)
        & (~is_aws)
    )
    val_core = val_all & is_core53
    val_core_27yr = val_core & is_core27
    val_core_27yr_djf = val_core_27yr & in_djf
    has_aifs = np.isfinite(pd.to_numeric(df["fc_AIFS"], errors="coerce").to_numpy(dtype=np.float64)) if "fc_AIFS" in df.columns else np.zeros(len(df), dtype=bool)
    has_ifs = np.isfinite(pd.to_numeric(df["fc_IFS"], errors="coerce").to_numpy(dtype=np.float64)) if "fc_IFS" in df.columns else np.zeros(len(df), dtype=bool)
    has_gfs = np.isfinite(pd.to_numeric(df["fc_GFS"], errors="coerce").to_numpy(dtype=np.float64)) if "fc_GFS" in df.columns else np.zeros(len(df), dtype=bool)
    big3 = has_aifs & has_ifs & has_gfs

    test_all = (
        elig
        & (splits == "test")
        & (init_ts >= test_init_min).to_numpy(dtype=bool)
        & (valid_ts >= test_valid_min).to_numpy(dtype=bool)
        & (~is_holdout)
        & (~is_aws)
    )
    test_core = test_all & is_core53
    test_core_27yr = test_core & is_core27
    test_core_26short = test_core & is_core26
    winter_core = test_core_27yr & in_win2526
    winter_tibet_4 = winter_core & is_tibet4

    holdout_core = (
        elig
        & (splits == "holdout_test")
        & is_holdout
        & (init_ts >= test_init_min).to_numpy(dtype=bool)
        & (valid_ts >= test_valid_min).to_numpy(dtype=bool)
    )
    winter_holdout = holdout_core & in_win2526

    return {
        "scope": scope,
        "big3": big3,
        "train_fit": train_fit,
        "train_all_ge1": train_all_ge1,
        "val_all": val_all,
        "val_core": val_core,
        "val_core_27yr": val_core_27yr,
        "val_core_27yr_djf": val_core_27yr_djf,
        "val_core_27yr_big3": val_core_27yr & big3,
        "test_all": test_all,
        "test_core": test_core,
        "test_core_27yr": test_core_27yr,
        "test_core_26short": test_core_26short,
        "winter_core": winter_core,
        "winter_tibet_4": winter_tibet_4,
        "holdout_core": holdout_core,
        "winter_holdout": winter_holdout,
        "is_tibet14": is_tibet14,
        "in_djf": in_djf,
    }
