"""Memory-safe fast vectorized wide loaders and cohort masks for M2 Extended T2m (`00Z+12Z × 12..168h` & `6/18h`).

Design highlights:
- Vectorized integer-factorized NumPy scatter pivot (`fast_pivot_long_to_wide`) matching
  `tp07.data.loader._pivot_long_to_wide` bit-for-bit (`max_abs_diff == 0.0`) on all shared columns
  while dropping ~90 unused per-model duplicate columns to keep peak RAM well below `< 4.0 GiB`.
- Strictly normalizes every timestamp column via `to_utc_ns()` (curing pandas 3.1.2 `timestamp[us, tz=UTC]`
  vs `timestamp[ns, tz=UTC]` mismatch in `d4_class1_op`).
- `load_appendix_6_18h_wide` uses the full `ALL_618` (`valid_hour ∈ {6, 18}`, `init ∈ {0, 6, 12, 18}`)
  Class-1 pool for symmetric causal 21d EWMA history density, left-joins strictly static D6 + `d6_grid_offset_km`
  from `op_strict_v1.1`, leaves dynamic `d8_detrended_*` strictly `NaN` (zero leakage), and restricts
  evaluation cohort masks strictly to `init_cycle_utc ∈ {0, 12} & forecast_lead_hours ∈ {6, 18}`.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp07.common.constants import (
    BLOCK1_AUX_COLS,
    D6_STATIC_44_COLS,
    FORBIDDEN_NON_OP_REGEX,
    MODEL_NAME_TO_SHORT,
    OP_AVAIL_TIME_14,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp07.data.loader import (
    PRIMARY_KEY,
    SLOT_KEY,
    _MODEL_VARYING_COLS,
    _load_master_station_flags,
    _prior_weighted_composite,
    compute_multimodel_spread,
    load_operational_long,
)

from tp07_eval.common.config import (
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    DEFAULT_DATA_ROOT,
    DEFAULT_MAX_THREADS,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    RESEARCH_AWS_30_IDS,
    TEST_VALID_MIN_UTC,
    TIBET_WINTER_4_IDS,
    TRAIN_VALID_MAX_UTC,
    WINTER_2526_END_UTC,
    WINTER_2526_START_UTC,
    enforce_pure_cpu,
    to_utc_ns,
)

EXT_INIT_CYCLES: tuple[int, ...] = (0, 12)
EXT_LEADS: tuple[int, ...] = (12, 24, 36, 48, 60, 72, 96, 120, 144, 168)
APPENDIX_618_LEADS: tuple[int, ...] = (6, 18)
APPENDIX_618_VALID_HOURS: tuple[int, ...] = (6, 18)
APPENDIX_ALL_INIT_CYCLES: tuple[int, ...] = (0, 6, 12, 18)

LEAD_BUCKETS: dict[str, tuple[int, ...]] = {
    "12-24h": (12, 24),
    "36-72h": (36, 48, 60, 72),
    "96-168h": (96, 120, 144, 168),
}

D4_CLASS1_OP_REL_PATH: str = (
    "D4_地面观测与历史业务预报/processed/forecast_obs_pairs_class1_operational.parquet"
)

# Exact 10 CORE_27_YR IGRA stations whose 06Z/18Z surface reports stopped after NOAA's 2025-08-24 ISD retirement
# (3 of them — 52866_LOC2, 55591, 56778 — are IGRA-only pre-2025 too; 7 others end 2025-08-21..22).
IGRA_10_STATIONS_MISSING_618_POST_20250824: tuple[str, ...] = (
    "WMO_52323",
    "WMO_52818",
    "WMO_52836",
    "WMO_52866_LOC2",
    "WMO_55299",
    "WMO_55591",
    "WMO_56029",
    "WMO_56080",
    "WMO_56691",
    "WMO_56778",
)

D8_DETRENDED_DYNAMIC_3: tuple[str, ...] = (
    "d8_detrended_bias_elev_band",
    "d8_detrended_neighbor_err_7d",
    "d8_detrended_neighbor_err_30d",
)

_MODEL_SHORT_TO_IDX: dict[str, int] = {code: idx for idx, code in enumerate(TP06_MODEL_ORDER)}
_MODEL_NAME_TO_IDX: dict[str, int] = {
    name: _MODEL_SHORT_TO_IDX[short] for name, short in MODEL_NAME_TO_SHORT.items()
}


def _fast_multimodel_spread(
    fc_matrix: np.ndarray,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
) -> dict[str, np.ndarray]:
    """Vectorized `np.sort` replacement for `compute_multimodel_spread` (~100x faster than `np.nanpercentile`, exact match)."""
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
        lo25 = np.floor(p25).astype(np.int64)
        hi25 = np.ceil(p25).astype(np.int64)
        q25 = srt[rows, lo25] + (p25 - lo25) * (srt[rows, hi25] - srt[rows, lo25])

        p75 = 0.75 * (c - 1)
        lo75 = np.floor(p75).astype(np.int64)
        hi75 = np.ceil(p75).astype(np.int64)
        q75 = srt[rows, lo75] + (p75 - lo75) * (srt[rows, hi75] - srt[rows, lo75])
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


def fast_pivot_long_to_wide(
    df_long: pd.DataFrame,
    *,
    include_d8_detrended: bool = True,
    keep_per_model_extras: bool = False,
) -> pd.DataFrame:
    """Vectorized NumPy scatter pivot matching `tp07.data.loader._pivot_long_to_wide` bit-for-bit.

    Preserves 100% of unique `(station_id, forecast_init_time, forecast_lead_hours)` slots,
    anchors Block 1 surface aux strictly on `noaa_gfs`, pivots all 15 canonical models in fixed
    `TP06_MODEL_ORDER`, and computes exact prior-weighted composites + `compute_multimodel_spread()`.
    Drops ~90 unused per-model duplicate columns unless `keep_per_model_extras=True`.
    """
    if df_long.empty:
        return pd.DataFrame(columns=SLOT_KEY)

    stn_arr = df_long["station_id"].astype(str)
    mname_arr = df_long["model_name"].astype(str)
    init_ns = to_utc_ns(df_long["forecast_init_time"])
    valid_ns = to_utc_ns(df_long["forecast_valid_time"])
    lead_i16 = pd.to_numeric(df_long["forecast_lead_hours"]).astype("int16")

    unknown_models = sorted(set(mname_arr.unique()) - set(_MODEL_NAME_TO_IDX.keys()))
    if unknown_models:
        raise ValueError(f"Unmapped model_name values in long table: {unknown_models}")

    model_idx = mname_arr.map(_MODEL_NAME_TO_IDX).to_numpy(dtype=np.int16)

    # 1. Build unique slot spine (identical column selection and mergesort order as loader.py)
    avail_set = set(OP_AVAIL_TIME_14)
    spine_cols: list[str] = []
    for c in df_long.columns:
        if c in SLOT_KEY or c in _MODEL_VARYING_COLS or c in avail_set:
            continue
        spine_cols.append(c)

    # Build normalized key frame once to deduplicate & sort deterministically
    key_df = pd.DataFrame(
        {
            "station_id": stn_arr.to_numpy(),
            "forecast_init_time": init_ns.to_numpy(),
            "forecast_lead_hours": lead_i16.to_numpy(),
        },
        index=df_long.index,
    )
    first_mask = ~key_df.duplicated(subset=SLOT_KEY, keep="first").to_numpy(dtype=bool)
    first_pos = np.flatnonzero(first_mask)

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

    # 2. Vectorized 1-to-1 integer slot code mapping via MultiIndex hash lookup
    wide_mi = pd.MultiIndex.from_arrays(
        [
            wide["station_id"].to_numpy(),
            wide["forecast_init_time"].astype("int64").to_numpy(),
            wide["forecast_lead_hours"].to_numpy(dtype=np.int16),
        ]
    )
    long_mi = pd.MultiIndex.from_arrays(
        [
            stn_arr.to_numpy(),
            init_ns.astype("int64").to_numpy(),
            lead_i16.to_numpy(dtype=np.int16),
        ]
    )
    slot_idx = wide_mi.get_indexer(long_mi)
    if np.any(slot_idx < 0):
        raise RuntimeError(f"Slot indexer failed on {int(np.sum(slot_idx < 0))} long rows")

    # Verify zero duplicate (slot, model) collisions
    n_models = len(TP06_MODEL_ORDER)
    pair_codes = slot_idx.astype(np.int64) * n_models + model_idx.astype(np.int64)
    if len(np.unique(pair_codes)) != len(pair_codes):
        raise ValueError("Duplicate (station_id, model_name, forecast_init_time, forecast_lead_hours) rows detected!")
    del pair_codes, wide_mi, long_mi, key_df

    if "observation_value" in df_long:
        obs = pd.to_numeric(df_long["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(obs)
        lowest = np.full(n_slots, np.inf)
        highest = np.full(n_slots, -np.inf)
        np.minimum.at(lowest, slot_idx[finite], obs[finite])
        np.maximum.at(highest, slot_idx[finite], obs[finite])
        if np.any(highest - lowest > 1e-9):
            raise ValueError("Conflicting observation_value across models in the same forecast slot")

    # 3. Anchor Block 1 GFS surface aux strictly on `noaa_gfs`
    gfs_mask = (mname_arr == "noaa_gfs").to_numpy(dtype=bool)
    gfs_slots = slot_idx[gfs_mask]
    extra_cols: dict[str, np.ndarray] = {}
    for c in BLOCK1_AUX_COLS:
        arr_out = np.full(n_slots, np.nan, dtype=np.float64)
        if c in df_long.columns and np.any(gfs_mask):
            vals = pd.to_numeric(df_long[c], errors="coerce").to_numpy(dtype=np.float64)
            arr_out[gfs_slots] = vals[gfs_mask]
        extra_cols[c] = arr_out

    # 4. Scatter canonical 15-model forecast & dz matrices
    model_order = list(TP06_MODEL_ORDER)
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)

    fc_mat = np.full((n_slots, n_models), np.nan, dtype=np.float64)
    fc_vals = pd.to_numeric(df_long["forecast_value"], errors="coerce").to_numpy(dtype=np.float64)
    fc_mat[slot_idx, model_idx] = fc_vals
    fc_avail = np.isfinite(fc_mat)

    dz_mat = np.full((n_slots, n_models), np.nan, dtype=np.float32)
    dz_vals = pd.to_numeric(df_long["dz_model_m"], errors="coerce").to_numpy(dtype=np.float32)
    dz_mat[slot_idx, model_idx] = dz_vals

    for j, code in enumerate(model_order):
        extra_cols[f"fc_{code}"] = fc_mat[:, j]
    for j, code in enumerate(model_order):
        extra_cols[f"dz_{code}"] = dz_mat[:, j]

    if keep_per_model_extras and "model_grid_elevation_m" in df_long.columns:
        me_mat = np.full((n_slots, n_models), np.nan, dtype=np.float32)
        me_mat[slot_idx, model_idx] = pd.to_numeric(
            df_long["model_grid_elevation_m"], errors="coerce"
        ).to_numpy(dtype=np.float32)
        for j, code in enumerate(model_order):
            extra_cols[f"model_elev_{code}"] = me_mat[:, j]
        del me_mat

    extra_cols["mean_dz_wmean"] = _prior_weighted_composite(
        dz_mat.astype(np.float64), fc_avail, prior_w
    )

    def _scatter_composite(src_col: str, per_model_prefix: str | None = None) -> None:
        if src_col not in df_long.columns:
            return
        mat = np.full((n_slots, n_models), np.nan, dtype=np.float32)
        mat[slot_idx, model_idx] = pd.to_numeric(df_long[src_col], errors="coerce").to_numpy(
            dtype=np.float32
        )
        if keep_per_model_extras and per_model_prefix is not None:
            for j, code in enumerate(model_order):
                extra_cols[f"{per_model_prefix}_{code}"] = mat[:, j]
        extra_cols[src_col] = _prior_weighted_composite(mat.astype(np.float64), fc_avail, prior_w)

    _scatter_composite("d6_grid_offset_km", "grid_offset")
    _scatter_composite("d6_dem30_minus_model_elev_m", "dem30_minus_model")

    if include_d8_detrended:
        for src_col, prefix in (
            ("d8_detrended_bias_elev_band", "d8_det_eb"),
            ("d8_detrended_neighbor_err_7d", "d8_det_n7"),
            ("d8_detrended_neighbor_err_30d", "d8_det_n30"),
        ):
            _scatter_composite(src_col, prefix)

    spread = _fast_multimodel_spread(fc_mat, model_order=model_order)
    extra_cols.update(spread)

    extra_df = pd.DataFrame(extra_cols, index=wide.index)
    wide = pd.concat([wide, extra_df], axis=1)
    # Re-confirm UTC ns precision after concat
    wide["forecast_init_time"] = to_utc_ns(wide["forecast_init_time"])
    wide["forecast_valid_time"] = to_utc_ns(wide["forecast_valid_time"])
    return wide


def _fast_read_operational_cycle_long(
    data_root: Path,
    *,
    init_cycle: int,
    leads: Sequence[int],
    splits: Sequence[str] | None,
    include_d6: bool,
    include_d8_detrended: bool,
) -> pd.DataFrame:
    """Fast minimal-column PyArrow read for one init cycle enforcing all operational_strict invariants."""
    pq_path = Path(data_root) / "D4_D8_v1.1/Integrated_Dataset/operational_strict_dataset_v1.1.parquet"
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
        "fc_rh_pct",
        "fc_cloud_pct",
        "fc_wind_ms",
        "d6_dem_30m_elevation_m",
        "d6_grid_offset_km",
    ]
    if include_d6:
        req_cols.extend(D6_STATIC_44_COLS)
    if include_d8_detrended:
        req_cols.extend(["d8_detrended_elev_band_id", *D8_DETRENDED_DYNAMIC_3])
    proj = list(dict.fromkeys(req_cols))

    filters: list[tuple[str, str, Any]] = [
        ("init_cycle_utc", "==", int(init_cycle)),
        ("forecast_lead_hours", "in", [int(h) for h in leads]),
    ]
    if splits is not None:
        filters.append(("split", "in", [str(s) for s in splits]))

    tbl = pq.read_table(pq_path, columns=proj, filters=filters)
    df = tbl.to_pandas()
    del tbl
    if df.empty:
        return df

    # Fast invariant checks on unique values / vectorized columns (identical guarantees to enforce_operational_invariants)
    bad_tier = [v for v in df["operational_tier"].dropna().astype(str).unique() if v != "operational_strict"]
    if bad_tier:
        raise ValueError(f"Non-operational tier detected: {bad_tier}")
    if bool((pd.to_numeric(df["provenance_class"], errors="coerce") != 1).any()):
        raise ValueError("Non-Class-1 provenance_class detected!")
    if bool(df["elevation_adjusted"].fillna(False).astype(bool).any()):
        raise ValueError("elevation_adjusted=True row detected!")
    for vcol in ("source", "model_name"):
        bad_v = [v for v in df[vcol].dropna().astype(str).unique() if FORBIDDEN_NON_OP_REGEX.search(v)]
        if bad_v:
            raise ValueError(f"Forbidden non-operational {vcol} values: {bad_v}")
    stns_u = df["station_id"].astype(str).unique()
    bad_res = [s for s in stns_u if s.startswith("RES_")]
    if bad_res:
        raise ValueError(f"Research AWS stations in operational loader: {bad_res[:5]}")

    df["forecast_init_time"] = to_utc_ns(df["forecast_init_time"])
    df["forecast_valid_time"] = to_utc_ns(df["forecast_valid_time"])
    df["forecast_lead_hours"] = pd.to_numeric(df["forecast_lead_hours"]).astype("int16")
    df["init_cycle_utc"] = pd.to_numeric(df["init_cycle_utc"]).astype("int8")

    # Canonical elevation & sign lock (bit-for-bit identical to enforce_operational_invariants)
    elev_raw = pd.to_numeric(df["elevation"], errors="coerce").astype("float64")
    dem30 = pd.to_numeric(df["d6_dem_30m_elevation_m"], errors="coerce").astype("float64")
    station_elev = elev_raw.fillna(dem30)
    if bool(station_elev.isna().any()):
        raise ValueError(f"station_elev_m still has {int(station_elev.isna().sum())} NaNs!")
    df["station_elev_m"] = station_elev
    me = pd.to_numeric(df["model_grid_elevation_m"], errors="coerce").astype("float64")
    df["dz_model_m"] = (me - station_elev).astype("float32")
    df["d6_dem30_minus_model_elev_m"] = (dem30 - me).astype("float32")
    return df


def fast_load_operational_ext_wide(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    init_cycles: Sequence[int] = EXT_INIT_CYCLES,
    leads: Sequence[int] = EXT_LEADS,
    splits: Sequence[str] | None = None,
    include_d6: bool = True,
    include_d8_detrended: bool = True,
    keep_per_model_extras: bool = False,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> pd.DataFrame:
    """Fast RAM-safe loader for `op_strict_v1.1` on `00Z+12Z × 12..168h` (`757,914` unique slots)."""
    enforce_pure_cpu(max_threads=max_threads)
    root = Path(data_root)
    cycles = [int(c) for c in init_cycles]
    parts: list[pd.DataFrame] = []
    for cyc in cycles:
        df_long = _fast_read_operational_cycle_long(
            root,
            init_cycle=cyc,
            leads=leads,
            splits=splits,
            include_d6=include_d6,
            include_d8_detrended=include_d8_detrended,
        )
        if not df_long.empty:
            parts.append(
                fast_pivot_long_to_wide(
                    df_long,
                    include_d8_detrended=include_d8_detrended,
                    keep_per_model_extras=keep_per_model_extras,
                )
            )
        del df_long
        gc.collect()

    if not parts:
        return pd.DataFrame(columns=SLOT_KEY)

    wide = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    del parts
    gc.collect()

    # Attach master_stations flags ONCE on pivoted slots (~3.3x faster than merging on 2.51M long rows)
    ms = _load_master_station_flags(root)
    wide = wide.merge(ms, on="station_id", how="left")
    if bool(wide["is_tp_core"].isna().any()):
        raise ValueError(f"{int(wide['is_tp_core'].isna().sum())} rows failed to join master_stations.csv!")
    wide["is_tp_core"] = wide["is_tp_core"].astype(bool)
    wide["is_holdout_9"] = wide["is_holdout_9"].astype(bool)
    wide["is_tibet"] = wide["is_tibet"].astype(bool)
    wide["is_research_aws"] = False

    wide = wide.sort_values(
        ["station_id", "forecast_valid_time", "forecast_lead_hours", "forecast_init_time"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Fast zero-duplicate slot check on sorted wide frame
    if bool(wide.duplicated(subset=SLOT_KEY).any()):
        n_dup = int(wide.duplicated(subset=SLOT_KEY).sum())
        raise ValueError(f"Duplicate slot keys after fast_load_operational_ext_wide: {n_dup}")

    if (
        tuple(cycles) == EXT_INIT_CYCLES
        and tuple(int(h) for h in leads) == EXT_LEADS
        and splits is None
        and len(wide) != 757_914
    ):
        raise AssertionError(f"Expected 757,914 slots for 00Z+12Z x 12..168h, got {len(wide)}")

    return wide


def extract_static_d6_lookup(
    data_root: Path = DEFAULT_DATA_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream `op_strict_v1.1` row-group-by-row-group to extract static station D6 & grid-offset lookups (<50 MB RAM)."""
    pq_path = Path(data_root) / "D4_D8_v1.1/Integrated_Dataset/operational_strict_dataset_v1.1.parquet"
    if not pq_path.is_file():
        raise FileNotFoundError(f"Missing operational strict v1.1 parquet: {pq_path}")

    pf = pq.ParquetFile(pq_path)
    stn_cols = ["station_id", "d8_detrended_elev_band_id", *D6_STATIC_44_COLS]
    pair_cols = ["station_id", "model_name", "d6_grid_offset_km"]
    read_cols = list(dict.fromkeys([*stn_cols, *pair_cols]))

    stn_chunks: list[pd.DataFrame] = []
    pair_chunks: list[pd.DataFrame] = []
    seen_stns: set[str] = set()

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=read_cols)
        chunk = tbl.to_pandas()
        del tbl
        chunk["station_id"] = chunk["station_id"].astype(str)
        chunk["model_name"] = chunk["model_name"].astype(str)

        new_stns = set(chunk["station_id"].unique()) - seen_stns
        if new_stns:
            sub_s = chunk.loc[chunk["station_id"].isin(new_stns), stn_cols].drop_duplicates(
                subset=["station_id"], keep="first"
            )
            stn_chunks.append(sub_s)
            seen_stns.update(new_stns)

        sub_p = chunk[pair_cols].drop_duplicates(subset=["station_id", "model_name"], keep="first")
        pair_chunks.append(sub_p)
        del chunk

    station_static = (
        pd.concat(stn_chunks, ignore_index=True)
        .drop_duplicates(subset=["station_id"], keep="first")
        .sort_values("station_id", kind="mergesort")
        .reset_index(drop=True)
    )
    pair_grid_offset = (
        pd.concat(pair_chunks, ignore_index=True)
        .drop_duplicates(subset=["station_id", "model_name"], keep="first")
        .sort_values(["station_id", "model_name"], kind="mergesort")
        .reset_index(drop=True)
    )
    return station_static, pair_grid_offset


def load_appendix_6_18h_wide(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    include_all_inits_for_ewma: bool = True,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> pd.DataFrame:
    """Load segregated `6h/18h` (`valid_hour ∈ {6, 18}`) Class-1 panel from `d4_class1_op`.

    Uses `ALL_618` (`init ∈ {0, 6, 12, 18}`) by default so `06Z` and `18Z` have symmetric causal 21d
    EWMA history density, while `extended_cohort_masks(..., panel_scope='appendix_6_18h')` restricts
    evaluation strictly to `init_cycle_utc ∈ {0, 12} & forecast_lead_hours ∈ {6, 18}`.
    """
    enforce_pure_cpu(max_threads=max_threads)
    root = Path(data_root)
    pq_path = root / D4_CLASS1_OP_REL_PATH
    if not pq_path.is_file():
        raise FileNotFoundError(f"Missing d4_class1_op parquet: {pq_path}")

    station_static, pair_grid_offset = extract_static_d6_lookup(root)
    ms_flags = _load_master_station_flags(root)

    # Read strictly operational columns (drop fc_dpt_c, fc_sp_hpa, fc_ens_spread_c)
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
        "fc_wind_ms",
        "fc_rh_pct",
        "fc_cloud_pct",
    ]
    min_valid_ts = pd.Timestamp("2022-01-01T00:00:00Z")

    pf = pq.ParquetFile(pq_path)
    filtered_chunks: list[pd.DataFrame] = []
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=read_cols)
        df = tbl.to_pandas()
        del tbl
        m = df["split"].astype(str) != "purge"
        if not bool(m.any()):
            del df
            continue
        df = df.loc[m].copy()
        df["forecast_valid_time"] = to_utc_ns(df["forecast_valid_time"])
        m_v = (df["forecast_valid_time"] >= min_valid_ts) & (
            df["forecast_valid_time"].dt.hour.isin(APPENDIX_618_VALID_HOURS)
        )
        if not include_all_inits_for_ewma:
            m_v = (
                m_v
                & pd.to_numeric(df["init_cycle_utc"], errors="coerce").isin(EXT_INIT_CYCLES)
                & pd.to_numeric(df["forecast_lead_hours"], errors="coerce").isin(APPENDIX_618_LEADS)
            )
        if not bool(m_v.any()):
            del df
            continue
        sub = df.loc[m_v].copy()
        del df
        filtered_chunks.append(sub)

    if not filtered_chunks:
        return pd.DataFrame(columns=SLOT_KEY)

    df_all = pd.concat(filtered_chunks, ignore_index=True)
    del filtered_chunks
    gc.collect()

    # Enforce strict Class-1 operational invariants & UTC-ns normalization
    df_all["station_id"] = df_all["station_id"].astype(str)
    df_all["model_name"] = df_all["model_name"].astype(str)
    df_all["split"] = df_all["split"].astype(str)
    df_all["forecast_init_time"] = to_utc_ns(df_all["forecast_init_time"])
    df_all["forecast_valid_time"] = to_utc_ns(df_all["forecast_valid_time"])
    df_all["forecast_lead_hours"] = pd.to_numeric(df_all["forecast_lead_hours"]).astype("int16")
    df_all["init_cycle_utc"] = pd.to_numeric(df_all["init_cycle_utc"]).astype("int8")

    if bool((pd.to_numeric(df_all["provenance_class"], errors="coerce") != 1).any()):
        raise ValueError("Non-Class-1 provenance_class row detected in d4_class1_op appendix!")
    if bool(df_all["elevation_adjusted"].fillna(False).astype(bool).any()):
        raise ValueError("elevation_adjusted=True row detected in d4_class1_op appendix!")
    if bool(df_all["station_id"].str.startswith("RES_").any()):
        raise ValueError("Research AWS RES_* row detected in d4_class1_op appendix!")
    for vcol in ("source", "model_name"):
        bad_vals = [v for v in df_all[vcol].dropna().astype(str).unique() if FORBIDDEN_NON_OP_REGEX.search(v)]
        if bad_vals:
            raise ValueError(f"Forbidden non-operational {vcol} in d4_class1_op appendix: {bad_vals}")
    if bool(df_all.duplicated(subset=PRIMARY_KEY).any()):
        raise ValueError("Duplicate PRIMARY_KEY rows detected in d4_class1_op appendix!")

    # Join static D6 + elev_band + static grid_offset + master station flags (zero leakage)
    df_all = df_all.merge(station_static, on="station_id", how="left")
    df_all = df_all.merge(pair_grid_offset, on=["station_id", "model_name"], how="left")
    df_all = df_all.merge(ms_flags, on="station_id", how="left")
    if bool(df_all["is_tp_core"].isna().any()):
        raise ValueError("Unmatched stations against master_stations.csv in d4_class1_op appendix!")
    df_all["is_tp_core"] = df_all["is_tp_core"].astype(bool)
    df_all["is_holdout_9"] = df_all["is_holdout_9"].astype(bool)
    df_all["is_tibet"] = df_all["is_tibet"].astype(bool)
    df_all["is_research_aws"] = False

    # Canonical elevation & sign lock
    elev_raw = pd.to_numeric(df_all["elevation"], errors="coerce").astype("float64")
    dem30 = pd.to_numeric(df_all["d6_dem_30m_elevation_m"], errors="coerce").astype("float64")
    station_elev = elev_raw.fillna(dem30)
    if bool(station_elev.isna().any()):
        raise ValueError(f"station_elev_m has {int(station_elev.isna().sum())} NaNs in appendix_6_18h!")
    df_all["station_elev_m"] = station_elev
    me = pd.to_numeric(df_all["model_grid_elevation_m"], errors="coerce").astype("float64")
    df_all["dz_model_m"] = (me - station_elev).astype("float32")
    df_all["d6_dem30_minus_model_elev_m"] = (dem30 - me).astype("float32")

    # Pivot per init cycle to keep peak RAM minimal
    parts: list[pd.DataFrame] = []
    present_cycles = sorted(int(c) for c in df_all["init_cycle_utc"].unique())
    for cyc in present_cycles:
        sub_c = df_all.loc[df_all["init_cycle_utc"] == cyc]
        if not sub_c.empty:
            parts.append(
                fast_pivot_long_to_wide(
                    sub_c,
                    include_d8_detrended=False,
                    keep_per_model_extras=False,
                )
            )
    del df_all, station_static, pair_grid_offset, ms_flags
    gc.collect()

    wide = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    del parts
    gc.collect()

    # Dynamic d8_detrended_* are strictly NaN on 6h/18h (zero cross-valid-hour forward-fill!)
    for col in D8_DETRENDED_DYNAMIC_3:
        wide[col] = np.float32(np.nan)

    wide = wide.sort_values(
        ["station_id", "forecast_valid_time", "forecast_lead_hours", "forecast_init_time"],
        kind="mergesort",
    ).reset_index(drop=True)

    if bool(wide.duplicated(subset=SLOT_KEY).any()):
        n_dup = int(wide.duplicated(subset=SLOT_KEY).sum())
        raise ValueError(f"Duplicate slot keys in load_appendix_6_18h_wide: {n_dup}")

    return wide


def big3_common_mask(wide: pd.DataFrame) -> np.ndarray:
    """Boolean mask of slots where `observation_value` AND `fc_{AIFS,IFS,GFS}` are all finite."""
    req = ("observation_value", "fc_AIFS", "fc_IFS", "fc_GFS")
    mask = np.ones(len(wide), dtype=bool)
    for col in req:
        if col not in wide.columns:
            return np.zeros(len(wide), dtype=bool)
        mask &= np.isfinite(pd.to_numeric(wide[col], errors="coerce").to_numpy(dtype=np.float64))
    return mask


def extended_cohort_masks(
    wide: pd.DataFrame,
    *,
    panel_scope: str = "main_12_168h",
    require_big3: bool = False,
) -> dict[str, np.ndarray]:
    """Build canonical M2 evaluation & training cohort masks for `main_12_168h` or `appendix_6_18h`.

    CRITICAL GUARANTEES:
    - `train_fit` strictly enforces `(split == 'train') & (forecast_valid_time <= TRAIN_VALID_MAX_UTC)`
      (excluding the 1,681 post-2024-06-27 purge-boundary slots!) and zero `HOLDOUT_9_IDS` / `RES_*`.
    - `appendix_6_18h` restricts all evaluation masks strictly to `init_cycle_utc ∈ {0, 12} & lead ∈ {6, 18}`
      even when the wide panel holds the full `ALL_618` (`init ∈ {0, 6, 12, 18}`) EWMA history pool.
    """
    n = len(wide)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return {
            k: empty
            for k in (
                "scope_eval",
                "train_fit",
                "val_core",
                "val_core_big3",
                "test_core",
                "test_core_27yr",
                "test_core_26short",
                "winter_core",
                "winter_tibet_4",
                "holdout_core",
                "winter_holdout",
            )
        }

    stns = wide["station_id"].astype(str)
    splits = wide["split"].astype(str).to_numpy()
    valid_ts = to_utc_ns(wide["forecast_valid_time"])
    vh = valid_ts.dt.hour.to_numpy(dtype=np.int16)
    init_c = pd.to_numeric(wide["init_cycle_utc"], errors="coerce").to_numpy(dtype=np.int16)
    leads = pd.to_numeric(wide["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.int16)
    n_mod = pd.to_numeric(wide["n_models_avail"], errors="coerce").fillna(0).to_numpy(dtype=np.int16)
    obs_ok = np.isfinite(pd.to_numeric(wide["observation_value"], errors="coerce").to_numpy(dtype=np.float64))

    if panel_scope == "main_12_168h":
        scope_eval = np.isin(init_c, EXT_INIT_CYCLES) & np.isin(leads, EXT_LEADS) & np.isin(vh, (0, 12))
    elif panel_scope == "appendix_6_18h":
        scope_eval = (
            np.isin(init_c, EXT_INIT_CYCLES)
            & np.isin(leads, APPENDIX_618_LEADS)
            & np.isin(vh, APPENDIX_618_VALID_HOURS)
        )
    else:
        raise ValueError(f"Unknown panel_scope={panel_scope!r}; expected 'main_12_168h' or 'appendix_6_18h'")

    wmo5 = stns.str.extract(r"(\d{5})")[0]
    is_holdout = (
        stns.isin(HOLDOUT_9_IDS).to_numpy(dtype=bool)
        | wmo5.isin(HOLDOUT_9_WMOS).to_numpy(dtype=bool)
    )
    is_aws = (
        stns.isin(RESEARCH_AWS_30_IDS).to_numpy(dtype=bool)
        | stns.str.startswith("RES_").to_numpy(dtype=bool)
    )

    train_max_ts = pd.Timestamp(TRAIN_VALID_MAX_UTC)
    test_min_ts = pd.Timestamp(TEST_VALID_MIN_UTC)
    win_start_ts = pd.Timestamp(WINTER_2526_START_UTC)
    win_end_ts = pd.Timestamp(WINTER_2526_END_UTC)

    in_winter = ((valid_ts >= win_start_ts) & (valid_ts <= win_end_ts)).to_numpy(dtype=bool)
    big3 = big3_common_mask(wide)
    eval_gate = (n_mod >= 3) & obs_ok & (big3 if require_big3 else True)

    train_fit = (
        scope_eval
        & (splits == "train")
        & (valid_ts <= train_max_ts).to_numpy(dtype=bool)
        & (~is_holdout)
        & (~is_aws)
        & (n_mod >= 3)
        & obs_ok
    )

    is_core53 = stns.isin(CORE_53_IDS).to_numpy(dtype=bool)
    is_core27 = stns.isin(CORE_27_YR_IDS).to_numpy(dtype=bool)
    is_core26 = stns.isin(CORE_26_SHORT_IDS).to_numpy(dtype=bool)
    is_tibet4 = stns.isin(TIBET_WINTER_4_IDS).to_numpy(dtype=bool)

    val_core = scope_eval & (splits == "val") & is_core53 & (~is_holdout) & (~is_aws) & (n_mod >= 3) & obs_ok
    val_core_big3 = val_core & big3

    test_core = scope_eval & (splits == "test") & is_core53 & (~is_holdout) & (~is_aws) & eval_gate
    test_core_27yr = test_core & is_core27
    test_core_26short = test_core & is_core26
    winter_core = test_core_27yr & in_winter
    winter_tibet_4 = winter_core & is_tibet4

    holdout_core = (
        scope_eval
        & (splits == "holdout_test")
        & stns.isin(HOLDOUT_9_IDS).to_numpy(dtype=bool)
        & (valid_ts >= test_min_ts).to_numpy(dtype=bool)
        & eval_gate
    )
    winter_holdout = holdout_core & in_winter

    return {
        "scope_eval": scope_eval,
        "train_fit": train_fit,
        "val_core": val_core,
        "val_core_big3": val_core_big3,
        "test_core": test_core,
        "test_core_27yr": test_core_27yr,
        "test_core_26short": test_core_26short,
        "winter_core": winter_core,
        "winter_tibet_4": winter_tibet_4,
        "holdout_core": holdout_core,
        "winter_holdout": winter_holdout,
    }


__all__ = [
    "APPENDIX_618_LEADS",
    "APPENDIX_618_VALID_HOURS",
    "APPENDIX_ALL_INIT_CYCLES",
    "D4_CLASS1_OP_REL_PATH",
    "D8_DETRENDED_DYNAMIC_3",
    "EXT_INIT_CYCLES",
    "EXT_LEADS",
    "IGRA_10_STATIONS_MISSING_618_POST_20250824",
    "LEAD_BUCKETS",
    "big3_common_mask",
    "extended_cohort_masks",
    "extract_static_d6_lookup",
    "fast_load_operational_ext_wide",
    "fast_pivot_long_to_wide",
    "load_appendix_6_18h_wide",
]
