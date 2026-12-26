"""Leak-free live scoring adapter for Fair-Cal Single Models (`T2/T3a/T4`) & Frozen `TP-0.7` (`tp07_round1_frozen`).

Also provides:
- `build_m4_station_universe`: Canonical union `PC_84 ∪ live_obs_83 ∪ MOSMIX_24_exact_WMO` with
  `station_elev_m = COALESCE(elevation_m, dem_30m_elevation_m)` (fixing `WMO_56187`).
- `compute_causal_d8_detrended_for_live`: Strict causal (`valid <= t_init`), zero-holdout, zero-AWS
  elevation-detrended spatial error features (`D8_DETRENDED_4`).
- `run_live_anti_leakage_canaries`: Live `+9999°C` holdout perturbation canary (`M4-AL-01`),
  `+9999°C` future-obs canary (`M4-AL-02`), and `HOLDOUT_9` exact cold-start identity check (`M4-AL-03`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import pandas as pd

from path_clite.schemas import load_path_clite_stations
from tp07.common.constants import (
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    D6_STATIC_44_COLS,
    D8_DETRENDED_4,
    DEFAULT_STAGING_ROOT,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    HOLDOUT_9_IDS,
    TIBET_WINTER_4_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp07.data.history import compute_ewma_history
from tp07.models.adaptive_lapse import AdaptiveLapsePrior
from tp07.models.dual_head import TP07DualHeadModel
from tp07.models.features import extract_model_matrices

from tp07_eval.common.canaries import CanaryResult, _compare_outputs
from tp07_eval.common.config import (
    BIG3_MODELS,
    DEFAULT_MAX_THREADS,
    FROZEN_MODEL_DIR,
    FROZEN_PRIOR_PATH,
    LEGACY_PATH_CLITE_DIR,
    MASTER_STATIONS_CSV_PATH,
    enforce_pure_cpu,
    to_utc_ns,
)
from tp07_eval.fair_baseline.calibration import (
    EWMA_ALPHA_K,
    EWMA_CONF_K,
    EWMA_ERR_CLIP,
    EWMA_HALF_LIFE_DAYS,
    EWMA_LAG_DAYS,
    apply_adaptive_lapse_tier_t2,
    load_frozen_adaptive_lapse_prior,
)
from tp07_eval.official_pp.http_utils import haversine_km

STATION_TERRAIN_PATH: Final[Path] = (
    DEFAULT_STAGING_ROOT / "D6_特殊地形与下垫面" / "terrain_features" / "station_terrain_features.parquet"
)
TARGET22_TERRAIN_PATH: Final[Path] = (
    DEFAULT_STAGING_ROOT / "D6_特殊地形与下垫面" / "terrain_features" / "target22_terrain_features.parquet"
)
PER_MODEL_ELEV_DIFF_PATH: Final[Path] = (
    DEFAULT_STAGING_ROOT / "D6_特殊地形与下垫面" / "terrain_features" / "per_model_elevation_diff.parquet"
)
LEGACY_LIVE_OBS_PATH: Final[Path] = LEGACY_PATH_CLITE_DIR / "live_obs.parquet"

LIVE_RAW_TO_TP06_SHORT: Final[dict[str, str]] = {
    "ecmwf_aifs_single": "AIFS",
    "ecmwf_ifs_hres": "IFS",
    "noaa_gfs": "GFS",
    "noaa_gefs_avg": "G_ENS",
    "ecmwf_aifs_ens_mean": "AENS",
}

TP06_SHORT_TO_PER_MODEL_KEY: Final[dict[str, str]] = {
    "AIFS": "ecmwf_aifs_single",
    "IFS": "ecmwf_ifs_hres",
    "GFS": "noaa_gfs",
    "G_ENS": "noaa_gfs",
    "AENS": "ecmwf_aifs_single",
}


def _extract_wmo5(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if re.fullmatch(r"\d{5}\.0+", s):
        return s[:5]
    if re.fullmatch(r"\d{5}", s):
        return s
    return None


def build_m4_station_universe(
    *,
    mosmix_wmo_ids: Sequence[str] | None = None,
    live_obs_path: Path = LEGACY_LIVE_OBS_PATH,
    master_csv_path: Path = MASTER_STATIONS_CSV_PATH,
) -> pd.DataFrame:
    """Build canonical deduplicated M4 station universe: `PC_84 ∪ live_obs_83 ∪ MOSMIX_exact_WMO`.

    Enforces canonical `station_elev_m = COALESCE(elevation_m, dem_30m_elevation_m)` (fixing `WMO_56187`).
    """
    pc84 = load_path_clite_stations(include_target_22=True, include_train_only_6=False).copy()
    master = pd.read_csv(master_csv_path)
    live_obs = pd.read_parquet(live_obs_path, columns=["station_id"])
    obs_sids = set(live_obs["station_id"].astype(str).unique())

    master_by_sid: dict[str, dict[str, Any]] = {}
    mosmix_set = set(str(w) for w in mosmix_wmo_ids) if mosmix_wmo_ids is not None else set()
    extra_mosmix_sids: set[str] = set()

    for _, row in master.iterrows():
        sid = str(row["station_id"])
        elev_m = float(row["elevation_m"]) if pd.notna(row.get("elevation_m")) else np.nan
        dem30 = float(row["dem_30m_elevation_m"]) if pd.notna(row.get("dem_30m_elevation_m")) else np.nan
        canon_elev = elev_m if np.isfinite(elev_m) else dem30
        wmo = _extract_wmo5(row.get("wmo_id"))
        if wmo is not None and wmo in mosmix_set:
            extra_mosmix_sids.add(sid)
        master_by_sid[sid] = {
            "station_id": sid,
            "wmo_id": wmo,
            "icao_id": str(row["icao_id"]).strip() if pd.notna(row.get("icao_id")) else None,
            "station_name": str(row.get("station_name", "")),
            "region": str(row.get("region_class", "")),
            "latitude": float(row["latitude"]),
            "longitude": float(row["longitude"]),
            "station_elev_m": canon_elev,
        }

    pc_sids = set(pc84["station_id"].astype(str).unique())
    all_sids = sorted(pc_sids | obs_sids | extra_mosmix_sids)

    pc_map = pc84.set_index(pc84["station_id"].astype(str)).to_dict(orient="index")
    core27_set = set(CORE_27_YR_IDS)
    core26_set = set(CORE_26_SHORT_IDS)
    core53_set = set(CORE_53_IDS)
    h9_set = set(HOLDOUT_9_IDS)
    tw4_set = set(TIBET_WINTER_4_IDS)

    records: list[dict[str, Any]] = []
    for sid in all_sids:
        if sid in pc_map:
            r = pc_map[sid]
            mrec = master_by_sid.get(sid)
            wmo = _extract_wmo5(r.get("wmo_id"))
            # Avoid duplicating T22_* onto WMO MOSMIX if T22_* isn't an actual WMO SYNOP station
            if sid.startswith("T22_"):
                wmo = None
            elif wmo is None and mrec is not None:
                wmo = mrec["wmo_id"]
            elev = float(r["station_elev_m"]) if pd.notna(r.get("station_elev_m")) else (
                mrec["station_elev_m"] if mrec is not None else np.nan
            )
            records.append(
                {
                    "station_id": sid,
                    "wmo_id": wmo,
                    "icao_id": str(r["icao_id"]).strip() if pd.notna(r.get("icao_id")) else None,
                    "station_name": str(r.get("station_name", "")),
                    "region": str(r.get("region", "")),
                    "latitude": float(r["latitude"]),
                    "longitude": float(r["longitude"]),
                    "station_elev_m": elev,
                    "station_cohort": str(r.get("station_cohort", "other")),
                    "is_pc_84": True,
                    "is_core_53": sid in core53_set,
                    "is_core_27_yr": sid in core27_set,
                    "is_core_26_short": sid in core26_set,
                    "is_holdout_9": sid in h9_set,
                    "is_tibet_win_4": sid in tw4_set,
                    "is_target_22": sid.startswith("T22_"),
                    "in_live_obs": sid in obs_sids,
                }
            )
        elif sid in master_by_sid:
            mrec = master_by_sid[sid]
            cohort = (
                "holdout_9"
                if sid in h9_set
                else "core_27_yr"
                if sid in core27_set
                else "core_26_short"
                if sid in core26_set
                else "master_extra"
            )
            records.append(
                {
                    **mrec,
                    "station_cohort": cohort,
                    "is_pc_84": False,
                    "is_core_53": sid in core53_set,
                    "is_core_27_yr": sid in core27_set,
                    "is_core_26_short": sid in core26_set,
                    "is_holdout_9": sid in h9_set,
                    "is_tibet_win_4": sid in tw4_set,
                    "is_target_22": False,
                    "in_live_obs": sid in obs_sids,
                }
            )

    return pd.DataFrame(records).reset_index(drop=True)


def load_d6_and_model_elev_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load canonical 44-col `D6_STATIC_44_COLS` (358 master + 22 target22) and `per_model_elevation_diff`."""
    st_d6 = pd.read_parquet(STATION_TERRAIN_PATH)
    t22_d6 = pd.read_parquet(TARGET22_TERRAIN_PATH)

    def _select_d6(df: pd.DataFrame, key_col: str) -> pd.DataFrame:
        out = pd.DataFrame({"station_id": df[key_col].astype(str)})
        for d6_col in D6_STATIC_44_COLS:
            src_col = "slope_mean_1km_deg" if d6_col == "d6_slope_1km_deg" else d6_col[3:]
            out[d6_col] = pd.to_numeric(df[src_col], errors="coerce").astype(np.float64)
        return out

    d6_all = pd.concat(
        [_select_d6(st_d6, "station_id"), _select_d6(t22_d6, "entity_id")],
        axis=0,
        ignore_index=True,
    ).drop_duplicates(subset=["station_id"], keep="first")

    pm = pd.read_parquet(
        PER_MODEL_ELEV_DIFF_PATH,
        columns=[
            "entity_id",
            "model_name",
            "model_grid_elevation_m",
            "grid_offset_km",
            "dem30_minus_model_elev_m",
        ],
    ).copy()
    pm["entity_id"] = pm["entity_id"].astype(str)
    pm["model_name"] = pm["model_name"].astype(str)
    return d6_all, pm


def _elev_band_id(elev_m: np.ndarray) -> np.ndarray:
    arr = np.asarray(elev_m, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    out[fin & (arr < 2500.0)] = 0.0
    out[fin & (arr >= 2500.0) & (arr < 3500.0)] = 1.0
    out[fin & (arr >= 3500.0) & (arr < 4500.0)] = 2.0
    out[fin & (arr >= 4500.0)] = 3.0
    return out


def compute_causal_d8_detrended_for_live(
    live_wide: pd.DataFrame,
    history_df: pd.DataFrame,
    station_coords: Mapping[str, tuple[float, float]],
    *,
    models: Sequence[str] = BIG3_MODELS,
    k_neighbors: int = 5,
    min_band_samples: int = 5,
) -> pd.DataFrame:
    """Compute leak-free, zero-holdout, strictly causal (`valid <= t_init`) `D8_DETRENDED_4` for live rows."""
    n = len(live_wide)
    out = pd.DataFrame(index=live_wide.index)
    live_elev = pd.to_numeric(live_wide["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
    live_band = _elev_band_id(live_elev)
    out["d8_detrended_elev_band_id"] = live_band

    if n == 0 or history_df is None or len(history_df) == 0:
        for col in ("d8_detrended_bias_elev_band", "d8_detrended_neighbor_err_7d", "d8_detrended_neighbor_err_30d"):
            out[col] = np.nan
        return out

    # Strictly filter donors: ZERO HOLDOUT_9, ZERO RES_*, ZERO holdout_test/research_aws splits!
    h_sids = history_df["station_id"].astype(str)
    holdout_set = set(HOLDOUT_9_IDS)
    donor_ok = (~h_sids.isin(holdout_set)) & (~h_sids.str.startswith("RES_"))
    if "split" in history_df.columns:
        donor_ok = donor_ok & (~history_df["split"].astype(str).isin(["holdout_test", "research_aws"]))
    h_obs = pd.to_numeric(history_df["observation_value"], errors="coerce")
    donor_ok = donor_ok & np.isfinite(h_obs.to_numpy(dtype=np.float64))

    hist_sub = history_df.loc[donor_ok].copy()
    if len(hist_sub) == 0:
        for col in ("d8_detrended_bias_elev_band", "d8_detrended_neighbor_err_7d", "d8_detrended_neighbor_err_30d"):
            out[col] = np.nan
        return out

    h_valid_ns = to_utc_ns(hist_sub["forecast_valid_time"]).astype("int64").to_numpy()
    h_obs_arr = pd.to_numeric(hist_sub["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
    h_elev_arr = pd.to_numeric(hist_sub["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
    h_band_arr = _elev_band_id(h_elev_arr)
    h_sid_arr = hist_sub["station_id"].astype(str).to_numpy()

    # Precompute donor detrended errors per model: (fc_m + 0.005 * clip(dz_m, -2000, 2000)) - obs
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

    # Deduplicate donor coordinates
    donor_coords = {sid: station_coords[sid] for sid in np.unique(h_sid_arr) if sid in station_coords}

    live_init_ns = to_utc_ns(live_wide["forecast_init_time"]).astype("int64").to_numpy()
    live_sids = live_wide["station_id"].astype(str).to_numpy()
    day_ns = int(24 * 3600 * 1_000_000_000)

    # Precompute unique (init_ns, model) donor windows once for speed
    unique_inits = np.unique(live_init_ns)
    eb_per_m = {c: np.full(n, np.nan, dtype=np.float64) for c in models}
    n7_per_m = {c: np.full(n, np.nan, dtype=np.float64) for c in models}
    n30_per_m = {c: np.full(n, np.nan, dtype=np.float64) for c in models}

    for t_init in unique_inits:
        q_idx = np.flatnonzero(live_init_ns == t_init)
        w30_mask = (h_valid_ns <= t_init) & (h_valid_ns > t_init - 30 * day_ns)
        w7_mask = (h_valid_ns <= t_init) & (h_valid_ns > t_init - 7 * day_ns)

        for code in models:
            if code not in err_by_model:
                continue
            errs = err_by_model[code]
            m30 = w30_mask & np.isfinite(errs)
            m7 = w7_mask & np.isfinite(errs)

            # Group 30d errors by donor station and by elevation band
            sids_30 = h_sid_arr[m30]
            errs_30 = errs[m30]
            bands_30 = h_band_arr[m30]
            stn_mean_30: dict[str, float] = {}
            if errs_30.size > 0:
                df30 = pd.DataFrame({"s": sids_30, "e": errs_30})
                stn_mean_30 = df30.groupby("s", sort=False)["e"].mean().to_dict()

            sids_7 = h_sid_arr[m7]
            errs_7 = errs[m7]
            stn_mean_7: dict[str, float] = {}
            if errs_7.size > 0:
                df7 = pd.DataFrame({"s": sids_7, "e": errs_7})
                stn_mean_7 = df7.groupby("s", sort=False)["e"].mean().to_dict()

            avail_30_sids = [s for s in stn_mean_30 if s in donor_coords]
            avail_7_sids = [s for s in stn_mean_7 if s in donor_coords]
            lat30 = np.asarray([donor_coords[s][0] for s in avail_30_sids], dtype=np.float64)
            lon30 = np.asarray([donor_coords[s][1] for s in avail_30_sids], dtype=np.float64)
            val30 = np.asarray([stn_mean_30[s] for s in avail_30_sids], dtype=np.float64)
            lat7 = np.asarray([donor_coords[s][0] for s in avail_7_sids], dtype=np.float64)
            lon7 = np.asarray([donor_coords[s][1] for s in avail_7_sids], dtype=np.float64)
            val7 = np.asarray([stn_mean_7[s] for s in avail_7_sids], dtype=np.float64)

            for row_i in q_idx:
                q_sid = live_sids[row_i]
                q_band = live_band[row_i]

                # Elevation-band bias (30d, strictly non-self non-holdout donors)
                if np.isfinite(q_band) and errs_30.size > 0:
                    b_mask = (bands_30 == q_band) & (sids_30 != q_sid)
                    if int(np.sum(b_mask)) >= min_band_samples:
                        eb_per_m[code][row_i] = float(np.mean(errs_30[b_mask]))

                if q_sid not in station_coords:
                    continue
                qlat, qlon = station_coords[q_sid]

                # 30d IDW over K nearest active non-self non-holdout donors
                if avail_30_sids:
                    not_self = np.asarray([s != q_sid for s in avail_30_sids], dtype=bool)
                    if np.any(not_self):
                        d_km = haversine_km(qlat, qlon, lat30[not_self], lon30[not_self])
                        v_cand = val30[not_self]
                        order = np.argsort(d_km)[:k_neighbors]
                        w = 1.0 / np.maximum(1.0, d_km[order])
                        n30_per_m[code][row_i] = float(np.sum(w * v_cand[order]) / np.sum(w))

                # 7d IDW over K nearest active non-self non-holdout donors
                if avail_7_sids:
                    not_self7 = np.asarray([s != q_sid for s in avail_7_sids], dtype=bool)
                    if np.any(not_self7):
                        d_km7 = haversine_km(qlat, qlon, lat7[not_self7], lon7[not_self7])
                        v_cand7 = val7[not_self7]
                        order7 = np.argsort(d_km7)[:k_neighbors]
                        w7 = 1.0 / np.maximum(1.0, d_km7[order7])
                        n7_per_m[code][row_i] = float(np.sum(w7 * v_cand7[order7]) / np.sum(w7))

    # Prior-weighted composite across available live models (matching tp07/data/loader.py:581-593)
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


def build_live_wide_for_scoring(
    raw_forecasts_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    history_df: pd.DataFrame,
    d6_df: pd.DataFrame,
    pm_elev_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build exact TP-0.7/Fair-Cal wide slot table from live raw NWP forecasts (`AIFS`, `IFS`, `GFS` + GFS aux)."""
    ok_raw = raw_forecasts_df.loc[
        (raw_forecasts_df["missing_reason"] == "ok")
        & (raw_forecasts_df["model_name"].isin(LIVE_RAW_TO_TP06_SHORT.keys()))
    ].copy()
    if len(ok_raw) == 0:
        raise ValueError("No valid raw NWP rows available to build live scoring panel")

    ok_raw["forecast_init_time"] = to_utc_ns(ok_raw["forecast_init_time_utc"])
    ok_raw["forecast_valid_time"] = to_utc_ns(ok_raw["forecast_valid_time_utc"])
    ok_raw["forecast_lead_hours"] = pd.to_numeric(ok_raw["forecast_lead_hours"]).astype(np.int16)
    ok_raw["_short"] = ok_raw["model_name"].map(LIVE_RAW_TO_TP06_SHORT)

    slot_cols = ["station_id", "forecast_init_time", "forecast_lead_hours", "forecast_valid_time"]
    slots = (
        ok_raw[slot_cols]
        .drop_duplicates()
        .sort_values(slot_cols)
        .reset_index(drop=True)
    )

    stn_meta = stations_df[["station_id", "latitude", "longitude", "station_elev_m"]].drop_duplicates("station_id")
    wide = slots.merge(stn_meta, on="station_id", how="left")
    wide["observation_value"] = np.nan  # Live obs NEVER enters query rows!
    h9_set = set(HOLDOUT_9_IDS)
    wide["split"] = np.where(wide["station_id"].isin(h9_set), "holdout_test", "live_eval")

    # Pivot per-model forecasts across all 15 TP06_MODEL_ORDER columns
    piv_fc = ok_raw.pivot_table(index=slot_cols, columns="_short", values="forecast_t2m_c", aggfunc="first")
    slot_idx = pd.MultiIndex.from_frame(wide[slot_cols])
    piv_fc = piv_fc.reindex(index=slot_idx, columns=list(TP06_MODEL_ORDER))

    # Lookup model_grid_elevation_m, grid_offset_km, dem30_minus_model_elev_m from per_model_elevation_diff
    pm_lookup = pm_elev_df.set_index(["entity_id", "model_name"])
    sids_list = wide["station_id"].astype(str).tolist()
    stn_elev = wide["station_elev_m"].to_numpy(dtype=np.float64)

    fc_mat = piv_fc.to_numpy(dtype=np.float64)
    fc_avail = np.isfinite(fc_mat)
    dz_mat = np.full_like(fc_mat, np.nan, dtype=np.float64)
    go_mat = np.full_like(fc_mat, np.nan, dtype=np.float64)
    dm_mat = np.full_like(fc_mat, np.nan, dtype=np.float64)

    for j, code in enumerate(TP06_MODEL_ORDER):
        wide[f"fc_{code}"] = fc_mat[:, j]
        pm_key = TP06_SHORT_TO_PER_MODEL_KEY.get(code)
        me_arr = np.full(len(wide), np.nan, dtype=np.float64)
        if pm_key is not None:
            for i, sid in enumerate(sids_list):
                if (sid, pm_key) in pm_lookup.index:
                    row_pm = pm_lookup.loc[(sid, pm_key)]
                    if isinstance(row_pm, pd.DataFrame):
                        row_pm = row_pm.iloc[0]
                    me_arr[i] = float(row_pm["model_grid_elevation_m"])
                    go_mat[i, j] = float(row_pm["grid_offset_km"])
                    dm_mat[i, j] = float(row_pm["dem30_minus_model_elev_m"])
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

    # Attach live GFS Block-A surface aux (fc_rh_pct, fc_cloud_pct, fc_wind_ms)
    gfs_aux = ok_raw.loc[
        ok_raw["model_name"] == "noaa_gfs",
        [*slot_cols, "fc_rh_pct", "fc_cloud_pct", "fc_wind_ms"],
    ].drop_duplicates(subset=slot_cols)
    wide = wide.merge(gfs_aux, on=slot_cols, how="left")

    # Join all 44 D6_STATIC_44_COLS
    wide = wide.merge(d6_df, on="station_id", how="left")

    # Build station coordinate map (master + live stations) for causal D8_DETRENDED_4
    master = pd.read_csv(MASTER_STATIONS_CSV_PATH, usecols=["station_id", "latitude", "longitude"])
    coord_map: dict[str, tuple[float, float]] = {
        str(r["station_id"]): (float(r["latitude"]), float(r["longitude"]))
        for _, r in master.iterrows()
        if pd.notna(r["latitude"]) and pd.notna(r["longitude"])
    }
    for _, r in stn_meta.iterrows():
        if pd.notna(r["latitude"]) and pd.notna(r["longitude"]):
            coord_map[str(r["station_id"])] = (float(r["latitude"]), float(r["longitude"]))

    d8_df = compute_causal_d8_detrended_for_live(wide, history_df, coord_map)
    for col in D8_DETRENDED_4:
        wide[col] = d8_df[col].to_numpy(dtype=np.float64)

    return wide.reset_index(drop=True)


def score_live_fair_cal_and_tp07(
    live_wide: pd.DataFrame,
    history_df: pd.DataFrame,
    *,
    frozen_model: TP07DualHeadModel | None = None,
    frozen_prior: AdaptiveLapsePrior | None = None,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> pd.DataFrame:
    """Compute leak-free Fair-Cal single models (`T2`, `T3a`, `T4a/b`) and Frozen `TP-0.7` on `live_wide`."""
    enforce_pure_cpu(max_threads=max_threads)
    prior = frozen_prior or load_frozen_adaptive_lapse_prior(FROZEN_PRIOR_PATH, verify_sha256=True)
    model = frozen_model or TP07DualHeadModel.load(FROZEN_MODEL_DIR, verify_sha256=True, num_threads=max_threads)

    # 1. Fair-Cal T2 + T3a (`lag=14d, hl=21.0, alpha_k=3.0`) + Zero-ML T4a/T4b via combined causal panel
    q_work = live_wide.copy()
    q_work["_m4_is_query"] = True
    h_work = history_df.copy()
    h_work["_m4_is_query"] = False
    comb = pd.concat([h_work, q_work], axis=0, ignore_index=True)
    q_mask = comb["_m4_is_query"].to_numpy(dtype=bool)

    y_prior_adapt, adj_mat, _gamma_mat = apply_adaptive_lapse_tier_t2(
        comb,
        prior,
        model_order=TP06_MODEL_ORDER,
        use_weather_aux=True,
    )

    ewma_in = comb[
        [
            "station_id",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "observation_value",
            "split",
        ]
    ].copy()
    idx_map = {code: j for j, code in enumerate(TP06_MODEL_ORDER)}
    big3_cols = [f"adj_{c}" for c in BIG3_MODELS]
    for code in BIG3_MODELS:
        ewma_in[f"adj_{code}"] = adj_mat[:, idx_map[code]]

    ewma_res = compute_ewma_history(
        ewma_in,
        big3_cols,
        half_life_days=EWMA_HALF_LIFE_DAYS,
        lag_days=EWMA_LAG_DAYS,
        max_window_days=None,
        err_clip=EWMA_ERR_CLIP,
        alpha_k=EWMA_ALPHA_K,
        conf_k=EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        excluded_stations=None,
        auto_lock_holdout_and_aws=True,
    )

    out = live_wide[["station_id", "forecast_init_time", "forecast_lead_hours", "forecast_valid_time"]].copy()
    out["fair_prior_adapt_all"] = y_prior_adapt[q_mask]

    t3a_big3: dict[str, np.ndarray] = {}
    for k_idx, code in enumerate(BIG3_MODELS):
        j_m = idx_map[code]
        adj_q = adj_mat[q_mask, j_m]
        neff_q = ewma_res["n_eff"][q_mask, k_idx]
        bias_q = ewma_res["ewma_bias"][q_mask, k_idx]
        alpha_q = ewma_res["alpha"][q_mask, k_idx]
        has_h = (neff_q > 0.0) & np.isfinite(bias_q)
        corr = np.where(has_h, alpha_q * np.where(has_h, bias_q, 0.0), 0.0)
        t3a_q = np.where(np.isfinite(adj_q), adj_q - corr, np.nan)

        lc = code.lower()
        out[f"fair_cal_t2_{lc}"] = adj_q
        out[f"fair_cal_{lc}_t3a"] = t3a_q
        out[f"fair_cal_{lc}_neff"] = neff_q
        t3a_big3[code] = t3a_q

    all3_fin = np.isfinite(t3a_big3["AIFS"]) & np.isfinite(t3a_big3["IFS"]) & np.isfinite(t3a_big3["GFS"])
    out["fair_cal_eqw_big3_t4a"] = np.where(
        all3_fin,
        (t3a_big3["AIFS"] + t3a_big3["IFS"] + t3a_big3["GFS"]) / 3.0,
        np.nan,
    )
    w_a, w_i, w_g = (
        float(TP06_PRIOR_WEIGHTS["AIFS"]),
        float(TP06_PRIOR_WEIGHTS["IFS"]),
        float(TP06_PRIOR_WEIGHTS["GFS"]),
    )
    out["fair_cal_priorw_big3_t4b"] = np.where(
        all3_fin,
        (w_a * t3a_big3["AIFS"] + w_i * t3a_big3["IFS"] + w_g * t3a_big3["GFS"]) / (w_a + w_i + w_g),
        np.nan,
    )

    # 2. Frozen TP-0.7 (`tp07_round1_frozen`)
    comp = model.predict_components(live_wide, history_df=history_df)
    out["tp07_round1_frozen"] = comp["y_hat"].to_numpy(dtype=np.float64)
    out["tp07_y_cold"] = comp["y_cold"].to_numpy(dtype=np.float64)
    out["tp07_y_prior_adapt"] = comp["y_prior_adapt"].to_numpy(dtype=np.float64)
    out["tp07_n_eff"] = comp["n_eff"].to_numpy(dtype=np.float64)
    out["tp07_gate"] = comp["gate"].to_numpy(dtype=np.float64)

    return out.reset_index(drop=True)


def run_live_anti_leakage_canaries(
    raw_forecasts_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    history_df: pd.DataFrame,
    d6_df: pd.DataFrame,
    pm_elev_df: pd.DataFrame,
    live_obs_df: pd.DataFrame,
    base_scored_df: pd.DataFrame,
    *,
    frozen_model: TP07DualHeadModel,
    frozen_prior: AdaptiveLapsePrior,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> dict[str, Any]:
    """Run live `+9999°C` holdout canary, future-obs canary, and `HOLDOUT_9` cold-start identity check."""
    target_cols = [
        "fair_cal_t2_aifs",
        "fair_cal_t2_ifs",
        "fair_cal_t2_gfs",
        "fair_cal_aifs_t3a",
        "fair_cal_ifs_t3a",
        "fair_cal_gfs_t3a",
        "fair_cal_priorw_big3_t4b",
        "tp07_round1_frozen",
        "tp07_y_cold",
        "tp07_n_eff",
        "tp07_gate",
    ]

    # Use 18-month active window (>= 2025-07-01: all 9 HOLDOUT_9 stations, >1,500 holdout obs,
    # 100% of 30d D8 donors & 21d EWMA active window) so canary diffs run in ~12s under CPU contention
    # while production scoring & M4-AL-03 run on the full 108,858-row history_df.
    recent_cut = to_utc_ns(pd.Series(["2025-07-01T00:00:00Z"])).iloc[0]
    h_recent = history_df.loc[to_utc_ns(history_df["forecast_valid_time"]) >= recent_cut].copy().reset_index(drop=True)
    wide_recent = build_live_wide_for_scoring(raw_forecasts_df, stations_df, h_recent, d6_df, pm_elev_df)
    base_recent = score_live_fair_cal_and_tp07(
        wide_recent,
        h_recent,
        frozen_model=frozen_model,
        frozen_prior=frozen_prior,
        max_threads=max_threads,
    )

    # Canary 1: M4-AL-01 — Perturb ALL finite HOLDOUT_9 observations in h_recent by +9999.0°C
    h_mut = h_recent.copy(deep=True)
    h_sids = h_mut["station_id"].astype(str)
    h9_mask = h_sids.isin(set(HOLDOUT_9_IDS)).to_numpy(dtype=bool)
    h_obs = pd.to_numeric(h_mut["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
    fin_h9 = h9_mask & np.isfinite(h_obs)
    n_h9_mut = int(np.sum(fin_h9))
    if n_h9_mut == 0:
        raise AssertionError("Vacuous M4-AL-01 canary: 0 finite HOLDOUT_9 observations found in history window")
    h_mut.loc[fin_h9, "observation_value"] = h_obs[fin_h9] + 9999.0

    wide_h9_mut = build_live_wide_for_scoring(raw_forecasts_df, stations_df, h_mut, d6_df, pm_elev_df)
    scored_h9_mut = score_live_fair_cal_and_tp07(
        wide_h9_mut,
        h_mut,
        frozen_model=frozen_model,
        frozen_prior=frozen_prior,
        max_threads=max_threads,
    )
    ok1, diff1, nan1, chk1, viol1, per_col1 = _compare_outputs(
        base_recent, scored_h9_mut, target_cols=target_cols, tol=0.0
    )
    c1 = CanaryResult(
        canary_id="M4-AL-01_holdout_9999",
        passed=ok1,
        max_abs_diff=diff1,
        checked_rows=chk1,
        mutated_rows=n_h9_mut,
        nan_mask_identical=nan1,
        violations=tuple(viol1),
        metrics={"delta_c": 9999.0, "history_window_start_utc": "2025-07-01T00:00:00Z", "per_col_max_abs_diff": per_col1},
    )
    c1.raise_if_failed()

    # Canary 2: M4-AL-02 — Perturb future observations (`valid > 2026-12-24 00Z`) by +9999.0°C
    # Evaluate all live slots with `init <= 2026-12-24 00Z` (which target `24 12Z, 25 00Z, 25 12Z`)!
    t_cut = to_utc_ns(pd.Series(["2026-12-24T00:00:00Z"])).iloc[0]
    wide_fut = wide_recent.copy(deep=True)
    obs_lookup = live_obs_df[["station_id", "valid_time_utc", "obs_t2m_c"]].copy()
    obs_lookup["forecast_valid_time"] = to_utc_ns(obs_lookup["valid_time_utc"])
    obs_map = obs_lookup.set_index(["station_id", "forecast_valid_time"])["obs_t2m_c"].to_dict()

    fut_obs_vals = np.full(len(wide_fut), np.nan, dtype=np.float64)
    n_fut_mut = 0
    for idx_r, row in wide_fut.iterrows():
        vts = row["forecast_valid_time"]
        key = (str(row["station_id"]), vts)
        if vts > t_cut and key in obs_map and np.isfinite(obs_map[key]):
            fut_obs_vals[idx_r] = float(obs_map[key]) + 9999.0
            n_fut_mut += 1
    if n_fut_mut == 0:
        raise AssertionError("Vacuous M4-AL-02 future-obs canary: 0 future live observations mutated")
    wide_fut["observation_value"] = fut_obs_vals

    scored_fut_mut = score_live_fair_cal_and_tp07(
        wide_fut,
        h_recent,
        frozen_model=frozen_model,
        frozen_prior=frozen_prior,
        max_threads=max_threads,
    )
    eval_mask = (to_utc_ns(base_recent["forecast_init_time"]) <= t_cut).to_numpy(dtype=bool)
    ok2, diff2, nan2, chk2, viol2, per_col2 = _compare_outputs(
        base_recent, scored_fut_mut, target_cols=target_cols, evaluate_mask=eval_mask, tol=0.0
    )
    c2 = CanaryResult(
        canary_id="M4-AL-02_future_obs_9999",
        passed=ok2,
        max_abs_diff=diff2,
        checked_rows=chk2,
        mutated_rows=n_fut_mut,
        nan_mask_identical=nan2,
        violations=tuple(viol2),
        metrics={"t_cut_utc": "2026-12-24T00:00:00Z", "delta_c": 9999.0, "per_col_max_abs_diff": per_col2},
    )
    c2.raise_if_failed()

    # Canary 3: M4-AL-03 — Exact HOLDOUT_9 cold-start identity on live production output
    h9_live = base_scored_df.loc[base_scored_df["station_id"].isin(set(HOLDOUT_9_IDS))].copy()
    max_neff = float(np.nanmax(h9_live["tp07_n_eff"].to_numpy(dtype=np.float64))) if len(h9_live) else float("inf")
    max_gate = float(np.nanmax(h9_live["tp07_gate"].to_numpy(dtype=np.float64))) if len(h9_live) else float("inf")
    max_cold_diff = (
        float(np.nanmax(np.abs(h9_live["tp07_round1_frozen"] - h9_live["tp07_y_cold"])))
        if len(h9_live)
        else float("inf")
    )
    max_fc_neff = max(
        float(np.nanmax(h9_live[f"fair_cal_{m.lower()}_neff"].to_numpy(dtype=np.float64)))
        for m in BIG3_MODELS
    ) if len(h9_live) else float("inf")

    c3_pass = (
        len(h9_live) > 0
        and max_neff == 0.0
        and max_gate == 0.0
        and max_cold_diff == 0.0
        and max_fc_neff == 0.0
    )
    c3 = CanaryResult(
        canary_id="M4-AL-03_holdout_cold_identity",
        passed=c3_pass,
        max_abs_diff=max(max_neff, max_gate, max_cold_diff, max_fc_neff),
        checked_rows=int(len(h9_live)),
        mutated_rows=0,
        nan_mask_identical=True,
        violations=() if c3_pass else (f"HOLDOUT_9 leaked history: neff={max_neff}, gate={max_gate}, diff={max_cold_diff}",),
        metrics={
            "holdout_9_rows_checked": int(len(h9_live)),
            "holdout_9_unique_stations": int(h9_live["station_id"].nunique()),
            "max_tp07_n_eff": max_neff,
            "max_tp07_gate": max_gate,
            "max_abs_yhat_minus_ycold": max_cold_diff,
            "max_fair_cal_n_eff": max_fc_neff,
        },
    )
    c3.raise_if_failed()

    return {
        "all_passed": bool(c1.passed and c2.passed and c3.passed),
        "M4-AL-01_holdout_9999": c1.to_dict(),
        "M4-AL-02_future_obs_9999": c2.to_dict(),
        "M4-AL-03_holdout_cold_identity": c3.to_dict(),
    }


__all__ = [
    "LEGACY_LIVE_OBS_PATH",
    "LIVE_RAW_TO_TP06_SHORT",
    "build_live_wide_for_scoring",
    "build_m4_station_universe",
    "compute_causal_d8_detrended_for_live",
    "load_d6_and_model_elev_tables",
    "run_live_anti_leakage_canaries",
    "score_live_fair_cal_and_tp07",
]
