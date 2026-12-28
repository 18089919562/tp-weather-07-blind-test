"""Causal, in-memory TP-0.8 input panels.

Each call scores one init and cutoff. Panel builders return (frame, report).
Only rows marked is_query are predictions. The remaining rows are unlabeled
with respect to the current cycle and supply strictly past station history.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import pandas as pd

from path_clite_v2.extrema import (
    aggregate_24h_forecast_extrema,
    clamp_wind_non_negative,
    required_extrema_substeps_for_model,
)
from path_clite_v2.feature_bridge import (
    LIVE_RAW_TO_TP06_CODE,
    LIVE_TP06_CODES,
    TP06_CODE_TO_PM_KEY,
    SeedBundle,
    _pivot_live_raw_to_tp06_wide_core,
    compute_causal_d8_detrended_v2,
)
from path_clite_v2.schemas import (
    CUTOFF_MODES,
    LIVE_OBS_FORBIDDEN_LEAD_COLS,
    WALLCLOCK_VERIFIED_WINDOW_S,
    Arrival,
    combine_arrivals,
    forecast_group_arrival,
    is_hard_cold_start_station,
    to_utc_ns,
)
from tp08_extvars.anti_leakage import CLEAN_EXTREMA_D6_41_COLS
from tp08_extvars.data_loaders import WIND_ATMOS_AUX_COLS, WIND_D6_COLS
from tp08_extvars.tmax_tmin_model import EXTRA_AUX
from tp08_t2m.constants import D6_STATIC_41_CLEAN_COLS, D8_DETRENDED_DYNAMIC_3

STRICT = "prospective_strict"
VERIFIED = "live_wallclock_verified"
WIND_LEADS = (12, 24, 48, 72, 120, 168)
EXTREMA_LEADS = {0: (24, 48, 72), 12: (36, 60, 84)}
_EXT_MODELS = ("IFS", "AIFS", "GFS")
_WIND_MODELS = (*_EXT_MODELS, "AI_GFS")
_UTC_INIT = "forecast_init_time_utc"
_UTC_VALID = "forecast_valid_time_utc"
_LEAD = "forecast_lead_hours"
_SLOT = ["station_id", "forecast_init_time", _LEAD]
_LATENCY = pd.Timedelta(hours=3)
_NAT_NS = pd.NaT.value
_INT64_MIN = np.iinfo(np.int64).min
_INT64_MAX = np.iinfo(np.int64).max
_WALLCLOCK_MIN_LAG_NS = 120_000_000_000  # -120s lower clock-skew tolerance
_WALLCLOCK_MAX_LAG_NS = int(round(WALLCLOCK_VERIFIED_WINDOW_S * 1_000_000_000))  # +3600s


def _valid_strict_window_ns(
    eff_ns: np.ndarray, lm_ns: np.ndarray, seen_ns: np.ndarray, cut_ns: int,
) -> np.ndarray:
    """Overflow-free exact int64 ns check: finite clocks, eff == max(lm, seen) <= cut, -120s <= seen - lm <= 3600s."""
    finite = (eff_ns != _NAT_NS) & (lm_ns != _NAT_NS) & (seen_ns != _NAT_NS)
    eff_ok = eff_ns == np.maximum(lm_ns, seen_ns)
    lo_ok = (lm_ns <= _INT64_MIN + _WALLCLOCK_MIN_LAG_NS) | (
        seen_ns >= np.maximum(lm_ns, _INT64_MIN + _WALLCLOCK_MIN_LAG_NS) - _WALLCLOCK_MIN_LAG_NS
    )
    hi_ok = (lm_ns >= _INT64_MAX - _WALLCLOCK_MAX_LAG_NS) | (
        seen_ns <= np.minimum(lm_ns, _INT64_MAX - _WALLCLOCK_MAX_LAG_NS) + _WALLCLOCK_MAX_LAG_NS
    )
    return finite & eff_ok & (eff_ns <= cut_ns) & lo_ok & hi_ok
_T2M_EXTRA = (
    "d5_ims_snow_binary", "d5_ims_snow_cover_frac_5km", "d5_ims_snow_change_rate_3d",
    "d5_ims_snow_duration_days", "d5_modis_surface_albedo", "d5_modis_albedo_freshness_w",
    "d7_gfs_pblh_m", "d7_gfs_inv_strength_c", "d7_gfs_n2_stability_s2",
    "d7_gfs_lapse_rate_c_km", "d7_gfs_thermal_adv_k_day", "d7_gfs_surface_pressure_hpa",
    "d7_gfs_skt_minus_t2m_c", "d7_gfs_inv_strength_sfc_c", "d7_gfs_u500_ms",
    "d7_gfs_v500_ms", "d7_gfs_wspd500_ms", "d7_gfs_omega500_pas",
)
_MEASUREMENTS = {
    "t2m": ("forecast_t2m_c",),
    "aux": ("fc_rh_pct", "fc_cloud_pct", "fc_sp_hpa"),
    "wind": ("fc_wind_ms", "fc_wind_raw_ms", "fc_u10_ms", "fc_v10_ms"),
    "extrema": ("fc_tmax_c", "fc_tmin_c"),
}


def _times(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df:
        return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    return to_utc_ns(df[col])


def _numbers(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df:
        return pd.Series(np.nan, index=df.index)
    v = pd.to_numeric(df[col], errors="coerce").astype(float)
    return v.where(np.isfinite(v))


def _limit(init_utc, cutoff_utc, lag_days=0) -> pd.Timestamp:
    init, cut = to_utc_ns(init_utc), to_utc_ns(cutoff_utc)
    if pd.isna(init) or pd.isna(cut) or lag_days < 0:
        raise ValueError("A valid init, cutoff and non-negative history lag are required")
    return min(init, cut) - pd.Timedelta(int(lag_days * 86_400_000_000_000), unit="ns")


def _cycle(admitted_df, init_utc, cutoff_utc, mode):
    if mode not in CUTOFF_MODES:
        raise ValueError(f"Unknown cutoff mode {mode!r}")
    if init_utc is None:
        inits = _times(admitted_df, _UTC_INIT).dropna().unique()
        if len(inits) != 1:
            raise ValueError("Supply init_utc for a missing or ambiguous cycle")
        init_utc = inits[0]
    init, cut = to_utc_ns(init_utc), to_utc_ns(cutoff_utc)
    _limit(init, cut)
    return init, cut


def _check_obs(obs: pd.DataFrame | None) -> None:
    if obs is not None and (bad := LIVE_OBS_FORBIDDEN_LEAD_COLS.intersection(obs.columns)):
        raise ValueError(f"live_obs_df contains forbidden lead cols: {sorted(bad)}")


def _split(stations: pd.Series) -> np.ndarray:
    return np.where(stations.str.startswith("RES_"), "research_aws",
                    np.where(stations.map(is_hard_cold_start_station).astype(bool), "holdout_test", "test"))


def _report(query: pd.DataFrame, columns: Sequence[str]) -> dict[str, Any]:
    rates = {c: float(query[c].isna().mean()) if len(query) and c in query else 1.0 for c in columns}
    return {"missing_columns": [c for c, rate in rates.items() if rate == 1.],
            "missing_rate": rates, "degradation_policy": "explicit_nan"}


def _arrival_fields(arrival: Arrival) -> dict[str, Any]:
    eff, lm, seen, tier = arrival
    return dict(max_input_effective_avail_utc=eff, effective_avail_utc=eff,
                upstream_last_modified_utc=lm, wall_clock_first_seen_utc=seen,
                availability_tier=tier, fc_available_time=eff, forecast_available_time=eff)


def compute_gated_gfs_sp_tendency(
    fc_sp_hpa, d7_sp_hpa, aux_arrival: Arrival | None, *,
    cutoff_utc, d7_available_utc, causal_limit, cutoff_mode: str = STRICT,
) -> float:
    """Pressure difference needs both independently timed operands."""
    if aux_arrival is None or cutoff_mode not in CUTOFF_MODES:
        return np.nan
    if aux_arrival[3] == "live_unavailable":
        return np.nan
    if cutoff_mode == STRICT and aux_arrival[3] != VERIFIED:
        return np.nan
    cut, limit, d7 = map(to_utc_ns, (cutoff_utc, causal_limit, d7_available_utc))
    if pd.isna(cut) or pd.isna(limit) or pd.isna(d7) or d7 > limit:
        return np.nan
    if cutoff_mode == STRICT:
        eff_ts, lm_ts, seen_ts = map(to_utc_ns, aux_arrival[:3])
        if any(pd.isna(t) for t in (eff_ts, lm_ts, seen_ts)):
            return np.nan
        if not bool(_valid_strict_window_ns(
            np.array([eff_ts.value], dtype=np.int64),
            np.array([lm_ts.value], dtype=np.int64),
            np.array([seen_ts.value], dtype=np.int64),
            int(cut.value),
        )[0]):
            return np.nan
    else:
        lm_ts = to_utc_ns(aux_arrival[1])
        if pd.isna(lm_ts) or lm_ts > cut:
            return np.nan
    try:
        diff = float(fc_sp_hpa) - float(d7_sp_hpa)
    except (TypeError, ValueError):
        return np.nan
    return diff if np.isfinite(diff) else np.nan


def _raw(
    df: pd.DataFrame | None, codes: Sequence[str], groups: Sequence[str],
    cut: pd.Timestamp, mode: str, *, init: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Redact inadmissible groups before any pivot, max, clamp or aggregation."""
    if mode not in CUTOFF_MODES:
        raise ValueError(f"Unknown cutoff mode {mode!r}")
    if df is None or df.empty:
        return pd.DataFrame()
    names = [name for name, code in LIVE_RAW_TO_TP06_CODE.items() if code in codes]
    ok = df["model_name"].isin(names) & df["station_id"].notna()
    if "missing_reason" in df:
        ok &= df["missing_reason"].eq("ok")
    if "is_spread" in df:
        ok &= ~df["is_spread"].fillna(False).astype(bool)
    if init is not None:
        ok &= _times(df, _UTC_INIT).eq(init)
    else:
        ok &= (_times(df, _UTC_VALID) <= cut - _LATENCY)
        ok &= ~df["station_id"].astype(str).map(is_hard_cold_start_station).astype(bool)
    out = df.loc[ok].reset_index(drop=True)
    if out.empty:
        return out
    out["station_id"] = out["station_id"].astype(str)
    out["missing_reason"] = "ok"
    out[_UTC_INIT] = _times(out, _UTC_INIT)
    out[_UTC_VALID] = _times(out, _UTC_VALID)
    lead = _numbers(out, _LEAD)
    valid = lead.between(1, 168) & lead.mod(1).eq(0)
    expected = out[_UTC_INIT] + pd.to_timedelta(lead.where(valid), unit="h")
    out = out.loc[valid & out[_UTC_VALID].eq(expected)].copy()
    if out.empty:
        return out
    out[_LEAD] = lead.loc[out.index].astype(int)
    out["_code"] = out.model_name.map(LIVE_RAW_TO_TP06_CODE)
    row_tier = out.get("availability_tier", pd.Series(None, index=out.index, dtype=object))
    row_unavail = row_tier.eq("live_unavailable").fillna(False)
    cut_ns = int(cut.value)
    for group in groups:
        # Never infer aux/wind/extrema clocks from a temperature or row clock.
        keys = [f"{group}_{s}" for s in ("effective_avail_utc", "upstream_lm_utc", "first_seen_utc")]
        tier_key = f"{group}_availability_tier"
        if group == "t2m" and not any(k in out for k in (*keys, tier_key)):
            for k, source in zip((*keys, tier_key), ("effective_avail_utc", "upstream_last_modified_utc",
                                                     "wall_clock_first_seen_utc", "availability_tier")):
                if source in out:
                    out[k] = out[source]
        eff, lm, seen = (_times(out, k) for k in keys)
        tier = out.get(tier_key, pd.Series(None, index=out.index, dtype=object))
        if mode == STRICT:
            strict_ok = pd.Series(
                _valid_strict_window_ns(eff.array.asi8, lm.array.asi8, seen.array.asi8, cut_ns),
                index=out.index,
            )
            passed = strict_ok & tier.eq(VERIFIED) & ~row_unavail
        else:
            passed = lm.notna() & (lm <= cut) & ~tier.eq("live_unavailable") & ~row_unavail
        for key, times in zip(keys, (eff, lm, seen)):
            out[key] = times.where(passed)
        out[tier_key] = tier.where(passed)
        if group == "aux":
            passed &= out["_code"].eq("GFS")
        for col in _MEASUREMENTS[group]:
            out[col] = _numbers(out, col).where(passed)
    if "wind" in groups:
        out, _ = clamp_wind_non_negative(out)
    # Live ledger keys are unique. Never mix a value and a clock from duplicate rows.
    return out.drop_duplicates(["station_id", _UTC_INIT, _LEAD, "model_name"], keep="first")


def _obs(obs: pd.DataFrame, limit: pd.Timestamp, kind: str, mode: str) -> pd.DataFrame:
    """Select the most recent usable report per station and physical valid time."""
    valid = _times(obs, "valid_time_utc")
    seen = _times(obs, "obs_first_seen_utc")
    if kind == "t2m" and mode != STRICT and "obs_first_seen_utc" not in obs:
        seen = valid
    good = valid.notna() & seen.notna() & obs.station_id.notna()
    good &= ~obs.station_id.astype(str).map(is_hard_cold_start_station).astype(bool)
    available = np.maximum((valid + _LATENCY).array.asi8, seen.array.asi8)
    good &= available <= limit.value
    out = pd.DataFrame(dict(station_id=obs.station_id.astype(str), forecast_valid_time=valid,
                            obs_first_seen_utc=seen))
    if kind == "t2m":
        value = _numbers(obs, "obs_t2m_c")
        reconciled = _numbers(obs, "obs_reconciled_ghcnh_c")
        stamp = _times(obs, "obs_reconciled_utc")
        use = reconciled.notna() & stamp.notna() & (stamp <= limit)
        out["observation_value"] = value.where(~use, reconciled)
        available = np.where(use, np.maximum(available, stamp.array.asi8), available)
        good &= out.observation_value.notna()
    elif kind == "wind":
        out["obs_wind_ms"] = _numbers(obs, "obs_wind_ms")
        good &= out.obs_wind_ms.ge(0)
    else:
        good &= valid.eq(valid.dt.normalize()) & _numbers(obs, "obs_extrema_window_hours").eq(24)
        good &= obs.get("obs_extrema_qc_flag", pd.Series(index=obs.index, dtype=object)).eq("pass")
        for var in ("tmax", "tmin"):
            out[f"obs_{var}_official"] = _numbers(obs, f"obs_{var}_24h_c")
        good &= out.obs_tmax_official.notna() | out.obs_tmin_official.notna()
    out["obs_available_time"] = pd.to_datetime(available, unit="ns", utc=True)
    return (out.loc[good].sort_values("obs_available_time", kind="stable")
            .drop_duplicates(["station_id", "forecast_valid_time"], keep="last"))


def _causal(df: pd.DataFrame, limit: pd.Timestamp) -> pd.DataFrame:
    clocks = np.column_stack([_times(df, c).array.asi8 for c in
                              ("forecast_valid_time", "obs_available_time", "fc_available_time")])
    keep = (clocks != pd.NaT.value).all(axis=1) & (clocks.max(axis=1) <= limit.value)
    keep &= ~df.station_id.astype(str).map(is_hard_cold_start_station).astype(bool).to_numpy()
    if "split" in df:
        keep &= ~df.split.isin(["holdout_test", "research_aws"]).to_numpy()
    return df.loc[keep].reset_index(drop=True)


def _pivot(raw: pd.DataFrame, seed: SeedBundle) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    pm = seed.pm_elev_df.reindex(columns=["entity_id", "model_name", "model_grid_elevation_m",
                                         "grid_offset_km", "dem30_minus_model_elev_m"])
    stations = seed.stations_df.reindex(columns=["station_id", "latitude", "longitude", "station_elev_m"])
    wide = _pivot_live_raw_to_tp06_wide_core(raw, stations, pm)
    used = wide[[f"fc_{c}" for c in LIVE_TP06_CODES]].notna().any(axis=1)
    return wide.loc[used].reset_index(drop=True)


def _static(df: pd.DataFrame, seed: SeedBundle, cols: Sequence[str]) -> pd.DataFrame:
    static = seed.d6_static_df.reindex(columns=["station_id", *cols]).drop_duplicates("station_id")
    return df.drop(columns=list(cols), errors="ignore").merge(static, on="station_id", how="left", validate="m:1")


def build_tp08_causal_t2m_history(
    seed_bundle: SeedBundle, *, init_utc=None, cutoff_utc=None, max_query_init_utc=None,
    live_forecasts_df: pd.DataFrame | None = None, live_obs_df: pd.DataFrame | None = None,
    cutoff_mode: str = STRICT, lag_days: int = 0,
) -> pd.DataFrame:
    """Map archive and live clocks separately, then apply one exact admission rule."""
    _check_obs(live_obs_df)
    init = init_utc if init_utc is not None else max_query_init_utc
    limit = _limit(init, init if cutoff_utc is None else cutoff_utc, lag_days)
    archive = seed_bundle.history_seed_df.copy()
    for c in ("forecast_init_time", "forecast_valid_time"):
        archive[c] = _times(archive, c)
    archive["obs_available_time"] = archive.forecast_valid_time + _LATENCY
    archive["fc_available_time"] = archive.forecast_init_time
    archive["donor_source"] = "seed_archive_frozen"
    parts = [archive]
    if live_obs_df is not None and not live_obs_df.empty:
        reports = _obs(live_obs_df, limit, "t2m", cutoff_mode)
        if not reports.empty:
            raw = _raw(live_forecasts_df, LIVE_TP06_CODES, ("t2m", "aux", "wind"), limit, cutoff_mode)
            past = _pivot(raw, seed_bundle)
            if not past.empty:
                past = past.drop(columns="observation_value").merge(
                    reports, on=["station_id", "forecast_valid_time"], validate="m:1")
                past["fc_available_time"] = _times(past, "_tp06_max_eff_avail_utc")
                past["donor_source"] = "live_paired"
                parts.append(past)
    history = pd.concat(parts, ignore_index=True)
    if history.empty:
        return history
    history = _causal(history, limit)
    history = history.loc[_numbers(history, "observation_value").notna()].drop_duplicates(_SLOT, keep="last")
    # No provenance for precomputed spatial residuals in this archive. Derive
    # query D8 from admitted observations only, never reuse cached residuals.
    for col in D8_DETRENDED_DYNAMIC_3:
        history[col] = np.nan
    history["split"] = "test"
    history["is_query"] = False
    return _static(history, seed_bundle, D6_STATIC_41_CLEAN_COLS)


def _timed_features(query, live_wide, limit):
    """Match only within a slot. No inherited weather, labels or spatial errors."""
    if live_wide is not None and not live_wide.empty:
        side = live_wide.copy()
        side["forecast_init_time"] = _times(
            side, "forecast_init_time" if "forecast_init_time" in side else _UTC_INIT)
        cols = [c for c in side if c.startswith(("d5_", "d7_"))]
        query = query.merge(side[[*_SLOT, *cols]], on=_SLOT, how="left", validate="1:1")
    for col in _T2M_EXTRA:
        prefix = ("d5_ims" if col.startswith("d5_ims") else
                  "d5_modis_albedo" if col.startswith("d5_") else "d7_gfs")
        clock = f"{prefix}_avail_time_utc"
        if prefix == "d7_gfs" and clock not in query:
            clock = "d7_available_utc"
        query[col] = _numbers(query, col).where(_times(query, clock) <= limit)
    return query


def _mark_queries(query, cutoff, channel, mode):
    query["split"] = _split(query.station_id)
    query["cutoff_utc"] = cutoff
    query["cutoff_mode"] = mode
    query["cutoff_channel"] = channel
    query[_UTC_INIT] = query.forecast_init_time
    query[_UTC_VALID] = query.forecast_valid_time
    query["is_query"] = True


def build_tp08_t2m_query_frame(
    admitted_df: pd.DataFrame, live_wide: pd.DataFrame | None, seed_bundle: SeedBundle, *,
    cutoff_utc, init_utc=None, cutoff_channel: str = "fast", cutoff_mode: str = STRICT,
    history_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rebuild the slot from admitted measurements, retaining only timed D5/D7 supplements."""
    init, cut = _cycle(admitted_df, init_utc, cutoff_utc, cutoff_mode)
    limit = min(init, cut)
    raw = _raw(admitted_df, LIVE_TP06_CODES, ("t2m", "aux", "wind"), cut, cutoff_mode, init=init)
    query = _pivot(raw, seed_bundle)
    features = (*_T2M_EXTRA, "gfs_sp_tendency_hpa")
    if query.empty:
        return query, _report(query, features)
    query = _timed_features(query, live_wide, limit)
    if query.empty:
        return query, _report(query, features)
    _mark_queries(query, cut, cutoff_channel, cutoff_mode)
    inputs = defaultdict(list)
    pressure = {}
    models = defaultdict(list)
    for row in raw.to_dict("records"):
        key = (row["station_id"], row[_LEAD])
        if np.isfinite(row["forecast_t2m_c"]):
            models[key].append(row["_code"])
            inputs[key].append(forecast_group_arrival(row, "t2m"))
        if row["_code"] == "GFS":
            aux = forecast_group_arrival(row, "aux")
            if np.isfinite(row["fc_rh_pct"]) or np.isfinite(row["fc_cloud_pct"]):
                inputs[key].append(aux)
            if np.isfinite(row["fc_wind_ms"]):
                inputs[key].append(forecast_group_arrival(row, "wind"))
            if np.isfinite(row["fc_sp_hpa"]):
                pressure[key] = (row["fc_sp_hpa"], aux)
    metadata = []
    for row in query.to_dict("records"):
        key = (row["station_id"], row[_LEAD])
        sp, aux = pressure.get(key, (np.nan, None))
        tendency = compute_gated_gfs_sp_tendency(
            sp, row["d7_gfs_surface_pressure_hpa"], aux, cutoff_utc=cut, causal_limit=limit,
            d7_available_utc=row.get("d7_gfs_avail_time_utc", row.get("d7_available_utc")),
            cutoff_mode=cutoff_mode)
        if np.isfinite(tendency):
            inputs[key].append(aux)
        metadata.append(dict(**_arrival_fields(combine_arrivals(inputs[key])),
                             n_models_used=len(models[key]), models_used_csv=",".join(sorted(models[key])),
                             fc_sp_hpa=sp, gfs_sp_tendency_hpa=tendency))
    query = pd.concat([query, pd.DataFrame(metadata)], axis=1)
    query = _static(query, seed_bundle, D6_STATIC_41_CLEAN_COLS)
    hist = pd.DataFrame()
    if history_df is not None and not history_df.empty:
        hist = _causal(history_df, limit)
        # The spatial helper checks this field even on archive rows.
        hist["obs_first_seen_utc"] = hist.obs_available_time
    coords = {str(r.station_id): (r.latitude, r.longitude)
              for r in seed_bundle.stations_df.itertuples()
              if pd.notna(r.latitude) and pd.notna(r.longitude)}
    d8 = compute_causal_d8_detrended_v2(query, hist, coords)
    query = pd.concat([query, d8], axis=1)
    return query, _report(query, features)


def _geometry(df: pd.DataFrame, seed: SeedBundle, kind: str) -> pd.DataFrame:
    wind = kind == "wind"
    st = seed.stations_df.reindex(columns=["station_id", "latitude", "longitude", "station_elev_m"])
    out = df.merge(st.drop_duplicates("station_id"), on="station_id", how="left", validate="m:1")
    out = _static(out, seed, WIND_D6_COLS if wind else CLEAN_EXTREMA_D6_41_COLS)
    pm = seed.pm_elev_df
    for code in (_WIND_MODELS if wind else _EXT_MODELS):
        subset = pm.loc[pm.model_name == TP06_CODE_TO_PM_KEY[code]].drop_duplicates("entity_id").set_index("entity_id")
        out[f"model_elev_{code}"] = out.station_id.map(_numbers(subset, "model_grid_elevation_m"))
        out[f"dz_{code}"] = out[f"model_elev_{code}"] - out.station_elev_m
        if wind and code == "GFS":
            for col in ("grid_offset_km", "dem30_minus_model_elev_m"):
                out[f"d6_{col}"] = out.station_id.map(_numbers(subset, col)).fillna(out[f"d6_{col}"])
    out["d6_dem30_minus_station_elev_m"] = out.d6_dem_30m_elevation_m - out.station_elev_m
    return out


def _wind_slots(raw: pd.DataFrame, leads: Sequence[int]) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    slots = {}
    for row in raw.loc[raw[_LEAD].isin(leads)].to_dict("records"):
        key = (row["station_id"], row[_UTC_INIT], row[_LEAD])
        slot = slots.setdefault(key, {})
        code = row["_code"]
        if np.isfinite(row["fc_wind_ms"]):
            slot[f"w_{code}"] = row["fc_wind_ms"]
            if np.isfinite(row["fc_u10_ms"]) and np.isfinite(row["fc_v10_ms"]):
                slot[f"u10_{code}"], slot[f"v10_{code}"] = row["fc_u10_ms"], row["fc_v10_ms"]
            slot.setdefault("models", []).append(code)
            slot.setdefault("inputs", []).append(forecast_group_arrival(row, "wind"))
        if code == "GFS" and (np.isfinite(row["fc_rh_pct"]) or np.isfinite(row["fc_cloud_pct"])):
            slot.update(fc_rh_pct=row["fc_rh_pct"], fc_cloud_pct=row["fc_cloud_pct"])
            slot.setdefault("inputs", []).append(forecast_group_arrival(row, "aux"))
    rows = []
    for (sid, init, lead), slot in slots.items():
        if not (models := slot.pop("models", [])):
            continue
        slot.update(_arrival_fields(combine_arrivals(slot.pop("inputs"))))
        slot.update(station_id=sid, forecast_init_time=init, forecast_lead_hours=lead,
                    forecast_valid_time=init + pd.Timedelta(hours=lead), init_cycle_utc=init.hour,
                    n_models_used=len(models), models_used_csv=",".join(sorted(models)))
        rows.append(slot)
    panel = pd.DataFrame(rows)
    for col in [*(f"{v}_{code}" for v in ("w", "u10", "v10") for code in _WIND_MODELS),
                *WIND_ATMOS_AUX_COLS, "obs_wind_ms"]:
        if col not in panel:
            panel[col] = np.nan
    return panel


def _native_extrema(raw: pd.DataFrame, leads: Sequence[int]) -> dict:
    """The shared aggregator normally expects IFS 3h through lead 144."""
    native = raw.loc[raw["_code"].isin(["IFS", "GFS"])].copy()
    # Disable the generic pre-aggregated and discrete alternatives.
    native = native.drop(columns=["forecast_t2m_c", "fc_tmax_24h_c", "fc_tmin_24h_c"], errors="ignore")
    agg = aggregate_24h_forecast_extrema(native, target_leads=leads, include_arrival_components=True)
    by_slot = {}
    for r in agg.to_dict("records"):
        code = LIVE_RAW_TO_TP06_CODE[r["model_name"]]
        method = r["extrema_method"]
        if method != "native_6h_agg_24h" and not (code == "IFS" and method == "native_3h_agg_24h"):
            continue
        key = (r["station_id"], r[_UTC_INIT], r[_LEAD], code)
        arrival = (r["max_input_effective_avail_utc"], r["upstream_last_modified_utc"],
                   r["wall_clock_first_seen_utc"], r["availability_tier"])
        by_slot[key] = (r["fc_tmax_24h_c"], r["fc_tmin_24h_c"], method, arrival)
    return by_slot


def _daily_slots(raw: pd.DataFrame, leads: Sequence[int]) -> pd.DataFrame:
    if raw.empty or not leads:
        return pd.DataFrame()
    native = _native_extrema(raw, leads)
    grouped = defaultdict(dict)
    for r in raw.to_dict("records"):
        grouped[(r["station_id"], r[_UTC_INIT])][r["_code"], r[_LEAD]] = r
    rows = []
    for (sid, init), records in grouped.items():
        for lead in EXTREMA_LEADS.get(init.hour, ()):
            if lead not in leads:
                continue
            end = init + pd.Timedelta(hours=lead)
            if end != end.normalize():
                continue
            steps = required_extrema_substeps_for_model("noaa_gfs", [lead])
            slot = dict(station_id=sid, forecast_init_time=init, forecast_lead_hours=lead,
                        forecast_valid_time=end, obs_valid_end_utc=end,
                        target_date_utc=end - pd.Timedelta(days=1), init_cycle_utc=init.hour,
                        forecast_day=(lead - init.hour) // 24, lead_h_end=lead)
            inputs, models = [], []
            for code in _EXT_MODELS:
                primary = native.get((sid, init, lead, code))
                blocks = [records.get((code, step), {}) for step in steps]
                path = [r.get("forecast_t2m_c", np.nan) for r in blocks]
                if np.isfinite(path).all():
                    for hour, temp in zip(("06", "12", "18", "24"), path):
                        slot[f"fc_t2m_{hour}z_{code}"] = temp
                    times = [forecast_group_arrival(r, "t2m") for r in blocks]
                    if code == "AIFS":
                        primary = (max(path), min(path), "discrete_6h_t2m_maxmin", combine_arrivals(times))
                    else:
                        slot[f"fc_tmax4_{code}"] = max(path)
                        slot[f"fc_tmin4_{code}"] = min(path)
                        inputs.extend(times)
                if primary is not None:
                    tx, tn, method, arrival = primary
                    slot[f"fc_tmax_{code}"], slot[f"fc_tmin_{code}"] = tx, tn
                    slot[f"extrema_method_{code}"] = method
                    inputs.append(arrival)
                    models.append(code)
            if not models:
                continue
            for hour, step in (("00z", lead), ("12z", lead - 12)):
                r = records.get(("GFS", step), {})
                used = set()
                for name, col, group in (("wind", "fc_wind_ms", "wind"), ("rh", "fc_rh_pct", "aux"),
                                         ("cloud", "fc_cloud_pct", "aux")):
                    val = r.get(col, np.nan)
                    slot[f"gfs_{name}_{hour}"] = val
                    if np.isfinite(val):
                        used.add(group)
                inputs.extend(forecast_group_arrival(r, group) for group in sorted(used))
                slot[f"aux_{hour}_missing"] = float(not used)
            arrival = combine_arrivals(inputs)
            slot.update(_arrival_fields(arrival))
            # Both frozen heads use the complete trajectory and paired native
            # blocks. Retain the individual clocks for joint projection.
            slot.update(tmax_arrival=arrival, tmin_arrival=arrival,
                        models_used_csv=",".join(sorted(models)), n_models_used=len(models))
            rows.append(slot)
    panel = pd.DataFrame(rows)
    for code in _EXT_MODELS:
        for c in ("fc_tmax", "fc_tmin", "extrema_method", "fc_t2m_06z", "fc_t2m_12z",
                  "fc_t2m_18z", "fc_t2m_24z", "fc_tmax4", "fc_tmin4"):
            if code == "AIFS" and c.endswith("4"):
                continue
            if f"{c}_{code}" not in panel:
                panel[f"{c}_{code}"] = np.nan
    for col in (*EXTRA_AUX, "obs_tmax_official", "obs_tmin_official"):
        panel[col] = np.nan
    return panel


def _ext_panel(
    kind, admitted_df, seed_bundle, init, cut, channel, mode, leads,
    live_forecasts_df, live_obs_df, lag_days,
):
    _check_obs(live_obs_df)
    limit = _limit(init, cut, lag_days)
    if kind == "wind":
        codes, groups, slots = _WIND_MODELS, ("wind", "aux"), _wind_slots
        extras, labels = WIND_ATMOS_AUX_COLS, ["obs_wind_ms"]
        hist_leads = leads
    else:
        codes, groups, slots = _EXT_MODELS, ("extrema", "t2m", "aux", "wind"), _daily_slots
        extras, labels = EXTRA_AUX, ["obs_tmax_official", "obs_tmin_official"]
        hist_leads = (*EXTREMA_LEADS[0], *EXTREMA_LEADS[12])
    query = slots(_raw(admitted_df, codes, groups, cut, mode, init=init), leads)
    report = _report(query, extras)
    if query.empty:
        return query, report
    _mark_queries(query, cut, channel, mode)
    parts = []
    if live_obs_df is not None and not live_obs_df.empty and live_forecasts_df is not None:
        reports = _obs(live_obs_df, limit, kind, mode)
        reports = reports.loc[reports.station_id.isin(query.station_id)]
        if not reports.empty and not live_forecasts_df.empty:
            past = live_forecasts_df.loc[live_forecasts_df.station_id.isin(reports.station_id)]
            history = slots(_raw(past, codes, groups, limit, mode), hist_leads)
            if not history.empty:
                history = history.drop(columns=labels).merge(
                    reports, on=["station_id", "forecast_valid_time"], validate="m:1")
                history = _causal(history, limit)
                history["is_query"] = False
                history["donor_source"] = "live_paired"
                history["split"] = "test"
                history["cutoff_utc"] = cut
                parts.append(history)
    panel = pd.concat([*parts, query], ignore_index=True)
    panel = _geometry(panel, seed_bundle, kind)
    panel["obs_available_time"] = _times(panel, "obs_available_time")
    for var in (("wind",) if kind == "wind" else ("tmax", "tmin")):
        panel[f"obs_{var}_avail_utc"] = panel.obs_available_time
    return panel, report


def build_tp08_extrema_panel(
    admitted_df: pd.DataFrame, seed_bundle: SeedBundle, *, cutoff_utc, init_utc=None,
    cutoff_channel: str = "fast", cutoff_mode: str = STRICT, target_leads: Sequence[int] | None = None,
    live_forecasts_df: pd.DataFrame | None = None, live_obs_df: pd.DataFrame | None = None,
    lag_days: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One UTC calendar day per query. Off-cycle substeps may contribute but never become outputs."""
    init, cut = _cycle(admitted_df, init_utc, cutoff_utc, cutoff_mode)
    domain = EXTREMA_LEADS.get(init.hour, ())
    requested = set(domain if target_leads is None else target_leads)
    leads = tuple(h for h in domain if h in requested)
    panel, report = _ext_panel("extrema", admitted_df, seed_bundle, init, cut, cutoff_channel,
                               cutoff_mode, leads, live_forecasts_df, live_obs_df, lag_days)
    skipped = requested.difference(domain)
    if init.hour == 12 and target_leads is None and panel.empty:
        skipped |= set(_numbers(admitted_df, _LEAD)).intersection(EXTREMA_LEADS[0])
    if skipped:
        report["skipped_reasons"] = {"non_utc_day_end_lead": len(skipped)}
    return panel, report


def build_tp08_wind_panel(
    admitted_df: pd.DataFrame, seed_bundle: SeedBundle, *, cutoff_utc, init_utc=None,
    cutoff_channel: str = "fast", cutoff_mode: str = STRICT, target_leads: Sequence[int] = WIND_LEADS,
    live_forecasts_df: pd.DataFrame | None = None, live_obs_df: pd.DataFrame | None = None,
    lag_days: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Wind scalar slots and co-admitted vector components with past verification rows."""
    init, cut = _cycle(admitted_df, init_utc, cutoff_utc, cutoff_mode)
    return _ext_panel("wind", admitted_df, seed_bundle, init, cut, cutoff_channel, cutoff_mode,
                      tuple(target_leads), live_forecasts_df, live_obs_df, lag_days)

