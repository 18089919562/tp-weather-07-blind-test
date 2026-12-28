"""End-to-End Orchestrator for Milestone M4 (Features F10–F11: Official PP Audit, Live Collectors & 48h Benchmark).

Executes:
1. Feature F10 (`run_availability_audit`): Machine-verified live NOAA NBM, ECMWF ecPoint, ECCC PROGNOS,
   and official agency availability audit -> `nbm_ecpoint_availability_audit.{json,md}`.
2. Feature F11 Live Collection across the verified 6-slot 48h window (`2026-12-24..25`) plus prospective
   `2026-12-25 00Z × {24, 48, 72}h` + `DWD MOSMIX LATEST` -> `live_official_pp_forecasts.parquet`.
   - ZERO Ogimet calls: reuses read-only `/home/antigravity/tp_weather_07/artifacts/path_clite/live_obs.parquet`.
3. Leak-free Live Fair-Cal Single Models (`T2/T3a/T4`) & Frozen `TP-0.7` (`tp07_round1_frozen`) scoring
   using exact causal `lag=14d, hl=21.0` history from `operational_strict_dataset_v1.1.parquet`,
   certified by live `+9999°C` holdout & future-obs canaries (`M4-AL-01..03`).
4. Exact 100% matched common-intersection evaluation (`assert_common_intersection` + `cell_weighted_metrics`
   + `paired_bootstrap_ci`) across `00Z`-native, `12Z`-out-of-domain, and all-6-slot regimes for both 2m
   temperature and 10m wind speed, with STRICT Class-4 Open-Meteo segregation ->
   `live_official_pp_benchmark.csv`, `official_pp_summary.json`, and `SHA256SUMS`.
5. Wrapped in 11-group `ReadOnlyGuard()` + `enforce_pure_cpu(max_threads=2)`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.common.constants import CORE_27_YR_IDS, CORE_53_IDS, HOLDOUT_9_IDS
from tp07.models.dual_head import TP07DualHeadModel

from tp07_eval.common.config import (
    DEFAULT_MAX_THREADS,
    FROZEN_MODEL_DIR,
    FROZEN_PRIOR_PATH,
    OFFICIAL_PP_DIR,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    enforce_pure_cpu,
    to_utc_ns,
    write_dir_sha256sums,
)
from tp07_eval.common.readonly_guard import ReadOnlyGuard
from tp07_eval.common.scoring_utils import (
    assert_common_intersection,
    cell_weighted_metrics,
    paired_bootstrap_ci,
)
from tp07_eval.fair_baseline.calibration import (
    load_frozen_adaptive_lapse_prior,
    load_operational_gate1_wide,
)
from tp07_eval.official_pp.availability_audit import run_availability_audit
from tp07_eval.official_pp.collectors import (
    AIFS_ENS_EXPECTED_PF_MEMBERS, IFS_0P1_ENS_EXPECTED_PF_MEMBERS,
    OPEN_METEO_DEFAULT_MODELS,
    audit_dwd_mosmix_station_coverage,
    clamp_official_pp_scalar_winds,
    fetch_dwd_mosmix,
    fetch_ecmwf_aifs_ens,
    fetch_ecmwf_ifs_0p1,
    fetch_naefs_bc,
    fetch_open_meteo_dem_ref,
    fetch_raw_nwp_comparators,
    merge_wind_clamp_audits,
    normalize_unified_forecast_df,
)
from tp07_eval.official_pp.http_utils import build_http_session, utc_now
from tp07_eval.official_pp.live_scorer import (
    LEGACY_LIVE_OBS_PATH,
    build_live_wide_for_scoring,
    build_m4_station_universe,
    load_d6_and_model_elev_tables,
    run_live_anti_leakage_canaries,
    score_live_fair_cal_and_tp07,
)

# 6 Verified 48h Slots (all HTTP 200 & 100% verified in read-only live_obs.parquet; zero Ogimet calls)
VERIFIED_SLOTS_48H: Final[tuple[tuple[str, int, str], ...]] = (
    ("2026-12-24T00:00:00Z", 24, "2026-12-25T00:00:00Z"),  # Slot 1: PRIMARY 00Z-valid f024
    ("2026-12-24T12:00:00Z", 12, "2026-12-25T00:00:00Z"),  # Slot 2: 00Z-valid 12Z-init
    ("2026-12-24T00:00:00Z", 12, "2026-12-24T12:00:00Z"),  # Slot 3: 12Z-valid
    ("2026-12-24T00:00:00Z", 36, "2026-12-25T12:00:00Z"),  # Slot 4: 12Z-valid
    ("2026-12-24T12:00:00Z", 24, "2026-12-25T12:00:00Z"),  # Slot 5: 12Z-valid
    ("2026-12-25T00:00:00Z", 12, "2026-12-25T12:00:00Z"),  # Slot 6: 12Z-valid
)

PROSPECTIVE_CYCLE_UTC: Final[str] = "2026-12-25T00:00:00Z"
PROSPECTIVE_LEADS: Final[tuple[int, ...]] = (24, 48, 72)

BENCHMARK_SECTION_OFFICIAL: Final[str] = "official_post_processing_and_nwp"
BENCHMARK_SECTION_CLASS4: Final[str] = "class4_third_party_dem_ref_segregated"

# Metadata for every benchmarked model (strictly tags provenance & Class-4 segregation!)
MODEL_BENCHMARK_META: Final[dict[str, dict[str, Any]]] = {
    "dwd_mosmix_l": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_station_mos",
        "is_official_agency": True,
        "elevation_adjusted": True,
    },
    "naefs_bc_geavg": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_gridded_bc_ensemble",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "naefs_bc_ge50pt": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_gridded_bc_ensemble",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "ecmwf_ifs_0p1_hres": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_highres_nwp",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "ecmwf_ifs_0p1_ens_mean": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_highres_nwp",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "ecmwf_aifs_ens_mean": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_ai_ensemble",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "ecmwf_aifs_ens_cf": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_ai_ensemble",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "ecmwf_aifs_single": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_raw_nwp",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "ecmwf_ifs_hres": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_raw_nwp",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "noaa_gfs": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_raw_nwp",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "noaa_gefs_avg": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "official_raw_nwp",
        "is_official_agency": True,
        "elevation_adjusted": False,
    },
    "fair_cal_t2_aifs": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "fair_cal_single_model_t2_lapse",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "fair_cal_t2_ifs": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "fair_cal_single_model_t2_lapse",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "fair_cal_t2_gfs": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "fair_cal_single_model_t2_lapse",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "fair_cal_aifs_t3a": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "fair_cal_single_model_t3a_ewma21d",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "fair_cal_ifs_t3a": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "fair_cal_single_model_t3a_ewma21d",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "fair_cal_gfs_t3a": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "fair_cal_single_model_t3a_ewma21d",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "fair_cal_priorw_big3_t4b": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "fair_cal_zero_ml_bridge_t4b",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "tp07_round1_frozen": {
        "benchmark_section": BENCHMARK_SECTION_OFFICIAL,
        "provenance_class": "tp07_frozen_dual_head",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "open_meteo_dem_ecmwf_ifs025": {
        "benchmark_section": BENCHMARK_SECTION_CLASS4,
        "provenance_class": "class4_third_party_dem_ref",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "open_meteo_dem_ecmwf_aifs025_single": {
        "benchmark_section": BENCHMARK_SECTION_CLASS4,
        "provenance_class": "class4_third_party_dem_ref",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "open_meteo_dem_gfs_global": {
        "benchmark_section": BENCHMARK_SECTION_CLASS4,
        "provenance_class": "class4_third_party_dem_ref",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
    "open_meteo_dem_ecmwf_ifs": {
        "benchmark_section": BENCHMARK_SECTION_CLASS4,
        "provenance_class": "class4_third_party_dem_ref",
        "is_official_agency": False,
        "elevation_adjusted": True,
    },
}

OFFICIAL_T2M_NO_MOSMIX: Final[tuple[str, ...]] = (
    "tp07_round1_frozen",
    "fair_cal_priorw_big3_t4b",
    "fair_cal_aifs_t3a",
    "fair_cal_ifs_t3a",
    "fair_cal_gfs_t3a",
    "fair_cal_t2_aifs",
    "fair_cal_t2_ifs",
    "fair_cal_t2_gfs",
    "naefs_bc_geavg",
    "naefs_bc_ge50pt",
    "ecmwf_ifs_0p1_hres",
    "ecmwf_ifs_0p1_ens_mean",
    "ecmwf_aifs_ens_mean",
    "ecmwf_aifs_ens_cf",
    "ecmwf_aifs_single",
    "ecmwf_ifs_hres",
    "noaa_gfs",
    "noaa_gefs_avg",
)
OFFICIAL_T2M_WITH_MOSMIX: Final[tuple[str, ...]] = ("dwd_mosmix_l", *OFFICIAL_T2M_NO_MOSMIX)

OFFICIAL_WIND_NO_MOSMIX: Final[tuple[str, ...]] = (
    "naefs_bc_geavg",
    "naefs_bc_ge50pt",
    "ecmwf_ifs_0p1_hres",
    "ecmwf_aifs_ens_mean",
    "ecmwf_aifs_ens_cf",
    "ecmwf_aifs_single",
    "ecmwf_ifs_hres",
    "noaa_gfs",
    "noaa_gefs_avg",
)
OFFICIAL_WIND_WITH_MOSMIX: Final[tuple[str, ...]] = ("dwd_mosmix_l", *OFFICIAL_WIND_NO_MOSMIX)

CLASS4_MODELS: Final[tuple[str, ...]] = tuple(f"open_meteo_dem_{m}" for m in OPEN_METEO_DEFAULT_MODELS)


def collect_live_official_pp_dataset(
    stations_df: pd.DataFrame,
    *,
    available_mosmix_wmos: set[str] | None = None,
    max_workers: int = 4,
) -> pd.DataFrame:
    """Collect all 6 verified 48h slots + prospective 2026-12-25 00Z captures across all M4 feeds."""
    sess = build_http_session(ipv4_only=False, pool_maxsize=max_workers)
    om_sess = build_http_session(ipv4_only=True, pool_maxsize=2)
    frames: list[pd.DataFrame] = []

    try:
        # Group verified slots by NWP init cycle
        verified_by_cycle: dict[str, list[int]] = {}
        valids_by_cycle: dict[str, list[str]] = {}
        for init_s, lead_h, valid_s in VERIFIED_SLOTS_48H:
            verified_by_cycle.setdefault(init_s, []).append(lead_h)
            valids_by_cycle.setdefault(init_s, []).append(valid_s)

        # 1. DWD MOSMIX: exact-WMO only (default include_prefix_matches=False), strictly causal cycles + LATEST
        for init_s, vlist in valids_by_cycle.items():
            target_valids = list(vlist)
            if init_s == PROSPECTIVE_CYCLE_UTC:
                init_ts = to_utc_ns(pd.Series([init_s])).iloc[0]
                for pl in PROSPECTIVE_LEADS:
                    target_valids.append((init_ts + pd.Timedelta(hours=pl)).strftime("%Y-%m-%dT%H:%M:%SZ"))
            frames.append(
                fetch_dwd_mosmix(
                    stations_df,
                    cycle_utc=init_s,
                    valid_times_utc=target_valids,
                    include_prefix_matches=False,
                    available_wmos=available_mosmix_wmos,
                    max_workers=max_workers,
                    session=sess,
                )
            )
        # Also archive MOSMIX_L_LATEST for prospective 00Z/12Z valid steps over next 72h
        latest_prosp_valids = [
            "2026-12-26T00:00:00Z",
            "2026-12-26T12:00:00Z",
            "2026-12-27T00:00:00Z",
            "2026-12-27T12:00:00Z",
            "2026-12-28T00:00:00Z",
        ]
        frames.append(
            fetch_dwd_mosmix(
                stations_df,
                cycle_utc=None,
                valid_times_utc=latest_prosp_valids,
                include_prefix_matches=False,
                available_wmos=available_mosmix_wmos,
                max_workers=max_workers,
                session=sess,
            )
        )

        # 2. NAEFS BC (0.50°) — all 5 stats on verified slots + mean/p50/spread on prospective
        for init_s, lead_list in verified_by_cycle.items():
            frames.append(
                fetch_naefs_bc(
                    stations_df,
                    init_utc=init_s,
                    leads=sorted(lead_list),
                    max_workers=max_workers,
                    session=sess,
                )
            )
        frames.append(
            fetch_naefs_bc(
                stations_df,
                init_utc=PROSPECTIVE_CYCLE_UTC,
                leads=PROSPECTIVE_LEADS,
                stats=("geavg", "ge50pt", "gespr"),
                max_workers=max_workers,
                session=sess,
            )
        )

        # 3. ECMWF IFS 0.1° (HRES + 50-mem ENS 2t on verified slots; HRES on prospective)
        for init_s, lead_list in verified_by_cycle.items():
            frames.append(
                fetch_ecmwf_ifs_0p1(
                    stations_df,
                    init_utc=init_s,
                    leads=sorted(lead_list),
                    include_ens=True,
                    expected_pf_members=IFS_0P1_ENS_EXPECTED_PF_MEMBERS,
                    include_ens_wind=False,
                    fetch_orography=True,
                    max_workers=max_workers,
                    session=sess,
                )
            )
        frames.append(
            fetch_ecmwf_ifs_0p1(
                stations_df,
                init_utc=PROSPECTIVE_CYCLE_UTC,
                leads=PROSPECTIVE_LEADS,
                include_ens=False,
                fetch_orography=False,
                max_workers=max_workers,
                session=sess,
            )
        )

        # 4. ECMWF AIFS-ENS (1 cf + 50 pf = 51 mem, per-member scalar wind on verified slots)
        for init_s, lead_list in verified_by_cycle.items():
            frames.append(
                fetch_ecmwf_aifs_ens(
                    stations_df,
                    expected_pf_members=AIFS_ENS_EXPECTED_PF_MEMBERS,
                    init_utc=init_s,
                    leads=sorted(lead_list),
                    fetch_orography=True,
                    max_workers=max_workers,
                    session=sess,
                )
            )

        # 5. Raw Official NWP Comparators (AIFS 0.25°, IFS 0.25°, GFS 0.25° + Block-A aux, GEFS avg)
        for init_s, lead_list in verified_by_cycle.items():
            all_leads = sorted(
                set(lead_list) | (set(PROSPECTIVE_LEADS) if init_s == PROSPECTIVE_CYCLE_UTC else set())
            )
            frames.append(
                fetch_raw_nwp_comparators(
                    stations_df,
                    init_utc=init_s,
                    leads=all_leads,
                    max_workers=max_workers,
                    session=sess,
                )
            )

        # 6. Strictly Segregated Class-4 Open-Meteo DEM Reference (IPv4-forced!)
        for init_s, lead_list in verified_by_cycle.items():
            all_leads = sorted(
                set(lead_list) | (set(PROSPECTIVE_LEADS) if init_s == PROSPECTIVE_CYCLE_UTC else set())
            )
            frames.append(
                fetch_open_meteo_dem_ref(
                    stations_df,
                    init_utc=init_s,
                    leads=all_leads,
                    models=OPEN_METEO_DEFAULT_MODELS,
                    batch_size=80,
                    session=om_sess,
                )
            )
    finally:
        sess.close()
        om_sess.close()

    non_empty = [f for f in frames if len(f) > 0]
    collector_audits = [f.attrs.get("wind_clamp_audit") for f in non_empty]
    combined = pd.concat(non_empty, axis=0, ignore_index=True) if non_empty else normalize_unified_forecast_df([])
    # Deduplicate exact primary keys if e.g. MOSMIX_LATEST overlapped a causal cycle
    pk = ["station_id", "model_name", "forecast_init_time_utc", "forecast_lead_hours"]
    combined = combined.drop_duplicates(subset=pk, keep="first").sort_values(pk).reset_index(drop=True)
    # Clear preserved single-frame/homogeneous pandas .attrs so wind_clamp_audit is never double-counted
    combined.attrs.clear()
    normalized = normalize_unified_forecast_df(combined)
    normalized.attrs["wind_clamp_audit"] = merge_wind_clamp_audits(
        [*collector_audits, normalized.attrs.get("wind_clamp_audit")]
    )
    return normalized


def _assemble_wide_verification_panel(
    forecasts_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    live_obs_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    *,
    target_var: str,
) -> pd.DataFrame:
    """Build canonical slot-aligned wide evaluation panel for `t2m_c` or `wind10m_ms` across the 6 verified slots."""
    val_col = "forecast_t2m_c" if target_var == "t2m_c" else "fc_wind_ms"
    obs_col = "obs_t2m_c" if target_var == "t2m_c" else "obs_wind_ms"

    # Build verified slot skeleton (station_id × 6 verified (eval_init, eval_lead, valid))
    slot_rows = [
        {
            "forecast_init_time": to_utc_ns(pd.Series([i_s])).iloc[0],
            "forecast_lead_hours": int(lh),
            "forecast_valid_time": to_utc_ns(pd.Series([v_s])).iloc[0],
        }
        for i_s, lh, v_s in VERIFIED_SLOTS_48H
    ]
    slots_df = pd.DataFrame(slot_rows)

    obs = live_obs_df[["station_id", "valid_time_utc", obs_col]].copy()
    obs["forecast_valid_time"] = to_utc_ns(obs["valid_time_utc"])
    obs = obs.rename(columns={obs_col: "observation_value"})[["station_id", "forecast_valid_time", "observation_value"]]
    obs = obs.drop_duplicates(subset=["station_id", "forecast_valid_time"])

    panel = slots_df.merge(obs, on="forecast_valid_time", how="inner")
    panel = panel.merge(
        stations_df[
            [
                "station_id",
                "is_pc_84",
                "is_core_53",
                "is_core_27_yr",
                "is_holdout_9",
                "wmo_id",
            ]
        ].drop_duplicates("station_id"),
        on="station_id",
        how="inner",
    )

    key_cols = ["station_id", "forecast_init_time", "forecast_lead_hours", "forecast_valid_time"]
    ok_fc = forecasts_df.loc[
        (forecasts_df["missing_reason"] == "ok") & (~forecasts_df["is_spread"].astype(bool))
    ].copy()
    ok_fc["forecast_init_time"] = to_utc_ns(ok_fc["forecast_init_time_utc"])
    ok_fc["forecast_valid_time"] = to_utc_ns(ok_fc["forecast_valid_time_utc"])
    ok_fc["forecast_lead_hours"] = pd.to_numeric(ok_fc["forecast_lead_hours"]).astype(int)

    # Non-MOSMIX feeds align 1:1 on (station_id, init, lead, valid)
    non_mos = ok_fc.loc[ok_fc["model_name"] != "dwd_mosmix_l"]
    for mname, grp in non_mos.groupby("model_name", sort=True):
        sub = grp[[*key_cols, val_col]].drop_duplicates(subset=key_cols).rename(columns={val_col: str(mname)})
        panel = panel.merge(sub, on=key_cols, how="left")

    # DWD MOSMIX aligns strictly causally: closest-preceding MOSMIX cycle <= eval forecast_init_time!
    mos = ok_fc.loc[
        (ok_fc["model_name"] == "dwd_mosmix_l") & (ok_fc["mosmix_match_type"] == "exact_wmo")
    ].copy()
    if len(mos) > 0:
        # Match each (eval_init_time) to causal MOSMIX issue time (init - 3h for 00Z/12Z!)
        mos_vals = np.full(len(panel), np.nan, dtype=np.float64)
        mos_index = mos.set_index(["station_id", "forecast_init_time", "forecast_valid_time"])[val_col].to_dict()
        for idx_r, row in panel.iterrows():
            causal_mos_init = row["forecast_init_time"] - pd.Timedelta(hours=3)
            k = (str(row["station_id"]), causal_mos_init, row["forecast_valid_time"])
            if k in mos_index and np.isfinite(mos_index[k]):
                mos_vals[idx_r] = float(mos_index[k])
        panel["dwd_mosmix_l"] = mos_vals
    else:
        panel["dwd_mosmix_l"] = np.nan

    # Merge Fair-Cal & Frozen TP-0.7 scores for t2m_c
    if target_var == "t2m_c" and scored_df is not None and len(scored_df) > 0:
        sc = scored_df.copy()
        sc["forecast_init_time"] = to_utc_ns(sc["forecast_init_time"])
        sc["forecast_valid_time"] = to_utc_ns(sc["forecast_valid_time"])
        sc["forecast_lead_hours"] = pd.to_numeric(sc["forecast_lead_hours"]).astype(int)
        score_cols = [
            "fair_cal_t2_aifs",
            "fair_cal_t2_ifs",
            "fair_cal_t2_gfs",
            "fair_cal_aifs_t3a",
            "fair_cal_ifs_t3a",
            "fair_cal_gfs_t3a",
            "fair_cal_priorw_big3_t4b",
            "tp07_round1_frozen",
        ]
        sc_sub = sc[[*key_cols, *score_cols]].drop_duplicates(subset=key_cols)
        panel = panel.merge(sc_sub, on=key_cols, how="left")

    return panel.sort_values(key_cols).reset_index(drop=True)


def evaluate_live_benchmarks(
    forecasts_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    live_obs_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    v11_station_ids: set[str],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Run 100% matched common-intersection evaluation with STRICT Class-4 Open-Meteo segregation."""
    t2m_panel = _assemble_wide_verification_panel(
        forecasts_df, scored_df, live_obs_df, stations_df, target_var="t2m_c"
    )
    wind_panel = _assemble_wide_verification_panel(
        forecasts_df, scored_df, live_obs_df, stations_df, target_var="wind10m_ms"
    )

    csv_rows: list[dict[str, Any]] = []
    official_summary: dict[str, Any] = {}
    class4_summary: dict[str, Any] = {}

    def _run_slice(
        panel: pd.DataFrame,
        *,
        target_var: str,
        regime_name: str,
        domain_note: str,
        cohort_name: str,
        cohort_mask: np.ndarray,
        official_models: Sequence[str],
        class4_models: Sequence[str],
        baseline_col: str,
    ) -> None:
        sub = panel.loc[cohort_mask].copy()
        avail_official = [m for m in official_models if m in sub.columns and sub[m].notna().any()]
        avail_class4 = [m for m in class4_models if m in sub.columns and sub[m].notna().any()]
        all_cols = [*avail_official, *avail_class4]
        if not avail_official or baseline_col not in avail_official:
            return

        # Enforce 100% identical matched slot intersection across ALL compared models (official + Class-4)!
        fin_mask = np.isfinite(pd.to_numeric(sub["observation_value"], errors="coerce").to_numpy(dtype=np.float64))
        for m in all_cols:
            fin_mask &= np.isfinite(pd.to_numeric(sub[m], errors="coerce").to_numpy(dtype=np.float64))
        matched = sub.loc[fin_mask].copy()
        if len(matched) == 0:
            return

        inter_id = f"{target_var}__{regime_name}__{cohort_name}"
        info = assert_common_intersection(
            matched,
            all_cols,
            intersection_id=inter_id,
            obs_col="observation_value",
            station_col="station_id",
            init_col="forecast_init_time",
            valid_col="forecast_valid_time",
            lead_col="forecast_lead_hours",
        )

        # Score official section and Class-4 section separately on the EXACT SAME verified slot_set_sha256!
        off_metrics = cell_weighted_metrics(
            matched,
            avail_official,
            obs_col="observation_value",
            station_col="station_id",
            lead_col="forecast_lead_hours",
            init_col="forecast_init_time",
            valid_col="forecast_valid_time",
            verify_unique_slots=False,
        )["models"]
        off_cands = [m for m in avail_official if m != baseline_col]
        off_boot = (
            paired_bootstrap_ci(
                matched,
                baseline_col,
                off_cands,
                obs_col="observation_value",
                station_col="station_id",
                lead_col="forecast_lead_hours",
                init_col="forecast_init_time",
            )
            if off_cands
            else {}
        )

        c4_metrics = (
            cell_weighted_metrics(
                matched,
                avail_class4,
                obs_col="observation_value",
                station_col="station_id",
                lead_col="forecast_lead_hours",
                init_col="forecast_init_time",
                valid_col="forecast_valid_time",
                verify_unique_slots=False,
            )["models"]
            if avail_class4
            else {}
        )
        c4_boot = (
            paired_bootstrap_ci(
                matched,
                baseline_col,
                avail_class4,
                obs_col="observation_value",
                station_col="station_id",
                lead_col="forecast_lead_hours",
                init_col="forecast_init_time",
            )
            if avail_class4
            else {}
        )

        base_mae = float(off_metrics[baseline_col]["mae"])

        def _append_rows(
            models_seq: Sequence[str],
            metrics_map: Mapping[str, Any],
            boot_map: Mapping[str, Any],
            expected_section: str,
        ) -> dict[str, Any]:
            sec_dict: dict[str, Any] = {
                "intersection": info.to_dict(),
                "baseline_col": baseline_col,
                "tp07_domain_note": domain_note,
                "models": {},
            }
            for m in models_seq:
                meta = MODEL_BENCHMARK_META[m]
                if meta["benchmark_section"] != expected_section:
                    raise AssertionError(f"Segregation violation: {m} section={meta['benchmark_section']} != {expected_section}")
                sm = metrics_map[m]
                bm = boot_map.get(m, {})
                delta_mae = base_mae - float(sm["mae"])
                ci_def = bool(bm.get("ci_defined", False))
                ci_lo = bm.get("ci_lo") if ci_def else np.nan
                ci_hi = bm.get("ci_hi") if ci_def else np.nan
                ci_reason = bm.get("ci_undefined_reason") if m != baseline_col else "baseline_self"

                row_dict = {
                    "benchmark_section": meta["benchmark_section"],
                    "provenance_class": meta["provenance_class"],
                    "is_official_agency": bool(meta["is_official_agency"]),
                    "elevation_adjusted": bool(meta["elevation_adjusted"]),
                    "target_var": target_var,
                    "valid_hour_regime": regime_name,
                    "tp07_domain_note": domain_note,
                    "cohort": cohort_name,
                    "intersection_id": inter_id,
                    "model_name": m,
                    "baseline_col": baseline_col,
                    "n_rows": info.n_rows,
                    "n_stations": info.n_stations,
                    "n_cells": info.n_cells,
                    "n_weeks": info.n_weeks,
                    "slot_set_sha256": info.slot_set_sha256,
                    "mae": float(sm["mae"]),
                    "rmse": float(sm["rmse"]),
                    "bias": float(sm["bias"]),
                    "mae_row": float(sm["mae_row"]),
                    "mean_abs_station_bias": float(sm["mean_abs_station_bias"]),
                    "max_abs_station_bias": float(sm["max_abs_station_bias"]),
                    "delta_mae_vs_baseline": float(delta_mae),
                    "ci_defined": ci_def,
                    "ci_lo": float(ci_lo) if (ci_lo is not None and np.isfinite(ci_lo)) else np.nan,
                    "ci_hi": float(ci_hi) if (ci_hi is not None and np.isfinite(ci_hi)) else np.nan,
                    "ci_undefined_reason": ci_reason,
                }
                csv_rows.append(row_dict)
                def _r6(v: float) -> float:
                    return float(f"{float(v):.6f}")

                sec_dict["models"][m] = {
                    "provenance_class": meta["provenance_class"],
                    "is_official_agency": bool(meta["is_official_agency"]),
                    "elevation_adjusted": bool(meta["elevation_adjusted"]),
                    "mae": _r6(sm["mae"]),
                    "rmse": _r6(sm["rmse"]),
                    "bias": _r6(sm["bias"]),
                    "mae_row": _r6(sm["mae_row"]),
                    "mean_abs_station_bias": _r6(sm["mean_abs_station_bias"]),
                    "max_abs_station_bias": _r6(sm["max_abs_station_bias"]),
                    "delta_mae_vs_baseline": _r6(delta_mae),
                    "ci_defined": ci_def,
                    "ci_lo": _r6(ci_lo) if (ci_lo is not None and np.isfinite(ci_lo)) else None,
                    "ci_hi": _r6(ci_hi) if (ci_hi is not None and np.isfinite(ci_hi)) else None,
                    "ci_undefined_reason": ci_reason,
                }
            return sec_dict

        official_summary[inter_id] = _append_rows(avail_official, off_metrics, off_boot, BENCHMARK_SECTION_OFFICIAL)
        if avail_class4:
            class4_summary[inter_id] = _append_rows(avail_class4, c4_metrics, c4_boot, BENCHMARK_SECTION_CLASS4)

    # Helper masks
    def _cohort_masks(panel: pd.DataFrame) -> list[tuple[str, np.ndarray, bool]]:
        sids = panel["station_id"].astype(str)
        in_v11 = sids.isin(v11_station_ids).to_numpy(dtype=bool)
        has_mos = np.isfinite(pd.to_numeric(panel["dwd_mosmix_l"], errors="coerce").to_numpy(dtype=np.float64))
        is_pc84 = panel["is_pc_84"].to_numpy(dtype=bool)
        is_c53 = sids.isin(set(CORE_53_IDS)).to_numpy(dtype=bool)
        is_c27 = sids.isin(set(CORE_27_YR_IDS)).to_numpy(dtype=bool)
        is_h9 = sids.isin(set(HOLDOUT_9_IDS)).to_numpy(dtype=bool)
        return [
            ("live_mosmix_exact12", in_v11 & has_mos, True),
            ("live_mosmix_core5", in_v11 & has_mos & is_c53, True),
            ("live_all_verified_79", in_v11, False),
            ("live_pc84_verified_59", in_v11 & is_pc84, False),
            ("live_core27_verified_25", in_v11 & is_c27, False),
            ("live_holdout9_cold_start", in_v11 & is_h9, False),
        ]

    # 1. T2m Regimes × Cohorts
    t2m_regimes = [
        (
            "00z_primary_f24",
            "native_00z_regime",
            (t2m_panel["forecast_init_time"] == to_utc_ns(pd.Series(["2026-12-24T00:00:00Z"])).iloc[0])
            & (t2m_panel["forecast_lead_hours"] == 24),
        ),
        (
            "00z_combined_2slots",
            "native_00z_valid_regime",
            t2m_panel["forecast_valid_time"].dt.hour == 0,
        ),
        (
            "12z_out_of_domain_4slots",
            "outside_frozen_tp07_00z_training_domain",
            t2m_panel["forecast_valid_time"].dt.hour == 12,
        ),
        (
            "all_6slots_00z_and_12z",
            "includes_12z_outside_frozen_tp07_00z_training_domain",
            pd.Series(True, index=t2m_panel.index),
        ),
    ]
    t2m_cohorts = _cohort_masks(t2m_panel)
    for rname, dnote, rmask in t2m_regimes:
        rmask_arr = rmask.to_numpy(dtype=bool)
        for cname, cmask, include_mos in t2m_cohorts:
            _run_slice(
                t2m_panel,
                target_var="t2m_c",
                regime_name=rname,
                domain_note=dnote,
                cohort_name=cname,
                cohort_mask=rmask_arr & cmask,
                official_models=OFFICIAL_T2M_WITH_MOSMIX if include_mos else OFFICIAL_T2M_NO_MOSMIX,
                class4_models=CLASS4_MODELS,
                baseline_col="ecmwf_aifs_single",
            )

    # 2. 10m Wind Regimes × Cohorts
    wind_regimes = [
        ("00z_combined_2slots", "wind10m_00z_valid", wind_panel["forecast_valid_time"].dt.hour == 0),
        ("all_6slots_00z_and_12z", "wind10m_all_6slots", pd.Series(True, index=wind_panel.index)),
    ]
    wind_cohorts = _cohort_masks(wind_panel)
    for rname, dnote, rmask in wind_regimes:
        rmask_arr = rmask.to_numpy(dtype=bool)
        for cname, cmask, include_mos in wind_cohorts:
            if cname in ("live_mosmix_core5", "live_pc84_verified_59"):
                continue
            _run_slice(
                wind_panel,
                target_var="wind10m_ms",
                regime_name=rname,
                domain_note=dnote,
                cohort_name=cname,
                cohort_mask=rmask_arr & cmask,
                official_models=OFFICIAL_WIND_WITH_MOSMIX if include_mos else OFFICIAL_WIND_NO_MOSMIX,
                class4_models=CLASS4_MODELS,
                baseline_col="ecmwf_aifs_single",
            )

    bench_df = pd.DataFrame(csv_rows)
    return bench_df, official_summary, class4_summary


def run_official_pp_pipeline(
    out_dir: Path | str = OFFICIAL_PP_DIR,
    *,
    max_workers: int = 4,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> dict[str, Any]:
    """Run complete Milestone M4 pipeline wrapped in 11-group `ReadOnlyGuard()` + `enforce_pure_cpu`."""
    enforce_pure_cpu(max_threads=max_threads)
    t_start = time.monotonic()
    out_path = Path(out_dir)

    def _log(msg: str) -> None:
        print(f"[M4 official_pp +{time.monotonic() - t_start:6.1f}s] {msg}", flush=True)

    ro_guard = ReadOnlyGuard()
    with ro_guard:
        # 1. Feature F10: Availability Audit (JSON + Chinese MD)
        _log("Stage 1/7: Running F10 availability audit (NBM 7 domains, ecPoint, ECCC)...")
        f10_audit = run_availability_audit(
            out_dir=out_path,
            max_workers=max_workers,
            check_readonly=False,  # guarded by outer ReadOnlyGuard
        )

        # 2. Audit DWD MOSMIX station coverage against master_stations.csv & build station universe
        _log("Stage 2/7: Auditing DWD MOSMIX station coverage & building M4 station universe...")
        mosmix_cov = audit_dwd_mosmix_station_coverage()
        stations_df = build_m4_station_universe(mosmix_wmo_ids=mosmix_cov["unique_wmo_ids_matched"])

        # 3. Collect all live official PP, high-res NWP, raw NWP comparators, and Class-4 Open-Meteo
        _log(f"Stage 3/7: Collecting live official PP & NWP feeds across {len(stations_df)} stations...")
        forecasts_df = collect_live_official_pp_dataset(
            stations_df,
            available_mosmix_wmos=set(mosmix_cov["unique_wmo_ids_matched"]),
            max_workers=max_workers,
        )
        atomic_write_parquet(forecasts_df, out_path / "live_official_pp_forecasts.parquet")
        _log(f"Stage 3/7 done: wrote {len(forecasts_df)} rows to live_official_pp_forecasts.parquet")

        # 4. Load read-only live_obs.parquet, v1.1 history, D6 terrain, and frozen TP-0.7 / Prior
        _log("Stage 4/7: Loading read-only live_obs.parquet, v1.1 history, D6 terrain & frozen TP-0.7...")
        live_obs_df = pd.read_parquet(LEGACY_LIVE_OBS_PATH)
        history_wide = load_operational_gate1_wide(max_threads=max_threads)
        v11_station_ids = set(history_wide["station_id"].astype(str).unique())
        d6_df, pm_elev_df = load_d6_and_model_elev_tables()
        frozen_prior = load_frozen_adaptive_lapse_prior(FROZEN_PRIOR_PATH, verify_sha256=True)
        frozen_model = TP07DualHeadModel.load(FROZEN_MODEL_DIR, verify_sha256=True, num_threads=max_threads)

        # 5. Build live scoring panel for verified slots & score Fair-Cal + Frozen TP-0.7
        _log("Stage 5/7: Scoring live Fair-Cal single models & Frozen TP-0.7 on full 108,858-row history...")
        verified_inits = {to_utc_ns(pd.Series([s[0]])).iloc[0] for s in VERIFIED_SLOTS_48H}
        verified_valids = {to_utc_ns(pd.Series([s[2]])).iloc[0] for s in VERIFIED_SLOTS_48H}
        raw_verified = forecasts_df.loc[
            forecasts_df["forecast_init_time_utc"].isin(verified_inits)
            & forecasts_df["forecast_valid_time_utc"].isin(verified_valids)
        ].copy()

        live_wide = build_live_wide_for_scoring(raw_verified, stations_df, history_wide, d6_df, pm_elev_df)
        scored_df = score_live_fair_cal_and_tp07(
            live_wide,
            history_wide,
            frozen_model=frozen_model,
            frozen_prior=frozen_prior,
            max_threads=max_threads,
        )

        # 6. Run live anti-leakage canaries (M4-AL-01..03)
        _log("Stage 6/7: Running live +9999°C anti-leakage canaries (M4-AL-01..03)...")
        canaries = run_live_anti_leakage_canaries(
            raw_verified,
            stations_df,
            history_wide,
            d6_df,
            pm_elev_df,
            live_obs_df,
            scored_df,
            frozen_model=frozen_model,
            frozen_prior=frozen_prior,
            max_threads=max_threads,
        )

        # 7. Evaluate 100% matched common intersections with STRICT Class-4 segregation
        _log("Stage 7/7: Evaluating matched common intersections & writing benchmark/summary/SHA256SUMS...")
        bench_df, official_summary, class4_summary = evaluate_live_benchmarks(
            forecasts_df,
            scored_df,
            live_obs_df,
            stations_df,
            v11_station_ids,
        )
        atomic_write_csv(bench_df, out_path / "live_official_pp_benchmark.csv")

        # Summarize collection stats & negative NAEFS wind clamp diagnostics
        wind_audit = forecasts_df.attrs.get("wind_clamp_audit")
        if not isinstance(wind_audit, Mapping):
            _, wind_audit = clamp_official_pp_scalar_winds(forecasts_df)
        n_naefs_neg_wind = sum(
            int(info.get("count") or 0)
            for mname, info in dict(wind_audit.get("clipped_by_model") or {}).items()
            if str(mname).startswith("naefs_bc_")
        )

        by_model_counts = (
            forecasts_df.groupby(["model_name", "provenance_class", "is_official_agency", "missing_reason"])
            .size()
            .reset_index(name="n_rows")
            .to_dict(orient="records")
        )
        tier_counts = forecasts_df["availability_tier"].value_counts(dropna=False).to_dict()

        # Verify WMO_52866 cold-start transparency note
        w52866_rows = scored_df.loc[scored_df["station_id"] == "WMO_52866"]
        w52866_neff = float(w52866_rows["tp07_n_eff"].max()) if len(w52866_rows) else None

        summary: dict[str, Any] = {
            "schema_version": "1.0.0",
            "generated_utc": utc_now(),
            "elapsed_seconds": round(time.monotonic() - t_start, 2),
            "small_sample_caveat": {
                "is_initial_48h_proof_of_concept": True,
                "verified_window_utc": ["2026-12-24T12:00:00Z", "2026-12-25T12:00:00Z"],
                "n_verified_slots": len(VERIFIED_SLOTS_48H),
                "n_iso_weeks": 1,
                "bootstrap_ci_defined": False,
                "caveat_statement": (
                    "Initial 48h live verification covers only 1 ISO week (n_weeks=1, ci_defined=False, "
                    "6 verified slots on 2026-12-24..25). Metrics represent initial operational sanity / "
                    "end-to-end verification only; formal winter statistical significance requires M5 "
                    "path_clite_v2 continuous >=8-week winter blind testing (2026-12-25 .. 2027-02-19+)."
                ),
            },
            "ogimet_calls_made": 0,
            "live_obs_reused_readonly": str(LEGACY_LIVE_OBS_PATH),
            "f10_audit_verdicts": f10_audit["verdicts"],
            "station_coverage_audit": {
                "m4_station_universe_count": int(len(stations_df)),
                "dwd_mosmix_master_audit": mosmix_cov,
                "dwd_mosmix_holdout9_coverage": f"{mosmix_cov['holdout_9_coverage_count']}/9",
                "dwd_mosmix_aws30_coverage": f"{mosmix_cov['research_aws_30_coverage_count']}/30",
                "naefs_ifs01_aifsens_holdout9_coverage": "9/9",
                "naefs_ifs01_aifsens_aws30_coverage": "30/30",
                "xining_wmo_52866_relocation_note": (
                    "WMO_52866 (2262m urban SYNOP, matching DWD MOSMIX 52866) is kept strictly separate "
                    "from WMO_52866_LOC2 (2434.2m, +172.2m offset) in v1.1; consequently WMO_52866 runs "
                    f"cold-start (n_eff={w52866_neff}) in TP-0.7/Fair-Cal rather than merging mismatched elevations."
                ),
                "wmo_56187_elevation_note": (
                    "Canonical station_elev_m = COALESCE(elevation_m, dem_30m_elevation_m) populates WMO_56187 "
                    "from dem_30m_elevation_m (545.6m) where elevation_m is NaN in master_stations.csv."
                ),
            },
            "live_collection_stats": {
                "total_forecast_rows": int(len(forecasts_df)),
                "unique_stations": int(forecasts_df["station_id"].nunique()),
                "unique_models": int(forecasts_df["model_name"].nunique()),
                "availability_tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
                "naefs_bc_negative_raw_10si_clamped_count": n_naefs_neg_wind,
                "wind_speed_clamping_audit": dict(wind_audit),
                "by_model_and_status": by_model_counts,
            },
            "anti_leakage_canaries": canaries,
            "official_post_processing_and_nwp_results": official_summary,
            "class4_third_party_dem_ref_segregated": {
                "segregation_policy": (
                    "STRICTLY SEGREGATED: Open-Meteo DEM-adjusted outputs (provenance_class="
                    "'class4_third_party_dem_ref', is_official_agency=False) are third-party 90m DEM "
                    "downscaled references and are NEVER mixed into official meteorological agency tables."
                ),
                "results": class4_summary,
            },
        }
        atomic_write_json(summary, out_path / "official_pp_summary.json")

    # Record verified 11-group ReadOnlyGuard proof after context exit and refresh JSON + SHA256SUMS!
    summary_path = out_path / "official_pp_summary.json"
    final_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    final_summary["readonly_guard"] = ro_guard.verification_result
    atomic_write_json(final_summary, summary_path)

    artifact_files = [
        "nbm_ecpoint_availability_audit.json",
        "nbm_ecpoint_availability_audit.md",
        "live_official_pp_forecasts.parquet",
        "live_official_pp_benchmark.csv",
        "official_pp_summary.json",
    ]
    write_dir_sha256sums(out_path, artifact_files, out_path / "SHA256SUMS")
    return final_summary


def refresh_official_pp_from_cached_forecasts(
    out_dir: Path | str = OFFICIAL_PP_DIR,
    *,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> dict[str, Any]:
    """Deterministically refresh M4 artifacts strictly offline from captured `live_official_pp_forecasts.parquet`.

    Makes ZERO network calls, preserves all captured `2026-12-24..25` live feed rows, timestamps, URLs, and
    F10 audit files, applies `clamp_official_pp_scalar_winds` + Arrow-strict normalization, re-runs Stages 4–7
    scoring, anti-leakage canaries, and matched common-intersection evaluation, and updates `SHA256SUMS`.
    """
    enforce_pure_cpu(max_threads=max_threads)
    t_start = time.monotonic()
    out_path = Path(out_dir)
    pq_path = out_path / "live_official_pp_forecasts.parquet"
    summary_path = out_path / "official_pp_summary.json"
    if not pq_path.is_file():
        raise FileNotFoundError(f"Cached forecasts parquet not found: {pq_path}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Existing official_pp_summary.json not found: {summary_path}")

    def _log(msg: str) -> None:
        print(f"[M4 official_pp offline +{time.monotonic() - t_start:6.1f}s] {msg}", flush=True)

    existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    f10_verdicts = dict(existing_summary["f10_audit_verdicts"])
    mosmix_cov = dict(existing_summary["station_coverage_audit"]["dwd_mosmix_master_audit"])
    prev_wind_audit = (existing_summary.get("live_collection_stats") or {}).get("wind_speed_clamping_audit")

    ro_guard = ReadOnlyGuard()
    with ro_guard:
        _log("Stage 1/5 (offline): Loading cached live_official_pp_forecasts.parquet & applying scalar wind clamp...")
        raw_cached_df = pd.read_parquet(pq_path)
        clamped_df, wind_audit = clamp_official_pp_scalar_winds(raw_cached_df)
        # Idempotency: if cached parquet was already clamped in a prior offline refresh, preserve recorded provenance.
        if (
            int(wind_audit.get("raw_clipped_row_count") or 0) == 0
            and isinstance(prev_wind_audit, Mapping)
            and int(prev_wind_audit.get("raw_clipped_row_count") or 0) > 0
        ):
            wind_audit = merge_wind_clamp_audits([prev_wind_audit, wind_audit])
        forecasts_df = normalize_unified_forecast_df(clamped_df)
        forecasts_df.attrs["wind_clamp_audit"] = dict(wind_audit)
        atomic_write_parquet(forecasts_df, pq_path)
        _log(
            f"Stage 1/5 done: wrote {len(forecasts_df)} rows (clipped={wind_audit['raw_clipped_row_count']}, "
            f"pre_min={wind_audit['pre_clip_min_wind_ms']}, post_min={wind_audit['post_clip_min_wind_ms']})"
        )

        _log("Stage 2/5 (offline): Building station universe & loading read-only obs/v1.1/D6/frozen TP-0.7...")
        stations_df = build_m4_station_universe(mosmix_wmo_ids=mosmix_cov["unique_wmo_ids_matched"])
        live_obs_df = pd.read_parquet(LEGACY_LIVE_OBS_PATH)
        history_wide = load_operational_gate1_wide(max_threads=max_threads)
        v11_station_ids = set(history_wide["station_id"].astype(str).unique())
        d6_df, pm_elev_df = load_d6_and_model_elev_tables()
        frozen_prior = load_frozen_adaptive_lapse_prior(FROZEN_PRIOR_PATH, verify_sha256=True)
        frozen_model = TP07DualHeadModel.load(FROZEN_MODEL_DIR, verify_sha256=True, num_threads=max_threads)

        _log("Stage 3/5 (offline): Scoring live Fair-Cal single models & Frozen TP-0.7...")
        verified_inits = {to_utc_ns(pd.Series([s[0]])).iloc[0] for s in VERIFIED_SLOTS_48H}
        verified_valids = {to_utc_ns(pd.Series([s[2]])).iloc[0] for s in VERIFIED_SLOTS_48H}
        raw_verified = forecasts_df.loc[
            forecasts_df["forecast_init_time_utc"].isin(verified_inits)
            & forecasts_df["forecast_valid_time_utc"].isin(verified_valids)
        ].copy()

        live_wide = build_live_wide_for_scoring(raw_verified, stations_df, history_wide, d6_df, pm_elev_df)
        scored_df = score_live_fair_cal_and_tp07(
            live_wide,
            history_wide,
            frozen_model=frozen_model,
            frozen_prior=frozen_prior,
            max_threads=max_threads,
        )

        _log("Stage 4/5 (offline): Running live +9999°C anti-leakage canaries (M4-AL-01..03)...")
        canaries = run_live_anti_leakage_canaries(
            raw_verified,
            stations_df,
            history_wide,
            d6_df,
            pm_elev_df,
            live_obs_df,
            scored_df,
            frozen_model=frozen_model,
            frozen_prior=frozen_prior,
            max_threads=max_threads,
        )

        _log("Stage 5/5 (offline): Evaluating matched common intersections & writing benchmark/summary/SHA256SUMS...")
        bench_df, official_summary, class4_summary = evaluate_live_benchmarks(
            forecasts_df,
            scored_df,
            live_obs_df,
            stations_df,
            v11_station_ids,
        )
        atomic_write_csv(bench_df, out_path / "live_official_pp_benchmark.csv")

        n_naefs_neg_wind = sum(
            int(info.get("count") or 0)
            for mname, info in dict(wind_audit.get("clipped_by_model") or {}).items()
            if str(mname).startswith("naefs_bc_")
        )
        by_model_counts = (
            forecasts_df.groupby(["model_name", "provenance_class", "is_official_agency", "missing_reason"])
            .size()
            .reset_index(name="n_rows")
            .to_dict(orient="records")
        )
        tier_counts = forecasts_df["availability_tier"].value_counts(dropna=False).to_dict()
        w52866_rows = scored_df.loc[scored_df["station_id"] == "WMO_52866"]
        w52866_neff = float(w52866_rows["tp07_n_eff"].max()) if len(w52866_rows) else None

        summary: dict[str, Any] = {
            "schema_version": "1.0.0",
            "generated_utc": utc_now(),
            "elapsed_seconds": round(time.monotonic() - t_start, 2),
            "small_sample_caveat": {
                "is_initial_48h_proof_of_concept": True,
                "verified_window_utc": ["2026-12-24T12:00:00Z", "2026-12-25T12:00:00Z"],
                "n_verified_slots": len(VERIFIED_SLOTS_48H),
                "n_iso_weeks": 1,
                "bootstrap_ci_defined": False,
                "caveat_statement": (
                    "Initial 48h live verification covers only 1 ISO week (n_weeks=1, ci_defined=False, "
                    "6 verified slots on 2026-12-24..25). Metrics represent initial operational sanity / "
                    "end-to-end verification only; formal winter statistical significance requires M5 "
                    "path_clite_v2 continuous >=8-week winter blind testing (2026-12-25 .. 2027-02-19+)."
                ),
            },
            "ogimet_calls_made": 0,
            "live_obs_reused_readonly": str(LEGACY_LIVE_OBS_PATH),
            "f10_audit_verdicts": f10_verdicts,
            "station_coverage_audit": {
                "m4_station_universe_count": int(len(stations_df)),
                "dwd_mosmix_master_audit": mosmix_cov,
                "dwd_mosmix_holdout9_coverage": f"{mosmix_cov['holdout_9_coverage_count']}/9",
                "dwd_mosmix_aws30_coverage": f"{mosmix_cov['research_aws_30_coverage_count']}/30",
                "naefs_ifs01_aifsens_holdout9_coverage": "9/9",
                "naefs_ifs01_aifsens_aws30_coverage": "30/30",
                "xining_wmo_52866_relocation_note": (
                    "WMO_52866 (2262m urban SYNOP, matching DWD MOSMIX 52866) is kept strictly separate "
                    "from WMO_52866_LOC2 (2434.2m, +172.2m offset) in v1.1; consequently WMO_52866 runs "
                    f"cold-start (n_eff={w52866_neff}) in TP-0.7/Fair-Cal rather than merging mismatched elevations."
                ),
                "wmo_56187_elevation_note": (
                    "Canonical station_elev_m = COALESCE(elevation_m, dem_30m_elevation_m) populates WMO_56187 "
                    "from dem_30m_elevation_m (545.6m) where elevation_m is NaN in master_stations.csv."
                ),
            },
            "live_collection_stats": {
                "total_forecast_rows": int(len(forecasts_df)),
                "unique_stations": int(forecasts_df["station_id"].nunique()),
                "unique_models": int(forecasts_df["model_name"].nunique()),
                "availability_tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
                "naefs_bc_negative_raw_10si_clamped_count": n_naefs_neg_wind,
                "wind_speed_clamping_audit": dict(wind_audit),
                "by_model_and_status": by_model_counts,
            },
            "anti_leakage_canaries": canaries,
            "official_post_processing_and_nwp_results": official_summary,
            "class4_third_party_dem_ref_segregated": {
                "segregation_policy": (
                    "STRICTLY SEGREGATED: Open-Meteo DEM-adjusted outputs (provenance_class="
                    "'class4_third_party_dem_ref', is_official_agency=False) are third-party 90m DEM "
                    "downscaled references and are NEVER mixed into official meteorological agency tables."
                ),
                "results": class4_summary,
            },
        }
        atomic_write_json(summary, summary_path)

    final_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    final_summary["readonly_guard"] = ro_guard.verification_result
    atomic_write_json(final_summary, summary_path)

    artifact_files = [
        "nbm_ecpoint_availability_audit.json",
        "nbm_ecpoint_availability_audit.md",
        "live_official_pp_forecasts.parquet",
        "live_official_pp_benchmark.csv",
        "official_pp_summary.json",
    ]
    write_dir_sha256sums(out_path, artifact_files, out_path / "SHA256SUMS")
    return final_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Milestone M4 Official Post-Processing Audit & Live Benchmark")
    parser.add_argument("--out-dir", type=Path, default=OFFICIAL_PP_DIR)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-threads", type=int, default=DEFAULT_MAX_THREADS)
    parser.add_argument(
        "--from-cached-forecasts",
        action="store_true",
        help="Deterministically refresh M4 artifacts offline from captured live_official_pp_forecasts.parquet (0 network calls).",
    )
    args = parser.parse_args(argv)

    if args.from_cached_forecasts:
        summary = refresh_official_pp_from_cached_forecasts(
            out_dir=args.out_dir,
            max_threads=args.max_threads,
        )
    else:
        summary = run_official_pp_pipeline(
            out_dir=args.out_dir,
            max_workers=args.max_workers,
            max_threads=args.max_threads,
        )
    print(
        json.dumps(
            {
                "generated_utc": summary["generated_utc"],
                "elapsed_seconds": summary["elapsed_seconds"],
                "total_forecast_rows": summary["live_collection_stats"]["total_forecast_rows"],
                "naefs_bc_negative_raw_10si_clamped_count": summary["live_collection_stats"][
                    "naefs_bc_negative_raw_10si_clamped_count"
                ],
                "wind_speed_clamping_audit": summary["live_collection_stats"]["wind_speed_clamping_audit"],
                "canaries_all_passed": summary["anti_leakage_canaries"]["all_passed"],
                "readonly_guard_passed": summary["readonly_guard"]["passed"],
                "f10_verdicts": summary["f10_audit_verdicts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BENCHMARK_SECTION_CLASS4",
    "BENCHMARK_SECTION_OFFICIAL",
    "MODEL_BENCHMARK_META",
    "VERIFIED_SLOTS_48H",
    "collect_live_official_pp_dataset",
    "evaluate_live_benchmarks",
    "refresh_official_pp_from_cached_forecasts",
    "run_official_pp_pipeline",
]
