"""Milestone M4 (`tp07_eval.official_pp`): Official Post-Processing Audit, Live Collectors & Benchmark.

Exports the reusable live collector API contracted for Milestone M5 (`path_clite_v2`) in
`PROJECT.md § Interface Contracts #4` alongside lazy-loaded CLI module entrypoints so
`python -m tp07_eval.official_pp.{availability_audit,run_official_pp}` runs with zero `runpy` warnings.
"""

from __future__ import annotations

import importlib
from typing import Any

from tp07_eval.official_pp.collectors import (
    MISSING_REASONS,
    SCALAR_WIND_COLUMNS,
    UNIFIED_FORECAST_COLUMNS,
    VECTOR_WIND_COLUMNS,
    audit_dwd_mosmix_station_coverage,
    clamp_official_pp_scalar_winds,
    decode_naefs_grib2_bytes,
    empty_unified_forecast_df,
    fetch_dwd_mosmix,
    fetch_ecmwf_aifs_ens,
    fetch_ecmwf_ifs_0p1,
    fetch_naefs_bc,
    fetch_open_meteo_dem_ref,
    fetch_raw_nwp_comparators,
    match_stations_to_mosmix,
    merge_wind_clamp_audits,
    parse_mosmix_kmz_bytes,
    parse_open_meteo_single_runs_json,
    resolve_causal_mosmix_cycle,
)
from tp07_eval.official_pp.http_utils import (
    AVAILABILITY_TIERS,
    IPv4HTTPAdapter,
    bilinear_sample_regular_ll,
    build_http_session,
    classify_availability_tier,
    parse_http_last_modified,
    request_with_retry,
)
from tp07_eval.official_pp.live_scorer import (
    build_live_wide_for_scoring,
    build_m4_station_universe,
    compute_causal_d8_detrended_for_live,
    run_live_anti_leakage_canaries,
    score_live_fair_cal_and_tp07,
)

_LAZY_AUDIT_EXPORTS = frozenset(
    {
        "TP_BBOX",
        "analyze_eccc_prognos_geojson",
        "analyze_nbm_global_idx",
        "audit_station_overlap_with_traps",
        "compute_circular_lon_gap",
        "decode_grib2_grid_bounds",
        "extract_bulletin_station_ids",
        "filter_opencharts_ecpoint",
        "parse_grib2_idx",
        "parse_ndbc_station_table",
        "render_audit_markdown_zh",
        "resolve_msg1_byte_range",
        "run_availability_audit",
    }
)
_LAZY_RUNNER_EXPORTS = frozenset(
    {
        "BENCHMARK_SECTION_CLASS4",
        "BENCHMARK_SECTION_OFFICIAL",
        "refresh_official_pp_from_cached_forecasts",
        "run_official_pp_pipeline",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_AUDIT_EXPORTS:
        mod = importlib.import_module("tp07_eval.official_pp.availability_audit")
        return getattr(mod, name)
    if name in _LAZY_RUNNER_EXPORTS:
        mod = importlib.import_module("tp07_eval.official_pp.run_official_pp")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AVAILABILITY_TIERS",
    "BENCHMARK_SECTION_CLASS4",
    "BENCHMARK_SECTION_OFFICIAL",
    "IPv4HTTPAdapter",
    "MISSING_REASONS",
    "SCALAR_WIND_COLUMNS",
    "TP_BBOX",
    "UNIFIED_FORECAST_COLUMNS",
    "VECTOR_WIND_COLUMNS",
    "analyze_eccc_prognos_geojson",
    "analyze_nbm_global_idx",
    "audit_dwd_mosmix_station_coverage",
    "audit_station_overlap_with_traps",
    "bilinear_sample_regular_ll",
    "build_http_session",
    "build_live_wide_for_scoring",
    "build_m4_station_universe",
    "clamp_official_pp_scalar_winds",
    "classify_availability_tier",
    "compute_causal_d8_detrended_for_live",
    "compute_circular_lon_gap",
    "decode_grib2_grid_bounds",
    "decode_naefs_grib2_bytes",
    "empty_unified_forecast_df",
    "extract_bulletin_station_ids",
    "fetch_dwd_mosmix",
    "fetch_ecmwf_aifs_ens",
    "fetch_ecmwf_ifs_0p1",
    "fetch_naefs_bc",
    "fetch_open_meteo_dem_ref",
    "fetch_raw_nwp_comparators",
    "filter_opencharts_ecpoint",
    "match_stations_to_mosmix",
    "merge_wind_clamp_audits",
    "parse_grib2_idx",
    "parse_http_last_modified",
    "parse_mosmix_kmz_bytes",
    "parse_ndbc_station_table",
    "parse_open_meteo_single_runs_json",
    "refresh_official_pp_from_cached_forecasts",
    "render_audit_markdown_zh",
    "request_with_retry",
    "resolve_causal_mosmix_cycle",
    "resolve_msg1_byte_range",
    "run_availability_audit",
    "run_live_anti_leakage_canaries",
    "run_official_pp_pipeline",
    "score_live_fair_cal_and_tp07",
]
