"""Canonical immutable constants, station cohorts, model maps, and anti-leakage governance rules.

All station tuples, split boundaries, 15-model prior weights, elevation/lapse sign conventions,
and forbidden feature sets are locked directly against `D4_D8_v1.1` and frozen `TP06` baselines.
"""

from __future__ import annotations

import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Authoritative Local Workspace & Read-Only Data Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path("/home/antigravity/tp_weather_07")
WORKSPACE_PARENT: Path = Path("/home/antigravity")
D4_D8_REPO_ROOT: Path = Path("/home/antigravity/tp_weather_d4_d8")

DEFAULT_DATA_ROOT: Path = D4_D8_REPO_ROOT / "data_staging"
DEFAULT_STAGING_ROOT: Path = DEFAULT_DATA_ROOT
DEFAULT_V11_ROOT: Path = DEFAULT_DATA_ROOT / "D4_D8_v1.1"
DEFAULT_D1_D3_ROOT: Path = D4_D8_REPO_ROOT / "cache" / "d1_d3_readonly"

BASELINE_TP06_DIR: Path = PROJECT_ROOT / "baseline_tp06_readonly"
DEFAULT_TP06_ROOT: Path = BASELINE_TP06_DIR
TP06_ROOT: Path = BASELINE_TP06_DIR / "TP06"
ARTIFACTS_ROOT: Path = PROJECT_ROOT / "artifacts"

OPERATIONAL_STRICT_V11_PATH: Path = (
    DEFAULT_V11_ROOT / "Integrated_Dataset" / "operational_strict_dataset_v1.1.parquet"
)
RESEARCH_AWS_PAIRS_V11_PATH: Path = (
    DEFAULT_V11_ROOT / "D4_research_aws_pairs" / "research_aws_forecast_pairs_v1.1.parquet"
)
RESEARCH_AWS_STATIONS_V11_PATH: Path = (
    DEFAULT_V11_ROOT / "D4_research_aws_pairs" / "research_aws_stations_v1.1.csv"
)
MASTER_STATIONS_CSV_PATH: Path = (
    DEFAULT_DATA_ROOT / "D4_地面观测与历史业务预报" / "station_metadata" / "master_stations.csv"
)

# ---------------------------------------------------------------------------
# Operational Tier & Gate 1 / Multi-Cycle Grid Constants
# ---------------------------------------------------------------------------
OPERATIONAL_STRICT: str = "operational_strict"
MIN_VALID_AVAIL_UTC: str = "2019-01-01T00:00:00Z"

GATE1_INIT_CYCLES: tuple[int, ...] = (0,)
GATE1_LEADS: tuple[int, ...] = (24, 48, 72)
GATE1_MIN_MODELS: int = 3

MULTICYCLE_INIT_CYCLES: tuple[int, ...] = (0, 6, 12, 18)
MULTICYCLE_LEADS: tuple[int, ...] = (6, 12, 18, 24, 36, 48, 60, 72, 96, 120, 144, 168)

# ---------------------------------------------------------------------------
# Frozen Station Cohorts (Verified Sorted Canonical Tuples)
# ---------------------------------------------------------------------------
HOLDOUT_9_WMOS: tuple[str, ...] = (
    "52737",
    "52754",
    "52787",
    "56046",
    "56079",
    "56146",
    "56167",
    "56182",
    "56462",
)
HOLDOUT_9_IDS: tuple[str, ...] = (
    "WMO_52737",
    "WMO_52754",
    "WMO_52787",
    "WMO_56046",
    "WMO_56079",
    "WMO_56146",
    "WMO_56167",
    "WMO_56182",
    "WMO_56462",
)

# 14 Tibet stations in operational_strict_dataset_v1.1.parquet (region.startswith("西藏"))
# Exact disjoint partition: 4 winter + 6 summer-short + 4 train-only = 14
TIBET_WINTER_4_IDS: tuple[str, ...] = (
    "WMO_55299",
    "WMO_55578",
    "WMO_55591",
    "WMO_56137",
)
TIBET_SUMMER_6_IDS: tuple[str, ...] = (
    "WMO_55228",
    "WMO_55591_AIRPORT",
    "WMO_55664",
    "WMO_55773",
    "WMO_56116",
    "WMO_56312",
)
TIBET_TRAIN_ONLY_4_IDS: tuple[str, ...] = (
    "WMO_55279",
    "WMO_55472",
    "WMO_55696",
    "WMO_56106",
)
TIBET_14_IDS: tuple[str, ...] = tuple(
    sorted(TIBET_WINTER_4_IDS + TIBET_SUMMER_6_IDS + TIBET_TRAIN_ONLY_4_IDS)
)

# 53 Core evaluated stations (exact parity across val_core=10,816 and test_core=7,962)
# Exact disjoint partition: 27 year-round (7,325 rows) + 26 summer-short (637 rows) = 53
CORE_27_YR_IDS: tuple[str, ...] = (
    "WMO_52323",
    "WMO_52818",
    "WMO_52836",
    "WMO_52866_AIRPORT",
    "WMO_52866_LOC2",
    "WMO_52983",
    "WMO_55299",
    "WMO_55578",
    "WMO_55591",
    "WMO_56029",
    "WMO_56033",
    "WMO_56080",
    "WMO_56137",
    "WMO_56247",
    "WMO_56257",
    "WMO_56385",
    "WMO_56571",
    "WMO_56586",
    "WMO_56651",
    "WMO_56671",
    "WMO_56684",
    "WMO_56691",
    "WMO_56751",
    "WMO_56778",
    "WMO_56778_AIRPORT",
    "WMO_56786",
    "WMO_57707",
)
CORE_26_SHORT_IDS: tuple[str, ...] = (
    "ICAO_ZLLL",
    "WMO_51711",
    "WMO_51886",
    "WMO_52436",
    "WMO_52602",
    "WMO_52713",
    "WMO_52908",
    "WMO_52955",
    "WMO_52996",
    "WMO_55228",
    "WMO_55591_AIRPORT",
    "WMO_55664",
    "WMO_55773",
    "WMO_56004",
    "WMO_56018",
    "WMO_56021",
    "WMO_56065",
    "WMO_56116",
    "WMO_56144",
    "WMO_56152",
    "WMO_56172",
    "WMO_56312",
    "WMO_56357",
    "WMO_56374",
    "WMO_56444",
    "WMO_56748",
)
CORE_53_IDS: tuple[str, ...] = tuple(sorted(CORE_27_YR_IDS + CORE_26_SHORT_IDS))

# 6 train-only is_tp_core stations (0 rows in val/test; 4 Tibet + WMO_52866 + WMO_56768)
CORE_TRAIN_ONLY_6_IDS: tuple[str, ...] = (
    "WMO_52866",
    "WMO_55279",
    "WMO_55472",
    "WMO_55696",
    "WMO_56106",
    "WMO_56768",
)
CORE_ALL_68_IDS: tuple[str, ...] = tuple(
    sorted(CORE_53_IDS + CORE_TRAIN_ONLY_6_IDS + HOLDOUT_9_IDS)
)

# Edge-case operational stations
ELEV_NAN_4_IDS: tuple[str, ...] = ("WMO_51656", "WMO_51777", "WMO_52267", "WMO_56187")
DEC_SHADOW_2_IDS: tuple[str, ...] = ("WMO_38856", "WMO_51711")

# 30 Research AWS high-altitude zero-history benchmark stations (100% disjoint from op_strict)
RESEARCH_AWS_30_IDS: tuple[str, ...] = (
    "RES_KQG_AWS",
    "RES_LAKES_LAC_NORTH",
    "RES_LAKES_LMC",
    "RES_PAR4_4600",
    "RES_PAR4_4641",
    "RES_PAR4_4674",
    "RES_PAR4_4686",
    "RES_PAR4_4745",
    "RES_PAR4_4833",
    "RES_PAR94_4948",
    "RES_PAR94_4990",
    "RES_PAR94_5028",
    "RES_PAR94_5098",
    "RES_PAR94_5218",
    "RES_PAR94_5261",
    "RES_PAR94_5302",
    "RES_PYR_KALAPATTHAR",
    "RES_PYR_LUKLA",
    "RES_PYR_NAMCHE",
    "RES_PYR_PHERICHE",
    "RES_PYR_PYRAMID",
    "RES_YANONG_4258",
    "RES_YANONG_4299",
    "RES_YANONG_4305",
    "RES_YANONG_4340",
    "RES_YANONG_4383",
    "RES_YANONG_4387",
    "RES_YANONG_4442",
    "RES_YANONG_4456",
    "RES_YANONG_AWS23",
)
RESEARCH_AWS_GE4500_18_IDS: tuple[str, ...] = (
    "RES_KQG_AWS",
    "RES_LAKES_LAC_NORTH",
    "RES_LAKES_LMC",
    "RES_PAR4_4600",
    "RES_PAR4_4641",
    "RES_PAR4_4674",
    "RES_PAR4_4686",
    "RES_PAR4_4745",
    "RES_PAR4_4833",
    "RES_PAR94_4948",
    "RES_PAR94_4990",
    "RES_PAR94_5028",
    "RES_PAR94_5098",
    "RES_PAR94_5218",
    "RES_PAR94_5261",
    "RES_PAR94_5302",
    "RES_PYR_KALAPATTHAR",
    "RES_PYR_PYRAMID",
)
RESEARCH_AWS_GE5000_9_IDS: tuple[str, ...] = (
    "RES_KQG_AWS",
    "RES_LAKES_LMC",
    "RES_PAR94_5028",
    "RES_PAR94_5098",
    "RES_PAR94_5218",
    "RES_PAR94_5261",
    "RES_PAR94_5302",
    "RES_PYR_KALAPATTHAR",
    "RES_PYR_PYRAMID",
)
RESEARCH_AWS_NO_G1_IDS: tuple[str, ...] = ("RES_LAKES_LMC",)

# ---------------------------------------------------------------------------
# Canonical 15 Operational Class-1 Models & TP06 Prior Weights
# ---------------------------------------------------------------------------
# Exact TP06/src/model06.py RAW order
TP06_MODEL_ORDER: tuple[str, ...] = (
    "IFS",
    "AIFS",
    "GFS",
    "ICON",
    "CMA",
    "AI_GFS",
    "JMA",
    "GEM",
    "ARPEGE",
    "UKMO",
    "G_ENS",
    "ENS",
    "AENS",
    "GRAPHCAST",
    "FCN",
)

MODEL_NAME_TO_SHORT: dict[str, str] = {
    "ecmwf_ifs_hres": "IFS",
    "ecmwf_aifs_single": "AIFS",
    "noaa_gfs": "GFS",
    "dwd_icon_global": "ICON",
    "cma_grapes_global": "CMA",
    "noaa_aigfs": "AI_GFS",
    "jma_gsm": "JMA",
    "eccc_gem_global": "GEM",
    "mf_arpege_world": "ARPEGE",
    "ukmo_global_10km": "UKMO",
    "noaa_gefs_mean": "G_ENS",
    "ecmwf_ifs_ens_mean": "ENS",
    "ecmwf_aifs_ens_mean": "AENS",
    "noaa_graphcastgfs": "GRAPHCAST",
    "noaa_fcngfs": "FCN",
}
SHORT_TO_MODEL_NAME: dict[str, str] = {v: k for k, v in MODEL_NAME_TO_SHORT.items()}

CLASS1_15_MODELS: tuple[str, ...] = tuple(sorted(MODEL_NAME_TO_SHORT.keys()))

TP06_PRIOR_WEIGHTS: dict[str, float] = {
    "IFS": 20.0,
    "AIFS": 26.0,
    "GFS": 6.0,
    "ICON": 8.0,
    "CMA": 6.0,
    "AI_GFS": 11.0,
    "JMA": 5.0,
    "GEM": 4.0,
    "ARPEGE": 4.0,
    "UKMO": 8.0,
    "G_ENS": 6.0,
    "ENS": 6.0,
    "AENS": 6.0,
    "GRAPHCAST": 6.0,
    "FCN": 6.0,
}
TP06_PRIOR_WEIGHTS_BY_MODEL: dict[str, float] = {
    SHORT_TO_MODEL_NAME[k]: v for k, v in TP06_PRIOR_WEIGHTS.items()
}
TP06_PRIOR_WEIGHTS_ARRAY: tuple[float, ...] = tuple(
    TP06_PRIOR_WEIGHTS[code] for code in TP06_MODEL_ORDER
)

# ---------------------------------------------------------------------------
# Split Boundaries, Purge Gaps, Elevation/Sign & Scoring/Bootstrap Constants
# ---------------------------------------------------------------------------
TRAIN_VALID_MAX_UTC: str = "2024-06-27T23:59:59Z"
VAL_INIT_MIN_UTC: str = "2024-07-12T00:00:00Z"
VAL_VALID_MIN_UTC: str = "2024-07-15T00:00:00Z"
VAL_VALID_MAX_UTC: str = "2025-06-30T23:59:59Z"
TEST_INIT_MIN_UTC: str = "2025-07-12T00:00:00Z"
TEST_VALID_MIN_UTC: str = "2025-07-15T00:00:00Z"
WINTER_2526_START_UTC: str = "2025-12-01T00:00:00Z"
WINTER_2526_END_UTC: str = "2026-02-28T23:59:59Z"

PURGE_MIN_HOURS_FULL: float = 168.0
PURGE_MIN_DAYS_TRAIN_VAL: int = 14
PURGE_MIN_DAYS_VAL_TEST: int = 12

# Canonical Elevation & Lapse-Rate Prior Sign Contract:
#   station_elev_m = COALESCE(elevation, d6_dem_30m_elevation_m)
#   dz_model_m = model_grid_elevation_m - station_elev_m
#   phys_err = -gamma * clip(dz_model_m, -DZ_CLIP_M, DZ_CLIP_M)
#   adjusted = forecast_value - phys_err = forecast_value + gamma * clip(dz_model_m, -DZ_CLIP_M, DZ_CLIP_M)
DZ_CLIP_M: float = 2000.0
FIXED_LAPSE_GAMMA: float = 0.005
GAMMA_MIN: float = 0.0
GAMMA_MAX: float = 0.008

# TP06 Scoring & Bootstrap Constants (exact parity with TP06/src/scoring.py)
BOOTSTRAP_DRAWS: int = 2000
BOOTSTRAP_SEED: int = 60624
BOOTSTRAP_WEEK_FREQ: str = "W-SUN"
WIN_RATE_TOL: float = 1e-10

# ---------------------------------------------------------------------------
# Disjoint D8 Partitions, Availability Timestamps, Freshness & D6/D7 Maps
# ---------------------------------------------------------------------------
# Exact disjoint partition of all 35 d8_* columns in operational_strict_dataset_v1.1.parquet:
#   2 avail + 3 raw_spatial + 21 own_history + 5 spread + 4 detrended == 35
D8_RAW_SPATIAL_3: tuple[str, ...] = (
    "d8_bias_elev_band",
    "d8_neighbor_err_7d",
    "d8_neighbor_err_30d",
)
D8_OWN_HISTORY_21: tuple[str, ...] = (
    "d8_err_1d",
    "d8_err_3d",
    "d8_err_7d",
    "d8_err_14d",
    "d8_err_30d",
    "d8_err_90d",
    "d8_err_ewma_hl7d",
    "d8_err_ewma_hl14d",
    "d8_mae_7d",
    "d8_mae_30d",
    "d8_mae_90d",
    "d8_rmse_30d",
    "d8_bias_seasonal",
    "d8_bias_diurnal",
    "d8_bias_weather_regime",
    "d8_bias_snow_cond",
    "d8_bias_clear_night",
    "d8_obs_t2m_latest",
    "d8_obs_trend_24h",
    "d8_model_err_corr_ifs_gfs_60d",
    "d8_model_err_corr_ifs_aifs_60d",
)
D8_MULTIMODEL_SPREAD_5: tuple[str, ...] = (
    "d8_n_models_avail",
    "d8_model_spread_std",
    "d8_model_spread_iqr",
    "d8_model_diff_ifs_gfs",
    "d8_model_diff_ifs_aifs",
)
D8_DETRENDED_4: tuple[str, ...] = (
    "d8_detrended_elev_band_id",
    "d8_detrended_bias_elev_band",
    "d8_detrended_neighbor_err_7d",
    "d8_detrended_neighbor_err_30d",
)

OP_AVAIL_TIME_14: tuple[str, ...] = (
    "d5_ims_avail_time_utc",
    "d5_mod10_avail_time_utc",
    "d5_modis_albedo_avail_time_utc",
    "d5_lst_day_avail_time_utc",
    "d5_lst_night_avail_time_utc",
    "d5_lst_avail_time_utc",
    "d5_modis_veg_avail_time_utc",
    "d5_himawari_avail_time_utc",
    "d7_gfs_avail_time_utc",
    "d7_ifs_avail_time_utc",
    "d7_igra_avail_time_utc",
    "d7_circ_avail_time_utc",
    "d8_avail_time_utc",
    "d8_detrended_avail_time_utc",
)

OP_STRICT_TOLERANCES_HOURS: dict[str, float] = {
    "d5_ims_avail_time_utc": 168.0,
    "d5_mod10_avail_time_utc": 336.0,
    "d5_modis_albedo_avail_time_utc": 720.0,
    "d5_lst_day_avail_time_utc": 336.0,
    "d5_lst_night_avail_time_utc": 336.0,
    "d5_lst_avail_time_utc": 336.0,
    "d5_modis_veg_avail_time_utc": 1080.0,
    "d5_himawari_avail_time_utc": 24.0,
    "d7_gfs_avail_time_utc": 48.0,
    "d7_ifs_avail_time_utc": 48.0,
    "d7_igra_avail_time_utc": 24.0,
    "d7_circ_avail_time_utc": 336.0,
    "d8_avail_time_utc": 2160.0,
    "d8_detrended_avail_time_utc": 720.0,
}

OP_FRESHNESS_W_10: tuple[str, ...] = (
    "d5_ims_freshness_w",
    "d5_mod10_freshness_w",
    "d5_modis_albedo_freshness_w",
    "d5_lst_day_freshness_w",
    "d5_lst_night_freshness_w",
    "d5_modis_veg_freshness_w",
    "d5_himawari_freshness_w",
    "d7_gfs_freshness_w",
    "d7_ifs_freshness_w",
    "d7_igra_freshness_w",
)

# All 19 operational_strict circulation indices in circulation_indices_v1.1.parquet
OP_CIRC_INDEX_MAP: dict[str, str] = {
    "ao_daily": "d7_ao_daily",
    "nao_daily": "d7_nao_daily",
    "mjo_rmm1": "d7_mjo_rmm1",
    "mjo_rmm2": "d7_mjo_rmm2",
    "mjo_rmm_amp": "d7_mjo_rmm_amp",
    "mjo_rmm_phase": "d7_mjo_rmm_phase",
    "mjo_romi_pc1": "d7_mjo_romi_pc1",
    "mjo_romi_pc2": "d7_mjo_romi_pc2",
    "mjo_romi_amp": "d7_mjo_romi_amp",
    "nino34_weekly_anom": "d7_nino34_weekly_anom",
    "westerly_jet_speed_200hpa_ms": "d7_jet_speed_200hpa_ms",
    "westerly_jet_lat_200hpa_deg": "d7_jet_lat_200hpa_deg",
    "tp_thermal_anom_500_200_k": "d7_tp_thermal_anom_500_200_k",
    "tp_thermal_skt_minus_t2m_anom_k": "d7_tp_thermal_skt_minus_t2m_anom_k",
    "tp_thermal_skt_minus_t2m_raw_k": "d7_tp_thermal_skt_minus_t2m_raw_k",
    "eawm_jhun_lee_winter_ms": "d7_eawm_jhun_lee_winter_ms",
    "easm_wang_fan_ms": "d7_easm_wang_fan_ms",
    "sami_wang_fan_ms": "d7_sami_wang_fan_ms",
    "sami_webster_yang_ms": "d7_sami_webster_yang_ms",
}

# Curated 44 static D6 microclimate columns present in both operational_strict v1.1 and research_aws_stations v1.1
D6_STATIC_44_COLS: tuple[str, ...] = (
    "d6_dem_30m_elevation_m",
    "d6_svf",
    "d6_slope_1km_deg",
    "d6_tpi_5km",
    "d6_relief_5km",
    "d6_valley_depth_5km_m",
    "d6_glacier_dist_km",
    "d6_lake_dist_km",
    "d6_cap_potential_500m",
    "d6_cap_potential_1km",
    "d6_cap_potential_5km",
    "d6_cap_potential_10km",
    "d6_cap_sink_depth_m",
    "d6_cap_sink_depth_15km_m",
    "d6_pot_rad_jun_sol_wm2",
    "d6_pot_rad_dec_sol_wm2",
    "d6_pot_rad_annual_wm2",
    "d6_insol_jun_sol_mj_m2_day",
    "d6_insol_dec_sol_mj_m2_day",
    "d6_topo_sunrise_utc_hr_jun_sol",
    "d6_topo_sunrise_utc_hr_dec_sol",
    "d6_topo_sunset_utc_hr_dec_sol",
    "d6_horizon_loss_jun_sol_min",
    "d6_horizon_loss_dec_sol_min",
    "d6_horizon_loss_annual_min",
    "d6_svf_5km",
    "d6_tpi_1km",
    "d6_tpi_25km",
    "d6_valley_depth_1km_m",
    "d6_valley_depth_25km_m",
    "d6_ridge_dist_km",
    "d6_curv_profile_1km_m1",
    "d6_curv_plan_1km_m1",
    "d6_curv_mean_1km_m1",
    "d6_glacier_frac_5km",
    "d6_glacier_frac_25km",
    "d6_lake_frac_5km",
    "d6_nearest_lake_area_km2",
    "d6_lc_forest_1km",
    "d6_lc_grass_1km",
    "d6_lc_bare_1km",
    "d6_lc_snow_ice_1km",
    "d6_lc_water_1km",
    "d6_lc_built_1km",
)

BLOCK1_AUX_COLS: tuple[str, ...] = ("fc_rh_pct", "fc_cloud_pct", "fc_wind_ms")

# ---------------------------------------------------------------------------
# Hard Anti-Leakage Regexes & Forbidden Feature Sets (Zero-FP / Zero-FN)
# ---------------------------------------------------------------------------
# Matches 18/18 timestamp cols in op_strict_v1.1 (17 Arrow ts + forecast_valid_bjt),
# 3/3 *_age cols in TP06 (lst_age, mod_age, air_age), 100% synthetic *_age*,
# and 0/168 non-timestamp op_strict cols & 0 benign words (average/coverage/stage/drainage).
FORBIDDEN_AGE_TS_REGEX: re.Pattern[str] = re.compile(
    r"(?i)(?:(?:^|_)age(?:$|_)|_avail_time_utc$|"
    r"^forecast_init_time(?:_utc)?$|^forecast_valid_time(?:_utc)?$|"
    r"^forecast_valid_bjt$|^actual_available_time$|"
    r"^(?:earliest_)?avail_time_utc$|^valid_time_utc$|^init_time_utc$)"
)

# Aligned 1:1 with build_v11_integrated.py & test_v11_e2e_audit.py.
# Matches 0/186 op_strict_v1.1 cols (explicitly preserves d7_mjo_romi_*, d7_nino34_weekly_anom,
# noaa_graphcastgfs, noaa_fcngfs, and canonical Class-1 wide short-code *_GRAPHCAST columns),
# 24/24 research_candidate-only cols, 0/48 TP06 cols.
# Token boundaries ensure 'romi' NEVER false-positives on 'omi'.
FORBIDDEN_NON_OP_REGEX: re.Pattern[str] = re.compile(
    r"^(?!(?:(?:fc|dz|model_elev|grid_offset|dem30_minus_model|"
    r"d8_det_eb|d8_det_n7|d8_det_n30|d8_err30|d8_mae30|e30|a30|"
    r"adj|bias|ewma_bias|ewma_stdev|n_eff|n_days|alpha|conf|w)_)?GRAPHCAST$)"
    r"(?s:.*)(?i:(?:era[-_]?5|ceres(?:[-_]?syn1deg)?|syn1deg|"
    r"gap[-_]?fill|cloud[-_]?free[-_]?ndsi|esa[-_\s]?cci|permafrost|"
    r"reanalysis|hindcast|reforecast|arco[-_]?era|"
    r"pangu|graphcast(?![-_]?gfs)|fourcastnet(?![-_]?gfs)|fuxi|aurora|gencast|neuralgcm|"
    r"(?:^|[\W_])wb2(?![-_]?(?:hres|ifs))(?:$|[\W_])|"
    r"oni[-_]?3m|(?:^|[\W_])(?:oni|dmi|iod|omi)(?:$|[\W_])|"
    r"nino[-_]?3[._-]?4(?!_?weekly)))"
)

FORBIDDEN_GLOBAL_FEATURES: frozenset[str] = frozenset(
    {
        # Target & audit/metadata non-features
        "observation_value",
        "obs",
        "obs_t2m_c",
        "target",
        "actual_available_time",
        "forecast_init_time",
        "forecast_valid_time",
        "forecast_valid_bjt",
        "target_group_id",
        "split",
        "operational_tier",
        "provenance_class",
        "availability_tier",
        "quality_flag",
        "source",
        # All 14 *_avail_time_utc columns
        *OP_AVAIL_TIME_14,
        # 3 raw non-detrended spatial D8 columns (causes topographic double-warming / 5.007 C MAE blowup)
        *D8_RAW_SPATIAL_3,
        # TP06 legacy raw age columns
        "lst_age",
        "mod_age",
        "air_age",
    }
)

FORBIDDEN_COLD_START_FEATURES: frozenset[str] = frozenset(
    FORBIDDEN_GLOBAL_FEATURES
    | {
        # Location / station identity memorization
        "station_id",
        "station",
        "lat",
        "lon",
        "latitude",
        "longitude",
        # History-proxy & shrinkage-weight features (TP06 root cause #1)
        "support",
        "trust",
        "prior_offset",
        "d8_mae",
        "d8_drift",
        "dynamic_shift",
        "weighted_noise",
        "gfs_weight",
        "ifs_weight",
        "max_weight",
        "n_hist",
        "n_eff",
        "hist_n",
        "hist_bias",
        "hist_ewma",
        "hist_stdev",
        # Station-T2m-derived D5 feature (100% NaN on holdout_test)
        "d5_lst_night_minus_t2m_c",
        # All 21 own-station-history D8 columns (46.6%-99.1% non-null on holdout_test)
        *D8_OWN_HISTORY_21,
    }
)
