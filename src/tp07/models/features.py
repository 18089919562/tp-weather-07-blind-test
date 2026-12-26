"""Modular feature registry, block toggles, and anti-leakage guardrails for TP-Weather 0.7.

Defines:
- Canonical Base zero-history physical/multi-model feature set
- Exact 4 v1.1 ablation feature blocks (`block_a_gfs_aux`, `block_b_d7_atmos_circ_igra`,
  `block_c_d5_uniform_freshness`, `block_d_d6_micro_d8_detrended`) plus diagnostic sub-blocks
  so `@tp07-m4-ablate` can cleanly toggle any subset of `{A, B, C, D}` and audit sub-blocks
- Daily-deduplicated causal 21-30d EWMA history feature builder for `hist_head`
- Programmatic `assert_no_forbidden_features(cols, head)` guardrails enforcing AL-02..AL-05
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.common.constants import (
    BLOCK1_AUX_COLS,
    D6_STATIC_44_COLS,
    D8_DETRENDED_4,
    D8_OWN_HISTORY_21,
    D8_RAW_SPATIAL_3,
    DZ_CLIP_M,
    FORBIDDEN_AGE_TS_REGEX,
    FORBIDDEN_COLD_START_FEATURES,
    FORBIDDEN_GLOBAL_FEATURES,
    FORBIDDEN_NON_OP_REGEX,
    OP_CIRC_INDEX_MAP,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp07.common.runtime import to_utc_ns
from tp07.data.history import compute_ewma_history
from tp07.data.loader import (
    D7_CIRC_19_COLS,
    D7_GFS_FEATURE_COLS,
    D7_IFS_FEATURE_COLS,
    D7_IGRA_FEATURE_COLS,
)
from tp07.eval.anti_leakage import (
    AntiLeakageError,
    check_al03_cold_start_features,
    check_al04_global_age_and_timestamp_ban,
)

# ---------------------------------------------------------------------------
# Canonical Ablation Block Names & Short Aliases
# ---------------------------------------------------------------------------
BLOCK_A: str = "block_a_gfs_aux"
BLOCK_B: str = "block_b_d7_atmos_circ_igra"
BLOCK_C: str = "block_c_d5_uniform_freshness"
BLOCK_D: str = "block_d_d6_micro_d8_detrended"

ALL_ABLATION_BLOCKS: tuple[str, ...] = (BLOCK_A, BLOCK_B, BLOCK_C, BLOCK_D)

BLOCK_ALIASES: dict[str, str] = {
    "A": BLOCK_A,
    "a": BLOCK_A,
    "block_a": BLOCK_A,
    BLOCK_A: BLOCK_A,
    "B": BLOCK_B,
    "b": BLOCK_B,
    "block_b": BLOCK_B,
    BLOCK_B: BLOCK_B,
    "C": BLOCK_C,
    "c": BLOCK_C,
    "block_c": BLOCK_C,
    BLOCK_C: BLOCK_C,
    "D": BLOCK_D,
    "d": BLOCK_D,
    "block_d": BLOCK_D,
    BLOCK_D: BLOCK_D,
}

BLOCK_TO_SHORT: dict[str, str] = {
    BLOCK_A: "A",
    BLOCK_B: "B",
    BLOCK_C: "C",
    BLOCK_D: "D",
}

# Model family indices within TP06_MODEL_ORDER
_MODEL_IDX: dict[str, int] = {code: idx for idx, code in enumerate(TP06_MODEL_ORDER)}
_AI_MODEL_INDICES: tuple[int, ...] = tuple(
    _MODEL_IDX[c] for c in ("AIFS", "AI_GFS", "GRAPHCAST", "FCN")
)
_NWP_MODEL_INDICES: tuple[int, ...] = tuple(
    _MODEL_IDX[c]
    for c in ("IFS", "GFS", "ICON", "CMA", "JMA", "GEM", "ARPEGE", "UKMO", "G_ENS", "ENS")
)

# Extra pattern guard for Cold-Start Head so no custom history column can ever sneak in
_COLD_START_HISTORY_REGEX: re.Pattern[str] = re.compile(
    r"(?i)(?:^hist_|^ewma_|^dyn_|^gate_|^n_eff|^n_days|^alpha_|^conf_|"
    r"^d8_err|^d8_mae|^d8_rmse|^d8_obs_|^d8_model_err_corr|"
    r"^d8_bias_(?:seasonal|diurnal|elev_band|weather_regime|snow_cond|clear_night)$|"
    r"^d8_neighbor_err_)"
)

# ---------------------------------------------------------------------------
# Base Zero-History Features & Exact 4 Ablation Blocks (+ Sub-Blocks)
# ---------------------------------------------------------------------------
BASE_COLD_FEATURES: tuple[str, ...] = (
    # Cyclic forecast timing & seasonality (zero raw timestamps)
    "forecast_lead_hours",
    "sin_doy",
    "cos_doy",
    "sin_doy2",
    "cos_doy2",
    "sin_valid_hour",
    "cos_valid_hour",
    # Elevation & canonical grid-elevation mismatch (dz = model_elev - station_elev)
    "station_elev_m",
    "mean_dz_wmean",
    "dz_pos_m",
    "dz_neg_m",
    "abs_dz_m",
    "elev_x_winter",
    "dz_pos_x_winter",
    "dz_neg_x_winter",
    # Adaptive lapse prior & zero-history multi-model physical state
    "y_prior_adapt",
    "y_prior_gamma",
    "y_prior_lapse_adj",
    "y_raw_wmean",
    "cold_regime_below_zero",
    "n_models_avail",
    "adj_spread_std",
    "adj_spread_iqr",
    "adj_range",
    "raw_spread_std",
    "adj_diff_ifs",
    "adj_diff_aifs",
    "adj_diff_gfs",
    "adj_diff_icon",
    "adj_diff_aigfs",
    "adj_diff_cma",
    "adj_diff_ifs_aifs",
    "adj_diff_ifs_gfs",
    "adj_diff_ai_vs_nwp",
)

# Block A: 100% GFS surface auxiliary + pure radiative/ventilation cold-pool interactions
BLOCK_A_FEATURES: tuple[str, ...] = (
    *BLOCK1_AUX_COLS,
    "gfs_clear_calm_idx",
    "gfs_clear_calm_x_dz_pos",
    "gfs_wind_x_dz_pos",
    "gfs_rh_x_below_zero",
)

# Block B: D7 GFS upper-air + 19 operational circulation indices + non-holdout IGRA
# (sparse d7_ifs_* is separated into optional sub-block `b_d7_ifs` and OFF by default)
SUBBLOCK_B_D7_GFS: tuple[str, ...] = (
    *D7_GFS_FEATURE_COLS,
    "d7_gfs_lapse_x_dz",
    "d7_gfs_inv_x_dz_pos",
)
SUBBLOCK_B_D7_CIRC: tuple[str, ...] = tuple(D7_CIRC_19_COLS)
SUBBLOCK_B_D7_IGRA: tuple[str, ...] = tuple(D7_IGRA_FEATURE_COLS)
SUBBLOCK_B_D7_IFS_OPTIONAL: tuple[str, ...] = tuple(D7_IFS_FEATURE_COLS)

BLOCK_B_FEATURES: tuple[str, ...] = (
    *SUBBLOCK_B_D7_GFS,
    *SUBBLOCK_B_D7_CIRC,
    *SUBBLOCK_B_D7_IGRA,
)

# Block C: Uniform-stride D5 satellite features + bounded [0, 1] freshness weights
# (ZERO *_age and ZERO d5_lst_night_minus_t2m_c!)
SUBBLOCK_C_IMS: tuple[str, ...] = (
    "d5_ims_snow_binary",
    "d5_ims_snow_cover_frac_5km",
    "d5_ims_snow_duration_days",
    "d5_ims_snow_days_30d",
    "d5_ims_snow_change_rate_1d",
    "d5_ims_snow_change_rate_3d",
    "d5_ims_snow_change_rate_7d",
    "d5_ims_snowmelt_state",
    "d5_ims_freshness_w",
)
SUBBLOCK_C_MODIS_SNOW: tuple[str, ...] = (
    "d5_mod10_snow_cover_frac",
    "d5_mod10_freshness_w",
    "d5_modis_surface_albedo",
    "d5_modis_albedo_freshness_w",
)
SUBBLOCK_C_MODIS_LST: tuple[str, ...] = (
    "d5_lst_day_c",
    "d5_lst_day_freshness_w",
    "d5_lst_night_c",
    "d5_lst_thermal_anomaly_c",
    "d5_lst_night_freshness_w",
    "d5_lst_night_minus_prior",
    "d5_lst_day_minus_prior",
    "d5_lst_diurnal_range",
)
SUBBLOCK_C_MODIS_VEG: tuple[str, ...] = (
    "d5_modis_ndvi",
    "d5_modis_evi",
    "d5_modis_veg_freshness_w",
)
SUBBLOCK_C_HIMAWARI: tuple[str, ...] = (
    "d5_himawari_cloud_pct",
    "d5_himawari_ctt_c",
    "d5_himawari_freshness_w",
)

BLOCK_C_FEATURES: tuple[str, ...] = (
    *SUBBLOCK_C_IMS,
    *SUBBLOCK_C_MODIS_SNOW,
    *SUBBLOCK_C_MODIS_LST,
    *SUBBLOCK_C_MODIS_VEG,
    *SUBBLOCK_C_HIMAWARI,
)

# Block D: 44 D6 microclimate + grid offset + elevation-detrended spatial D8 (ZERO raw spatial D8!)
_D6_MICRO_43_COLS: tuple[str, ...] = tuple(
    c for c in D6_STATIC_44_COLS if c != "d6_dem_30m_elevation_m"
)
SUBBLOCK_D_D6_MICRO: tuple[str, ...] = (
    *_D6_MICRO_43_COLS,
    "d6_dem30_minus_station_elev_m",
    "d6_cap_5km_x_winter",
    "d6_valley_depth_5km_x_winter",
    "d6_svf_x_winter",
    "d6_horizon_dec_x_winter",
)
SUBBLOCK_D_GRID_OFFSET: tuple[str, ...] = (
    "d6_grid_offset_km",
    "d6_dem30_minus_model_elev_m",
)
SUBBLOCK_D_D8_DETRENDED: tuple[str, ...] = tuple(D8_DETRENDED_4)

BLOCK_D_FEATURES: tuple[str, ...] = (
    *SUBBLOCK_D_D6_MICRO,
    *SUBBLOCK_D_GRID_OFFSET,
    *SUBBLOCK_D_D8_DETRENDED,
)

# Sub-block registry for clean diagnostic ablations in M4
SUBBLOCK_REGISTRY: dict[str, tuple[str, tuple[str, ...]]] = {
    "a_gfs_aux": (BLOCK_A, BLOCK_A_FEATURES),
    "b_d7_gfs": (BLOCK_B, SUBBLOCK_B_D7_GFS),
    "b_d7_circ": (BLOCK_B, SUBBLOCK_B_D7_CIRC),
    "b_d7_igra": (BLOCK_B, SUBBLOCK_B_D7_IGRA),
    "b_d7_ifs": (BLOCK_B, SUBBLOCK_B_D7_IFS_OPTIONAL),
    "c_ims": (BLOCK_C, SUBBLOCK_C_IMS),
    "c_modis_snow": (BLOCK_C, SUBBLOCK_C_MODIS_SNOW),
    "c_modis_lst": (BLOCK_C, SUBBLOCK_C_MODIS_LST),
    "c_modis_veg": (BLOCK_C, SUBBLOCK_C_MODIS_VEG),
    "c_himawari": (BLOCK_C, SUBBLOCK_C_HIMAWARI),
    "d_d6_micro": (BLOCK_D, SUBBLOCK_D_D6_MICRO),
    "d_grid_offset": (BLOCK_D, SUBBLOCK_D_GRID_OFFSET),
    "d_d8_detrended": (BLOCK_D, SUBBLOCK_D_D8_DETRENDED),
}

DEFAULT_BLOCK_SUBBLOCKS: dict[str, tuple[str, ...]] = {
    BLOCK_A: ("a_gfs_aux",),
    BLOCK_B: ("b_d7_gfs", "b_d7_circ", "b_d7_igra"),  # b_d7_ifs strictly separated (opt-in)
    BLOCK_C: ("c_ims", "c_modis_snow", "c_modis_lst", "c_modis_veg", "c_himawari"),
    BLOCK_D: ("d_d6_micro", "d_grid_offset", "d_d8_detrended"),
}

FEATURE_BLOCK_REGISTRY: dict[str, tuple[str, ...]] = {
    "base": BASE_COLD_FEATURES,
    BLOCK_A: BLOCK_A_FEATURES,
    BLOCK_B: BLOCK_B_FEATURES,
    BLOCK_C: BLOCK_C_FEATURES,
    BLOCK_D: BLOCK_D_FEATURES,
}

# History-Head-only features derived strictly from daily-deduplicated causal 21-30d EWMA
HIST_ONLY_FEATURES: tuple[str, ...] = (
    "hist_n_eff_wmean",
    "hist_n_eff_cold",
    "hist_n_days_wmean",
    "hist_gate",
    "hist_alpha_wmean",
    "hist_conf_wmean",
    "hist_ewma_cold_bias",
    "hist_ewma_cold_bias_shrunk",
    "hist_ewma_cold_stdev",
    "hist_ewma_cold_bias_fast",
    "hist_ewma_cold_drift",
    "hist_ewma_prior_bias",
    "hist_ewma_cal_shift",
    "hist_ewma_dyn_shift",
    "hist_ewma_dyn_vs_cal",
    "hist_ewma_weighted_noise",
    "hist_ewma_weighted_spread",
    "hist_ewma_max_weight",
    "hist_ewma_ifs_bias",
    "hist_ewma_aifs_bias",
    "hist_ewma_gfs_bias",
    "hist_ewma_ifs_minus_aifs_bias",
    "hist_ewma_cold_bias_x_winter",
    "hist_ewma_cal_shift_x_winter",
)


# ---------------------------------------------------------------------------
# Block Selection & Programmatic Anti-Leakage Guardrails
# ---------------------------------------------------------------------------
def normalize_blocks(blocks: Iterable[str] | None) -> tuple[str, ...]:
    """Normalize an iterable of block names or short keys (`A`/`B`/`C`/`D`) to canonical order.

    Passing `blocks=None` enables all 4 canonical blocks `(A, B, C, D)`.
    Passing an empty iterable `()` or `[]` returns `()` (Base-only configuration).
    """
    if blocks is None:
        return ALL_ABLATION_BLOCKS
    if isinstance(blocks, (str, bytes)):
        raise TypeError("blocks must be an iterable of block names or None, not a bare string")

    resolved: set[str] = set()
    for raw in blocks:
        key = str(raw).strip()
        if key not in BLOCK_ALIASES:
            valid = sorted(set(BLOCK_ALIASES.keys()))
            raise ValueError(f"Unknown feature block {raw!r}; expected one of {valid}")
        resolved.add(BLOCK_ALIASES[key])
    return tuple(b for b in ALL_ABLATION_BLOCKS if b in resolved)


def assert_no_forbidden_features(
    cols: Iterable[str],
    head: Literal["cold", "hist", "cold_start", "history", "all"] = "cold",
) -> list[str]:
    """Hard-enforce global & head-specific anti-leakage feature bans (AL-02..AL-05).

    Raises `AntiLeakageError` immediately if ANY column violates global bans
    (target, timestamps, `*_age`, 3 raw spatial D8, non-operational cols) or
    cold-start bans (`support`, `trust`, `lat`, `lon`, `station_id`, 21 own-history D8,
    `d5_lst_night_minus_t2m_c`, `prior_offset`, `d8_mae`, `d8_drift`, custom `hist_*`/`ewma_*`).
    """
    if isinstance(cols, (str, bytes)):
        raise TypeError("cols must be an iterable of column names, not a single str")
    col_list = [str(c) for c in cols]

    head_norm = str(head).strip().lower()
    if head_norm in ("cold", "cold_start"):
        is_cold = True
    elif head_norm in ("hist", "history", "all"):
        is_cold = False
    else:
        raise ValueError(f"Unknown head={head!r}; expected 'cold' or 'hist'")

    violations: list[str] = []

    al04 = check_al04_global_age_and_timestamp_ban(col_list)
    if not al04.passed:
        violations.extend(al04.violations)

    for c in col_list:
        cl = c.lower()
        if c in FORBIDDEN_GLOBAL_FEATURES or cl in FORBIDDEN_GLOBAL_FEATURES:
            violations.append(f"Globally forbidden feature: {c!r}")
        if FORBIDDEN_AGE_TS_REGEX.search(c):
            violations.append(f"Forbidden age/timestamp feature: {c!r}")
        if FORBIDDEN_NON_OP_REGEX.search(c):
            violations.append(f"Forbidden non-operational feature: {c!r}")
        if c in D8_RAW_SPATIAL_3:
            violations.append(f"Forbidden raw spatial D8 feature: {c!r}")

    if is_cold:
        al03 = check_al03_cold_start_features(col_list)
        if not al03.passed:
            violations.extend(al03.violations)
        for c in col_list:
            cl = c.lower()
            if c in FORBIDDEN_COLD_START_FEATURES or cl in FORBIDDEN_COLD_START_FEATURES:
                violations.append(f"Forbidden cold-start feature: {c!r}")
            if c in D8_OWN_HISTORY_21:
                violations.append(f"Forbidden own-history D8 feature in cold head: {c!r}")
            if _COLD_START_HISTORY_REGEX.search(c):
                violations.append(f"Forbidden history-derived feature in cold head: {c!r}")

    if violations:
        # Deduplicate while preserving order
        uniq = list(dict.fromkeys(violations))
        raise AntiLeakageError(
            f"Forbidden features detected for head={head!r} ({len(uniq)} violations): "
            + "; ".join(uniq[:8])
        )
    return col_list


def get_feature_columns(
    head: Literal["cold", "hist"] = "cold",
    *,
    blocks: Iterable[str] | None = ALL_ABLATION_BLOCKS,
    disabled_subblocks: Iterable[str] | None = None,
    extra_subblocks: Iterable[str] | None = None,
) -> list[str]:
    """Return ordered, guardrail-verified feature list for `cold` or `hist` head."""
    active_blocks = normalize_blocks(blocks)
    disabled = set(str(s) for s in (disabled_subblocks or ()))
    extras = list(dict.fromkeys(str(s) for s in (extra_subblocks or ())))

    unknown_sub = (disabled | set(extras)) - set(SUBBLOCK_REGISTRY.keys())
    if unknown_sub:
        raise ValueError(
            f"Unknown subblock(s) {sorted(unknown_sub)}; valid={sorted(SUBBLOCK_REGISTRY.keys())}"
        )

    cols: list[str] = list(BASE_COLD_FEATURES)
    for b in active_blocks:
        for sb in DEFAULT_BLOCK_SUBBLOCKS[b]:
            if sb not in disabled:
                cols.extend(SUBBLOCK_REGISTRY[sb][1])
    for sb in extras:
        if sb not in disabled:
            cols.extend(SUBBLOCK_REGISTRY[sb][1])

    if head in ("hist", "history"):
        cols.extend(HIST_ONLY_FEATURES)

    # Deduplicate preserving order and enforce hard anti-leakage guardrails
    ordered = list(dict.fromkeys(cols))
    return assert_no_forbidden_features(ordered, head=head)


def get_block_feature_map(
    *,
    include_optional_d7_ifs: bool = False,
) -> dict[str, list[str]]:
    """Return mapping `{block_name: [col, ...]}` for inspection & M4 ablation reporting."""
    out: dict[str, list[str]] = {
        "base": list(BASE_COLD_FEATURES),
        BLOCK_A: list(BLOCK_A_FEATURES),
        BLOCK_B: list(BLOCK_B_FEATURES)
        + (list(SUBBLOCK_B_D7_IFS_OPTIONAL) if include_optional_d7_ifs else []),
        BLOCK_C: list(BLOCK_C_FEATURES),
        BLOCK_D: list(BLOCK_D_FEATURES),
        "hist_only": list(HIST_ONLY_FEATURES),
    }
    return out


# ---------------------------------------------------------------------------
# Feature Matrix Builders (Wide Slot DataFrame -> Guardrail-Checked Matrices)
# ---------------------------------------------------------------------------
def _safe_numeric(df: pd.DataFrame, col: str, n: int, *, fill_value: float = np.nan) -> np.ndarray:
    if col not in df.columns:
        return np.full(n, fill_value, dtype=np.float64)
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    if np.isfinite(fill_value):
        arr = np.where(np.isfinite(arr), arr, fill_value)
    else:
        arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr


def _safe_freshness(df: pd.DataFrame, col: str, n: int) -> np.ndarray:
    """Bounded freshness weight guaranteed finite in [0.0, 1.0] (AL-04 compliant)."""
    if col not in df.columns:
        return np.zeros(n, dtype=np.float64)
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    return np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), 0.0)


def extract_model_matrices(
    df: pd.DataFrame,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(fc_mat, dz_mat)` of shape `(N, M)` in canonical `TP06_MODEL_ORDER`."""
    n = len(df)
    m = len(model_order)
    fc_mat = np.full((n, m), np.nan, dtype=np.float64)
    dz_mat = np.full((n, m), np.nan, dtype=np.float64)

    for j, code in enumerate(model_order):
        fc_col = f"fc_{code}"
        if fc_col in df.columns:
            arr = pd.to_numeric(df[fc_col], errors="coerce").to_numpy(dtype=np.float64)
            fc_mat[:, j] = np.where(np.isfinite(arr), arr, np.nan)
        dz_col = f"dz_{code}"
        if dz_col in df.columns:
            arr = pd.to_numeric(df[dz_col], errors="coerce").to_numpy(dtype=np.float64)
            dz_mat[:, j] = np.where(np.isfinite(arr), arr, np.nan)

    # Support single-model fallback if caller passes long/minimal frame with forecast_value/dz_model_m
    if not np.any(np.isfinite(fc_mat)) and "forecast_value" in df.columns:
        gfs_j = _MODEL_IDX["GFS"]
        arr = pd.to_numeric(df["forecast_value"], errors="coerce").to_numpy(dtype=np.float64)
        fc_mat[:, gfs_j] = np.where(np.isfinite(arr), arr, np.nan)
        if "dz_model_m" in df.columns:
            dz_arr = pd.to_numeric(df["dz_model_m"], errors="coerce").to_numpy(dtype=np.float64)
            dz_mat[:, gfs_j] = np.where(np.isfinite(dz_arr), dz_arr, np.nan)

    return fc_mat, dz_mat


def _weighted_row_mean(
    mat: np.ndarray,
    avail: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Prior-weighted mean across available & finite entries per row (`NaN` if none)."""
    valid = avail & np.isfinite(mat)
    w = np.where(valid, weights[None, :], 0.0)
    w_sum = w.sum(axis=1)
    has = w_sum > 0.0
    num = np.where(valid, mat * weights[None, :], 0.0).sum(axis=1)
    out = np.full(mat.shape[0], np.nan, dtype=np.float64)
    out[has] = num[has] / w_sum[has]
    return out


def _row_spread_stats(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized `(std, iqr, range)` across finite entries per row (`NaN` if `< 2` finite)."""
    n = mat.shape[0]
    fin = np.isfinite(mat)
    cnt = fin.sum(axis=1)
    std = np.full(n, np.nan, dtype=np.float64)
    iqr = np.full(n, np.nan, dtype=np.float64)
    rng = np.full(n, np.nan, dtype=np.float64)
    ge2 = cnt >= 2
    if np.any(ge2):
        fin_sub = fin[ge2]
        sub = np.where(fin_sub, mat[ge2], np.nan)
        c = cnt[ge2]
        s0 = np.where(fin_sub, sub, 0.0)
        mean = s0.sum(axis=1) / c
        diff = np.where(fin_sub, sub - mean[:, None], 0.0)
        std[ge2] = np.sqrt(np.maximum(0.0, (diff * diff).sum(axis=1) / c))

        # IEEE-754 np.sort places NaNs at the right end of every row
        srt = np.sort(sub, axis=1)
        rows = np.arange(len(c))
        rng[ge2] = srt[rows, c - 1] - srt[rows, 0]

        p25 = 0.25 * (c - 1)
        lo25 = np.floor(p25).astype(np.int64)
        hi25 = np.ceil(p25).astype(np.int64)
        q25 = srt[rows, lo25] + (p25 - lo25) * (srt[rows, hi25] - srt[rows, lo25])

        p75 = 0.75 * (c - 1)
        lo75 = np.floor(p75).astype(np.int64)
        hi75 = np.ceil(p75).astype(np.int64)
        q75 = srt[rows, lo75] + (p75 - lo75) * (srt[rows, hi75] - srt[rows, lo75])
        iqr[ge2] = q75 - q25
    return std, iqr, rng


def _resolve_station_elev(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    if "station_elev_m" in df.columns:
        elev = _safe_numeric(df, "station_elev_m", n)
    elif "elevation" in df.columns:
        elev = _safe_numeric(df, "elevation", n)
    else:
        elev = np.full(n, np.nan, dtype=np.float64)
    if "d6_dem_30m_elevation_m" in df.columns:
        dem = _safe_numeric(df, "d6_dem_30m_elevation_m", n)
        elev = np.where(np.isfinite(elev), elev, dem)
    return elev


def build_cold_feature_matrix(
    df: pd.DataFrame,
    *,
    adjusted_mat: np.ndarray,
    y_prior_adapt: np.ndarray,
    gamma_eff: np.ndarray,
    fc_mat: np.ndarray | None = None,
    dz_mat: np.ndarray | None = None,
    blocks: Iterable[str] | None = ALL_ABLATION_BLOCKS,
    disabled_subblocks: Iterable[str] | None = None,
    extra_subblocks: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Build guardrail-verified Cold-Start Head feature matrix (`float32`, zero NaN-free-inf).

    Accepts precomputed lapse-adjusted per-model forecast matrix `adjusted_mat` `(N, M)`,
    prior-weighted composite `y_prior_adapt` `(N,)`, and effective lapse rate `gamma_eff` `(N,)`
    so training-time model-subset dropout can cleanly recompute consistent multi-model summaries.
    """
    n = len(df)
    cols_needed = get_feature_columns(
        head="cold",
        blocks=blocks,
        disabled_subblocks=disabled_subblocks,
        extra_subblocks=extra_subblocks,
    )
    need_set = set(cols_needed)

    if fc_mat is None or dz_mat is None:
        fc_raw, dz_raw = extract_model_matrices(df)
        if fc_mat is None:
            fc_mat = fc_raw
        if dz_mat is None:
            dz_mat = dz_raw

    fc_mat = np.asarray(fc_mat, dtype=np.float64)
    dz_mat = np.asarray(dz_mat, dtype=np.float64)
    adj_mat = np.asarray(adjusted_mat, dtype=np.float64)
    y_prior = np.asarray(y_prior_adapt, dtype=np.float64)
    gamma_arr = np.asarray(gamma_eff, dtype=np.float64)

    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    avail = np.isfinite(fc_mat) & np.isfinite(adj_mat)
    n_models = avail.sum(axis=1).astype(np.float64)

    valid_col = "forecast_valid_time" if "forecast_valid_time" in df.columns else "valid"
    valid_ts = to_utc_ns(df[valid_col])
    doy = valid_ts.dt.day_of_year.to_numpy(dtype=np.float64)
    angle = 2.0 * np.pi * (doy - 1.0) / 365.25
    sin_doy = np.sin(angle)
    cos_doy = np.cos(angle)
    sin_doy2 = np.sin(2.0 * angle)
    cos_doy2 = np.cos(2.0 * angle)

    vhour = valid_ts.dt.hour.to_numpy(dtype=np.float64)
    h_angle = 2.0 * np.pi * vhour / 24.0
    sin_vhour = np.sin(h_angle)
    cos_vhour = np.cos(h_angle)

    lead_col = "forecast_lead_hours" if "forecast_lead_hours" in df.columns else "lead"
    lead_h = _safe_numeric(df, lead_col, n, fill_value=24.0)

    station_elev = _resolve_station_elev(df)
    mean_dz = _weighted_row_mean(dz_mat, avail, prior_w)
    if "mean_dz_wmean" in df.columns:
        fallback_dz = _safe_numeric(df, "mean_dz_wmean", n)
        mean_dz = np.where(np.isfinite(mean_dz), mean_dz, fallback_dz)
    dz_clipped = np.where(np.isfinite(mean_dz), np.clip(mean_dz, -DZ_CLIP_M, DZ_CLIP_M), np.nan)
    dz_pos = np.where(np.isfinite(dz_clipped), np.maximum(dz_clipped, 0.0), np.nan)
    dz_neg = np.where(np.isfinite(dz_clipped), np.minimum(dz_clipped, 0.0), np.nan)
    abs_dz = np.where(np.isfinite(dz_clipped), np.abs(dz_clipped), np.nan)

    y_raw = _weighted_row_mean(fc_mat, avail, prior_w)
    lapse_adj = y_prior - y_raw
    cold_below_zero = np.where(np.isfinite(y_prior), np.minimum(y_prior, 0.0), np.nan)

    adj_std, adj_iqr, adj_rng = _row_spread_stats(np.where(avail, adj_mat, np.nan))
    raw_std, _, _ = _row_spread_stats(np.where(avail, fc_mat, np.nan))

    ai_sub = np.where(avail[:, _AI_MODEL_INDICES], adj_mat[:, _AI_MODEL_INDICES], np.nan)
    nwp_sub = np.where(avail[:, _NWP_MODEL_INDICES], adj_mat[:, _NWP_MODEL_INDICES], np.nan)
    has_ai = np.isfinite(ai_sub).any(axis=1)
    has_nwp = np.isfinite(nwp_sub).any(axis=1)
    ai_mean = np.full(n, np.nan, dtype=np.float64)
    nwp_mean = np.full(n, np.nan, dtype=np.float64)
    if np.any(has_ai):
        ai_mean[has_ai] = np.nanmean(ai_sub[has_ai], axis=1)
    if np.any(has_nwp):
        nwp_mean[has_nwp] = np.nanmean(nwp_sub[has_nwp], axis=1)
    diff_ai_nwp = ai_mean - nwp_mean

    data: dict[str, np.ndarray] = {
        "forecast_lead_hours": lead_h,
        "sin_doy": sin_doy,
        "cos_doy": cos_doy,
        "sin_doy2": sin_doy2,
        "cos_doy2": cos_doy2,
        "sin_valid_hour": sin_vhour,
        "cos_valid_hour": cos_vhour,
        "station_elev_m": station_elev,
        "mean_dz_wmean": dz_clipped,
        "dz_pos_m": dz_pos,
        "dz_neg_m": dz_neg,
        "abs_dz_m": abs_dz,
        "elev_x_winter": (station_elev / 1000.0) * cos_doy,
        "dz_pos_x_winter": (dz_pos / 1000.0) * cos_doy,
        "dz_neg_x_winter": (dz_neg / 1000.0) * cos_doy,
        "y_prior_adapt": y_prior,
        "y_prior_gamma": gamma_arr,
        "y_prior_lapse_adj": lapse_adj,
        "y_raw_wmean": y_raw,
        "cold_regime_below_zero": cold_below_zero,
        "n_models_avail": n_models,
        "adj_spread_std": adj_std,
        "adj_spread_iqr": adj_iqr,
        "adj_range": adj_rng,
        "raw_spread_std": raw_std,
        "adj_diff_ifs": np.where(avail[:, _MODEL_IDX["IFS"]], adj_mat[:, _MODEL_IDX["IFS"]] - y_prior, np.nan),
        "adj_diff_aifs": np.where(avail[:, _MODEL_IDX["AIFS"]], adj_mat[:, _MODEL_IDX["AIFS"]] - y_prior, np.nan),
        "adj_diff_gfs": np.where(avail[:, _MODEL_IDX["GFS"]], adj_mat[:, _MODEL_IDX["GFS"]] - y_prior, np.nan),
        "adj_diff_icon": np.where(avail[:, _MODEL_IDX["ICON"]], adj_mat[:, _MODEL_IDX["ICON"]] - y_prior, np.nan),
        "adj_diff_aigfs": np.where(avail[:, _MODEL_IDX["AI_GFS"]], adj_mat[:, _MODEL_IDX["AI_GFS"]] - y_prior, np.nan),
        "adj_diff_cma": np.where(avail[:, _MODEL_IDX["CMA"]], adj_mat[:, _MODEL_IDX["CMA"]] - y_prior, np.nan),
        "adj_diff_ifs_aifs": np.where(
            avail[:, _MODEL_IDX["IFS"]] & avail[:, _MODEL_IDX["AIFS"]],
            adj_mat[:, _MODEL_IDX["IFS"]] - adj_mat[:, _MODEL_IDX["AIFS"]],
            np.nan,
        ),
        "adj_diff_ifs_gfs": np.where(
            avail[:, _MODEL_IDX["IFS"]] & avail[:, _MODEL_IDX["GFS"]],
            adj_mat[:, _MODEL_IDX["IFS"]] - adj_mat[:, _MODEL_IDX["GFS"]],
            np.nan,
        ),
        "adj_diff_ai_vs_nwp": diff_ai_nwp,
    }

    # Block A: GFS surface aux
    if need_set & set(BLOCK_A_FEATURES):
        rh = _safe_numeric(df, "fc_rh_pct", n)
        cloud = _safe_numeric(df, "fc_cloud_pct", n)
        wind = _safe_numeric(df, "fc_wind_ms", n)
        clear_calm = (1.0 - np.clip(cloud, 0.0, 100.0) / 100.0) * np.exp(-np.maximum(wind, 0.0) / 3.0)
        data["fc_rh_pct"] = rh
        data["fc_cloud_pct"] = cloud
        data["fc_wind_ms"] = wind
        data["gfs_clear_calm_idx"] = clear_calm
        data["gfs_clear_calm_x_dz_pos"] = clear_calm * (dz_pos / 1000.0)
        data["gfs_wind_x_dz_pos"] = wind * (dz_pos / 1000.0)
        data["gfs_rh_x_below_zero"] = (np.clip(rh, 0.0, 100.0) / 100.0) * cold_below_zero

    # Block B: D7 GFS + 19 circ + IGRA (+ optional D7 IFS)
    if need_set & (set(BLOCK_B_FEATURES) | set(SUBBLOCK_B_D7_IFS_OPTIONAL)):
        for c in (*D7_GFS_FEATURE_COLS, *D7_CIRC_19_COLS, *D7_IGRA_FEATURE_COLS, *D7_IFS_FEATURE_COLS):
            if c not in need_set:
                continue
            if c.endswith("_freshness_w"):
                data[c] = _safe_freshness(df, c, n)
            elif c in ("d7_gfs_thermal_adv_k_day", "d7_ifs_thermal_adv_k_day"):
                v = _safe_numeric(df, c, n)
                data[c] = np.where(np.isfinite(v), np.clip(v, -35.0, 35.0), np.nan)
            else:
                data[c] = _safe_numeric(df, c, n)
        if "d7_gfs_lapse_x_dz" in need_set:
            lr = _safe_numeric(df, "d7_gfs_lapse_rate_c_km", n)
            data["d7_gfs_lapse_x_dz"] = lr * (dz_clipped / 1000.0)
        if "d7_gfs_inv_x_dz_pos" in need_set:
            inv = _safe_numeric(df, "d7_gfs_inv_strength_c", n)
            data["d7_gfs_inv_x_dz_pos"] = inv * (dz_pos / 1000.0)

    # Block C: Uniform-stride D5 + bounded [0, 1] freshness weights
    if need_set & set(BLOCK_C_FEATURES):
        for c in BLOCK_C_FEATURES:
            if c not in need_set:
                continue
            if c in ("d5_lst_night_minus_prior", "d5_lst_day_minus_prior", "d5_lst_diurnal_range"):
                continue
            if c.endswith("_freshness_w"):
                data[c] = _safe_freshness(df, c, n)
            else:
                data[c] = _safe_numeric(df, c, n)
        if need_set & {"d5_lst_night_minus_prior", "d5_lst_day_minus_prior", "d5_lst_diurnal_range"}:
            lst_n = _safe_numeric(df, "d5_lst_night_c", n)
            lst_d = _safe_numeric(df, "d5_lst_day_c", n)
            data["d5_lst_night_minus_prior"] = lst_n - y_prior
            data["d5_lst_day_minus_prior"] = lst_d - y_prior
            data["d5_lst_diurnal_range"] = lst_d - lst_n

    # Block D: D6 microclimate + grid offset + detrended spatial D8
    if need_set & set(BLOCK_D_FEATURES):
        for c in (*_D6_MICRO_43_COLS, *SUBBLOCK_D_GRID_OFFSET, *SUBBLOCK_D_D8_DETRENDED):
            if c in need_set:
                data[c] = _safe_numeric(df, c, n)
        if "d6_dem30_minus_station_elev_m" in need_set:
            dem30 = _safe_numeric(df, "d6_dem_30m_elevation_m", n)
            data["d6_dem30_minus_station_elev_m"] = dem30 - station_elev
        if "d6_cap_5km_x_winter" in need_set:
            data["d6_cap_5km_x_winter"] = _safe_numeric(df, "d6_cap_potential_5km", n) * cos_doy
        if "d6_valley_depth_5km_x_winter" in need_set:
            data["d6_valley_depth_5km_x_winter"] = (
                _safe_numeric(df, "d6_valley_depth_5km_m", n) / 1000.0
            ) * cos_doy
        if "d6_svf_x_winter" in need_set:
            data["d6_svf_x_winter"] = _safe_numeric(df, "d6_svf", n) * cos_doy
        if "d6_horizon_dec_x_winter" in need_set:
            data["d6_horizon_dec_x_winter"] = (
                _safe_numeric(df, "d6_horizon_loss_dec_sol_min", n) * np.maximum(cos_doy, 0.0)
            )

    # Assemble in exact deterministic order & replace any accidental +-Inf with NaN
    out_dict: dict[str, np.ndarray] = {}
    for col in cols_needed:
        arr = np.asarray(data[col], dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        out_dict[col] = arr.astype(np.float32)

    X = pd.DataFrame(out_dict, index=df.index)
    assert_no_forbidden_features(X.columns, head="cold")
    return X


# ---------------------------------------------------------------------------
# Causal Daily-Deduplicated 21-30d EWMA History Features (for History Head)
# ---------------------------------------------------------------------------
def compute_dual_head_ewma_features(
    df: pd.DataFrame,
    *,
    fc_mat: np.ndarray,
    adjusted_mat: np.ndarray,
    y_prior_adapt: np.ndarray,
    y_cold: np.ndarray,
    half_life_days: float = 21.0,
    fast_half_life_days: float = 10.0,
    lag_days: int = 14,
    max_window_days: int | None = None,
    gate_k: float = 3.0,
    alpha_k: float = 3.0,
    conf_k: float = 8.0,
    dedup_policy: Literal["mean", "shortest_lead"] = "mean",
    excluded_stations: Iterable[str] | None = None,
    locked_mask: np.ndarray | pd.Series | None = None,
    auto_lock_holdout_and_aws: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Compute strictly causal daily-deduplicated EWMA history features for `hist_head`.

    Returns `(hist_df, n_eff_gate, gate)`:
    - `hist_df`: DataFrame with exact `HIST_ONLY_FEATURES` columns (`float32`), index aligned to `df`
    - `n_eff_gate`: `(N,)` non-negative effective sample count driving the residual gate (`0.0` iff no history)
    - `gate`: `(N,)` in `[0, 1)`, mathematically `0.0` whenever `n_eff_gate <= 0.0`
    """
    if gate_k <= 0.0 or not np.isfinite(gate_k):
        raise ValueError(f"gate_k must be finite and > 0, got {gate_k}")

    n = len(df)
    fc_arr = np.asarray(fc_mat, dtype=np.float64)
    adj_arr = np.asarray(adjusted_mat, dtype=np.float64)
    y_prior = np.asarray(y_prior_adapt, dtype=np.float64)
    y_c = np.asarray(y_cold, dtype=np.float64)

    station_col = "station_id" if "station_id" in df.columns else "station"
    valid_col = "forecast_valid_time" if "forecast_valid_time" in df.columns else "valid"
    init_col = "forecast_init_time" if "forecast_init_time" in df.columns else "init"
    lead_col = "forecast_lead_hours" if "forecast_lead_hours" in df.columns else "lead"
    obs_col = "observation_value" if "observation_value" in df.columns else "obs"

    # Build temporary view with canonical model forecast cols + y_prior_adapt + y_cold
    work = pd.DataFrame(
        {
            station_col: df[station_col].astype(str).to_numpy(),
            valid_col: df[valid_col].to_numpy(),
            init_col: df[init_col].to_numpy(),
            lead_col: pd.to_numeric(df[lead_col], errors="coerce").fillna(24.0).to_numpy()
            if lead_col in df.columns
            else np.full(n, 24.0),
            obs_col: pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64)
            if obs_col in df.columns
            else np.full(n, np.nan, dtype=np.float64),
        },
        index=df.index,
    )
    if "obs_first_seen_utc" in df:
        work["obs_first_seen_utc"] = df["obs_first_seen_utc"]
    if "split" in df.columns:
        work["split"] = df["split"].astype(str).to_numpy()

    m_count = len(TP06_MODEL_ORDER)
    model_cols: list[str] = []
    for j, code in enumerate(TP06_MODEL_ORDER):
        col_name = f"_m_{code}"
        work[col_name] = fc_arr[:, j]
        model_cols.append(col_name)
    work["_m_prior"] = y_prior
    work["_m_cold"] = y_c
    all_hist_cols = [*model_cols, "_m_prior", "_m_cold"]

    ewma_main = compute_ewma_history(
        work,
        all_hist_cols,
        station_col=station_col,
        valid_col=valid_col,
        init_col=init_col,
        lead_col=lead_col,
        obs_col=obs_col,
        excluded_stations=excluded_stations,
        locked_mask=locked_mask,
        half_life_days=float(half_life_days),
        lag_days=int(lag_days),
        max_window_days=max_window_days,
        alpha_k=float(alpha_k),
        conf_k=float(conf_k),
        dedup_policy=dedup_policy,
        auto_lock_holdout_and_aws=auto_lock_holdout_and_aws,
    )

    ewma_fast = compute_ewma_history(
        work,
        ["_m_cold"],
        station_col=station_col,
        valid_col=valid_col,
        init_col=init_col,
        lead_col=lead_col,
        obs_col=obs_col,
        excluded_stations=excluded_stations,
        locked_mask=locked_mask,
        half_life_days=float(fast_half_life_days),
        lag_days=int(lag_days),
        max_window_days=max_window_days,
        alpha_k=float(alpha_k),
        conf_k=float(conf_k),
        dedup_policy=dedup_policy,
        auto_lock_holdout_and_aws=auto_lock_holdout_and_aws,
    )

    # Slice per-model (N, 15) vs composite prior/cold (N,)
    n_days_m = ewma_main["n_days"][:, :m_count]
    n_eff_m = ewma_main["n_eff"][:, :m_count]
    bias_m = ewma_main["ewma_bias"][:, :m_count]
    stdev_m = ewma_main["ewma_stdev"][:, :m_count]
    alpha_m = ewma_main["alpha"][:, :m_count]
    conf_m = ewma_main["conf"][:, :m_count]

    prior_bias = ewma_main["ewma_bias"][:, m_count]
    cold_n_eff = ewma_main["n_eff"][:, m_count + 1]
    cold_alpha = ewma_main["alpha"][:, m_count + 1]
    cold_bias = ewma_main["ewma_bias"][:, m_count + 1]
    cold_stdev = ewma_main["ewma_stdev"][:, m_count + 1]
    cold_bias_fast = ewma_fast["ewma_bias"][:, 0]

    avail = np.isfinite(fc_arr) & np.isfinite(adj_arr)
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    w_avail = prior_w[None, :] * avail
    w_sum = w_avail.sum(axis=1, keepdims=True)
    has_any = w_sum[:, 0] > 0.0
    w_norm = np.where(w_sum > 0.0, w_avail / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)

    # Adaptive physical error implied by adjusted_mat = fc_mat - phys_err_adapt
    phys_err_adapt = fc_arr - adj_arr
    bias_filled = np.where(np.isfinite(bias_m), bias_m, 0.0)
    corr_ewma = alpha_m * bias_filled + (1.0 - alpha_m) * np.where(np.isfinite(phys_err_adapt), phys_err_adapt, 0.0)
    adj_ewma = fc_arr - corr_ewma
    y_ewma_cal = np.where(has_any, np.nansum(adj_ewma * w_norm, axis=1), np.nan)

    # Skill-weighted dynamic EWMA blend (using 21-30d EWMA stdev, zero 120d lag!)
    stdev_filled = np.where(np.isfinite(stdev_m), stdev_m, 3.0)
    noise_m = conf_m * stdev_filled + (1.0 - conf_m) * 3.0
    skill_m = np.power(1.2 + noise_m, -1.65)
    dyn_raw = skill_m * w_norm
    dyn_sum = dyn_raw.sum(axis=1, keepdims=True)
    w_dyn = np.where(dyn_sum > 0.0, dyn_raw / np.where(dyn_sum > 0.0, dyn_sum, 1.0), w_norm)
    y_ewma_dyn = np.where(has_any, np.nansum(adj_ewma * w_dyn, axis=1), np.nan)

    n_eff_wmean = np.where(has_any, (n_eff_m * w_norm).sum(axis=1), 0.0)
    n_days_wmean = np.where(has_any, (n_days_m * w_norm).sum(axis=1), 0.0)
    alpha_wmean = np.where(has_any, (alpha_m * w_norm).sum(axis=1), 0.0)
    conf_wmean = np.where(has_any, (conf_m * w_norm).sum(axis=1), 0.0)
    weighted_noise = np.where(has_any, (noise_m * w_dyn).sum(axis=1), np.nan)
    weighted_spread = np.where(
        has_any,
        np.nansum(np.abs(adj_ewma - y_ewma_dyn[:, None]) * w_dyn, axis=1),
        np.nan,
    )
    max_weight = np.where(has_any, w_dyn.max(axis=1), np.nan)

    # Slot-level gating n_eff: strictly 0.0 whenever station has zero causal history!
    n_eff_gate = np.maximum(n_eff_wmean, cold_n_eff)
    n_eff_gate = np.where(np.isfinite(n_eff_gate) & (n_eff_gate > 0.0), n_eff_gate, 0.0)
    gate = np.where(n_eff_gate > 0.0, n_eff_gate / (n_eff_gate + float(gate_k)), 0.0)

    # When n_eff_gate == 0.0, zero/NaN out ALL history-dependent summaries cleanly
    has_hist = n_eff_gate > 0.0
    valid_ts = to_utc_ns(df[valid_col])
    cos_doy = np.cos(2.0 * np.pi * (valid_ts.dt.day_of_year.to_numpy(dtype=np.float64) - 1.0) / 365.25)

    cold_bias_clean = np.where(has_hist, cold_bias, np.nan)
    cold_bias_shrunk = np.where(has_hist & np.isfinite(cold_bias), -cold_alpha * cold_bias, 0.0)
    cold_stdev_clean = np.where(has_hist, cold_stdev, np.nan)
    cold_bias_fast_clean = np.where(has_hist, cold_bias_fast, np.nan)
    cold_drift = np.where(
        has_hist & np.isfinite(cold_bias_fast) & np.isfinite(cold_bias),
        cold_bias_fast - cold_bias,
        np.nan,
    )
    prior_bias_clean = np.where(has_hist, prior_bias, np.nan)
    cal_shift = np.where(has_hist, y_ewma_cal - y_c, 0.0)
    dyn_shift = np.where(has_hist, y_ewma_dyn - y_c, 0.0)
    dyn_vs_cal = np.where(has_hist, y_ewma_dyn - y_ewma_cal, 0.0)

    ifs_b = np.where(has_hist, bias_m[:, _MODEL_IDX["IFS"]], np.nan)
    aifs_b = np.where(has_hist, bias_m[:, _MODEL_IDX["AIFS"]], np.nan)
    gfs_b = np.where(has_hist, bias_m[:, _MODEL_IDX["GFS"]], np.nan)

    hist_data: dict[str, np.ndarray] = {
        "hist_n_eff_wmean": np.where(has_hist, n_eff_wmean, 0.0),
        "hist_n_eff_cold": np.where(has_hist, cold_n_eff, 0.0),
        "hist_n_days_wmean": np.where(has_hist, n_days_wmean, 0.0),
        "hist_gate": gate,
        "hist_alpha_wmean": np.where(has_hist, alpha_wmean, 0.0),
        "hist_conf_wmean": np.where(has_hist, conf_wmean, 0.0),
        "hist_ewma_cold_bias": cold_bias_clean,
        "hist_ewma_cold_bias_shrunk": cold_bias_shrunk,
        "hist_ewma_cold_stdev": cold_stdev_clean,
        "hist_ewma_cold_bias_fast": cold_bias_fast_clean,
        "hist_ewma_cold_drift": cold_drift,
        "hist_ewma_prior_bias": prior_bias_clean,
        "hist_ewma_cal_shift": cal_shift,
        "hist_ewma_dyn_shift": dyn_shift,
        "hist_ewma_dyn_vs_cal": dyn_vs_cal,
        "hist_ewma_weighted_noise": np.where(has_hist, weighted_noise, np.nan),
        "hist_ewma_weighted_spread": np.where(has_hist, weighted_spread, np.nan),
        "hist_ewma_max_weight": np.where(has_hist, max_weight, np.nan),
        "hist_ewma_ifs_bias": ifs_b,
        "hist_ewma_aifs_bias": aifs_b,
        "hist_ewma_gfs_bias": gfs_b,
        "hist_ewma_ifs_minus_aifs_bias": np.where(
            has_hist & np.isfinite(ifs_b) & np.isfinite(aifs_b), ifs_b - aifs_b, np.nan
        ),
        "hist_ewma_cold_bias_x_winter": np.where(
            has_hist & np.isfinite(cold_bias_clean), cold_bias_clean * cos_doy, np.nan
        ),
        "hist_ewma_cal_shift_x_winter": np.where(has_hist, cal_shift * cos_doy, 0.0),
    }

    out_dict = {
        c: np.where(np.isfinite(hist_data[c]), hist_data[c], np.nan).astype(np.float32)
        for c in HIST_ONLY_FEATURES
    }
    hist_df = pd.DataFrame(out_dict, index=df.index)
    assert_no_forbidden_features(hist_df.columns, head="hist")
    return hist_df, n_eff_gate.astype(np.float64), gate.astype(np.float64)


def mask_history_features_inplace(hist_df: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """Zero/NaN all history features on `mask` rows to simulate exact `n_eff == 0` cold-start."""
    out = hist_df.copy()
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return out
    zero_cols = {
        "hist_n_eff_wmean",
        "hist_n_eff_cold",
        "hist_n_days_wmean",
        "hist_gate",
        "hist_alpha_wmean",
        "hist_conf_wmean",
        "hist_ewma_cold_bias_shrunk",
        "hist_ewma_cal_shift",
        "hist_ewma_dyn_shift",
        "hist_ewma_dyn_vs_cal",
        "hist_ewma_cal_shift_x_winter",
    }
    for c in out.columns:
        if c in zero_cols:
            out.loc[m, c] = np.float32(0.0)
        else:
            out.loc[m, c] = np.float32(np.nan)
    return out


__all__ = [
    "ALL_ABLATION_BLOCKS",
    "BASE_COLD_FEATURES",
    "BLOCK_A",
    "BLOCK_A_FEATURES",
    "BLOCK_ALIASES",
    "BLOCK_B",
    "BLOCK_B_FEATURES",
    "BLOCK_C",
    "BLOCK_C_FEATURES",
    "BLOCK_D",
    "BLOCK_D_FEATURES",
    "BLOCK_TO_SHORT",
    "DEFAULT_BLOCK_SUBBLOCKS",
    "FEATURE_BLOCK_REGISTRY",
    "HIST_ONLY_FEATURES",
    "SUBBLOCK_B_D7_CIRC",
    "SUBBLOCK_B_D7_GFS",
    "SUBBLOCK_B_D7_IFS_OPTIONAL",
    "SUBBLOCK_B_D7_IGRA",
    "SUBBLOCK_C_HIMAWARI",
    "SUBBLOCK_C_IMS",
    "SUBBLOCK_C_MODIS_LST",
    "SUBBLOCK_C_MODIS_SNOW",
    "SUBBLOCK_C_MODIS_VEG",
    "SUBBLOCK_D_D6_MICRO",
    "SUBBLOCK_D_D8_DETRENDED",
    "SUBBLOCK_D_GRID_OFFSET",
    "SUBBLOCK_REGISTRY",
    "assert_no_forbidden_features",
    "build_cold_feature_matrix",
    "compute_dual_head_ewma_features",
    "extract_model_matrices",
    "get_block_feature_map",
    "get_feature_columns",
    "mask_history_features_inplace",
    "normalize_blocks",
]
