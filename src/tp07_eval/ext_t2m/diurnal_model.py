"""Isomorphic 5-Seed Diurnal-Aware Dual-Head Model (`TP07ExtT2mModel`) for M2 Track B.

Standalone pure-CPU dual-head model mirroring TP-0.7 Round 1 (`Selected(A+D)`) while curing all
legacy single-valid-hour traps without mutating `/home/antigravity/tp_weather_07/`:
- Uses `DiurnalAdaptiveLapsePrior` (`gamma in [0.0, 0.012] °C/m`) with ZERO `0.008` hard-clipping.
- Enforces `separate_valid_hours=True` on BOTH 21d main and 10d fast causal EWMA history passes.
- Exact `102` cold features (`95` Selected(A+D) + `7` diurnal physics interactions; strictly excluding
  `init_cycle_utc`/`sin_init_hour`/`cos_init_hour`) and `128` hist features (`102` + `24` `HIST_ONLY`
  + `2` diurnal hist interactions properly masked/jittered during all-season history dropout).
- Programmatically enforces hard-banned feature checks (`HARD_BANNED_COLD_EXACT`, `assert_no_forbidden_features`,
  `check_al03_cold_start_features`, `check_al04_global_age_and_timestamp_ban`, `_COLD_START_HISTORY_REGEX`)
  in feature building, `fit()`, `predict_components()`, `save()`, and `load()` on BOTH DataFrames AND every
  LightGBM booster's `feature_name()`.
- Exact cold-start mathematical identity: `y_hat == y_cold` and `seed_s == cold_seed_s` bit-for-bit when `n_eff == 0`.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp07.common.checksums import parse_sha256sums, sha256_bytes, sha256_file
from tp07.common.constants import (
    D8_OWN_HISTORY_21,
    D8_RAW_SPATIAL_3,
    FORBIDDEN_COLD_START_FEATURES,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    OP_AVAIL_TIME_14,
    RESEARCH_AWS_30_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
    TRAIN_VALID_MAX_UTC,
)
from tp07.common.runtime import assert_lgb_cpu_params
from tp07.eval.anti_leakage import (
    check_al01_holdout_and_aws_isolation,
    check_al03_cold_start_features,
    check_al04_global_age_and_timestamp_ban,
)
from tp07.models.cold_head import (
    DEFAULT_COLD_LGB_PARAMS,
    DEFAULT_SEEDS,
    _mask_aux_columns_inplace,
    compute_cell_weights,
    make_cell_mae_feval,
    make_station_group_folds,
)
from tp07.models.features import (
    BLOCK_A_FEATURES,
    HIST_ONLY_FEATURES,
    _COLD_START_HISTORY_REGEX,
    _MODEL_IDX,
    _weighted_row_mean,
    assert_no_forbidden_features,
    build_cold_feature_matrix,
    extract_model_matrices,
    get_feature_columns,
    mask_history_features_inplace,
)
from tp07.models.hist_head import (
    DEFAULT_HIST_LGB_PARAMS,
    _make_gated_cell_mae_feval,
    _make_gated_huber_objective,
    apply_gated_residual,
    compute_history_gate,
)

from tp07_eval.common.config import (
    DEFAULT_MAX_THREADS,
    assert_safe_output_path,
    atomic_write_json,
    atomic_write_text,
    enforce_pure_cpu,
    to_utc_ns,
)
from tp07_eval.ext_t2m.calibration_ext import (
    DIURNAL_EXTRA_HIST_FEATURES,
    compute_dual_head_ewma_features_ext,
)
from tp07_eval.ext_t2m.diurnal_lapse import (
    DEFAULT_DIURNAL_PRIOR_FILENAME,
    DiurnalAdaptiveLapseConfig,
    DiurnalAdaptiveLapsePrior,
)

class CheckpointPauseError(RuntimeError):
    """Raised cleanly when a resumable training stage hits `max_wall_sec` after checkpointing progress."""


EXT_BLOCKS: tuple[str, ...] = ("block_a_gfs_aux", "block_d_d6_micro_d8_detrended")

DIURNAL_EXTRA_COLD_FEATURES: tuple[str, ...] = (
    "dz_pos_x_cos_vh",
    "dz_neg_x_cos_vh",
    "cos_doy_x_cos_vh",
    "gfs_clear_calm_x_cos_vh",
    "d6_cap_5km_x_cos_vh",
    "d6_svf_x_cos_vh",
    "d6_horizon_dec_x_cos_vh",
)

FORBIDDEN_INIT_CYCLE_FEATURES: frozenset[str] = frozenset(
    {"init_cycle_utc", "sin_init_hour", "cos_init_hour"}
)

HARD_BANNED_COLD_EXACT: frozenset[str] = frozenset(FORBIDDEN_COLD_START_FEATURES) | frozenset(
    {
        "init_cycle_utc",
        "sin_init_hour",
        "cos_init_hour",
        "support",
        "trust",
        "lat",
        "lon",
        "latitude",
        "longitude",
        "station_id",
        "station",
        *D8_OWN_HISTORY_21,
        *D8_RAW_SPATIAL_3,
        "d5_lst_night_minus_t2m_c",
        "lst_age",
        "mod_age",
        "air_age",
        *OP_AVAIL_TIME_14,
    }
)

EXT_COLD_FEATURE_NAMES: tuple[str, ...] = (
    *get_feature_columns(head="cold", blocks=EXT_BLOCKS),
    *DIURNAL_EXTRA_COLD_FEATURES,
)
EXT_HIST_ONLY_FEATURE_NAMES: tuple[str, ...] = (
    *HIST_ONLY_FEATURES,
    *DIURNAL_EXTRA_HIST_FEATURES,
)
EXT_HIST_FEATURE_NAMES: tuple[str, ...] = (
    *EXT_COLD_FEATURE_NAMES,
    *EXT_HIST_ONLY_FEATURE_NAMES,
)

assert len(EXT_COLD_FEATURE_NAMES) == 102
assert len(EXT_HIST_ONLY_FEATURE_NAMES) == 26
assert len(EXT_HIST_FEATURE_NAMES) == 128


def assert_ext_features_clean(
    features: Iterable[str],
    *,
    head: Literal["cold", "hist"] = "cold",
) -> None:
    """Enforce ALL programmatic hard-banned feature checks for M2 Track B (`cold` and `hist`)."""
    cols = [str(c) for c in features]
    assert_no_forbidden_features(cols, head=head)
    check_al04_global_age_and_timestamp_ban(cols).raise_if_failed()
    bad_init = [c for c in cols if c in FORBIDDEN_INIT_CYCLE_FEATURES or c.lower() in FORBIDDEN_INIT_CYCLE_FEATURES]
    if bad_init:
        raise ValueError(f"Forbidden init-cycle features detected in {head}_head: {bad_init}")
    if head == "cold":
        check_al03_cold_start_features(cols).raise_if_failed()
        bad_exact = [c for c in cols if c in HARD_BANNED_COLD_EXACT or c.lower() in HARD_BANNED_COLD_EXACT]
        if bad_exact:
            raise ValueError(f"Hard-banned cold-start features detected: {bad_exact}")
        bad_rx = [c for c in cols if _COLD_START_HISTORY_REGEX.search(c)]
        if bad_rx:
            raise ValueError(f"History-regex forbidden features detected in cold_head: {bad_rx}")


def _assert_zero_holdout_or_aws(df: pd.DataFrame, *, label: str = "df_fit") -> None:
    if df.empty:
        raise ValueError(f"{label} is empty")
    scol = "station_id" if "station_id" in df.columns else ("station" if "station" in df.columns else None)
    if scol is not None:
        s = df[scol].astype(str)
        h9 = sorted(set(s.unique()) & set(HOLDOUT_9_IDS))
        if h9:
            raise ValueError(f"Anti-leakage violation: {label} contains HOLDOUT_9_IDS: {h9}")
        wmo5 = s.str.extract(r"(\d{5})")[0]
        h9_wmo = sorted(set(wmo5.dropna()) & set(HOLDOUT_9_WMOS))
        if h9_wmo:
            raise ValueError(f"Anti-leakage violation: {label} contains HOLDOUT_9_WMOS: {h9_wmo}")
        aws = sorted(set(s[s.isin(RESEARCH_AWS_30_IDS) | s.str.startswith("RES_")].unique()))
        if aws:
            raise ValueError(f"Anti-leakage violation: {label} contains Research AWS: {aws[:5]}")
    if "split" in df.columns:
        bad_sp = sorted(set(df["split"].astype(str).unique()) & {"holdout_test", "research_aws"})
        if bad_sp:
            raise ValueError(f"Anti-leakage violation: {label} contains forbidden splits: {bad_sp}")


def _evaluate_diurnal_prior_on_wide(
    prior: DiurnalAdaptiveLapsePrior,
    df: pd.DataFrame,
    fc_mat: np.ndarray,
    dz_mat: np.ndarray,
    *,
    use_weather_aux: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate `DiurnalAdaptiveLapsePrior` WITHOUT any legacy `0.008` clipping."""
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    y_prior, adj_mat, gamma_mat = prior.apply_prior_arrays(
        df,
        fc_mat,
        dz_mat,
        prior_weights=prior_w,
        use_weather_aux=use_weather_aux,
    )
    avail = np.isfinite(fc_mat) & np.isfinite(adj_mat)
    gamma_eff = _weighted_row_mean(gamma_mat, avail, prior_w)
    gmin = float(prior.config.gamma_min)
    gmax = float(prior.config.gamma_max)
    gamma_eff = np.where(np.isfinite(gamma_eff), np.clip(gamma_eff, gmin, gmax), np.nan)
    return y_prior, adj_mat, gamma_eff


def build_diurnal_cold_feature_matrix(
    df: pd.DataFrame,
    *,
    adjusted_mat: np.ndarray,
    y_prior_adapt: np.ndarray,
    gamma_eff: np.ndarray,
    fc_mat: np.ndarray | None = None,
    dz_mat: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build exact `102`-column `float32` Cold-Start feature matrix (`95` Selected(A+D) + `7` diurnal interactions)."""
    X_base = build_cold_feature_matrix(
        df,
        adjusted_mat=adjusted_mat,
        y_prior_adapt=y_prior_adapt,
        gamma_eff=gamma_eff,
        fc_mat=fc_mat,
        dz_mat=dz_mat,
        blocks=EXT_BLOCKS,
    )
    # Snap cos_valid_hour near zero (06Z/18Z) to exact 0.0 for deterministic midpoint interpolation
    cos_vh_raw = X_base["cos_valid_hour"].to_numpy(dtype=np.float64)
    cos_vh = np.where(np.abs(cos_vh_raw) < 1e-6, 0.0, cos_vh_raw)
    sin_vh_raw = X_base["sin_valid_hour"].to_numpy(dtype=np.float64)
    sin_vh = np.where(np.abs(sin_vh_raw) < 1e-6, 0.0, sin_vh_raw)
    X_base["cos_valid_hour"] = cos_vh.astype(np.float32)
    X_base["sin_valid_hour"] = sin_vh.astype(np.float32)

    dz_pos = X_base["dz_pos_m"].to_numpy(dtype=np.float64)
    dz_neg = X_base["dz_neg_m"].to_numpy(dtype=np.float64)
    cos_doy = X_base["cos_doy"].to_numpy(dtype=np.float64)
    clear_calm = X_base["gfs_clear_calm_idx"].to_numpy(dtype=np.float64)
    cap5 = X_base["d6_cap_potential_5km"].to_numpy(dtype=np.float64)
    svf = X_base["d6_svf"].to_numpy(dtype=np.float64)
    hloss = X_base["d6_horizon_loss_dec_sol_min"].to_numpy(dtype=np.float64)

    extra_raw = {
        "dz_pos_x_cos_vh": (dz_pos / 1000.0) * cos_vh,
        "dz_neg_x_cos_vh": (dz_neg / 1000.0) * cos_vh,
        "cos_doy_x_cos_vh": cos_doy * cos_vh,
        "gfs_clear_calm_x_cos_vh": clear_calm * cos_vh,
        "d6_cap_5km_x_cos_vh": cap5 * cos_vh,
        "d6_svf_x_cos_vh": svf * cos_vh,
        "d6_horizon_dec_x_cos_vh": hloss * cos_vh,
    }
    extra_df = pd.DataFrame(
        {
            k: np.where(np.isfinite(v), v, np.nan).astype(np.float32)
            for k, v in extra_raw.items()
        },
        index=X_base.index,
    )
    X = pd.concat([X_base, extra_df], axis=1)[list(EXT_COLD_FEATURE_NAMES)]
    assert_ext_features_clean(X.columns, head="cold")
    return X


def _augment_diurnal_cold_training_fold(
    df_tr: pd.DataFrame,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    fc_tr: np.ndarray,
    dz_tr: np.ndarray,
    adj_tr: np.ndarray,
    y_prior_tr: np.ndarray,
    gamma_tr: np.ndarray,
    aux_dropout_prob: float,
    model_subset_dropout_prob: float,
    aux_copy_weight: float,
    subset_copy_weight: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Mirror `tp07.models.cold_head._augment_cold_training_fold` for the 102 diurnal cold features."""
    n = len(X_tr)
    if n == 0 or (aux_dropout_prob <= 0.0 and model_subset_dropout_prob <= 0.0):
        return X_tr, y_tr, w_tr

    parts_X: list[pd.DataFrame] = [X_tr]
    parts_y: list[np.ndarray] = [y_tr]
    parts_w: list[np.ndarray] = [w_tr]
    prior_w = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    block_a_plus_diurnal = (*BLOCK_A_FEATURES, "gfs_clear_calm_x_cos_vh")

    if model_subset_dropout_prob > 0.0:
        avail_tr = np.isfinite(fc_tr) & np.isfinite(adj_tr)
        multi_idx = np.flatnonzero(avail_tr.sum(axis=1) >= 2)
        n_sub = int(round(len(multi_idx) * min(max(model_subset_dropout_prob, 0.0), 1.0)))
        if n_sub > 0:
            chosen = np.sort(rng.choice(multi_idx, size=n_sub, replace=False))
            fc_sub = fc_tr[chosen].copy()
            dz_sub = dz_tr[chosen].copy()
            adj_sub = adj_tr[chosen].copy()
            avail_sub = np.isfinite(fc_sub) & np.isfinite(adj_sub)

            gfs_j = _MODEL_IDX["GFS"]
            ifs_j = _MODEL_IDX["IFS"]
            aifs_j = _MODEL_IDX["AIFS"]

            keep_mask = np.zeros_like(avail_sub, dtype=bool)
            draws = rng.random(n_sub)
            rows_idx = np.arange(n_sub)
            m_gfs = (draws < 0.55) & avail_sub[:, gfs_j]
            m_ifs = (~m_gfs) & (draws < 0.72) & avail_sub[:, ifs_j]
            m_aifs = (~m_gfs) & (~m_ifs) & (draws < 0.85) & avail_sub[:, aifs_j]
            keep_mask[rows_idx[m_gfs], gfs_j] = True
            keep_mask[rows_idx[m_ifs], ifs_j] = True
            keep_mask[rows_idx[m_aifs], aifs_j] = True
            rem = np.flatnonzero(~(m_gfs | m_ifs | m_aifs))
            for i in rem:
                row_av = np.flatnonzero(avail_sub[i])
                if len(row_av) >= 2:
                    k_keep = 1 if draws[i] < 0.92 else 2
                    pick = rng.choice(row_av, size=k_keep, replace=False)
                    keep_mask[i, pick] = True
                elif len(row_av) == 1:
                    keep_mask[i, row_av[0]] = True

            fc_sub = np.where(keep_mask, fc_sub, np.nan)
            dz_sub = np.where(keep_mask, dz_sub, np.nan)
            adj_sub = np.where(keep_mask, adj_sub, np.nan)
            y_prior_sub = _weighted_row_mean(adj_sub, keep_mask, prior_w)

            valid_sub = np.isfinite(y_prior_sub)
            if np.any(valid_sub):
                chosen_v = chosen[valid_sub]
                y_prior_sub_v = y_prior_sub[valid_sub]
                X_sub = build_diurnal_cold_feature_matrix(
                    df_tr.iloc[chosen_v],
                    adjusted_mat=adj_sub[valid_sub],
                    y_prior_adapt=y_prior_sub_v,
                    gamma_eff=gamma_tr[chosen_v],
                    fc_mat=fc_sub[valid_sub],
                    dz_mat=dz_sub[valid_sub],
                )
                X_sub = X_sub[X_tr.columns]
                drop_a_on_sub = rng.random(len(X_sub)) < 0.50
                _mask_aux_columns_inplace(X_sub, drop_a_on_sub, block_a_plus_diurnal)

                y_sub = y_tr[chosen_v] + (y_prior_tr[chosen_v] - y_prior_sub_v)
                w_sub = w_tr[chosen_v] * float(subset_copy_weight)
                parts_X.append(X_sub)
                parts_y.append(y_sub)
                parts_w.append(w_sub)

    if aux_dropout_prob > 0.0:
        n_aux = int(round(n * min(max(aux_dropout_prob, 0.0), 1.0)))
        if n_aux > 0:
            idx_aux = np.sort(rng.choice(n, size=n_aux, replace=False))
            X_aux = X_tr.iloc[idx_aux].copy()
            # Mask Block A + diurnal clear_calm interaction (plus 30% dynamic d8_detrended masking for 6/18h resilience)
            m_a = rng.random(n_aux) < 0.65
            m_d8 = rng.random(n_aux) < 0.25
            unmasked = ~(m_a | m_d8)
            m_a |= unmasked
            _mask_aux_columns_inplace(X_aux, m_a, block_a_plus_diurnal)
            _mask_aux_columns_inplace(
                X_aux,
                m_d8,
                (
                    "d8_detrended_bias_elev_band",
                    "d8_detrended_neighbor_err_7d",
                    "d8_detrended_neighbor_err_30d",
                ),
            )
            parts_X.append(X_aux)
            parts_y.append(y_tr[idx_aux])
            parts_w.append(w_tr[idx_aux] * float(aux_copy_weight))

    X_cat = pd.concat(parts_X, axis=0, ignore_index=True)
    y_cat = np.concatenate(parts_y, axis=0)
    w_cat = np.concatenate(parts_w, axis=0)
    w_cat /= float(np.mean(w_cat))
    return X_cat, y_cat, w_cat


def apply_diurnal_history_dropout(
    df_tr: pd.DataFrame,
    X_hist_tr: pd.DataFrame,
    y_res_tr: np.ndarray,
    n_eff_tr: np.ndarray,
    w_tr: np.ndarray,
    *,
    dropout_rate: float = 0.40,
    gate_k: float = 2.0,
    full_drop_weight_scale: float = 0.25,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """All-season 40% `(station, iso_week)` Station-History Dropout masking & jittering ALL 26 hist features."""
    X_out = X_hist_tr.copy()
    y_out = np.asarray(y_res_tr, dtype=np.float64).copy()
    ne_arr = np.asarray(n_eff_tr, dtype=np.float64).copy()
    w_out = np.asarray(w_tr, dtype=np.float64).copy()
    gate_train = compute_history_gate(ne_arr, gate_k=gate_k)

    n = len(X_out)
    season_rates: dict[str, float] = {"DJF": 0.0, "MAM": 0.0, "JJA": 0.0, "SON": 0.0, "overall": 0.0}
    if n == 0 or dropout_rate <= 0.0:
        nat_zero = ne_arr <= 0.0
        if np.any(nat_zero):
            y_out[nat_zero] = 0.0
            gate_train[nat_zero] = 1.0
            w_out[nat_zero] *= float(full_drop_weight_scale)
        return X_out, y_out, gate_train, w_out, season_rates

    scol = "station_id" if "station_id" in df_tr.columns else "station"
    vcol = "forecast_valid_time" if "forecast_valid_time" in df_tr.columns else "valid"
    valid_ts = to_utc_ns(df_tr[vcol])
    months = valid_ts.dt.month.to_numpy(dtype=np.int32)
    iso = valid_ts.dt.isocalendar()
    wk_key = (
        df_tr[scol].astype(str).to_numpy()
        + "|"
        + iso["year"].astype(str).to_numpy()
        + "W"
        + iso["week"].astype(str).to_numpy()
    )

    has_hist = ne_arr > 0.0
    full_drop_mask = np.zeros(n, dtype=bool)
    partial_drop_mask = np.zeros(n, dtype=bool)
    partial_scale = np.ones(n, dtype=np.float64)

    season_map = {
        "DJF": np.isin(months, [12, 1, 2]),
        "MAM": np.isin(months, [3, 4, 5]),
        "JJA": np.isin(months, [6, 7, 8]),
        "SON": np.isin(months, [9, 10, 11]),
    }

    p = float(np.clip(dropout_rate, 0.0, 0.90))
    for s_name, s_mask in season_map.items():
        elig_idx = np.flatnonzero(s_mask & has_hist)
        if len(elig_idx) == 0:
            continue
        blk_series = pd.Series(wk_key[elig_idx])
        groups = list(blk_series.groupby(blk_series, sort=True).indices.values())
        draws = rng.random(len(groups))
        for g_pos, local_ix in enumerate(groups):
            d = draws[g_pos]
            if d < 0.5 * p:
                full_drop_mask[elig_idx[local_ix]] = True
            elif d < p:
                rows_g = elig_idx[local_ix]
                partial_drop_mask[rows_g] = True
                partial_scale[rows_g] = float(rng.uniform(0.10, 0.55))

        dropped_s = (full_drop_mask | partial_drop_mask) & s_mask & has_hist
        season_rates[s_name] = round(float(dropped_s.sum() / len(elig_idx)), 4)

    total_hist = int(has_hist.sum())
    if total_hist > 0:
        season_rates["overall"] = round(
            float(((full_drop_mask | partial_drop_mask) & has_hist).sum() / total_hist), 4
        )

    # 1. Partial short-history attenuation + consistent diurnal hist interaction recomputation
    if np.any(partial_drop_mask):
        pm = partial_drop_mask
        sc = partial_scale[pm]
        ne_scaled = np.maximum(0.25, ne_arr[pm] * sc)
        gate_scaled = compute_history_gate(ne_scaled, gate_k=gate_k)
        gate_train[pm] = gate_scaled

        for col_s in ("hist_n_eff_wmean", "hist_n_eff_cold", "hist_n_days_wmean"):
            if col_s in X_out.columns:
                X_out.loc[pm, col_s] = (
                    X_out.loc[pm, col_s].to_numpy(dtype=np.float64) * sc
                ).astype(np.float32)
        if "hist_gate" in X_out.columns:
            X_out.loc[pm, "hist_gate"] = gate_scaled.astype(np.float32)
        if "hist_alpha_wmean" in X_out.columns:
            X_out.loc[pm, "hist_alpha_wmean"] = (ne_scaled / (ne_scaled + 3.0)).astype(np.float32)
        if "hist_conf_wmean" in X_out.columns:
            X_out.loc[pm, "hist_conf_wmean"] = (ne_scaled / (ne_scaled + 8.0)).astype(np.float32)

        sd = np.clip(
            np.nan_to_num(
                X_out.loc[pm, "hist_ewma_cold_stdev"].to_numpy(dtype=np.float64), nan=2.0
            ),
            0.5,
            6.0,
        )
        jitter_scale = 0.25 * sd / np.sqrt(np.maximum(ne_scaled, 0.5))
        for bcol in (
            "hist_ewma_cold_bias",
            "hist_ewma_prior_bias",
            "hist_ewma_cal_shift",
            "hist_ewma_dyn_shift",
        ):
            if bcol in X_out.columns:
                vals = X_out.loc[pm, bcol].to_numpy(dtype=np.float64)
                fin = np.isfinite(vals)
                if np.any(fin):
                    vals = np.where(fin, vals + rng.normal(0.0, jitter_scale), np.nan)
                    X_out.loc[pm, bcol] = vals.astype(np.float32)

        cb = X_out.loc[pm, "hist_ewma_cold_bias"].to_numpy(dtype=np.float64)
        cs = X_out.loc[pm, "hist_ewma_cal_shift"].to_numpy(dtype=np.float64)
        al = ne_scaled / (ne_scaled + 3.0)
        X_out.loc[pm, "hist_ewma_cold_bias_shrunk"] = np.where(np.isfinite(cb), -al * cb, 0.0).astype(
            np.float32
        )

        cos_doy = np.cos(
            2.0 * np.pi * (valid_ts.dt.day_of_year.to_numpy(dtype=np.float64)[pm] - 1.0) / 365.25
        )
        X_out.loc[pm, "hist_ewma_cold_bias_x_winter"] = np.where(
            np.isfinite(cb), cb * cos_doy, np.nan
        ).astype(np.float32)
        X_out.loc[pm, "hist_ewma_cal_shift_x_winter"] = np.where(
            np.isfinite(cs), cs * cos_doy, 0.0
        ).astype(np.float32)

        vh_pm = valid_ts.dt.hour.to_numpy(dtype=np.float64)[pm]
        cos_vh_raw = np.cos(2.0 * np.pi * vh_pm / 24.0)
        cos_vh_pm = np.where(np.abs(cos_vh_raw) < 1e-12, 0.0, cos_vh_raw)
        if "hist_ewma_cold_bias_x_cos_vh" in X_out.columns:
            X_out.loc[pm, "hist_ewma_cold_bias_x_cos_vh"] = np.where(
                np.isfinite(cb), cb * cos_vh_pm, np.nan
            ).astype(np.float32)
        if "hist_ewma_cal_shift_x_cos_vh" in X_out.columns:
            X_out.loc[pm, "hist_ewma_cal_shift_x_cos_vh"] = np.where(
                np.isfinite(cs), cs * cos_vh_pm, 0.0
            ).astype(np.float32)

        pm_idx = np.flatnonzero(pm)
        for mcol in ("hist_ewma_ifs_bias", "hist_ewma_aifs_bias", "hist_ewma_gfs_bias"):
            if mcol in X_out.columns:
                drop_m = rng.random(len(pm_idx)) < 0.35
                if np.any(drop_m):
                    X_out.iloc[pm_idx[drop_m], X_out.columns.get_loc(mcol)] = np.float32(np.nan)

    # 2. Full-history masking (ALL 24 base + 2 diurnal hist features!)
    all_zero_mask = full_drop_mask | (~has_hist)
    if np.any(all_zero_mask):
        base_hist_cols = [c for c in HIST_ONLY_FEATURES if c in X_out.columns]
        X_out[base_hist_cols] = mask_history_features_inplace(X_out[base_hist_cols], all_zero_mask)
        if "hist_ewma_cold_bias_x_cos_vh" in X_out.columns:
            X_out.loc[all_zero_mask, "hist_ewma_cold_bias_x_cos_vh"] = np.float32(np.nan)
        if "hist_ewma_cal_shift_x_cos_vh" in X_out.columns:
            X_out.loc[all_zero_mask, "hist_ewma_cal_shift_x_cos_vh"] = np.float32(0.0)
        y_out[all_zero_mask] = 0.0
        gate_train[all_zero_mask] = 1.0
        w_out[all_zero_mask] *= float(full_drop_weight_scale)

    if np.mean(w_out) > 0.0:
        w_out /= float(np.mean(w_out))
    return X_out, y_out, gate_train, w_out, season_rates


class ExtColdStartHead:
    """Isomorphic 5-seed Cold-Start Residual LightGBM Ensemble for `102` diurnal cold features."""

    def __init__(
        self,
        *,
        seeds: Sequence[int] = DEFAULT_SEEDS,
        n_folds: int = 5,
        huber_delta: float = 1.5,
        max_rounds: int = 650,
        stopping_rounds: int = 40,
        aux_dropout_prob: float = 0.20,
        model_subset_dropout_prob: float = 0.20,
        aux_copy_weight: float = 0.25,
        subset_copy_weight: float = 0.30,
        num_threads: int = DEFAULT_MAX_THREADS,
        require_min_seeds: int = 5,
    ) -> None:
        self.seeds: tuple[int, ...] = tuple(int(s) for s in seeds)
        if len(self.seeds) < int(require_min_seeds):
            raise ValueError(f"ExtColdStartHead requires >= {require_min_seeds} seeds, got {len(self.seeds)}")
        self.n_folds: int = int(n_folds)
        self.huber_delta: float = float(huber_delta)
        self.max_rounds: int = int(max_rounds)
        self.stopping_rounds: int = int(stopping_rounds)
        self.aux_dropout_prob: float = float(aux_dropout_prob)
        self.model_subset_dropout_prob: float = float(model_subset_dropout_prob)
        self.aux_copy_weight: float = float(aux_copy_weight)
        self.subset_copy_weight: float = float(subset_copy_weight)
        self.num_threads: int = max(1, min(int(num_threads), 2))
        self.require_min_seeds: int = int(require_min_seeds)

        params = dict(DEFAULT_COLD_LGB_PARAMS)
        params["objective"] = "huber"
        params["alpha"] = self.huber_delta
        params["num_threads"] = self.num_threads
        params["device_type"] = "cpu"
        params["deterministic"] = True
        params["force_col_wise"] = True
        params["verbosity"] = -1
        params["metric"] = "None"
        assert_lgb_cpu_params(params)
        self.lgb_params: dict[str, Any] = params

        self.feature_names_: list[str] = list(EXT_COLD_FEATURE_NAMES)
        assert_ext_features_clean(self.feature_names_, head="cold")

        self.boosters_: dict[int, list[lgb.Booster]] = {}
        self.oof_residual_: np.ndarray | None = None
        self.oof_residual_per_seed_: np.ndarray | None = None
        self.fit_metadata_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    def fit(
        self,
        df_train: pd.DataFrame,
        X_cold: pd.DataFrame,
        y_residual: np.ndarray,
        *,
        fc_mat: np.ndarray,
        dz_mat: np.ndarray,
        adjusted_mat: np.ndarray,
        y_prior_adapt: np.ndarray,
        gamma_eff: np.ndarray,
        fold_ids: np.ndarray,
        sample_weights: np.ndarray,
        checkpoint_dir: Path | None = None,
        max_wall_sec: float | None = None,
    ) -> ExtColdStartHead:
        t0 = time.monotonic()
        assert_ext_features_clean(X_cold.columns, head="cold")
        X_in = X_cold[self.feature_names_]
        y = np.asarray(y_residual, dtype=np.float64)
        folds = np.asarray(fold_ids, dtype=np.int32)
        weights = np.asarray(sample_weights, dtype=np.float64)
        uniq_folds = sorted(int(f) for f in np.unique(folds))
        ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if ckpt is not None:
            ckpt.mkdir(parents=True, exist_ok=True)

        n = len(df_train)
        n_seeds = len(self.seeds)
        oof_cv = np.full(n, np.nan, dtype=np.float64)
        best_iters: list[int] = []
        fold_maes: list[float] = []

        # Phase A: K-fold Station-GroupKFold CV for leak-free OOF & median refit_rounds
        for k_pos, k in enumerate(uniq_folds):
            va_mask = folds == k
            tr_idx = np.flatnonzero(~va_mask)
            va_idx = np.flatnonzero(va_mask)
            cv_seed = int(self.seeds[k % n_seeds])

            fold_ckpt = ckpt / f"cold_cv_fold_{k}.npz" if ckpt is not None else None
            if fold_ckpt is not None and fold_ckpt.is_file():
                z = np.load(fold_ckpt)
                oof_cv[va_idx] = np.asarray(z["pred_va"], dtype=np.float64)
                b_iter = int(z["best_iter"])
                f_mae = float(z["fold_mae"])
                z.close()
                best_iters.append(b_iter)
                fold_maes.append(f_mae)
                if n >= 50_000:
                    print(f"[M2][Cold CV fold {k}] RESUMED from checkpoint (best_iter={b_iter}, fold_mae={f_mae:.4f})", flush=True)
                continue

            rng = np.random.default_rng(cv_seed * 1009 + int(k) * 37 + 17)
            X_tr_aug, y_tr_aug, w_tr_aug = _augment_diurnal_cold_training_fold(
                df_train.iloc[tr_idx],
                X_in.iloc[tr_idx],
                y[tr_idx],
                weights[tr_idx],
                fc_tr=fc_mat[tr_idx],
                dz_tr=dz_mat[tr_idx],
                adj_tr=adjusted_mat[tr_idx],
                y_prior_tr=y_prior_adapt[tr_idx],
                gamma_tr=gamma_eff[tr_idx],
                aux_dropout_prob=self.aux_dropout_prob,
                model_subset_dropout_prob=self.model_subset_dropout_prob,
                aux_copy_weight=self.aux_copy_weight,
                subset_copy_weight=self.subset_copy_weight,
                rng=rng,
            )
            X_va = X_in.iloc[va_idx]
            y_va = y[va_idx]
            w_va = weights[va_idx]

            tr_ds = lgb.Dataset(
                X_tr_aug,
                label=y_tr_aug,
                weight=w_tr_aug,
                feature_name=list(self.feature_names_),
                free_raw_data=True,
            )
            va_ds = lgb.Dataset(
                X_va,
                label=y_va,
                weight=w_va,
                feature_name=list(self.feature_names_),
                reference=tr_ds,
                free_raw_data=True,
            )
            run_params = dict(self.lgb_params)
            run_params["seed"] = cv_seed + int(k) * 97
            run_params["bagging_seed"] = cv_seed * 3 + int(k) * 13
            run_params["feature_fraction_seed"] = cv_seed * 7 + int(k) * 29
            run_params["data_random_seed"] = cv_seed * 11 + int(k) * 53
            assert_lgb_cpu_params(run_params)

            cv_booster = lgb.train(
                run_params,
                tr_ds,
                num_boost_round=self.max_rounds,
                valid_sets=[va_ds],
                valid_names=["val_fold"],
                feval=make_cell_mae_feval(w_va),
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=self.stopping_rounds,
                        first_metric_only=True,
                        verbose=False,
                    )
                ],
            )
            assert_ext_features_clean(cv_booster.feature_name(), head="cold")
            b_iter = int(cv_booster.best_iteration or cv_booster.num_trees())
            pred_va = cv_booster.predict(X_va, num_iteration=b_iter, num_threads=self.num_threads)
            f_mae = float(np.sum(w_va * np.abs(pred_va - y_va)) / np.sum(w_va))
            oof_cv[va_idx] = pred_va
            best_iters.append(b_iter)
            fold_maes.append(f_mae)

            if fold_ckpt is not None:
                np.savez(fold_ckpt, pred_va=pred_va, best_iter=np.int64(b_iter), fold_mae=np.float64(f_mae))

            if n >= 50_000:
                print(
                    f"[M2][Cold CV fold {k}] best_iter={b_iter}, fold_mae={f_mae:.4f} "
                    f"(elapsed {time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

            del X_tr_aug, y_tr_aug, w_tr_aug, tr_ds, va_ds, cv_booster
            gc.collect()

            if max_wall_sec is not None and (time.monotonic() - t0) >= float(max_wall_sec):
                raise CheckpointPauseError(f"Paused cleanly after Cold CV fold {k} (elapsed {time.monotonic()-t0:.1f}s)")

        # Phase B: Fit S full-data seed boosters for median CV rounds
        refit_rounds = max(10, min(self.max_rounds, int(round(float(np.median(best_iters))))))
        if n >= 50_000:
            print(f"[M2][Cold refit] median refit_rounds={refit_rounds}, training {len(self.seeds)} seeds...", flush=True)
        boosters: dict[int, list[lgb.Booster]] = {}
        for s_pos, seed in enumerate(self.seeds):
            seed_ckpt = ckpt / f"cold_refit_s{seed}.txt" if ckpt is not None else None
            if seed_ckpt is not None and seed_ckpt.is_file():
                b_full = lgb.Booster(model_file=str(seed_ckpt))
                assert_ext_features_clean(b_full.feature_name(), head="cold")
                boosters[seed] = [b_full]
                if n >= 50_000:
                    print(f"[M2][Cold refit seed {seed}] RESUMED from checkpoint", flush=True)
                continue

            rng = np.random.default_rng(int(seed) * 3001 + 17)
            X_all_aug, y_all_aug, w_all_aug = _augment_diurnal_cold_training_fold(
                df_train,
                X_in,
                y,
                weights,
                fc_tr=fc_mat,
                dz_tr=dz_mat,
                adj_tr=adjusted_mat,
                y_prior_tr=y_prior_adapt,
                gamma_tr=gamma_eff,
                aux_dropout_prob=self.aux_dropout_prob,
                model_subset_dropout_prob=self.model_subset_dropout_prob,
                aux_copy_weight=self.aux_copy_weight,
                subset_copy_weight=self.subset_copy_weight,
                rng=rng,
            )
            full_ds = lgb.Dataset(
                X_all_aug,
                label=y_all_aug,
                weight=w_all_aug,
                feature_name=list(self.feature_names_),
                free_raw_data=True,
            )
            run_params = dict(self.lgb_params)
            run_params["seed"] = int(seed)
            run_params["bagging_seed"] = int(seed) * 3 + 7
            run_params["feature_fraction_seed"] = int(seed) * 7 + 11
            run_params["data_random_seed"] = int(seed) * 11 + 19
            assert_lgb_cpu_params(run_params)
            b_full = lgb.train(run_params, full_ds, num_boost_round=refit_rounds)
            assert_ext_features_clean(b_full.feature_name(), head="cold")
            boosters[seed] = [b_full]
            if seed_ckpt is not None:
                b_full.save_model(str(seed_ckpt), num_iteration=refit_rounds)
            if n >= 50_000:
                print(f"[M2][Cold refit seed {seed}] done (elapsed {time.monotonic()-t0:.1f}s)", flush=True)
            del X_all_aug, y_all_aug, w_all_aug, full_ds
            gc.collect()

            if (
                max_wall_sec is not None
                and s_pos + 1 < len(self.seeds)
                and (time.monotonic() - t0) >= float(max_wall_sec)
            ):
                raise CheckpointPauseError(
                    f"Paused cleanly after Cold refit seed {seed} (elapsed {time.monotonic()-t0:.1f}s)"
                )

        if not np.all(np.isfinite(oof_cv)):
            raise RuntimeError("OOF cold residual predictions contain non-finite values!")

        self.boosters_ = boosters
        self.oof_residual_ = oof_cv
        self.oof_residual_per_seed_ = np.repeat(oof_cv[:, None], n_seeds, axis=1)
        self.is_fitted_ = True

        ens_oof_mae = float(np.sum(weights * np.abs(oof_cv - y)) / np.sum(weights))
        prior_oof_mae = float(np.sum(weights * np.abs(y)) / np.sum(weights))
        self.fit_metadata_ = {
            "n_rows": int(n),
            "n_features": int(len(self.feature_names_)),
            "n_seeds": int(n_seeds),
            "n_folds": int(len(uniq_folds)),
            "ensemble_mode": "full_refit",
            "seeds": list(self.seeds),
            "loss": "huber",
            "huber_delta": self.huber_delta,
            "aux_dropout_prob": self.aux_dropout_prob,
            "model_subset_dropout_prob": self.model_subset_dropout_prob,
            "prior_cell_mae_oof": round(prior_oof_mae, 6),
            "cold_cell_mae_oof": round(ens_oof_mae, 6),
            "fold_maes": [round(m, 6) for m in fold_maes],
            "refit_rounds": int(refit_rounds),
            "best_iters": [int(i) for i in best_iters],
            "mean_best_iteration": round(float(np.mean(best_iters)), 2),
            "median_best_iteration": int(refit_rounds),
            "fit_seconds": round(time.monotonic() - t0, 3),
        }
        return self

    def predict_per_seed(self, X_cold: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("ExtColdStartHead is not fitted yet")
        assert_ext_features_clean(X_cold.columns, head="cold")
        X_in = X_cold[self.feature_names_]
        out = np.empty((len(X_in), len(self.seeds)), dtype=np.float64)
        for s_idx, seed in enumerate(self.seeds):
            fold_preds = [
                b.predict(
                    X_in,
                    num_iteration=b.best_iteration if b.best_iteration > 0 else None,
                    num_threads=self.num_threads,
                )
                for b in self.boosters_[seed]
            ]
            out[:, s_idx] = np.mean(fold_preds, axis=0)
        return out

    def save(self, outdir: Path, *, allow_tmp: bool = True) -> dict[str, str]:
        if not self.is_fitted_:
            raise RuntimeError("Cannot save unfitted ExtColdStartHead")
        out = assert_safe_output_path(outdir, allow_tmp=allow_tmp)
        out.mkdir(parents=True, exist_ok=True)
        booster_files: dict[str, list[dict[str, Any]]] = {}
        file_hashes: dict[str, str] = {}
        for seed in self.seeds:
            entries: list[dict[str, Any]] = []
            for f_idx, booster in enumerate(self.boosters_[seed]):
                assert_ext_features_clean(booster.feature_name(), head="cold")
                fname = f"cold_s{seed}_f{f_idx}.txt"
                fpath = assert_safe_output_path(out / fname, allow_tmp=allow_tmp)
                best_iter = int(booster.best_iteration) if booster.best_iteration > 0 else int(booster.num_trees())
                booster.save_model(str(fpath), num_iteration=best_iter)
                os.chmod(fpath, 0o644)
                digest = sha256_file(fpath)
                file_hashes[fname] = digest
                entries.append(
                    {"file": fname, "fold": int(f_idx), "num_trees": int(best_iter), "sha256": digest}
                )
            booster_files[str(seed)] = entries

        meta = {
            "head": "cold",
            "blocks": list(EXT_BLOCKS),
            "seeds": list(self.seeds),
            "n_folds": self.n_folds,
            "ensemble_mode": "full_refit",
            "loss": "huber",
            "huber_delta": self.huber_delta,
            "max_rounds": self.max_rounds,
            "stopping_rounds": self.stopping_rounds,
            "aux_dropout_prob": self.aux_dropout_prob,
            "model_subset_dropout_prob": self.model_subset_dropout_prob,
            "aux_copy_weight": self.aux_copy_weight,
            "subset_copy_weight": self.subset_copy_weight,
            "num_threads": self.num_threads,
            "require_min_seeds": self.require_min_seeds,
            "lgb_params": self.lgb_params,
            "feature_names": list(self.feature_names_),
            "booster_files": booster_files,
            "fit_metadata": self.fit_metadata_,
            "lightgbm_version": lgb.__version__,
        }
        meta_path = atomic_write_json(meta, out / "meta.json", allow_tmp=allow_tmp)
        file_hashes["meta.json"] = sha256_file(meta_path)
        return file_hashes

    @classmethod
    def load(
        cls,
        outdir: Path,
        *,
        verify_sha256: bool = True,
        num_threads: int | None = None,
    ) -> ExtColdStartHead:
        out = Path(outdir)
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        obj = cls(
            seeds=meta["seeds"],
            n_folds=int(meta["n_folds"]),
            huber_delta=float(meta["huber_delta"]),
            max_rounds=int(meta["max_rounds"]),
            stopping_rounds=int(meta["stopping_rounds"]),
            aux_dropout_prob=float(meta["aux_dropout_prob"]),
            model_subset_dropout_prob=float(meta["model_subset_dropout_prob"]),
            aux_copy_weight=float(meta["aux_copy_weight"]),
            subset_copy_weight=float(meta["subset_copy_weight"]),
            num_threads=int(num_threads if num_threads is not None else meta["num_threads"]),
            require_min_seeds=int(meta.get("require_min_seeds", 1)),
        )
        obj.feature_names_ = [str(c) for c in meta["feature_names"]]
        assert_ext_features_clean(obj.feature_names_, head="cold")
        if obj.feature_names_ != list(EXT_COLD_FEATURE_NAMES):
            raise ValueError(f"Unexpected ExtColdStartHead feature_names length {len(obj.feature_names_)}")

        boosters: dict[int, list[lgb.Booster]] = {}
        for seed in obj.seeds:
            b_list: list[lgb.Booster] = []
            for entry in meta["booster_files"][str(seed)]:
                fpath = out / entry["file"]
                if verify_sha256:
                    actual = sha256_file(fpath)
                    if actual != entry["sha256"]:
                        raise ValueError(f"SHA-256 mismatch for {fpath}: {actual} != {entry['sha256']}")
                booster = lgb.Booster(model_file=str(fpath))
                assert_ext_features_clean(booster.feature_name(), head="cold")
                if booster.feature_name() != obj.feature_names_:
                    raise ValueError(f"Booster feature_name mismatch in {fpath}")
                b_list.append(booster)
            boosters[seed] = b_list

        obj.boosters_ = boosters
        obj.fit_metadata_ = dict(meta.get("fit_metadata", {}))
        obj.is_fitted_ = True
        return obj


class ExtHistoryResidualHead:
    """Isomorphic 5-seed History Residual LightGBM Ensemble for `128` diurnal hist features (`sep=True`)."""

    def __init__(
        self,
        *,
        seeds: Sequence[int] = DEFAULT_SEEDS,
        n_folds: int = 5,
        huber_delta: float = 1.5,
        gate_k: float = 2.0,
        history_dropout_rate: float = 0.40,
        full_drop_weight_scale: float = 0.25,
        max_rounds: int = 500,
        stopping_rounds: int = 40,
        num_threads: int = DEFAULT_MAX_THREADS,
        require_min_seeds: int = 5,
    ) -> None:
        self.seeds: tuple[int, ...] = tuple(int(s) for s in seeds)
        if len(self.seeds) < int(require_min_seeds):
            raise ValueError(
                f"ExtHistoryResidualHead requires >= {require_min_seeds} seeds, got {len(self.seeds)}"
            )
        self.n_folds: int = int(n_folds)
        self.huber_delta: float = float(huber_delta)
        self.gate_k: float = float(gate_k)
        self.history_dropout_rate: float = float(history_dropout_rate)
        self.full_drop_weight_scale: float = float(full_drop_weight_scale)
        self.max_rounds: int = int(max_rounds)
        self.stopping_rounds: int = int(stopping_rounds)
        self.num_threads: int = max(1, min(int(num_threads), 2))
        self.require_min_seeds: int = int(require_min_seeds)

        params = dict(DEFAULT_HIST_LGB_PARAMS)
        params["objective"] = "gated_huber"
        params["alpha"] = self.huber_delta
        params["num_threads"] = self.num_threads
        params["device_type"] = "cpu"
        params["deterministic"] = True
        params["force_col_wise"] = True
        params["verbosity"] = -1
        params["metric"] = "None"
        assert_lgb_cpu_params(params)
        self.lgb_params: dict[str, Any] = params

        self.feature_names_: list[str] = list(EXT_HIST_FEATURE_NAMES)
        assert_ext_features_clean(self.feature_names_, head="hist")

        self.boosters_: dict[int, list[lgb.Booster]] = {}
        self.oof_delta_: np.ndarray | None = None
        self.oof_delta_per_seed_: np.ndarray | None = None
        self.fit_metadata_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    def fit(
        self,
        df_train: pd.DataFrame,
        X_hist: pd.DataFrame,
        y_cold_residual: np.ndarray,
        n_eff: np.ndarray,
        *,
        fold_ids: np.ndarray,
        sample_weights: np.ndarray,
        checkpoint_dir: Path | None = None,
        max_wall_sec: float | None = None,
    ) -> ExtHistoryResidualHead:
        t0 = time.monotonic()
        assert_ext_features_clean(X_hist.columns, head="hist")
        X_in = X_hist[self.feature_names_]
        y = np.asarray(y_cold_residual, dtype=np.float64)
        ne = np.asarray(n_eff, dtype=np.float64)
        folds = np.asarray(fold_ids, dtype=np.int32)
        weights = np.asarray(sample_weights, dtype=np.float64)
        uniq_folds = sorted(int(f) for f in np.unique(folds))
        true_gate = compute_history_gate(ne, gate_k=self.gate_k)
        ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if ckpt is not None:
            ckpt.mkdir(parents=True, exist_ok=True)

        n = len(df_train)
        n_seeds = len(self.seeds)
        oof_cv = np.full(n, np.nan, dtype=np.float64)
        best_iters: list[int] = []
        season_rate_logs: list[dict[str, float]] = []

        def _run_params(seed_val: int, k_val: int, gate_vec: np.ndarray, w_vec: np.ndarray) -> dict[str, Any]:
            rp = dict(self.lgb_params)
            rp["seed"] = int(seed_val) + int(k_val) * 101
            rp["bagging_seed"] = int(seed_val) * 5 + int(k_val) * 19
            rp["feature_fraction_seed"] = int(seed_val) * 11 + int(k_val) * 31
            rp["data_random_seed"] = int(seed_val) * 13 + int(k_val) * 59
            assert_lgb_cpu_params(rp)
            rp["objective"] = _make_gated_huber_objective(gate_vec, w_vec, delta=self.huber_delta)
            return rp

        # Phase A: K-fold CV
        for k in uniq_folds:
            va_mask = folds == k
            tr_idx = np.flatnonzero(~va_mask)
            va_idx = np.flatnonzero(va_mask)
            cv_seed = int(self.seeds[k % n_seeds])

            fold_ckpt = ckpt / f"hist_cv_fold_{k}.npz" if ckpt is not None else None
            if fold_ckpt is not None and fold_ckpt.is_file():
                z = np.load(fold_ckpt, allow_pickle=False)
                oof_cv[va_idx] = np.asarray(z["pred_va"], dtype=np.float64)
                b_iter = int(z["best_iter"])
                s_rates = json.loads(str(z["s_rates_json"].item()))
                z.close()
                best_iters.append(b_iter)
                season_rate_logs.append(s_rates)
                if n >= 50_000:
                    print(f"[M2][Hist CV fold {k}] RESUMED from checkpoint (best_iter={b_iter})", flush=True)
                continue

            rng = np.random.default_rng(cv_seed * 2027 + int(k) * 71 + 31)
            X_tr_d, y_tr_d, gate_tr_d, w_tr_d, s_rates = apply_diurnal_history_dropout(
                df_train.iloc[tr_idx],
                X_in.iloc[tr_idx],
                y[tr_idx],
                ne[tr_idx],
                weights[tr_idx],
                dropout_rate=self.history_dropout_rate,
                gate_k=self.gate_k,
                full_drop_weight_scale=self.full_drop_weight_scale,
                rng=rng,
            )
            season_rate_logs.append(s_rates)

            X_va = X_in.iloc[va_idx]
            y_va = y[va_idx]
            w_va = weights[va_idx]
            g_va = true_gate[va_idx]

            tr_ds = lgb.Dataset(
                X_tr_d,
                label=y_tr_d,
                weight=w_tr_d,
                feature_name=list(self.feature_names_),
                free_raw_data=True,
            )
            va_ds = lgb.Dataset(
                X_va,
                label=y_va,
                weight=w_va,
                feature_name=list(self.feature_names_),
                reference=tr_ds,
                free_raw_data=True,
            )
            cv_booster = lgb.train(
                _run_params(cv_seed, k, gate_tr_d, w_tr_d),
                tr_ds,
                num_boost_round=self.max_rounds,
                valid_sets=[va_ds],
                valid_names=["val_fold"],
                feval=_make_gated_cell_mae_feval(g_va, w_va),
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=self.stopping_rounds,
                        first_metric_only=True,
                        verbose=False,
                    )
                ],
            )
            assert_ext_features_clean(cv_booster.feature_name(), head="hist")
            b_iter = int(cv_booster.best_iteration or cv_booster.num_trees())
            pred_va = cv_booster.predict(X_va, num_iteration=b_iter, num_threads=self.num_threads)
            oof_cv[va_idx] = pred_va
            best_iters.append(b_iter)

            if fold_ckpt is not None:
                np.savez(
                    fold_ckpt,
                    pred_va=pred_va,
                    best_iter=np.int64(b_iter),
                    s_rates_json=np.array(json.dumps(s_rates)),
                )

            if n >= 50_000:
                print(
                    f"[M2][Hist CV fold {k}] best_iter={b_iter} (elapsed {time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

            del X_tr_d, y_tr_d, gate_tr_d, w_tr_d, tr_ds, va_ds, cv_booster
            gc.collect()

            if max_wall_sec is not None and (time.monotonic() - t0) >= float(max_wall_sec):
                raise CheckpointPauseError(f"Paused cleanly after Hist CV fold {k} (elapsed {time.monotonic()-t0:.1f}s)")

        # Phase B: Full-data refit for median CV rounds
        refit_rounds = max(10, min(self.max_rounds, int(round(float(np.median(best_iters))))))
        if n >= 50_000:
            print(f"[M2][Hist refit] median refit_rounds={refit_rounds}, training {len(self.seeds)} seeds...", flush=True)
        boosters: dict[int, list[lgb.Booster]] = {}
        for s_pos, seed in enumerate(self.seeds):
            seed_ckpt = ckpt / f"hist_refit_s{seed}.txt" if ckpt is not None else None
            rate_ckpt = ckpt / f"hist_refit_s{seed}_rates.json" if ckpt is not None else None
            if seed_ckpt is not None and seed_ckpt.is_file() and rate_ckpt is not None and rate_ckpt.is_file():
                b_full = lgb.Booster(model_file=str(seed_ckpt))
                assert_ext_features_clean(b_full.feature_name(), head="hist")
                boosters[seed] = [b_full]
                season_rate_logs.append(json.loads(rate_ckpt.read_text(encoding="utf-8")))
                if n >= 50_000:
                    print(f"[M2][Hist refit seed {seed}] RESUMED from checkpoint", flush=True)
                continue

            rng = np.random.default_rng(int(seed) * 4003 + 31)
            X_all_d, y_all_d, gate_all_d, w_all_d, s_rates = apply_diurnal_history_dropout(
                df_train,
                X_in,
                y,
                ne,
                weights,
                dropout_rate=self.history_dropout_rate,
                gate_k=self.gate_k,
                full_drop_weight_scale=self.full_drop_weight_scale,
                rng=rng,
            )
            season_rate_logs.append(s_rates)
            full_ds = lgb.Dataset(
                X_all_d,
                label=y_all_d,
                weight=w_all_d,
                feature_name=list(self.feature_names_),
                free_raw_data=True,
            )
            b_full = lgb.train(
                _run_params(seed, 0, gate_all_d, w_all_d),
                full_ds,
                num_boost_round=refit_rounds,
            )
            assert_ext_features_clean(b_full.feature_name(), head="hist")
            boosters[seed] = [b_full]
            if seed_ckpt is not None and rate_ckpt is not None:
                b_full.save_model(str(seed_ckpt), num_iteration=refit_rounds)
                rate_ckpt.write_text(json.dumps(s_rates), encoding="utf-8")
            if n >= 50_000:
                print(f"[M2][Hist refit seed {seed}] done (elapsed {time.monotonic()-t0:.1f}s)", flush=True)
            del X_all_d, y_all_d, gate_all_d, w_all_d, full_ds
            gc.collect()

            if (
                max_wall_sec is not None
                and s_pos + 1 < len(self.seeds)
                and (time.monotonic() - t0) >= float(max_wall_sec)
            ):
                raise CheckpointPauseError(
                    f"Paused cleanly after Hist refit seed {seed} (elapsed {time.monotonic()-t0:.1f}s)"
                )

        if not np.all(np.isfinite(oof_cv)):
            raise RuntimeError("OOF history residual predictions contain non-finite values!")

        self.boosters_ = boosters
        self.oof_delta_ = oof_cv
        self.oof_delta_per_seed_ = np.repeat(oof_cv[:, None], n_seeds, axis=1)
        self.is_fitted_ = True

        cold_oof_mae = float(np.sum(weights * np.abs(y)) / np.sum(weights))
        ens_oof_mae = float(np.sum(weights * np.abs(true_gate * oof_cv - y)) / np.sum(weights))
        mean_season_rates = {
            sk: round(float(np.mean([log[sk] for log in season_rate_logs])), 4)
            for sk in ("DJF", "MAM", "JJA", "SON", "overall")
        }
        self.fit_metadata_ = {
            "n_rows": int(n),
            "n_features": int(len(self.feature_names_)),
            "n_seeds": int(n_seeds),
            "n_folds": int(len(uniq_folds)),
            "ensemble_mode": "full_refit",
            "seeds": list(self.seeds),
            "loss": "gated_huber",
            "huber_delta": self.huber_delta,
            "gate_k": self.gate_k,
            "history_dropout_rate": self.history_dropout_rate,
            "dropout_rates_by_season": mean_season_rates,
            "cold_cell_mae_oof": round(cold_oof_mae, 6),
            "hist_cell_mae_oof": round(ens_oof_mae, 6),
            "refit_rounds": int(refit_rounds),
            "best_iters": [int(i) for i in best_iters],
            "mean_best_iteration": round(float(np.mean(best_iters)), 2),
            "median_best_iteration": int(refit_rounds),
            "fit_seconds": round(time.monotonic() - t0, 3),
        }
        return self

    def predict_delta_per_seed(self, X_hist: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("ExtHistoryResidualHead is not fitted yet")
        assert_ext_features_clean(X_hist.columns, head="hist")
        X_in = X_hist[self.feature_names_]
        out = np.empty((len(X_in), len(self.seeds)), dtype=np.float64)
        for s_idx, seed in enumerate(self.seeds):
            fold_preds = [
                b.predict(
                    X_in,
                    num_iteration=b.best_iteration if b.best_iteration > 0 else None,
                    num_threads=self.num_threads,
                )
                for b in self.boosters_[seed]
            ]
            out[:, s_idx] = np.mean(fold_preds, axis=0)
        return out

    def save(self, outdir: Path, *, allow_tmp: bool = True) -> dict[str, str]:
        if not self.is_fitted_:
            raise RuntimeError("Cannot save unfitted ExtHistoryResidualHead")
        out = assert_safe_output_path(outdir, allow_tmp=allow_tmp)
        out.mkdir(parents=True, exist_ok=True)
        booster_files: dict[str, list[dict[str, Any]]] = {}
        file_hashes: dict[str, str] = {}
        for seed in self.seeds:
            entries: list[dict[str, Any]] = []
            for f_idx, booster in enumerate(self.boosters_[seed]):
                assert_ext_features_clean(booster.feature_name(), head="hist")
                fname = f"hist_s{seed}_f{f_idx}.txt"
                fpath = assert_safe_output_path(out / fname, allow_tmp=allow_tmp)
                best_iter = int(booster.best_iteration) if booster.best_iteration > 0 else int(booster.num_trees())
                booster.save_model(str(fpath), num_iteration=best_iter)
                os.chmod(fpath, 0o644)
                digest = sha256_file(fpath)
                file_hashes[fname] = digest
                entries.append(
                    {"file": fname, "fold": int(f_idx), "num_trees": int(best_iter), "sha256": digest}
                )
            booster_files[str(seed)] = entries

        clean_params = {k: (v if not callable(v) else "gated_huber") for k, v in self.lgb_params.items()}
        meta = {
            "head": "hist",
            "blocks": list(EXT_BLOCKS),
            "seeds": list(self.seeds),
            "n_folds": self.n_folds,
            "ensemble_mode": "full_refit",
            "loss": "gated_huber",
            "huber_delta": self.huber_delta,
            "gate_k": self.gate_k,
            "history_dropout_rate": self.history_dropout_rate,
            "full_drop_weight_scale": self.full_drop_weight_scale,
            "max_rounds": self.max_rounds,
            "stopping_rounds": self.stopping_rounds,
            "num_threads": self.num_threads,
            "require_min_seeds": self.require_min_seeds,
            "lgb_params": clean_params,
            "feature_names": list(self.feature_names_),
            "booster_files": booster_files,
            "fit_metadata": self.fit_metadata_,
            "lightgbm_version": lgb.__version__,
        }
        meta_path = atomic_write_json(meta, out / "meta.json", allow_tmp=allow_tmp)
        file_hashes["meta.json"] = sha256_file(meta_path)
        return file_hashes

    @classmethod
    def load(
        cls,
        outdir: Path,
        *,
        verify_sha256: bool = True,
        num_threads: int | None = None,
    ) -> ExtHistoryResidualHead:
        out = Path(outdir)
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        obj = cls(
            seeds=meta["seeds"],
            n_folds=int(meta["n_folds"]),
            huber_delta=float(meta["huber_delta"]),
            gate_k=float(meta["gate_k"]),
            history_dropout_rate=float(meta["history_dropout_rate"]),
            full_drop_weight_scale=float(meta["full_drop_weight_scale"]),
            max_rounds=int(meta["max_rounds"]),
            stopping_rounds=int(meta["stopping_rounds"]),
            num_threads=int(num_threads if num_threads is not None else meta["num_threads"]),
            require_min_seeds=int(meta.get("require_min_seeds", 1)),
        )
        obj.feature_names_ = [str(c) for c in meta["feature_names"]]
        assert_ext_features_clean(obj.feature_names_, head="hist")
        if obj.feature_names_ != list(EXT_HIST_FEATURE_NAMES):
            raise ValueError(f"Unexpected ExtHistoryResidualHead feature_names length {len(obj.feature_names_)}")

        boosters: dict[int, list[lgb.Booster]] = {}
        for seed in obj.seeds:
            b_list: list[lgb.Booster] = []
            for entry in meta["booster_files"][str(seed)]:
                fpath = out / entry["file"]
                if verify_sha256:
                    actual = sha256_file(fpath)
                    if actual != entry["sha256"]:
                        raise ValueError(f"SHA-256 mismatch for {fpath}: {actual} != {entry['sha256']}")
                booster = lgb.Booster(model_file=str(fpath))
                assert_ext_features_clean(booster.feature_name(), head="hist")
                if booster.feature_name() != obj.feature_names_:
                    raise ValueError(f"Booster feature_name mismatch in {fpath}")
                b_list.append(booster)
            boosters[seed] = b_list

        obj.boosters_ = boosters
        obj.fit_metadata_ = dict(meta.get("fit_metadata", {}))
        obj.is_fitted_ = True
        return obj


class TP07ExtT2mModel:
    """Isomorphic 5-seed Diurnal-Aware Dual-Head Model (`TP07-Ext-T2m`) for `00Z+12Z × 12..168h` (+`6/18h`)."""

    def __init__(
        self,
        *,
        seeds: Sequence[int] = DEFAULT_SEEDS,
        n_folds: int = 5,
        prior_config: DiurnalAdaptiveLapseConfig | None = None,
        prior_use_weather_aux: bool = True,
        ewma_half_life_days: float = 21.0,
        ewma_fast_half_life_days: float = 10.0,
        ewma_lag_days: int = 14,
        ewma_max_window_days: int | None = None,
        gate_k: float = 2.0,
        history_dropout_rate: float = 0.40,
        full_drop_weight_scale: float = 0.25,
        huber_delta: float = 1.5,
        cold_aux_dropout_prob: float = 0.20,
        cold_model_subset_dropout_prob: float = 0.20,
        cold_max_rounds: int = 650,
        hist_max_rounds: int = 500,
        stopping_rounds: int = 40,
        num_threads: int = DEFAULT_MAX_THREADS,
        enforce_train_cutoff: bool = True,
        require_min_seeds: int = 5,
    ) -> None:
        self.seeds: tuple[int, ...] = tuple(int(s) for s in seeds)
        self.n_folds: int = int(n_folds)
        self.prior_config: DiurnalAdaptiveLapseConfig = (
            prior_config if prior_config is not None else DiurnalAdaptiveLapseConfig()
        )
        self.prior_use_weather_aux: bool = bool(prior_use_weather_aux)
        self.separate_valid_hours: bool = True  # Hard-locked True for Track B!
        self.ewma_half_life_days: float = float(ewma_half_life_days)
        self.ewma_fast_half_life_days: float = float(ewma_fast_half_life_days)
        self.ewma_lag_days: int = int(ewma_lag_days)
        self.ewma_max_window_days: int | None = ewma_max_window_days
        self.gate_k: float = float(gate_k)
        self.history_dropout_rate: float = float(history_dropout_rate)
        self.full_drop_weight_scale: float = float(full_drop_weight_scale)
        self.huber_delta: float = float(huber_delta)
        self.cold_aux_dropout_prob: float = float(cold_aux_dropout_prob)
        self.cold_model_subset_dropout_prob: float = float(cold_model_subset_dropout_prob)
        self.cold_max_rounds: int = int(cold_max_rounds)
        self.hist_max_rounds: int = int(hist_max_rounds)
        self.stopping_rounds: int = int(stopping_rounds)
        self.num_threads: int = max(1, min(int(num_threads), 2))
        self.enforce_train_cutoff: bool = bool(enforce_train_cutoff)
        self.require_min_seeds: int = int(require_min_seeds)

        self.prior_model_: DiurnalAdaptiveLapsePrior | None = None
        self.cold_head_: ExtColdStartHead = ExtColdStartHead(
            seeds=self.seeds,
            n_folds=self.n_folds,
            huber_delta=self.huber_delta,
            max_rounds=self.cold_max_rounds,
            stopping_rounds=self.stopping_rounds,
            aux_dropout_prob=self.cold_aux_dropout_prob,
            model_subset_dropout_prob=self.cold_model_subset_dropout_prob,
            num_threads=self.num_threads,
            require_min_seeds=self.require_min_seeds,
        )
        self.hist_head_: ExtHistoryResidualHead = ExtHistoryResidualHead(
            seeds=self.seeds,
            n_folds=self.n_folds,
            huber_delta=self.huber_delta,
            gate_k=self.gate_k,
            history_dropout_rate=self.history_dropout_rate,
            full_drop_weight_scale=self.full_drop_weight_scale,
            max_rounds=self.hist_max_rounds,
            stopping_rounds=self.stopping_rounds,
            num_threads=self.num_threads,
            require_min_seeds=self.require_min_seeds,
        )
        self.fit_summary_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    @property
    def cold_features(self) -> list[str]:
        return list(self.cold_head_.feature_names_)

    @property
    def hist_features(self) -> list[str]:
        return list(self.hist_head_.feature_names_)

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        fit_mask: np.ndarray | pd.Series | None = None,
        prior_model: DiurnalAdaptiveLapsePrior | None = None,
        excluded_stations: Iterable[str] | None = None,
    ) -> TP07ExtT2mModel:
        """Fit `DiurnalAdaptiveLapsePrior` (unless provided), 5-seed Cold Head, and 5-seed Hist Head strictly on `df_fit`."""
        t0 = time.monotonic()
        enforce_pure_cpu(max_threads=self.num_threads)

        df_fit = df_train.loc[np.asarray(fit_mask, dtype=bool)].copy() if fit_mask is not None else df_train.copy()
        df_fit = df_fit.reset_index(drop=True)

        _assert_zero_holdout_or_aws(df_fit, label="TP07ExtT2mModel.fit(df_fit)")
        if self.enforce_train_cutoff:
            al01 = check_al01_holdout_and_aws_isolation(df_fit, max_train_valid_utc=TRAIN_VALID_MAX_UTC)
            al01.raise_if_failed()

        obs_col = "observation_value" if "observation_value" in df_fit.columns else "obs"
        obs = pd.to_numeric(df_fit[obs_col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(obs)):
            raise ValueError("Non-finite observations present in df_fit")

        # 1. Fit or attach DiurnalAdaptiveLapsePrior strictly on df_fit
        if prior_model is not None:
            if not prior_model.is_fitted_:
                raise ValueError("Passed prior_model must already be fitted")
            self.prior_model_ = prior_model
        else:
            self.prior_model_ = DiurnalAdaptiveLapsePrior(config=self.prior_config).fit(df_fit, check_leakage=True)

        fc_mat, dz_mat = extract_model_matrices(df_fit)
        y_prior_adapt, adjusted_mat, gamma_eff = _evaluate_diurnal_prior_on_wide(
            self.prior_model_, df_fit, fc_mat, dz_mat, use_weather_aux=self.prior_use_weather_aux
        )
        if not np.all(np.isfinite(y_prior_adapt)):
            raise ValueError("Non-finite y_prior_adapt on df_fit")

        # 2. Build 102-feature Cold-Start matrix & fit ExtColdStartHead
        X_cold = build_diurnal_cold_feature_matrix(
            df_fit,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            gamma_eff=gamma_eff,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
        )
        fold_ids = make_station_group_folds(df_fit, n_folds=self.n_folds)
        cell_weights = compute_cell_weights(df_fit)

        self.cold_head_.fit(
            df_fit,
            X_cold,
            obs - y_prior_adapt,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            gamma_eff=gamma_eff,
            fold_ids=fold_ids,
            sample_weights=cell_weights,
        )
        assert self.cold_head_.oof_residual_ is not None
        y_cold_oof = y_prior_adapt + self.cold_head_.oof_residual_

        # 3. Compute causal separate_valid_hours=True EWMA history ON TOP OF leak-free OOF y_cold
        hist_only_df, n_eff_gate, gate = compute_dual_head_ewma_features_ext(
            df_fit,
            fc_mat=fc_mat,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            y_cold=y_cold_oof,
            separate_valid_hours=True,
            include_diurnal_interactions=True,
            half_life_days=self.ewma_half_life_days,
            fast_half_life_days=self.ewma_fast_half_life_days,
            lag_days=self.ewma_lag_days,
            max_window_days=self.ewma_max_window_days,
            gate_k=self.gate_k,
            excluded_stations=excluded_stations,
            auto_lock_holdout_and_aws=True,
        )
        X_hist = pd.concat([X_cold, hist_only_df], axis=1)
        assert_ext_features_clean(X_hist.columns, head="hist")
        del X_cold, hist_only_df, fc_mat, dz_mat, adjusted_mat
        gc.collect()

        # 4. Fit ExtHistoryResidualHead on obs - y_cold_oof
        self.hist_head_.fit(
            df_fit,
            X_hist,
            obs - y_cold_oof,
            n_eff_gate,
            fold_ids=fold_ids,
            sample_weights=cell_weights,
        )
        del X_hist
        gc.collect()

        self.is_fitted_ = True
        self.fit_summary_ = {
            "n_train_rows": int(len(df_fit)),
            "n_train_stations": int(df_fit["station_id"].astype(str).nunique()),
            "blocks": list(EXT_BLOCKS),
            "n_cold_features": int(len(self.cold_features)),
            "n_hist_features": int(len(self.hist_features)),
            "seeds": list(self.seeds),
            "n_folds": self.n_folds,
            "separate_valid_hours": True,
            "gamma_min": float(self.prior_model_.config.gamma_min),
            "gamma_max": float(self.prior_model_.config.gamma_max),
            "ewma_half_life_days": self.ewma_half_life_days,
            "ewma_fast_half_life_days": self.ewma_fast_half_life_days,
            "ewma_lag_days": self.ewma_lag_days,
            "ewma_max_window_days": self.ewma_max_window_days,
            "gate_k": self.gate_k,
            "history_dropout_rate": self.history_dropout_rate,
            "prior_meta": dict(self.prior_model_.fit_metadata_),
            "cold_head": dict(self.cold_head_.fit_metadata_),
            "hist_head": dict(self.hist_head_.fit_metadata_),
            "total_fit_seconds": round(time.monotonic() - t0, 3),
        }
        return self

    def _predict_chunk(
        self,
        df: pd.DataFrame,
        *,
        excluded_stations: Iterable[str] | None = None,
        locked_mask: np.ndarray | pd.Series | None = None,
        eval_row_mask: np.ndarray | None = None,
        force_cold_start: bool = False,
    ) -> pd.DataFrame:
        assert self.prior_model_ is not None
        n_q = len(df)
        fc_mat, dz_mat = extract_model_matrices(df)
        y_prior_adapt, adjusted_mat, gamma_eff = _evaluate_diurnal_prior_on_wide(
            self.prior_model_, df, fc_mat, dz_mat, use_weather_aux=self.prior_use_weather_aux
        )
        X_cold = build_diurnal_cold_feature_matrix(
            df,
            adjusted_mat=adjusted_mat,
            y_prior_adapt=y_prior_adapt,
            gamma_eff=gamma_eff,
            fc_mat=fc_mat,
            dz_mat=dz_mat,
        )
        cold_res_per_seed = self.cold_head_.predict_per_seed(X_cold)
        valid_prior = np.isfinite(y_prior_adapt)
        cold_seed_mat = np.where(valid_prior[:, None], y_prior_adapt[:, None] + cold_res_per_seed, np.nan)
        y_cold = np.where(valid_prior, cold_seed_mat.mean(axis=1), np.nan)

        if force_cold_start:
            n_eff_gate = np.zeros(n_q, dtype=np.float64)
            gate = np.zeros(n_q, dtype=np.float64)
            delta_mean = np.zeros(n_q, dtype=np.float64)
            seed_mat = cold_seed_mat.copy()
            y_hat = y_cold.copy()
        else:
            hist_only_df, n_eff_gate, gate = compute_dual_head_ewma_features_ext(
                df,
                fc_mat=fc_mat,
                adjusted_mat=adjusted_mat,
                y_prior_adapt=y_prior_adapt,
                y_cold=y_cold,
                separate_valid_hours=True,
                include_diurnal_interactions=True,
                half_life_days=self.ewma_half_life_days,
                fast_half_life_days=self.ewma_fast_half_life_days,
                lag_days=self.ewma_lag_days,
                max_window_days=self.ewma_max_window_days,
                gate_k=self.gate_k,
                excluded_stations=excluded_stations,
                locked_mask=locked_mask,
                auto_lock_holdout_and_aws=True,
            )
            run_rows = np.ones(n_q, dtype=bool) if eval_row_mask is None else np.asarray(eval_row_mask, dtype=bool)
            has_hist = np.isfinite(n_eff_gate) & (n_eff_gate > 0.0) & valid_prior & run_rows
            if np.any(has_hist):
                X_hist_sub = pd.concat([X_cold.loc[has_hist], hist_only_df.loc[has_hist]], axis=1)
                delta_per_seed = np.zeros((n_q, len(self.seeds)), dtype=np.float64)
                delta_per_seed[has_hist] = self.hist_head_.predict_delta_per_seed(X_hist_sub)
                del X_hist_sub
                delta_mean = delta_per_seed.mean(axis=1)
                seed_mat = np.where(
                    has_hist[:, None],
                    cold_seed_mat + gate[:, None] * delta_per_seed,
                    cold_seed_mat,
                )
                y_hat = np.where(has_hist, seed_mat.mean(axis=1), y_cold)
            else:
                delta_mean = np.zeros(n_q, dtype=np.float64)
                seed_mat = cold_seed_mat.copy()
                y_hat = y_cold.copy()
            del hist_only_df

        del X_cold, fc_mat, dz_mat, adjusted_mat
        out_cols: dict[str, np.ndarray] = {
            "y_prior_adapt": y_prior_adapt,
            "y_prior_gamma": gamma_eff,
            "y_cold": y_cold,
            "delta_hist": delta_mean,
            "n_eff": n_eff_gate,
            "gate": gate,
            "y_hat": y_hat,
        }
        for s_idx, seed in enumerate(self.seeds):
            out_cols[f"cold_seed_{seed}"] = cold_seed_mat[:, s_idx]
            out_cols[f"seed_{seed}"] = seed_mat[:, s_idx]
        return pd.DataFrame(out_cols, index=df.index)

    def predict_components(
        self,
        df: pd.DataFrame,
        *,
        excluded_stations: Iterable[str] | None = None,
        locked_mask: np.ndarray | pd.Series | None = None,
        eval_row_mask: np.ndarray | None = None,
        force_cold_start: bool = False,
        station_batch_size: int | None = 30,
    ) -> pd.DataFrame:
        """Predict components (`y_prior_adapt`, `y_cold`, `delta_hist`, `n_eff`, `gate`, `y_hat`, per-seed).

        Uses disjoint station batching when `station_batch_size` is set (zero cross-station dependency in
        EWMA or per-slot predictions!) to keep peak RAM strictly flat even on `757,914`-row panels.
        """
        if not self.is_fitted_ or self.prior_model_ is None:
            raise RuntimeError("TP07ExtT2mModel is not fitted yet")
        n_q = len(df)
        if n_q == 0:
            base_cols = [
                "y_prior_adapt",
                "y_prior_gamma",
                "y_cold",
                "delta_hist",
                "n_eff",
                "gate",
                "y_hat",
                *[f"cold_seed_{s}" for s in self.seeds],
                *[f"seed_{s}" for s in self.seeds],
            ]
            return pd.DataFrame(columns=base_cols, index=df.index)

        scol = "station_id" if "station_id" in df.columns else ("station" if "station" in df.columns else None)
        if station_batch_size is None or scol is None or n_q <= 40_000:
            return self._predict_chunk(
                df,
                excluded_stations=excluded_stations,
                locked_mask=locked_mask,
                eval_row_mask=eval_row_mask,
                force_cold_start=force_cold_start,
            )

        stns = df[scol].astype(str).to_numpy()
        uniq_stns = sorted(set(stns.tolist()))
        if len(uniq_stns) <= station_batch_size:
            return self._predict_chunk(
                df,
                excluded_stations=excluded_stations,
                locked_mask=locked_mask,
                eval_row_mask=eval_row_mask,
                force_cold_start=force_cold_start,
            )

        lk_arr = np.asarray(locked_mask, dtype=bool) if locked_mask is not None else None
        em_arr = np.asarray(eval_row_mask, dtype=bool) if eval_row_mask is not None else None
        out_cols = [
            "y_prior_adapt",
            "y_prior_gamma",
            "y_cold",
            "delta_hist",
            "n_eff",
            "gate",
            "y_hat",
            *[f"cold_seed_{s}" for s in self.seeds],
            *[f"seed_{s}" for s in self.seeds],
        ]
        out_arrays = {c: np.full(n_q, np.nan, dtype=np.float64) for c in out_cols}

        for b_start in range(0, len(uniq_stns), int(station_batch_size)):
            b_stns = set(uniq_stns[b_start : b_start + int(station_batch_size)])
            mask = np.isin(stns, list(b_stns))
            pos = np.flatnonzero(mask)
            sub_df = df.iloc[pos]
            sub_lk = lk_arr[pos] if lk_arr is not None else None
            sub_em = em_arr[pos] if em_arr is not None else None
            sub_res = self._predict_chunk(
                sub_df,
                excluded_stations=excluded_stations,
                locked_mask=sub_lk,
                eval_row_mask=sub_em,
                force_cold_start=force_cold_start,
            )
            for c in out_cols:
                out_arrays[c][pos] = sub_res[c].to_numpy(dtype=np.float64)
            del sub_df, sub_res
            gc.collect()

        return pd.DataFrame(out_arrays, index=df.index)

    def save(self, outdir: Path | str, *, allow_tmp: bool = True) -> dict[str, Any]:
        """Persist model bundle (`prior/`, `cold_head/`, `hist_head/`, `manifest.json`, `SHA256SUMS`)."""
        if not self.is_fitted_ or self.prior_model_ is None:
            raise RuntimeError("Cannot save unfitted TP07ExtT2mModel")
        out = assert_safe_output_path(outdir, allow_tmp=allow_tmp)
        out.mkdir(parents=True, exist_ok=True)

        prior_path = self.prior_model_.save(out / "prior" / DEFAULT_DIURNAL_PRIOR_FILENAME, allow_tmp=allow_tmp)
        cold_hashes = self.cold_head_.save(out / "cold_head", allow_tmp=allow_tmp)
        hist_hashes = self.hist_head_.save(out / "hist_head", allow_tmp=allow_tmp)

        file_sha256: dict[str, str] = {
            f"prior/{DEFAULT_DIURNAL_PRIOR_FILENAME}": sha256_file(prior_path)
        }
        for rel, h in sorted(cold_hashes.items()):
            file_sha256[f"cold_head/{rel}"] = h
        for rel, h in sorted(hist_hashes.items()):
            file_sha256[f"hist_head/{rel}"] = h

        digest_lines = "\n".join(f"{h}  {rel}" for rel, h in sorted(file_sha256.items())) + "\n"
        bundle_sha256 = sha256_bytes(digest_lines.encode("utf-8"))

        manifest: dict[str, Any] = {
            "schema_version": "tp07_ext_t2m_dual_head_v1",
            "model_class": "TP07ExtT2mModel",
            "bundle_sha256": bundle_sha256,
            "lightgbm_version": lgb.__version__,
            "config": {
                "blocks": list(EXT_BLOCKS),
                "seeds": list(self.seeds),
                "n_folds": self.n_folds,
                "ensemble_mode": "full_refit",
                "prior_use_weather_aux": self.prior_use_weather_aux,
                "separate_valid_hours": True,
                "gamma_min": float(self.prior_model_.config.gamma_min),
                "gamma_max": float(self.prior_model_.config.gamma_max),
                "gamma_anchor": float(self.prior_model_.config.gamma_anchor),
                "ewma_half_life_days": self.ewma_half_life_days,
                "ewma_fast_half_life_days": self.ewma_fast_half_life_days,
                "ewma_lag_days": self.ewma_lag_days,
                "ewma_max_window_days": self.ewma_max_window_days,
                "gate_k": self.gate_k,
                "history_dropout_rate": self.history_dropout_rate,
                "full_drop_weight_scale": self.full_drop_weight_scale,
                "huber_delta": self.huber_delta,
                "cold_aux_dropout_prob": self.cold_aux_dropout_prob,
                "cold_model_subset_dropout_prob": self.cold_model_subset_dropout_prob,
                "cold_max_rounds": self.cold_max_rounds,
                "hist_max_rounds": self.hist_max_rounds,
                "stopping_rounds": self.stopping_rounds,
                "num_threads": self.num_threads,
                "enforce_train_cutoff": self.enforce_train_cutoff,
                "require_min_seeds": self.require_min_seeds,
            },
            "cold_features": self.cold_features,
            "hist_features": self.hist_features,
            "fit_summary": self.fit_summary_,
            "file_sha256": file_sha256,
        }
        manifest_path = atomic_write_json(manifest, out / "manifest.json", allow_tmp=allow_tmp)

        all_sums = dict(file_sha256)
        all_sums["manifest.json"] = sha256_file(manifest_path)
        sums_text = "\n".join(f"{h}  {rel}" for rel, h in sorted(all_sums.items())) + "\n"
        atomic_write_text(sums_text, out / "SHA256SUMS", allow_tmp=allow_tmp)
        return manifest

    @classmethod
    def load(
        cls,
        outdir: Path | str,
        *,
        verify_sha256: bool = True,
        num_threads: int | None = None,
    ) -> TP07ExtT2mModel:
        out = Path(outdir)
        manifest_path = out / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing TP07ExtT2mModel manifest at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if verify_sha256:
            sums_path = out / "SHA256SUMS"
            if sums_path.is_file():
                for expected_sha, rel in parse_sha256sums(sums_path):
                    fpath = out / rel
                    if not fpath.is_file():
                        raise FileNotFoundError(f"Missing file listed in SHA256SUMS: {fpath}")
                    actual = sha256_file(fpath)
                    if actual != expected_sha:
                        raise ValueError(f"SHA-256 mismatch for {rel}: {actual} != {expected_sha}")
            for rel, expected_sha in sorted(manifest["file_sha256"].items()):
                fpath = out / rel
                actual = sha256_file(fpath)
                if actual != expected_sha:
                    raise ValueError(f"Manifest SHA-256 mismatch for {rel}: {actual} != {expected_sha}")
            digest_lines = "\n".join(f"{h}  {rel}" for rel, h in sorted(manifest["file_sha256"].items())) + "\n"
            if sha256_bytes(digest_lines.encode("utf-8")) != manifest["bundle_sha256"]:
                raise ValueError("Bundle SHA-256 digest verification failed!")

        cfg = manifest["config"]
        if not bool(cfg.get("separate_valid_hours", False)):
            raise ValueError("Refusing to load TP07ExtT2mModel with separate_valid_hours != True")

        prior = DiurnalAdaptiveLapsePrior.load(out / "prior" / DEFAULT_DIURNAL_PRIOR_FILENAME)
        thr = int(num_threads if num_threads is not None else cfg["num_threads"])
        cold_head = ExtColdStartHead.load(out / "cold_head", verify_sha256=verify_sha256, num_threads=thr)
        hist_head = ExtHistoryResidualHead.load(out / "hist_head", verify_sha256=verify_sha256, num_threads=thr)

        obj = cls(
            seeds=cfg["seeds"],
            n_folds=int(cfg["n_folds"]),
            prior_config=prior.config,
            prior_use_weather_aux=bool(cfg["prior_use_weather_aux"]),
            ewma_half_life_days=float(cfg["ewma_half_life_days"]),
            ewma_fast_half_life_days=float(cfg["ewma_fast_half_life_days"]),
            ewma_lag_days=int(cfg["ewma_lag_days"]),
            ewma_max_window_days=cfg["ewma_max_window_days"],
            gate_k=float(cfg["gate_k"]),
            history_dropout_rate=float(cfg["history_dropout_rate"]),
            full_drop_weight_scale=float(cfg["full_drop_weight_scale"]),
            huber_delta=float(cfg["huber_delta"]),
            cold_aux_dropout_prob=float(cfg["cold_aux_dropout_prob"]),
            cold_model_subset_dropout_prob=float(cfg["cold_model_subset_dropout_prob"]),
            cold_max_rounds=int(cfg["cold_max_rounds"]),
            hist_max_rounds=int(cfg["hist_max_rounds"]),
            stopping_rounds=int(cfg["stopping_rounds"]),
            num_threads=thr,
            enforce_train_cutoff=bool(cfg["enforce_train_cutoff"]),
            require_min_seeds=int(cfg.get("require_min_seeds", 1)),
        )
        obj.prior_model_ = prior
        obj.cold_head_ = cold_head
        obj.hist_head_ = hist_head
        obj.fit_summary_ = dict(manifest.get("fit_summary", {}))
        obj.is_fitted_ = True
        return obj


def verify_reload_determinism(
    model: TP07ExtT2mModel,
    outdir: Path | str,
    sample_df: pd.DataFrame,
) -> dict[str, Any]:
    """Assert `max_abs_diff == 0.0` across `y_prior_adapt`, `y_cold`, `y_hat`, and all 5 seeds after reload."""
    reloaded = TP07ExtT2mModel.load(outdir, verify_sha256=True, num_threads=model.num_threads)
    p1 = model.predict_components(sample_df, station_batch_size=None)
    p2 = reloaded.predict_components(sample_df, station_batch_size=None)
    cols = ["y_prior_adapt", "y_prior_gamma", "y_cold", "delta_hist", "n_eff", "gate", "y_hat"] + [
        f"seed_{s}" for s in model.seeds
    ]
    per_col: dict[str, float] = {}
    max_diff = 0.0
    for c in cols:
        a = p1[c].to_numpy(dtype=np.float64)
        b = p2[c].to_numpy(dtype=np.float64)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f"Reload NaN mask mismatch on column {c}")
        fin = np.isfinite(a)
        d = float(np.max(np.abs(a[fin] - b[fin]))) if np.any(fin) else 0.0
        per_col[c] = d
        max_diff = max(max_diff, d)
    if max_diff != 0.0:
        raise AssertionError(f"Reload determinism failed: max_abs_diff={max_diff} ({per_col})")
    return {
        "passed": True,
        "max_abs_diff": max_diff,
        "checked_rows": int(len(sample_df)),
        "per_col_max_abs_diff": per_col,
    }


__all__ = [
    "DIURNAL_EXTRA_COLD_FEATURES",
    "EXT_BLOCKS",
    "EXT_COLD_FEATURE_NAMES",
    "EXT_HIST_FEATURE_NAMES",
    "EXT_HIST_ONLY_FEATURE_NAMES",
    "FORBIDDEN_INIT_CYCLE_FEATURES",
    "HARD_BANNED_COLD_EXACT",
    "ExtColdStartHead",
    "ExtHistoryResidualHead",
    "TP07ExtT2mModel",
    "apply_diurnal_history_dropout",
    "assert_ext_features_clean",
    "build_diurnal_cold_feature_matrix",
    "verify_reload_determinism",
]
