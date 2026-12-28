"""Strict Internal Leak-Free CV Framework (JOINT_DESIGN_AUDIT.md §3.2 & §4.2).

HARD SCIENTIFIC RED LINE:
- NEVER touches `test`, `holdout_test` (`HOLDOUT_9_IDS`), or `RESEARCH_AWS_30_IDS`!
- Explicit `forecast_valid_time < 2024-06-28T00:00:00Z` cutoff for all training fits!
- Evaluates BOTH:
  1. `cold_loso`: strict zero-history (`n_eff == 0`) WMO-5-atomic Spatial CV on `CORE_27_YR_IDS` & `NON_HOLDOUT_RIDGE_12_IDS`
     (with full fold-internal Prior + Aligner + ColdHead refit), tracking MAE, DJF MAE, P90 error, bias.
  2. `warm_loso_prequential`: 27 permanent stations held out from global fitting, running causal `lag=0`/`lag=14` history
     strictly as runtime operational state (never in global fit!).
  3. `val_migration` (`val_core_27yr`, `val_core_27yr_djf`, `val_core_27yr_big3_aifs`, `val_core_53`):
     out-of-time & cross-model (AIFS) confirmation strictly NEVER used for early stopping!
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Sequence

import numpy as np
import pandas as pd

from tp08_t2m.anti_leakage import TRAIN_END_EXCLUSIVE_UTC, assert_no_holdout_or_aws_or_test
from tp08_t2m.constants import (
    ADAPT_LAPSE_DJF_GAMMA,
    ADAPT_LAPSE_OTHER_GAMMA,
    CORE_27_YR_IDS,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    NON_HOLDOUT_RIDGE_12_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp08_t2m.data_loader import operational_cohort_masks
from tp08_t2m.dual_head import ModelConfig, TP08DualHeadModel
from tp08_t2m.history import compute_single_model_t3a, compute_zero_ml_t4_baselines
from tp08_t2m.prior import AdaptiveLapseConfig, AdaptiveLapsePrior, extract_model_matrices
from tp08_t2m.runtime import to_utc_ns
from tp08_t2m.scoring import score_panel


def build_internal_cv_frame(wide_full: pd.DataFrame) -> pd.DataFrame:
    """Strictly strip `test`, `holdout_test`, and any `HOLDOUT_9_IDS`/`RES_*` from wide panel for internal CV."""
    m = wide_full["split"].astype(str).isin(["train", "val"]).to_numpy(dtype=bool)
    df_cv = wide_full.loc[m].copy().reset_index(drop=True)
    assert_no_holdout_or_aws_or_test(df_cv, label="internal_cv_frame", forbid_test_split=True)
    return df_cv


def compute_internal_fair_baselines(
    df_cv: pd.DataFrame,
    *,
    panel_scope: str = "gate1",
    separate_valid_hours: bool = False,
) -> pd.DataFrame:
    """Compute physical (`fix5`, `adapt_step`, `t2_prior`) and fair (`lag=14d` & `lag=0/56d`) baselines on internal CV."""
    assert_no_holdout_or_aws_or_test(df_cv, label="fair_baselines_cv", forbid_test_split=True)
    masks = operational_cohort_masks(df_cv, panel_scope=panel_scope)
    df_tr = df_cv.loc[masks["train_fit"]].copy()

    prior_cfg = AdaptiveLapseConfig(
        mode="diurnal" if panel_scope != "gate1" else "tp07_00z",
        gamma_max=0.012 if panel_scope != "gate1" else 0.008,
        gamma_anchor=0.006 if panel_scope != "gate1" else 0.005,
    )
    prior = AdaptiveLapsePrior(prior_cfg).fit(df_tr)
    fc_mat, dz_mat = extract_model_matrices(df_cv)
    y_prior, adj_mat, _ = prior.apply_prior_arrays(df_cv, fc_mat, dz_mat, prior_weights=TP06_PRIOR_WEIGHTS_ARRAY)

    # Simple physical cold-start baselines: Fixed 5 C/km & AdaptStep (DJF 2.2 / other 5.0 C/km)
    dz_clip = np.clip(np.nan_to_num(dz_mat, nan=0.0), -DZ_CLIP_M, DZ_CLIP_M)
    fin = np.isfinite(fc_mat)
    pw = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    w_av = fin * pw[None, :]
    w_s = w_av.sum(axis=1)
    has_any = w_s > 0.0

    fix5_mat = np.where(fin, fc_mat + FIXED_LAPSE_GAMMA * dz_clip, np.nan)
    is_djf = to_utc_ns(df_cv["forecast_valid_time"]).dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
    g_step = np.where(is_djf, ADAPT_LAPSE_DJF_GAMMA, ADAPT_LAPSE_OTHER_GAMMA)
    step_mat = np.where(fin, fc_mat + g_step[:, None] * dz_clip, np.nan)

    phys_fix5 = np.full(len(df_cv), np.nan, dtype=np.float64)
    phys_step = np.full(len(df_cv), np.nan, dtype=np.float64)
    phys_fix5[has_any] = np.nansum(fix5_mat[has_any] * pw[None, :], axis=1) / w_s[has_any]
    phys_step[has_any] = np.nansum(step_mat[has_any] * pw[None, :], axis=1) / w_s[has_any]

    idx_map = {code: j for j, code in enumerate(TP06_MODEL_ORDER)}
    out = pd.DataFrame(index=df_cv.index)
    out["raw_aifs"] = fc_mat[:, idx_map["AIFS"]]
    out["raw_ifs"] = fc_mat[:, idx_map["IFS"]]
    out["raw_gfs"] = fc_mat[:, idx_map["GFS"]]
    out["phys_fix5"] = phys_fix5
    out["phys_adapt_step"] = phys_step
    out["t2_prior_all"] = y_prior

    for lag, mw in ((14, None), (0, 56)):
        t3a_mat, ewma_r = compute_single_model_t3a(
            df_cv,
            adj_mat,
            half_life_days=21.0,
            lag_days=lag,
            max_window_days=mw,
            alpha_k=3.0,
            separate_valid_hours=separate_valid_hours,
        )
        t4 = compute_zero_ml_t4_baselines(adj_mat, t3a_mat, y_prior, ewma_r)
        out[f"t3a_lag{lag}_aifs"] = t3a_mat[:, idx_map["AIFS"]]
        out[f"t3a_lag{lag}_ifs"] = t3a_mat[:, idx_map["IFS"]]
        out[f"t3a_lag{lag}_gfs"] = t3a_mat[:, idx_map["GFS"]]
        out[f"t4a_lag{lag}"] = t4["t4a_eqw_big3"]
        out[f"t4b_lag{lag}"] = t4["t4b_priorw_big3"]
        out[f"t4c_lag{lag}"] = t4["t4c_priorw_all"]
        out[f"t4c_skill_lag{lag}"] = t4["t4c_skill_all"]

    return out


def _wmo5_series(df: pd.DataFrame) -> pd.Series:
    s = df["station_id"].astype(str)
    return s.str.extract(r"(\d{5})")[0].fillna(s)


def _pack_error_summary(sub: pd.DataFrame, col: str, obs_col: str = "observation_value") -> dict[str, Any]:
    if sub.empty:
        return {}
    sc = score_panel(sub, [col], obs_col=obs_col)
    err = np.abs(
        pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=np.float64)
        - pd.to_numeric(sub[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    )
    m = sc["models"][col]
    return {
        "n": sc["n"],
        "stations": sc["stations"],
        "mae": round(m["mae"], 6),
        "bias": round(m["bias"], 6),
        "rmse": round(m["rmse"], 6),
        "mean_abs_stn_bias": round(m["mean_abs_station_bias"], 6),
        "p90_abs_err": round(float(np.nanpercentile(err, 90.0)), 6),
    }


def run_spatial_wmo5_cv(
    df_cv: pd.DataFrame,
    model_cfg: ModelConfig,
    *,
    panel_scope: str = "gate1",
    n_folds: int = 9,
    exact_loso_stations: Sequence[str] | None = None,
    fixed_cold_rounds: int | None = None,
    eval_warm_prequential: bool = False,
) -> dict[str, Any]:
    """Run WMO-5-atomic Spatial CV (9-fold fast OR exact 27-station LOSO) for cold-start (+ optional warm prequential)."""
    t0 = time.monotonic()
    assert_no_holdout_or_aws_or_test(df_cv, label="spatial_wmo5_cv", forbid_test_split=True)
    masks = operational_cohort_masks(df_cv, panel_scope=panel_scope)
    tr_base = masks["train_fit"]
    va_base = masks["val_all"]

    wmo5 = _wmo5_series(df_cv).to_numpy()
    stns = df_cv["station_id"].astype(str).to_numpy()
    elev = pd.to_numeric(df_cv["station_elev_m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    if exact_loso_stations is not None:
        tgt_m = np.isin(stns, exact_loso_stations)
        fold_groups = [wmo5 == g for g in sorted(set(wmo5[tgt_m].tolist()))]
        mode_tag = f"exact_loso_{len(fold_groups)}groups"
    else:
        uniq_g = sorted(set(wmo5.tolist()))
        g_elev = pd.DataFrame({"g": wmo5, "e": elev}).groupby("g", sort=True)["e"].median()
        ranked = sorted(uniq_g, key=lambda g: (float(g_elev.loc[g]), g))
        g2f = {g: int(i % n_folds) for i, g in enumerate(ranked)}
        f_arr = np.array([g2f[g] for g in wmo5], dtype=np.int32)
        fold_groups = [f_arr == k for k in range(n_folds)]
        mode_tag = f"wmo5_{n_folds}fold"

    n = len(df_cv)
    oof_val_cold = np.full(n, np.nan, dtype=np.float64)
    oof_val_prior = np.full(n, np.nan, dtype=np.float64)
    oof_val_warm = np.full(n, np.nan, dtype=np.float64)
    oof_tr_cold = np.full(n, np.nan, dtype=np.float64)
    oof_tr_prior = np.full(n, np.nan, dtype=np.float64)

    for is_k in fold_groups:
        fit_m = tr_base & (~is_k)
        ev_va = va_base & is_k
        ev_tr = tr_base & is_k
        if not np.any(ev_va) and not np.any(ev_tr):
            continue
        df_fit_k = df_cv.loc[fit_m].copy()
        df_va_k = df_cv.loc[ev_va].copy() if np.any(ev_va) else None
        df_tr_k = df_cv.loc[ev_tr].copy() if np.any(ev_tr) else None
        if model_cfg.feat_cfg.use_d8_detrended:
            from tp08_t2m.d8_fold_rebuild import rebuild_fold_isolated_d8_detrended
            excl_w = sorted(set(wmo5[is_k].tolist()))
            donor_all = df_cv.loc[~is_k]
            d8_fit = rebuild_fold_isolated_d8_detrended(df_fit_k, donor_all.loc[donor_all["split"] == "train"], excluded_wmo5=excl_w)
            for c in d8_fit.columns:
                df_fit_k[c] = d8_fit[c].to_numpy()
            if df_va_k is not None:
                d8_va = rebuild_fold_isolated_d8_detrended(df_va_k, donor_all, excluded_wmo5=excl_w)
                for c in d8_va.columns:
                    df_va_k[c] = d8_va[c].to_numpy()
            if df_tr_k is not None:
                d8_tr = rebuild_fold_isolated_d8_detrended(df_tr_k, donor_all.loc[donor_all["split"] == "train"], excluded_wmo5=excl_w)
                for c in d8_tr.columns:
                    df_tr_k[c] = d8_tr[c].to_numpy()

        model = TP08DualHeadModel(model_cfg).fit(
            df_fit_k,
            fit_hist_head=eval_warm_prequential,
            fixed_cold_rounds=None if eval_warm_prequential else fixed_cold_rounds,
        )
        if df_va_k is not None:
            p_va_c = model.predict_components(df_va_k, force_cold_start=True)
            oof_val_cold[ev_va] = p_va_c["y_cold"].to_numpy(dtype=np.float64)
            oof_val_prior[ev_va] = p_va_c["y_prior"].to_numpy(dtype=np.float64)
        if df_tr_k is not None:
            p_tr_c = model.predict_components(df_tr_k, force_cold_start=True)
            oof_tr_cold[ev_tr] = p_tr_c["y_cold"].to_numpy(dtype=np.float64)
            oof_tr_prior[ev_tr] = p_tr_c["y_prior"].to_numpy(dtype=np.float64)
        if eval_warm_prequential and np.any(ev_va):
            df_k_all = df_cv.loc[is_k].copy()
            if model_cfg.feat_cfg.use_d8_detrended:
                from tp08_t2m.d8_fold_rebuild import rebuild_fold_isolated_d8_detrended
                excl_w = sorted(set(wmo5[is_k].tolist()))
                d8_k = rebuild_fold_isolated_d8_detrended(df_k_all, df_cv.loc[~is_k], excluded_wmo5=excl_w)
                for c in d8_k.columns:
                    df_k_all[c] = d8_k[c].to_numpy()
            p_k_all = model.predict_components(df_k_all, force_cold_start=False)
            idx_k = np.flatnonzero(is_k)
            is_va_in_k = va_base[idx_k]
            oof_val_warm[idx_k[is_va_in_k]] = p_k_all["y_hat"].to_numpy(dtype=np.float64)[is_va_in_k]

    eval_df = df_cv[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "observation_value"]].copy()
    eval_df["val_cold"] = oof_val_cold
    eval_df["val_prior"] = oof_val_prior
    eval_df["val_warm"] = oof_val_warm
    eval_df["tr_cold"] = oof_tr_cold
    eval_df["tr_prior"] = oof_tr_prior

    obs_ok = np.isfinite(eval_df["observation_value"].to_numpy(dtype=np.float64))
    va_ok = np.isfinite(oof_val_cold) & obs_ok
    tr_ok = np.isfinite(oof_tr_cold) & obs_ok
    djf = masks["in_djf"]
    is_c27 = np.isin(stns, CORE_27_YR_IDS)
    is_rdg12 = np.isin(stns, NON_HOLDOUT_RIDGE_12_IDS)

    def _pair(m_sub: np.ndarray, p_col: str, c_col: str) -> dict[str, Any]:
        if not np.any(m_sub):
            return {}
        sub = eval_df.loc[m_sub]
        p_s = _pack_error_summary(sub, p_col)
        c_s = _pack_error_summary(sub, c_col)
        return {
            "n": c_s["n"],
            "stations": c_s["stations"],
            "prior_mae": p_s["mae"],
            "prior_bias": p_s["bias"],
            "cold_mae": c_s["mae"],
            "cold_bias": c_s["bias"],
            "cold_p90": c_s["p90_abs_err"],
            "cold_mean_abs_stn_bias": c_s["mean_abs_stn_bias"],
        }

    out = {
        "mode": mode_tag,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "spatial_loso_27": {
            "loso_val_all": _pair(va_ok & is_c27, "val_prior", "val_cold"),
            "loso_val_djf": _pair(va_ok & is_c27 & djf, "val_prior", "val_cold"),
            "loso_train_all": _pair(tr_ok & is_c27, "tr_prior", "tr_cold"),
            "loso_train_djf": _pair(tr_ok & is_c27 & djf, "tr_prior", "tr_cold"),
        },
        "spatial_loso_ridge12": {
            "loso_val_all": _pair(va_ok & is_rdg12, "val_prior", "val_cold"),
            "loso_val_djf": _pair(va_ok & is_rdg12 & djf, "val_prior", "val_cold"),
            "loso_train_all": _pair(tr_ok & is_rdg12, "tr_prior", "tr_cold"),
            "loso_train_djf": _pair(tr_ok & is_rdg12 & djf, "tr_prior", "tr_cold"),
        },
    }
    if eval_warm_prequential:
        w_ok = np.isfinite(oof_val_warm) & obs_ok
        out["warm_loso_prequential_27"] = {
            "val_all": _pack_error_summary(eval_df.loc[w_ok & is_c27], "val_warm"),
            "val_djf": _pack_error_summary(eval_df.loc[w_ok & is_c27 & djf], "val_warm"),
        }
    return out


def run_time_purged_cv(
    df_cv: pd.DataFrame,
    model_cfg: ModelConfig,
    baselines_df: pd.DataFrame,
    *,
    panel_scope: str = "gate1",
) -> dict[str, Any]:
    """Fit strictly on `train_fit` (`< 2024-06-28`) and evaluate on `val` (`>= 2024-07-15`, never used for ES!)."""
    t0 = time.monotonic()
    assert_no_holdout_or_aws_or_test(df_cv, label="time_purged_cv", forbid_test_split=True)
    masks = operational_cohort_masks(df_cv, panel_scope=panel_scope)
    model = TP08DualHeadModel(model_cfg).fit(df_cv.loc[masks["train_fit"]], fit_hist_head=True)
    comps = model.predict_components(df_cv, force_cold_start=False)

    eval_df = df_cv[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "observation_value"]].copy()
    for c in ("y_prior", "y_cold", "B_fused", "y_hat", "q10", "q90"):
        eval_df[c] = comps[c].to_numpy(dtype=np.float64)
    for c in baselines_df.columns:
        eval_df[c] = baselines_df[c].to_numpy(dtype=np.float64)

    cohorts: dict[str, Any] = {}
    for cname, cm, bcols in (
        (
            "val_core_27yr",
            masks["val_core_27yr"],
            ["phys_fix5", "phys_adapt_step", "y_prior", "y_cold", "B_fused", "y_hat", "t3a_lag14_ifs", "t3a_lag0_ifs", "t4c_lag14", "t4c_lag0", "t4c_skill_lag0"],
        ),
        (
            "val_core_27yr_djf",
            masks["val_core_27yr_djf"],
            ["phys_fix5", "phys_adapt_step", "y_prior", "y_cold", "B_fused", "y_hat", "t3a_lag14_ifs", "t3a_lag0_ifs", "t4c_lag14", "t4c_lag0", "t4c_skill_lag0"],
        ),
        (
            "val_core_27yr_big3_aifs",
            masks["val_core_27yr_big3"],
            ["raw_aifs", "phys_fix5", "y_prior", "y_cold", "B_fused", "y_hat", "t3a_lag14_aifs", "t3a_lag0_aifs", "t4b_lag14", "t4b_lag0", "t4c_lag14", "t4c_lag0"],
        ),
        (
            "val_core_53",
            masks["val_core"],
            ["y_prior", "y_cold", "B_fused", "y_hat", "t3a_lag14_ifs", "t3a_lag0_ifs", "t4c_lag14", "t4c_lag0"],
        ),
    ):
        sub = eval_df.loc[cm]
        if len(sub) == 0:
            continue
        fin_cols = [c for c in bcols if c in sub.columns and np.all(np.isfinite(sub[c].to_numpy(dtype=np.float64)))]
        sc = score_panel(sub, fin_cols)
        obs_v = sub["observation_value"].to_numpy(dtype=np.float64)
        q10_v = sub["q10"].to_numpy(dtype=np.float64)
        q90_v = sub["q90"].to_numpy(dtype=np.float64)
        cov80 = float(np.mean((obs_v >= q10_v) & (obs_v <= q90_v)))
        width80 = float(np.mean(q90_v - q10_v))
        cohorts[cname] = {
            "n": sc["n"],
            "stations": sc["stations"],
            "q80_coverage": round(cov80, 4),
            "q80_width_c": round(width80, 4),
            "models": {
                m: {
                    "mae": round(v["mae"], 6),
                    "bias": round(v["bias"], 6),
                    "rmse": round(v["rmse"], 6),
                    "mean_abs_stn_bias": round(v["mean_abs_station_bias"], 6),
                }
                for m, v in sc["models"].items()
            },
        }

    return {
        "fit_summary": model.fit_summary_,
        "cohorts": cohorts,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "model": model,
        "comps": comps,
    }


def evaluate_candidate_internal_cv(
    df_cv: pd.DataFrame,
    model_cfg: ModelConfig,
    baselines_df: pd.DataFrame,
    *,
    label: str,
    panel_scope: str = "gate1",
    spatial_cv_mode: str = "9fold",
    run_spatial: bool = True,
    eval_warm_prequential: bool = False,
) -> dict[str, Any]:
    """Complete leak-free internal CV benchmark (Time-Purged Val + WMO-5 Spatial Cold/Warm CV)."""
    t0 = time.monotonic()
    tp = run_time_purged_cv(df_cv, model_cfg, baselines_df, panel_scope=panel_scope)
    outer_cold_rounds = int(tp["fit_summary"]["cold_refit_rounds"])
    res: dict[str, Any] = {
        "label": label,
        "panel_scope": panel_scope,
        "fit_summary": tp["fit_summary"],
        "time_purged_val": tp["cohorts"],
    }
    if run_spatial:
        loso_cfg = replace(model_cfg, seeds=(model_cfg.seeds[0],)) if len(model_cfg.seeds) > 1 else model_cfg
        exact_stns = CORE_27_YR_IDS if spatial_cv_mode == "exact_loso" else None
        sp = run_spatial_wmo5_cv(
            df_cv,
            loso_cfg,
            panel_scope=panel_scope,
            n_folds=9,
            exact_loso_stations=exact_stns,
            fixed_cold_rounds=outer_cold_rounds,
            eval_warm_prequential=eval_warm_prequential,
        )
        res["spatial_loso_27"] = sp["spatial_loso_27"]
        res["spatial_loso_ridge12"] = sp["spatial_loso_ridge12"]
        if "warm_loso_prequential_27" in sp:
            res["warm_loso_prequential_27"] = sp["warm_loso_prequential_27"]
        res["spatial_cv_mode"] = sp["mode"]
        res["spatial_elapsed_sec"] = sp["elapsed_sec"]

    res["total_cv_seconds"] = round(time.monotonic() - t0, 2)
    return res
