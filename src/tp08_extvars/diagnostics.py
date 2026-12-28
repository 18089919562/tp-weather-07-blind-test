"""Phase 1 baseline diagnostics for TP-0.8 extended variables (strictly dev train/val ONLY!).

Quantifies M3's structural failure modes BEFORE Phase 2 full blueprint ablations:
1. `val_core` same-53-station ColdHead early-stopping memorization (400/400 trees) vs true
   Station-GroupKFold unseen-station optimum (~50-80 trees) and resulting `HistHead` starvation
   (11-19 trees).
2. `lag=14d` -> strict business-causal `lag=0` (`obs_avail_utc <= forecast_init_time`, handling
   Ogimet 03Z fallback for Tmin) gains on `val_core_27yr`, `val_winter_27yr`, `val_ifs_27yr`, `val_big3_27yr`.
3. Official Tmax/Tmin GFS-train -> ECMWF-val/test NWP-regime bias jump inside `val` (`IFS` from
   2024-11-14, `AIFS` from 2025-02-28) — strictly ZERO peeking at `test`, `holdout_test`, or `research_aws`.
4. Live anti-leakage canary verification (UTC lon proxy ban, AL-01 holdout/AWS `+9999`, AL-02 `lag=0` `+9999`).
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from tp07.data.history import compute_ewma_history
from tp07.models.cold_head import DEFAULT_COLD_LGB_PARAMS, compute_cell_weights, make_cell_mae_feval
from tp07.models.hist_head import (
    DEFAULT_HIST_LGB_PARAMS,
    _make_gated_cell_mae_feval,
    _make_gated_huber_objective,
    compute_history_gate,
)
from tp07_eval.ext_vars.tmax_tmin_model import (
    DAILY_EWMA_ALPHA_K,
    DAILY_EWMA_CONF_K,
    DAILY_EWMA_ERR_CLIP,
    DAILY_EWMA_HALF_LIFE_DAYS,
    DAILY_GATE_K,
    _apply_daily_history_dropout,
    compute_extrema_ewma_features,
    compute_extrema_prior_state,
)
from tp07_eval.ext_vars.tmax_tmin_prior import (
    DailyExtremaLapsePrior,
    DailyExtremaLapsePriorConfig,
    EXTREMA_GAMMA_MAX,
    EXTREMA_GAMMA_MIN,
    Seasonal6hToContOffsetPrior,
    TMAX_GAMMA_ANCHOR,
    TMIN_GAMMA_ANCHOR,
)
from tp07_eval.ext_vars.wind_model import (
    WIND_COLD_LGB_PARAMS,
    WIND_EWMA_ALPHA_K,
    WIND_EWMA_CONF_K,
    WIND_EWMA_ERR_CLIP,
    WIND_EWMA_HALF_LIFE_DAYS,
    WIND_GATE_K,
    WIND_HIST_LGB_PARAMS,
    _apply_wind_history_dropout,
    _augment_wind_cold_fold,
    build_wind_cold_features,
    compute_wind_ewma_features,
    extract_wind_model_matrices,
)
from tp07_eval.ext_vars.wind_prior import TerrainWindPrior
from tp08_extvars.anti_leakage import (
    CLEAN_EXTREMA_D6_41_COLS,
    assert_no_holdout_aws_or_test_in_dev,
    assert_tp08_features_clean,
    perturb_holdout_and_aws,
    run_lag0_future_causality_canary,
)
from tp08_extvars.config import (
    CORE_27_YR_IDS,
    CORE_53_IDS,
    TP06_PRIOR_WEIGHTS,
    TP08_DIAGNOSTICS_DIR,
    TRAIN_VALID_MAX_UTC,
    assert_lgb_cpu_params,
    atomic_write_json,
    enforce_pure_cpu,
    to_utc_ns,
)
from tp08_extvars.cv_eval import (
    build_dev_val_cohorts,
    build_train_oof_cohorts,
    make_dev_station_group_folds,
    score_dev_slice,
)
from tp08_extvars.data_loaders import (
    DAILY_TRAIN_TARGET_MAX_UTC,
    WIND_PRIOR_WEIGHTS,
    load_clean_tmax_tmin_panel,
    load_clean_wind10m_panel,
)


def _weighted_row_mean(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    w = np.where(fin, weights[None, :], 0.0)
    wsum = np.sum(w, axis=1)
    num = np.sum(np.where(fin, mat * w, 0.0), axis=1)
    return np.where(wsum > 0.0, num / np.where(wsum > 0.0, wsum, 1.0), np.nan)


def _row_nanstd(mat: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    mean = np.sum(np.where(fin, mat, 0.0), axis=1) / np.maximum(cnt, 1)
    var = np.sum(np.where(fin, (mat - mean[:, None]) ** 2, 0.0), axis=1) / np.maximum(cnt, 1)
    return np.where(cnt >= 2, np.sqrt(np.maximum(var, 0.0)), 0.0)


def _row_nanrange(mat: np.ndarray) -> np.ndarray:
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    mx = np.max(np.where(fin, mat, -np.inf), axis=1)
    mn = np.min(np.where(fin, mat, np.inf), axis=1)
    return np.where(cnt >= 2, mx - mn, 0.0)


def build_clean_extrema_cold_features(
    df: pd.DataFrame,
    prior_state: dict[str, np.ndarray],
    *,
    dtr_prior: np.ndarray,
) -> pd.DataFrame:
    """M3 extrema cold features MINUS the 3 UTC longitude proxy columns."""
    n = len(df)
    dts = to_utc_ns(df["target_date_utc"])
    doy = dts.dt.day_of_year.to_numpy(dtype=np.float64)
    ang1 = 2.0 * np.pi * (doy / 365.25)
    ang2 = 4.0 * np.pi * (doy / 365.25)
    w_winter = np.maximum(0.0, 0.5 * (1.0 + np.cos(2.0 * np.pi * (doy - 355.0) / 365.25))) ** 1.5

    elev = pd.to_numeric(df["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
    mean_dz = prior_state["mean_dz_wmean"]
    dz_pos = np.maximum(mean_dz, 0.0)
    dz_neg = np.minimum(mean_dz, 0.0)

    y_prior = prior_state["y_prior_adapt"]
    y_raw = prior_state["y_raw_wmean"]
    y_gam = prior_state["y_prior_gamma"]
    adj_mat = prior_state["adj_mat"]
    adj_anc = prior_state["adj_anchor_mat"]

    n_avail = np.sum(np.isfinite(adj_anc), axis=1).astype(np.float64)
    gfs_w00 = pd.to_numeric(df["gfs_wind_00z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_c00 = pd.to_numeric(df["gfs_cloud_00z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_r00 = pd.to_numeric(df["gfs_rh_00z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_w12 = pd.to_numeric(df["gfs_wind_12z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_c12 = pd.to_numeric(df["gfs_cloud_12z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_r12 = pd.to_numeric(df["gfs_rh_12z"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_wm = pd.to_numeric(df["gfs_wind_mean"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_cm = pd.to_numeric(df["gfs_cloud_mean"], errors="coerce").to_numpy(dtype=np.float64)
    gfs_rm = pd.to_numeric(df["gfs_rh_mean"], errors="coerce").to_numpy(dtype=np.float64)
    cc00 = pd.to_numeric(df["gfs_clear_calm_00z"], errors="coerce").to_numpy(dtype=np.float64)
    cd12 = pd.to_numeric(df["gfs_clear_day_12z"], errors="coerce").to_numpy(dtype=np.float64)

    pot_rad_ann = pd.to_numeric(df["d6_pot_rad_annual_wm2"], errors="coerce").to_numpy(dtype=np.float64)
    pot_rad_dec = pd.to_numeric(df["d6_pot_rad_dec_sol_wm2"], errors="coerce").to_numpy(dtype=np.float64)
    cap5 = pd.to_numeric(df["d6_cap_potential_5km"], errors="coerce").to_numpy(dtype=np.float64)
    vd5 = pd.to_numeric(df["d6_valley_depth_5km_m"], errors="coerce").to_numpy(dtype=np.float64)
    svf = pd.to_numeric(df["d6_svf"], errors="coerce").to_numpy(dtype=np.float64)
    hdec = pd.to_numeric(df["d6_horizon_loss_dec_sol_min"], errors="coerce").to_numpy(dtype=np.float64)

    feats: dict[str, np.ndarray] = {
        "forecast_day": pd.to_numeric(df["forecast_day"], errors="coerce").to_numpy(dtype=np.float64),
        "init_cycle_utc": pd.to_numeric(df["init_cycle_utc"], errors="coerce").to_numpy(dtype=np.float64),
        "lead_h_end": pd.to_numeric(df["lead_h_end"], errors="coerce").to_numpy(dtype=np.float64),
        "sin_doy": np.sin(ang1),
        "cos_doy": np.cos(ang1),
        "sin_2doy": np.sin(ang2),
        "cos_2doy": np.cos(ang2),
        "station_elev_m": elev,
        "mean_dz_wmean": mean_dz,
        "dz_pos_m": dz_pos,
        "dz_neg_m": dz_neg,
        "abs_dz_m": np.abs(mean_dz),
        "elev_x_winter": elev * w_winter,
        "dz_pos_x_winter": dz_pos * w_winter,
        "dz_neg_x_winter": dz_neg * w_winter,
        "y_prior_adapt": y_prior,
        "y_prior_gamma": y_gam,
        "y_prior_lapse_adj": y_prior - y_raw,
        "y_raw_wmean": y_raw,
        "cold_regime_below_zero": (y_prior < 0.0).astype(np.float64),
        "dtr_prior": np.asarray(dtr_prior, dtype=np.float64),
        "n_models_avail": n_avail,
        "adj_spread_std": _row_nanstd(adj_anc),
        "adj_range": _row_nanrange(adj_anc),
        "adj_diff_ifs": adj_mat[:, 0] - y_prior,
        "adj_diff_aifs": adj_mat[:, 1] - y_prior,
        "adj_diff_gfs": adj_mat[:, 2] - y_prior,
        "adj_diff_ifs_gfs": adj_mat[:, 0] - adj_mat[:, 2],
        "gfs_wind_00z": gfs_w00,
        "gfs_cloud_00z": gfs_c00,
        "gfs_rh_00z": gfs_r00,
        "gfs_wind_12z": gfs_w12,
        "gfs_cloud_12z": gfs_c12,
        "gfs_rh_12z": gfs_r12,
        "gfs_wind_mean": gfs_wm,
        "gfs_cloud_mean": gfs_cm,
        "gfs_rh_mean": gfs_rm,
        "gfs_clear_calm_00z": cc00,
        "gfs_clear_day_12z": cd12,
        "gfs_clear_calm_x_dz_pos": cc00 * dz_pos,
        "gfs_wind_x_dz_pos": gfs_w00 * dz_pos,
        "gfs_clear_day_x_pot_rad": cd12 * pot_rad_ann,
        "d6_cap_5km_x_winter": cap5 * w_winter,
        "d6_valley_depth_5km_x_winter": vd5 * w_winter,
        "d6_svf_x_winter": svf * w_winter,
        "d6_horizon_dec_x_winter": hdec * w_winter,
        "d6_pot_rad_dec_x_winter": pot_rad_dec * w_winter,
    }
    for col in (*CLEAN_EXTREMA_D6_41_COLS, "d6_dem30_minus_station_elev_m", "d6_grid_offset_km", "d6_dem30_minus_model_elev_m"):
        if col == "d6_dem_30m_elevation_m":
            continue
        feats[col] = (
            pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            if col in df.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
    assert_tp08_features_clean(list(feats.keys()), head="cold")
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in feats.items()}, index=df.index)


def run_wind10m_phase1_diagnostics(max_threads: int = 2) -> dict[str, Any]:
    """Diagnose Wind10m Bug 1 (val_core 400-tree memorization -> HistHead starvation) & Bug 2 (lag=14 -> lag=0)."""
    enforce_pure_cpu(max_threads=max_threads)
    t0 = time.perf_counter()
    print("[Phase1-Wind] Loading clean dev-only Wind10m panel (ZERO test/holdout/AWS)...", flush=True)
    df_dev, load_meta = load_clean_wind10m_panel(dev_only=True, allow_val=True)
    assert_no_holdout_aws_or_test_in_dev(df_dev, allow_val=True, context="wind_phase1_diag")

    raw_all, dz_all = extract_wind_model_matrices(df_dev)
    has_any = np.any(np.isfinite(raw_all), axis=1)
    obs_all = pd.to_numeric(df_dev["obs_wind_ms"], errors="coerce").to_numpy(dtype=np.float64)
    obs_ok = np.isfinite(obs_all) & (obs_all >= 0.0)
    vts_all = to_utc_ns(df_dev["forecast_valid_time"])

    tr_mask = (df_dev["split"] == "train").to_numpy() & (vts_all <= pd.Timestamp(TRAIN_VALID_MAX_UTC)).to_numpy() & obs_ok & has_any
    va_mask = (df_dev["split"] == "val").to_numpy() & df_dev["station_id"].isin(CORE_53_IDS).to_numpy() & obs_ok & has_any
    df_tr = df_dev.loc[tr_mask].copy()
    df_va = df_dev.loc[va_mask].copy()

    # 1. Fit TerrainWindPrior strictly on train
    prior = TerrainWindPrior().fit(df_tr, obs_col="obs_wind_ms", check_leakage=True)
    y_prior_all, adj_all, scale_all, offset_all = prior.apply_prior_arrays(df_dev, raw_all, dz_all, WIND_PRIOR_WEIGHTS)

    # 2. Compute lag=14 and lag=0 fair comparators strictly on dev panel
    p_aifs = adj_all[:, 1]
    p_ifs = adj_all[:, 0]
    p_gfs = adj_all[:, 2]
    work = pd.DataFrame(
        {
            "station_id": df_dev["station_id"].astype(str).to_numpy(),
            "forecast_valid_time": vts_all,
            "forecast_init_time": to_utc_ns(df_dev["forecast_init_time"]),
            "forecast_lead_hours": df_dev["forecast_lead_hours"].to_numpy(dtype=np.float64),
            "obs_wind_ms": obs_all,
            "prior_ifs": p_ifs,
            "prior_aifs": p_aifs,
            "prior_gfs": p_gfs,
        },
        index=df_dev.index,
    )
    ew14 = compute_ewma_history(
        work, ["prior_ifs", "prior_aifs", "prior_gfs"], obs_col="obs_wind_ms",
        half_life_days=WIND_EWMA_HALF_LIFE_DAYS, lag_days=14, err_clip=WIND_EWMA_ERR_CLIP,
        alpha_k=WIND_EWMA_ALPHA_K, conf_k=WIND_EWMA_CONF_K, separate_valid_hours=True,
        auto_lock_holdout_and_aws=True,
    )
    ew0 = compute_ewma_history(
        work, ["prior_ifs", "prior_aifs", "prior_gfs"], obs_col="obs_wind_ms",
        half_life_days=WIND_EWMA_HALF_LIFE_DAYS, lag_days=0, err_clip=WIND_EWMA_ERR_CLIP,
        alpha_k=WIND_EWMA_ALPHA_K, conf_k=WIND_EWMA_CONF_K, separate_valid_hours=True,
        auto_lock_holdout_and_aws=True,
    )

    comp_df = pd.DataFrame(index=df_dev.index)
    comp_df["prior_ifs"] = p_ifs
    comp_df["prior_aifs"] = p_aifs
    comp_df["prior_gfs"] = p_gfs
    for j, nm in enumerate(("ifs", "aifs", "gfs")):
        pa = work[f"prior_{nm}"].to_numpy(dtype=np.float64)
        for tag, ew in (("lag14", ew14), ("lag0", ew0)):
            b = ew["ewma_bias"][:, j]
            a = ew["alpha"][:, j]
            ne = ew["n_eff"][:, j]
            ok = np.isfinite(ne) & (ne > 0.0) & np.isfinite(b)
            comp_df[f"fair_{tag}_{nm}"] = np.where(np.isfinite(pa), np.where(ok, np.maximum(0.0, pa - a * b), pa), np.nan)

    w_i, w_a, w_g = float(TP06_PRIOR_WEIGHTS["IFS"]), float(TP06_PRIOR_WEIGHTS["AIFS"]), float(TP06_PRIOR_WEIGHTS["GFS"])
    w_ig_sum = w_i + w_g
    w_b3_sum = w_i + w_a + w_g
    for tag in ("lag14", "lag0"):
        comp_df[f"t4b_ig_{tag}"] = (w_i * comp_df[f"fair_{tag}_ifs"] + w_g * comp_df[f"fair_{tag}_gfs"]) / w_ig_sum
        comp_df[f"t4b_big3_{tag}"] = (
            w_i * comp_df[f"fair_{tag}_ifs"] + w_a * comp_df[f"fair_{tag}_aifs"] + w_g * comp_df[f"fair_{tag}_gfs"]
        ) / w_b3_sum
        # Adaptive available-model weighted blend (IFS+AIFS+GFS when AIFS available, else IFS+GFS)
        m_mat = np.column_stack([comp_df[f"fair_{tag}_ifs"], comp_df[f"fair_{tag}_aifs"], comp_df[f"fair_{tag}_gfs"]])
        comp_df[f"t4b_avail_{tag}"] = _weighted_row_mean(m_mat, np.array([w_i, w_a, w_g]))

    # 3. Build clean ColdHead features & run 5-fold Station-GroupKFold OOF on train
    X_cold_all = build_wind_cold_features(df_dev, raw_all, dz_all, adj_all, y_prior_all, scale_all, offset_all)
    assert_tp08_features_clean(list(X_cold_all.columns), head="cold")
    X_cold_tr = X_cold_all.loc[tr_mask]
    X_cold_va = X_cold_all.loc[va_mask]
    y_cold_res_tr = obs_all[tr_mask] - y_prior_all[tr_mask]
    y_cold_res_va = obs_all[va_mask] - y_prior_all[va_mask]
    w_tr = compute_cell_weights(df_tr)
    w_va = compute_cell_weights(df_va)

    folds = make_dev_station_group_folds(df_tr, n_folds=5)
    oof_res = np.zeros(len(df_tr), dtype=np.float64)
    oof_iters: list[int] = []
    for f_idx in range(5):
        va_f = folds == f_idx
        tr_f = ~va_f
        rng_f = np.random.default_rng(7100 + f_idx)
        X_aug, y_aug, w_aug = _augment_wind_cold_fold(
            df_tr.iloc[tr_f], X_cold_tr.iloc[tr_f], y_cold_res_tr[tr_f], w_tr[tr_f],
            raw_tr=raw_all[tr_mask][tr_f], dz_tr=dz_all[tr_mask][tr_f], adj_tr=adj_all[tr_mask][tr_f],
            scale_tr=scale_all[tr_mask][tr_f], offset_tr=offset_all[tr_mask][tr_f],
            obs_tr=obs_all[tr_mask][tr_f], rng=rng_f,
        )
        p = dict(WIND_COLD_LGB_PARAMS)
        p["seed"] = 7100 + f_idx
        p["num_threads"] = max_threads
        assert_lgb_cpu_params(p)
        dtr = lgb.Dataset(X_aug, label=y_aug, weight=w_aug, free_raw_data=True)
        dva = lgb.Dataset(X_cold_tr.iloc[va_f], label=y_cold_res_tr[va_f], reference=dtr, free_raw_data=True)
        bst = lgb.train(
            p, dtr, num_boost_round=200, valid_sets=[dva],
            feval=make_cell_mae_feval(w_tr[va_f]),
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        bit = int(bst.best_iteration) if bst.best_iteration and bst.best_iteration > 0 else 200
        oof_iters.append(bit)
        oof_res[va_f] = bst.predict(X_cold_tr.iloc[va_f], num_iteration=bit)
        print(f"  [Phase1-Wind] OOF fold {f_idx+1}/5 best_it={bit} ({time.perf_counter()-t0:.1f}s)", flush=True)
        del bst, dtr, dva, X_aug
        gc.collect()

    med_gkf_it = int(np.median(oof_iters))
    print(f"  [Phase1-Wind] 5-fold Station-GroupKFold OOF best_iters={oof_iters}, median={med_gkf_it}", flush=True)

    # 4. Compare M3 Bug (val_core ES -> 400 trees) vs Fixed (GKF median trees) on ColdHead + HistHead!
    rng_s = np.random.default_rng(7001)
    X_aug_full, y_aug_full, w_aug_full = _augment_wind_cold_fold(
        df_tr, X_cold_tr, y_cold_res_tr, w_tr,
        raw_tr=raw_all[tr_mask], dz_tr=dz_all[tr_mask], adj_tr=adj_all[tr_mask],
        scale_tr=scale_all[tr_mask], offset_tr=offset_all[tr_mask],
        obs_tr=obs_all[tr_mask], rng=rng_s,
    )
    p_cold = dict(WIND_COLD_LGB_PARAMS)
    p_cold["seed"] = 7001
    p_cold["num_threads"] = max_threads
    assert_lgb_cpu_params(p_cold)
    dtr_full = lgb.Dataset(X_aug_full, label=y_aug_full, weight=w_aug_full, free_raw_data=True)
    dva_full = lgb.Dataset(X_cold_va, label=y_cold_res_va, reference=dtr_full, free_raw_data=True)
    bst_cold_400 = lgb.train(
        p_cold, dtr_full, num_boost_round=400, valid_sets=[dva_full],
        feval=make_cell_mae_feval(w_va),
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    m3_bug_cold_it = int(bst_cold_400.best_iteration or 400)
    print(f"  [Phase1-Wind] M3 val_core ES cold_best_it={m3_bug_cold_it} (vs GKF median={med_gkf_it})! ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Predict on full dev panel (needed for EWMA history across val) then immediately free X_cold_all!
    cold_res_m3 = bst_cold_400.predict(X_cold_all, num_iteration=m3_bug_cold_it)
    cold_res_gkf = bst_cold_400.predict(X_cold_all, num_iteration=med_gkf_it)
    del bst_cold_400, dtr_full, dva_full, X_aug_full, X_cold_all
    gc.collect()

    def _fit_and_eval_hist(
        cold_res_vec: np.ndarray,
        *,
        lag_days: int,
        tag: str,
        anchor_blend: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        c_for_h = cold_res_vec.copy()
        c_for_h[tr_mask] = oof_res
        y_cold_h = np.maximum(0.0, y_prior_all + c_for_h)
        X_ho, neff_all, _ = compute_wind_ewma_features(
            df_dev, adj_all, y_prior_all, y_cold_h, obs_col="obs_wind_ms",
            lag_days=lag_days, separate_valid_hours=True, auto_lock_holdout_and_aws=True,
        )
        X_h_tr = pd.concat([X_cold_tr, X_ho.loc[tr_mask]], axis=1)
        X_h_va = pd.concat([X_cold_va, X_ho.loc[va_mask]], axis=1)
        del X_ho
        gc.collect()

        g_all = compute_history_gate(neff_all, gate_k=WIND_GATE_K)
        y_cold_pred = np.maximum(0.0, y_prior_all + cold_res_vec)
        if anchor_blend is not None:
            has_ab = np.isfinite(anchor_blend) & np.isfinite(neff_all) & (neff_all > 0.0)
            y_base_h = np.where(has_ab, (1.0 - g_all) * y_cold_h + g_all * anchor_blend, y_cold_h)
            y_base_pred = np.where(has_ab, (1.0 - g_all) * y_cold_pred + g_all * anchor_blend, y_cold_pred)
        else:
            y_base_h = y_cold_h
            y_base_pred = y_cold_pred

        y_h_tr = obs_all[tr_mask] - y_base_h[tr_mask]
        y_h_va = obs_all[va_mask] - y_base_h[va_mask]
        ne_tr = neff_all[tr_mask]
        ne_va = neff_all[va_mask]
        g_va = compute_history_gate(ne_va, gate_k=WIND_GATE_K)

        rng_h = np.random.default_rng(8001)
        X_hd, y_hd, g_hd, w_hd, _ = _apply_wind_history_dropout(
            df_tr, X_h_tr, y_h_tr, ne_tr, w_tr, dropout_rate=0.40, gate_k=WIND_GATE_K, rng=rng_h,
        )
        del X_h_tr
        gc.collect()

        ph = dict(WIND_HIST_LGB_PARAMS)
        ph["seed"] = 7001
        ph["num_threads"] = max_threads
        ph["objective"] = _make_gated_huber_objective(g_hd, w_hd, delta=1.0)
        dtr = lgb.Dataset(X_hd, label=y_hd, free_raw_data=True)
        dva = lgb.Dataset(X_h_va, label=y_h_va, reference=dtr, free_raw_data=True)
        bst = lgb.train(
            ph, dtr, num_boost_round=200, valid_sets=[dva],
            feval=_make_gated_cell_mae_feval(g_va, w_va),
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        val_es_it = int(bst.best_iteration or 200)
        # Fill full-length array with NaN outside va_mask (only val_core cohorts are scored!)
        y_hat = np.full(len(df_dev), np.nan, dtype=np.float64)
        delta_va = bst.predict(X_h_va, num_iteration=val_es_it)
        has_va = np.isfinite(ne_va) & (ne_va > 0.0)
        y_hat[va_mask] = np.where(has_va, np.maximum(0.0, y_base_pred[va_mask] + g_va * delta_va), y_cold_pred[va_mask])
        del bst, dtr, dva, X_hd, X_h_va
        gc.collect()
        print(f"  [Phase1-Wind] {tag}: hist val_es_it={val_es_it} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return y_hat, val_es_it

    y_m3_bug, h_val_m3 = _fit_and_eval_hist(cold_res_m3, lag_days=14, tag="m3_bug")
    y_gkf_lag14, h_val_g14 = _fit_and_eval_hist(cold_res_gkf, lag_days=14, tag="gkf_lag14")
    y_gkf_lag0, h_val_g0 = _fit_and_eval_hist(cold_res_gkf, lag_days=0, tag="gkf_lag0")
    y_gkf_l0_anc, h_val_anc = _fit_and_eval_hist(
        cold_res_gkf, lag_days=0, tag="gkf_lag0_anchored",
        anchor_blend=comp_df["t4b_avail_lag0"].to_numpy(dtype=np.float64),
    )

    comp_df["y_cold_m3_400"] = np.maximum(0.0, y_prior_all + cold_res_m3)
    comp_df["y_cold_gkf_med"] = np.maximum(0.0, y_prior_all + cold_res_gkf)
    comp_df["diag_m3_bug_val400_lag14"] = y_m3_bug
    comp_df["diag_gkf_med_lag14"] = y_gkf_lag14
    comp_df["diag_gkf_med_lag0"] = y_gkf_lag0
    comp_df["diag_gkf_med_lag0_anchored"] = y_gkf_l0_anc

    # Score OOF cold-start on train (unseen stations!)
    df_oof_eval = df_tr[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "split", "obs_wind_ms"]].copy()
    df_oof_eval["y_prior"] = y_prior_all[tr_mask]
    df_oof_eval["y_cold_oof"] = np.maximum(0.0, y_prior_all[tr_mask] + oof_res)
    oof_cohorts = build_train_oof_cohorts(df_tr, time_col="forecast_valid_time")
    oof_scores: dict[str, Any] = {}
    for cname in ("oof_all_train", "oof_core27", "oof_core27_djf"):
        oof_scores[cname] = score_dev_slice(
            df_oof_eval.loc[oof_cohorts[cname]],
            method_cols=["y_prior", "y_cold_oof"],
            candidate_col="y_cold_oof",
            obs_col="obs_wind_ms",
            lead_col="forecast_lead_hours",
            valid_col="forecast_valid_time",
            intersection_id=f"wind_{cname}",
            draws=500,
        )

    # Score purged val cohorts
    eval_df = pd.concat(
        [df_dev[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "split", "obs_wind_ms"]], comp_df],
        axis=1,
    )
    val_cohorts = build_dev_val_cohorts(
        df_dev, time_col="forecast_valid_time", big3_cols=("w_IFS", "w_AIFS", "w_GFS"), ifs_col="w_IFS"
    )
    val_scores: dict[str, Any] = {}
    for cname, mcols in (
        (
            "val_core_27yr",
            ["prior_ifs", "prior_gfs", "fair_lag14_ifs", "fair_lag0_ifs", "fair_lag14_gfs", "fair_lag0_gfs",
             "t4b_ig_lag14", "t4b_ig_lag0", "t4b_avail_lag14", "t4b_avail_lag0",
             "diag_m3_bug_val400_lag14", "diag_gkf_med_lag14", "diag_gkf_med_lag0", "diag_gkf_med_lag0_anchored"],
        ),
        (
            "val_winter_27yr",
            ["prior_ifs", "prior_gfs", "fair_lag14_ifs", "fair_lag0_ifs", "fair_lag14_gfs", "fair_lag0_gfs",
             "t4b_ig_lag14", "t4b_ig_lag0", "t4b_avail_lag14", "t4b_avail_lag0",
             "diag_m3_bug_val400_lag14", "diag_gkf_med_lag14", "diag_gkf_med_lag0", "diag_gkf_med_lag0_anchored"],
        ),
        (
            "val_big3_27yr",
            ["prior_aifs", "prior_ifs", "prior_gfs",
             "fair_lag14_aifs", "fair_lag0_aifs", "fair_lag14_ifs", "fair_lag0_ifs", "fair_lag14_gfs", "fair_lag0_gfs",
             "t4b_big3_lag14", "t4b_big3_lag0",
             "diag_m3_bug_val400_lag14", "diag_gkf_med_lag14", "diag_gkf_med_lag0", "diag_gkf_med_lag0_anchored"],
        ),
    ):
        val_scores[cname] = score_dev_slice(
            eval_df.loc[val_cohorts[cname]],
            method_cols=mcols,
            candidate_col="diag_gkf_med_lag0_anchored",
            obs_col="obs_wind_ms",
            lead_col="forecast_lead_hours",
            valid_col="forecast_valid_time",
            intersection_id=f"wind_{cname}",
            draws=500,
        )

    # Live lag=0 future causality canary on Wind10m dev panel slice
    sub_can = work.iloc[::25].reset_index(drop=True)
    def _wind_lag0_fn(d_in: pd.DataFrame) -> pd.DataFrame:
        ew = compute_ewma_history(
            d_in, ["prior_ifs"], obs_col="obs_wind_ms",
            half_life_days=WIND_EWMA_HALF_LIFE_DAYS, lag_days=0, err_clip=WIND_EWMA_ERR_CLIP,
            alpha_k=WIND_EWMA_ALPHA_K, conf_k=WIND_EWMA_CONF_K, separate_valid_hours=True,
            auto_lock_holdout_and_aws=True,
        )
        return pd.DataFrame({"bias": ew["ewma_bias"][:, 0], "n_eff": ew["n_eff"][:, 0]})

    can_lag0 = run_lag0_future_causality_canary(
        sub_can, _wind_lag0_fn, t_cut="2025-01-15T00:00:00Z",
        target_cols=["bias", "n_eff"], obs_col="obs_wind_ms", avail_col="forecast_valid_time",
        canary_id="TP08-WIND-AL-02-LAG0",
    )
    can_lag0.raise_if_failed()

    del df_dev, comp_df, eval_df
    gc.collect()

    return {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "dropped_utc_lon_proxy_cols": load_meta["dropped_utc_lon_proxy_cols"],
        "bug1_iteration_diagnosis": {
            "oof_5fold_gkf_best_iters": oof_iters,
            "oof_5fold_gkf_median_iter": med_gkf_it,
            "m3_val_core_es_cold_iter": m3_bug_cold_it,
            "m3_bug_hist_val_es_iter": h_val_m3,
            "fixed_gkf_lag14_hist_val_es_iter": h_val_g14,
            "fixed_gkf_lag0_hist_val_es_iter": h_val_g0,
            "fixed_gkf_lag0_anchored_hist_val_es_iter": h_val_anc,
        },
        "oof_cold_start_scores": oof_scores,
        "val_purged_scores": val_scores,
        "canaries": {"lag0_future": can_lag0.to_dict()},
    }


def run_tmax_tmin_phase1_diagnostics(max_threads: int = 2) -> dict[str, Any]:
    """Diagnose Tmax/Tmin Bug 1 (400-tree memorization), Bug 2 (lag=14 -> lag=0), & Bug 3 (GFS->ECMWF shift)."""
    enforce_pure_cpu(max_threads=max_threads)
    t0 = time.perf_counter()
    print("[Phase1-Extrema] Loading clean dev-only Tmax/Tmin panel (ZERO test/holdout/AWS)...", flush=True)
    df_dev, load_meta = load_clean_tmax_tmin_panel(include_extra_aux=False, dev_only=True, allow_val=True)
    assert_no_holdout_aws_or_test_in_dev(df_dev, allow_val=True, context="extrema_phase1_diag")

    out: dict[str, Any] = {
        "dropped_utc_lon_proxy_cols": load_meta["dropped_utc_lon_proxy_cols"],
        "exact_obs_availability": load_meta["exact_obs_availability"],
        "variables": {},
    }

    tr_base = (df_dev["split"] == "train").to_numpy() & (
        to_utc_ns(df_dev["target_date_utc"]) <= DAILY_TRAIN_TARGET_MAX_UTC
    ).to_numpy()
    va_base = (df_dev["split"] == "val").to_numpy() & df_dev["station_id"].isin(CORE_53_IDS).to_numpy()

    # Fit pure-NWP 6h->cont bridges on train (zero obs!)
    d6_priors: dict[str, Seasonal6hToContOffsetPrior] = {}
    for var in ("tmax", "tmin"):
        d6_priors[var] = Seasonal6hToContOffsetPrior(var).fit(
            df_dev.loc[tr_base], native_col=f"fc_{var}_GFS", step4_col=f"fc_{var}4_GFS"
        )

    # Fit official priors for both tmax and tmin first so we have dtr_prior
    priors_off: dict[str, DailyExtremaLapsePrior] = {}
    p_states_off: dict[str, dict[str, np.ndarray]] = {}
    for var in ("tmax", "tmin"):
        obs_c = f"obs_{var}_official"
        anchor_g = TMAX_GAMMA_ANCHOR if var == "tmax" else TMIN_GAMMA_ANCHOR
        pr = DailyExtremaLapsePrior(
            DailyExtremaLapsePriorConfig(
                variable=var, gamma_min=EXTREMA_GAMMA_MIN, gamma_max=EXTREMA_GAMMA_MAX, gamma_anchor=anchor_g
            )
        )
        pr.fit(
            df_dev.loc[tr_base & df_dev[obs_c].notna().to_numpy()],
            obs_col=obs_c,
            model_spec=((f"fc_{var}_GFS", "dz_GFS", 1.0),),
            check_leakage=True,
        )
        priors_off[var] = pr
        p_states_off[var] = compute_extrema_prior_state(
            df_dev, pr, variable=var, rubric="official", anchor_mode="big3_debiased", delta_6h_prior=d6_priors[var]
        )

    dtr_off = p_states_off["tmax"]["y_prior_adapt"] - p_states_off["tmin"]["y_prior_adapt"]

    val_cohorts = build_dev_val_cohorts(
        df_dev,
        time_col="target_date_utc",
        big3_cols=("fc_tmax_IFS", "fc_tmax_AIFS", "fc_tmax_GFS"),
        ifs_col="fc_tmax_IFS",
    )

    for var in ("tmax", "tmin"):
        obs_c = f"obs_{var}_official"
        avail_c = f"obs_{var}_avail_utc"
        pr = priors_off[var]
        ps = p_states_off[var]
        obs_all = pd.to_numeric(df_dev[obs_c], errors="coerce").to_numpy(dtype=np.float64)
        y_prior_all = ps["y_prior_adapt"]
        ok_all = np.isfinite(obs_all) & np.isfinite(y_prior_all)
        tr_m = tr_base & ok_all
        va_m = va_base & ok_all

        df_tr = df_dev.loc[tr_m].copy()
        df_va = df_dev.loc[va_m].copy()
        w_tr = compute_cell_weights(df_tr, lead_col="lead_h_end")
        w_va = compute_cell_weights(df_va, lead_col="lead_h_end")

        # 1. Per-model prior + fair_cal lag14 vs lag0 (with exact avail_c!)
        work = pd.DataFrame(
            {
                "station_id": df_dev["station_id"].astype(str).to_numpy(),
                avail_c: to_utc_ns(df_dev[avail_c]),
                "forecast_init_time": to_utc_ns(df_dev["forecast_init_time"]),
                "lead_h_end": df_dev["lead_h_end"].to_numpy(dtype=np.float64),
                obs_c: obs_all,
                "p_ifs": ps["adj_ifs"],
                "p_gfs": ps["adj_gfs"],
                "p_aifs": ps["adj_aifs_raw"],
                "p_aifs_d6": ps["adj_aifs_use"],
            },
            index=df_dev.index,
        )
        ew14 = compute_ewma_history(
            work, ["p_ifs", "p_gfs", "p_aifs", "p_aifs_d6"],
            valid_col=avail_c, init_col="forecast_init_time", lead_col="lead_h_end", obs_col=obs_c,
            half_life_days=DAILY_EWMA_HALF_LIFE_DAYS, lag_days=14, err_clip=DAILY_EWMA_ERR_CLIP,
            alpha_k=DAILY_EWMA_ALPHA_K, conf_k=DAILY_EWMA_CONF_K, separate_valid_hours=False,
            auto_lock_holdout_and_aws=True,
        )
        ew0 = compute_ewma_history(
            work, ["p_ifs", "p_gfs", "p_aifs", "p_aifs_d6"],
            valid_col=avail_c, init_col="forecast_init_time", lead_col="lead_h_end", obs_col=obs_c,
            half_life_days=DAILY_EWMA_HALF_LIFE_DAYS, lag_days=0, err_clip=DAILY_EWMA_ERR_CLIP,
            alpha_k=DAILY_EWMA_ALPHA_K, conf_k=DAILY_EWMA_CONF_K, separate_valid_hours=False,
            auto_lock_holdout_and_aws=True,
        )
        comp = pd.DataFrame(index=df_dev.index)
        comp["t2_prior_ifs"] = ps["adj_ifs"]
        comp["t2_prior_gfs"] = ps["adj_gfs"]
        comp["t2_prior_aifs"] = ps["adj_aifs_raw"]
        comp["t2_prior_aifs_d6"] = ps["adj_aifs_use"]
        for j, nm in enumerate(("ifs", "gfs", "aifs", "aifs_d6")):
            pa = work[f"p_{nm}"].to_numpy(dtype=np.float64)
            for tag, ew in (("lag14", ew14), ("lag0", ew0)):
                b = ew["ewma_bias"][:, j]
                a = ew["alpha"][:, j]
                ne = ew["n_eff"][:, j]
                ok = np.isfinite(ne) & (ne > 0.0) & np.isfinite(b)
                comp[f"fair_{tag}_{nm}"] = np.where(np.isfinite(pa), np.where(ok, pa - a * b, pa), np.nan)

        w_i, w_a, w_g = float(TP06_PRIOR_WEIGHTS["IFS"]), float(TP06_PRIOR_WEIGHTS["AIFS"]), float(TP06_PRIOR_WEIGHTS["GFS"])
        for tag in ("lag14", "lag0"):
            comp[f"t4_native_ig_{tag}"] = (w_i * comp[f"fair_{tag}_ifs"] + w_g * comp[f"fair_{tag}_gfs"]) / (w_i + w_g)
            comp[f"t4b_d6_{tag}"] = (
                w_i * comp[f"fair_{tag}_ifs"] + w_a * comp[f"fair_{tag}_aifs_d6"] + w_g * comp[f"fair_{tag}_gfs"]
            ) / (w_i + w_a + w_g)

        # 2. ColdHead OOF Station-GroupKFold vs val_core 400-tree bug (1 seed)
        X_cold_all = build_clean_extrema_cold_features(df_dev, ps, dtr_prior=dtr_off)
        X_cold_tr = X_cold_all.loc[tr_m]
        X_cold_va = X_cold_all.loc[va_m]
        y_res_tr = obs_all[tr_m] - y_prior_all[tr_m]
        y_res_va = obs_all[va_m] - y_prior_all[va_m]

        folds = make_dev_station_group_folds(df_tr, n_folds=5)
        oof_res = np.zeros(len(df_tr), dtype=np.float64)
        oof_iters: list[int] = []
        for f_idx in range(5):
            va_f = folds == f_idx
            tr_f = ~va_f
            p = dict(DEFAULT_COLD_LGB_PARAMS)
            p["objective"] = "huber"
            p["learning_rate"] = 0.06
            p["max_bin"] = 63
            p["seed"] = 7200 + f_idx
            p["num_threads"] = max_threads
            assert_lgb_cpu_params(p)
            dtr = lgb.Dataset(X_cold_tr.iloc[tr_f], label=y_res_tr[tr_f], weight=w_tr[tr_f], free_raw_data=True)
            dva = lgb.Dataset(X_cold_tr.iloc[va_f], label=y_res_tr[va_f], reference=dtr, free_raw_data=True)
            bst = lgb.train(
                p, dtr, num_boost_round=400, valid_sets=[dva],
                feval=make_cell_mae_feval(w_tr[va_f]),
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            bit = int(bst.best_iteration or 400)
            oof_iters.append(bit)
            oof_res[va_f] = bst.predict(X_cold_tr.iloc[va_f], num_iteration=bit)
            del bst, dtr, dva
            gc.collect()
        med_gkf_it = int(np.median(oof_iters))

        p_full = dict(DEFAULT_COLD_LGB_PARAMS)
        p_full["objective"] = "huber"
        p_full["learning_rate"] = 0.06
        p_full["max_bin"] = 63
        p_full["seed"] = 7001
        p_full["num_threads"] = max_threads
        assert_lgb_cpu_params(p_full)
        dtr_f = lgb.Dataset(X_cold_tr, label=y_res_tr, weight=w_tr, free_raw_data=True)
        dva_f = lgb.Dataset(X_cold_va, label=y_res_va, reference=dtr_f, free_raw_data=True)
        bst_400 = lgb.train(
            p_full, dtr_f, num_boost_round=400, valid_sets=[dva_f],
            feval=make_cell_mae_feval(w_va),
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        m3_cold_it = int(bst_400.best_iteration or 400)
        cold_m3 = bst_400.predict(X_cold_all, num_iteration=m3_cold_it)
        cold_gkf = bst_400.predict(X_cold_all, num_iteration=med_gkf_it)
        del bst_400, dtr_f, dva_f
        gc.collect()

        comp["y_cold_m3_vales"] = y_prior_all + cold_m3
        comp["y_cold_gkf_med"] = y_prior_all + cold_gkf

        # Compare M3 HistHead (on cold_m3, lag=14) vs Fixed GKF HistHead (on cold_gkf, lag=0)
        def _fit_hist(
            c_res: np.ndarray,
            *,
            lag_days: int,
            tag: str,
            anchor_blend: np.ndarray | None = None,
        ) -> tuple[np.ndarray, int]:
            c_h = c_res.copy()
            c_h[tr_m] = oof_res
            yc_h = y_prior_all + c_h
            # Compute EWMA using exact avail_c!
            df_tmp = df_dev.copy()
            df_tmp["obs_valid_end_utc"] = to_utc_ns(df_dev[avail_c])
            X_ho, neff_all = compute_extrema_ewma_features(
                df_tmp, ps, yc_h, obs_col=obs_c, lag_days=lag_days, auto_lock_holdout_and_aws=True
            )
            X_h_tr = pd.concat([X_cold_tr, X_ho.loc[tr_m]], axis=1)
            X_h_va = pd.concat([X_cold_va, X_ho.loc[va_m]], axis=1)
            del X_ho, df_tmp
            gc.collect()

            g_all = compute_history_gate(neff_all, gate_k=DAILY_GATE_K)
            yc_pred = y_prior_all + c_res
            if anchor_blend is not None:
                has_ab = np.isfinite(anchor_blend) & np.isfinite(neff_all) & (neff_all > 0.0)
                y_base_h = np.where(has_ab, (1.0 - g_all) * yc_h + g_all * anchor_blend, yc_h)
                y_base_pred = np.where(has_ab, (1.0 - g_all) * yc_pred + g_all * anchor_blend, yc_pred)
            else:
                y_base_h = yc_h
                y_base_pred = yc_pred

            y_h_tr = obs_all[tr_m] - y_base_h[tr_m]
            y_h_va = obs_all[va_m] - y_base_h[va_m]
            ne_tr = neff_all[tr_m]
            ne_va = neff_all[va_m]
            g_va = compute_history_gate(ne_va, gate_k=DAILY_GATE_K)

            rng_h = np.random.default_rng(9001)
            X_hd, y_hd, g_hd, w_hd = _apply_daily_history_dropout(
                df_tr, X_h_tr, y_h_tr, ne_tr, w_tr, dropout_rate=0.40, gate_k=DAILY_GATE_K, rng=rng_h
            )
            del X_h_tr
            gc.collect()
            ph = dict(DEFAULT_HIST_LGB_PARAMS)
            ph["learning_rate"] = 0.06
            ph["max_bin"] = 63
            ph["seed"] = 7001
            ph["num_threads"] = max_threads
            ph["objective"] = _make_gated_huber_objective(g_hd, w_hd, delta=1.5)
            dtr = lgb.Dataset(X_hd, label=y_hd, free_raw_data=True)
            dva = lgb.Dataset(X_h_va, label=y_h_va, reference=dtr, free_raw_data=True)
            bst = lgb.train(
                ph, dtr, num_boost_round=250, valid_sets=[dva],
                feval=_make_gated_cell_mae_feval(g_va, w_va),
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            bit = int(bst.best_iteration or 250)
            yh = np.full(len(df_dev), np.nan, dtype=np.float64)
            dh_va = bst.predict(X_h_va, num_iteration=bit)
            has_va = np.isfinite(ne_va) & (ne_va > 0.0)
            yh[va_m] = np.where(has_va, y_base_pred[va_m] + g_va * dh_va, yc_pred[va_m])
            del bst, dtr, dva, X_hd, X_h_va
            gc.collect()
            print(f"  [Phase1-Extrema/{var}] {tag}: hist_val_es_it={bit} ({time.perf_counter()-t0:.1f}s)", flush=True)
            return yh, bit

        # Adaptive available-model lag=0 blend for gated-anchor test
        m_mat_l0 = np.column_stack([comp["fair_lag0_ifs"], comp["fair_lag0_aifs_d6"], comp["fair_lag0_gfs"]])
        comp["t4b_avail_lag0"] = _weighted_row_mean(m_mat_l0, np.array([w_i, w_a, w_g]))

        y_m3_bug, h_it_m3 = _fit_hist(cold_m3, lag_days=14, tag="m3_bug")
        y_gkf_l0, h_it_gkf_l0 = _fit_hist(cold_gkf, lag_days=0, tag="gkf_lag0")
        y_gkf_l0_anc, h_it_anc = _fit_hist(
            cold_gkf, lag_days=0, tag="gkf_lag0_anchored",
            anchor_blend=comp["t4b_avail_lag0"].to_numpy(dtype=np.float64),
        )
        comp["diag_m3_bug_vales_lag14"] = y_m3_bug
        comp["diag_gkf_med_lag0"] = y_gkf_l0
        comp["diag_gkf_med_lag0_anchored"] = y_gkf_l0_anc

        eval_df = pd.concat(
            [df_dev[["station_id", "forecast_init_time", "obs_valid_end_utc", "lead_h_end", "split", obs_c]], comp],
            axis=1,
        )
        v_scores: dict[str, Any] = {}
        for cname, mcols in (
            (
                "val_ifs_27yr",
                ["t2_prior_gfs", "t2_prior_ifs", "fair_lag14_gfs", "fair_lag0_gfs",
                 "fair_lag14_ifs", "fair_lag0_ifs", "t4_native_ig_lag14", "t4_native_ig_lag0",
                 "y_cold_m3_vales", "y_cold_gkf_med", "diag_m3_bug_vales_lag14", "diag_gkf_med_lag0", "diag_gkf_med_lag0_anchored"],
            ),
            (
                "val_ifs_winter_27yr",
                ["t2_prior_gfs", "t2_prior_ifs", "fair_lag14_gfs", "fair_lag0_gfs",
                 "fair_lag14_ifs", "fair_lag0_ifs", "t4_native_ig_lag14", "t4_native_ig_lag0",
                 "y_cold_m3_vales", "y_cold_gkf_med", "diag_m3_bug_vales_lag14", "diag_gkf_med_lag0", "diag_gkf_med_lag0_anchored"],
            ),
            (
                "val_big3_27yr",
                ["t2_prior_gfs", "t2_prior_ifs", "t2_prior_aifs", "t2_prior_aifs_d6",
                 "fair_lag14_aifs", "fair_lag0_aifs", "fair_lag14_ifs", "fair_lag0_ifs",
                 "t4b_d6_lag14", "t4b_d6_lag0",
                 "y_cold_m3_vales", "y_cold_gkf_med", "diag_m3_bug_vales_lag14", "diag_gkf_med_lag0", "diag_gkf_med_lag0_anchored"],
            ),
        ):
            v_scores[cname] = score_dev_slice(
                eval_df.loc[val_cohorts[cname]],
                method_cols=mcols,
                candidate_col="diag_gkf_med_lag0_anchored",
                obs_col=obs_c,
                lead_col="lead_h_end",
                valid_col="obs_valid_end_utc",
                intersection_id=f"extrema_{var}_{cname}",
                draws=500,
            )

        out["variables"][var] = {
            "bug1_iteration_diagnosis": {
                "oof_5fold_gkf_best_iters": oof_iters,
                "oof_5fold_gkf_median_iter": med_gkf_it,
                "m3_val_core_es_cold_iter": m3_cold_it,
                "m3_bug_hist_val_es_iter": h_it_m3,
                "fixed_gkf_lag0_hist_val_es_iter": h_it_gkf_l0,
                "fixed_gkf_lag0_anchored_hist_val_es_iter": h_it_anc,
            },
            "val_purged_scores": v_scores,
        }
        del X_cold_all, comp, eval_df
        gc.collect()

    # Live AL-02 lag=0 causality canary on real dev panel (Tmin with exact obs_tmin_avail_utc!)
    can_slice = df_dev.iloc[::15].reset_index(drop=True)
    def _tmin_lag0_fn(d_in: pd.DataFrame) -> pd.DataFrame:
        ew = compute_ewma_history(
            d_in, ["fc_tmin_GFS"],
            valid_col="obs_tmin_avail_utc", init_col="forecast_init_time", lead_col="lead_h_end",
            obs_col="obs_tmin_official", half_life_days=21.0, lag_days=0,
            separate_valid_hours=False, auto_lock_holdout_and_aws=True,
        )
        return pd.DataFrame({"bias": ew["ewma_bias"][:, 0], "n_eff": ew["n_eff"][:, 0]})

    can_tmin = run_lag0_future_causality_canary(
        can_slice, _tmin_lag0_fn, t_cut="2025-06-15T00:00:00Z",
        target_cols=["bias", "n_eff"], obs_col="obs_tmin_official", avail_col="obs_tmin_avail_utc",
        canary_id="TP08-TMIN-AL-02-LAG0",
    )
    can_tmin.raise_if_failed()
    out["canaries"] = {"tmin_lag0_future": can_tmin.to_dict()}
    out["wall_sec"] = round(time.perf_counter() - t0, 2)
    return out


def _print_wind_summary(wind_res: dict[str, Any]) -> None:
    print("\n=== WIND10M PHASE 1 DIAGNOSTICS ===")
    print("Bug1 iterations:", wind_res["bug1_iteration_diagnosis"])
    for c, v in wind_res["oof_cold_start_scores"].items():
        print(f"\n[Wind10m OOF {c}] n={v['intersection']['n_rows']}")
        for m, mm in v["methods"].items():
            print(f"  {m:28s}: MAE={mm['mae_cell']:.4f}  bias={mm['bias_cell']:+.4f}")
    for c, v in wind_res["val_purged_scores"].items():
        print(f"\n[Wind10m {c}] n={v['intersection']['n_rows']}")
        for m, mm in v["methods"].items():
            print(f"  {m:28s}: MAE={mm['mae_cell']:.4f}  bias={mm['bias_cell']:+.4f}")


def _print_extrema_summary(ext_res: dict[str, Any]) -> None:
    print("\n=== TMAX/TMIN PHASE 1 DIAGNOSTICS ===")
    for var in ("tmax", "tmin"):
        print(f"\nExtrema/{var} bug1:", ext_res["variables"][var]["bug1_iteration_diagnosis"])
        for c, v in ext_res["variables"][var]["val_purged_scores"].items():
            print(f"\n[Extrema/{var} {c}] n={v['intersection']['n_rows']}")
            for m, mm in v["methods"].items():
                print(f"  {m:28s}: MAE={mm['mae_cell']:.4f}  bias={mm['bias_cell']:+.4f}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="TP-0.8 ExtVars Phase 1 Baseline Diagnostics (dev-only)")
    parser.add_argument("--mode", choices=("extrema", "wind", "all"), default="all")
    parser.add_argument("--out-dir", type=Path, default=TP08_DIAGNOSTICS_DIR)
    args = parser.parse_args()
    enforce_pure_cpu(max_threads=2)

    if args.mode in ("extrema", "all"):
        ext_res = run_tmax_tmin_phase1_diagnostics(max_threads=2)
        atomic_write_json(ext_res, args.out_dir / "phase1_extrema_diagnostics.json")
        _print_extrema_summary(ext_res)
    if args.mode in ("wind", "all"):
        wind_res = run_wind10m_phase1_diagnostics(max_threads=2)
        atomic_write_json(wind_res, args.out_dir / "phase1_wind10m_diagnostics.json")
        _print_wind_summary(wind_res)


if __name__ == "__main__":
    main()
