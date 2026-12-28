"""Staged 5-seed frozen training & ONE-SHOT blind final evaluation for TP-0.8 Daily Tmax & Tmin.

Frozen Winning Architecture (selected strictly on dev train/val CV `E09_flagship`, ZERO test/holdout/AWS peeking):
- Official & Synoptic4 Tmax: `G2_direct_anchor`, `lambda_w_dyn=0.8`, `fast_bias_weight=0.30`,
  `lambda_h_grid=(0.0, 0.25, 0.5, 0.75, 1.0)` (OOF 1-SE freeze-fallback), `hist_feature_mode="compact_model_agnostic"`,
  `hist_bound_m=0.75`, `allow_dtr_prior=False`, `use_trajectories=True`, `use_extra_aux=True`,
  `enable_cold_pool_prior=True`, `cold_bound_m=1.0`, `max_rounds=120`, 5 seeds `(7001..7005)`.
- Official & Synoptic4 Tmin: `G1_protected`, `lambda_w_dyn=0.7`, `fast_bias_weight=0.25`,
  `lambda_h_grid=(1.0,)`, `hist_feature_mode="full"`, `hist_bound_m=2.5`, `allow_dtr_prior=True`,
  `use_trajectories=True`, `use_extra_aux=True`, `enable_cold_pool_prior=True` (independent `A_pool <= 0`),
  `cold_bound_m=2.0`, `max_rounds=120`, 5 seeds `(7001..7005)`.
- Joint physical hard constraint: `enforce_tmax_ge_tmin` guaranteeing 0.0% `Tmax < Tmin` on BOTH `y_hat` and `y_cold`.
- Trains BOTH `causal_lag0` (primary) and `causal_lag14` (control) bundles with fail-closed `SHA256SUMS` & reload `0.0`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from tp07.data.history import compute_ewma_history
from tp07_eval.common.readonly_guard import assert_readonly_intact, snapshot_readonly_hashes
from tp07_eval.common.scoring_utils import (
    cell_weighted_metrics,
    extract_common_intersection,
    paired_bootstrap_ci,
)
from tp07_eval.ext_vars.run_tmax_tmin import _daily_cohort_masks
from tp07_eval.ext_vars.tmax_tmin_model import load_variable_dual_rubric_bundle as load_m3_extrema_bundle
from tp07_eval.ext_vars.tmax_tmin_model import compute_extrema_prior_state as compute_m3_prior_state
from tp08_extvars.anti_leakage import (
    assert_cold_start_identity,
    perturb_holdout_and_aws,
    run_lag0_future_causality_canary,
)
from tp08_extvars.config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    HOLDOUT_9_IDS,
    M3_EXT_VARS_DIR,
    TP06_PRIOR_WEIGHTS,
    TP08_FROZEN_DIR,
    WIN_RATE_TOL,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    current_peak_rss_mib,
    enforce_pure_cpu,
    to_utc_ns,
    utc_now_ns,
    write_dir_sha256sums,
)
from tp08_extvars.cv_eval import paired_joint_station_week_bootstrap_ci
from tp08_extvars.data_loaders import load_clean_tmax_tmin_panel
from tp08_extvars.pk_contract import (
    build_pk_contract_frame,
    interval_coverage_and_width,
    pinball_loss,
    verify_bundle_sha256sums,
)
from tp08_extvars.tmax_tmin_model import (
    TP08ExtremaConfig,
    TP08ExtremaDualHeadModel,
    joint_components,
)
from tp08_extvars.tmax_tmin_prior import (
    Seasonal6hToContOffsetPrior,
    TP08ExtremaLapsePrior,
    TP08ExtremaLapsePriorConfig,
    train_fit_mask,
)

SEEDS_5: tuple[int, ...] = (7001, 7002, 7003, 7004, 7005)


def make_frozen_extrema_config(
    variable: Literal["tmax", "tmin"],
    rubric: Literal["official", "synoptic4"],
    history_policy: Literal["causal_lag0", "causal_lag14"],
) -> TP08ExtremaConfig:
    if variable == "tmax":
        return TP08ExtremaConfig(
            variable="tmax",
            rubric=rubric,
            history_policy=history_policy,
            gate_mode="G2_direct_anchor",
            lambda_w_dyn=0.8,
            fast_bias_weight=0.30,
            lambda_h_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
            hist_feature_mode="compact_model_agnostic",
            hist_bound_m=0.75,
            cold_bound_m=1.0,
            allow_dtr_prior=False,
            use_trajectories=True,
            use_extra_aux=True,
            enable_cold_pool_prior=True,
            lambda_gfs_align=0.0,
            seeds=SEEDS_5,
            max_rounds=120,
            stopping_rounds=20,
        )
    return TP08ExtremaConfig(
        variable="tmin",
        rubric=rubric,
        history_policy=history_policy,
        gate_mode="G1_protected",
        lambda_w_dyn=0.7,
        fast_bias_weight=0.25,
        lambda_h_grid=(1.0,),
        hist_feature_mode="full",
        hist_bound_m=2.5,
        cold_bound_m=2.0,
        allow_dtr_prior=True,
        use_trajectories=True,
        use_extra_aux=True,
        enable_cold_pool_prior=True,
        lambda_gfs_align=0.0,
        seeds=SEEDS_5,
        max_rounds=120,
        stopping_rounds=20,
    )


def bundle_dir_for(out_dir: Path, variable: str, rubric: str, history_policy: str) -> Path:
    sub = rubric if history_policy == "causal_lag0" else f"{rubric}_lag14"
    return out_dir / f"tp08_ext_{variable}" / sub


def _fit_and_verify_single(
    df_panel: pd.DataFrame,
    *,
    variable: Literal["tmax", "tmin"],
    rubric: Literal["official", "synoptic4"],
    history_policy: Literal["causal_lag0", "causal_lag14"],
    out_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = make_frozen_extrema_config(variable, rubric, history_policy)
    print(f"[Final-Extrema] Fitting 5-seed {variable}/{rubric}/{history_policy}...", flush=True)
    mdl = TP08ExtremaDualHeadModel(cfg).fit(df_panel)
    bdir = bundle_dir_for(out_dir, variable, rubric, history_policy)
    mdl.save(bdir)

    # Fail-closed reload & bit-for-bit determinism check on train slice (ZERO test/holdout!)
    reloaded = TP08ExtremaDualHeadModel.load(bdir, verify_sha256=True)
    verify_bundle_sha256sums(bdir, require_complete_dir=True)
    chk_df = df_panel.loc[train_fit_mask(df_panel)].iloc[:2000].reset_index(drop=True)
    p1 = mdl.predict_components(chk_df, force_cold_start=True)["y_hat"]
    p2 = reloaded.predict_components(chk_df, force_cold_start=True)["y_hat"]
    assert np.array_equal(np.isnan(p1), np.isnan(p2))
    fin = np.isfinite(p1) & np.isfinite(p2)
    assert fin.any(), f"Vacuous all-NaN reload check for {variable}/{rubric}/{history_policy}"
    diff = float(np.max(np.abs(p1[fin] - p2[fin])))
    assert diff == 0.0, f"Reload determinism failed: {diff}"
    print(
        f"  Saved & verified {bdir} in {time.perf_counter()-t0:.1f}s "
        f"(cold_it={mdl.cold_median_iter_}, hist_it={mdl.hist_median_iter_}, "
        f"lam_c={mdl.lambda_c_}, lam_h={mdl.lambda_h_}, reload_diff={diff})",
        flush=True,
    )
    return {
        "bundle_dir": str(bdir),
        "fit_summary": mdl.fit_summary_,
        "reload_max_abs_diff": diff,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def _compute_full_extrema_baselines(
    df_panel: pd.DataFrame,
    *,
    variable: str,
    rubric: str,
) -> pd.DataFrame:
    cfg = TP08ExtremaConfig(variable=variable, rubric=rubric)
    tr_df = df_panel.loc[train_fit_mask(df_panel)].reset_index(drop=True)
    prior = TP08ExtremaLapsePrior(
        TP08ExtremaLapsePriorConfig(variable=variable, enable_cold_pool_term=(variable == "tmin"))
    )
    spec = [(f"fc_{variable}{cfg.suffix}_{m}", f"dz_{m}", float(TP06_PRIOR_WEIGHTS[m])) for m in ("IFS", "AIFS", "GFS")]
    prior.fit(tr_df, obs_col=cfg.obs_col, model_spec=spec)
    d6 = Seasonal6hToContOffsetPrior(variable).fit(tr_df) if rubric == "official" else None

    out = pd.DataFrame(index=df_panel.index)
    for m_low, m_code in (("ifs", "IFS"), ("gfs", "GFS"), ("aifs", "AIFS")):
        fc_col = f"fc_{variable}{cfg.suffix}_{m_code}"
        out[f"raw_{m_low}"] = pd.to_numeric(df_panel[fc_col], errors="coerce").to_numpy(dtype=np.float64)
        adj, _ = prior.apply_prior(df_panel, fc_col, f"dz_{m_code}")
        out[f"t2_{m_low}"] = adj
    if rubric == "official" and d6 is not None:
        out["t2_aifs_d6"] = out["t2_aifs"] + d6.predict(df_panel)

    pcols = ["t2_ifs", "t2_gfs", "t2_aifs"] + (["t2_aifs_d6"] if rubric == "official" else [])
    end_ts = to_utc_ns(df_panel["obs_valid_end_utc"])
    avail_ts = to_utc_ns(df_panel[cfg.avail_col])
    ready = np.maximum(end_ts, avail_ts)
    work = pd.DataFrame(
        {
            "station_id": df_panel["station_id"].astype(str).to_numpy(),
            "ready": ready.array,
            "forecast_init_time": to_utc_ns(df_panel["forecast_init_time"]).array,
            "lead_h_end": pd.to_numeric(df_panel["lead_h_end"], errors="coerce").to_numpy(dtype=np.float64),
            "obs": pd.to_numeric(df_panel[cfg.obs_col], errors="coerce").to_numpy(dtype=np.float64),
            **{c: out[c].to_numpy(dtype=np.float64) for c in pcols},
        },
        index=df_panel.index,
    )
    work["ready"] = work["ready"].groupby([work["station_id"], end_ts.array], sort=False).transform("max")

    wi, wa, wg = float(TP06_PRIOR_WEIGHTS["IFS"]), float(TP06_PRIOR_WEIGHTS["AIFS"]), float(TP06_PRIOR_WEIGHTS["GFS"])
    for tag, lag in (("lag14", 14), ("lag0", 0)):
        ew = compute_ewma_history(
            work, pcols, valid_col="ready", init_col="forecast_init_time", lead_col="lead_h_end",
            obs_col="obs", half_life_days=21.0, lag_days=lag, max_window_days=56,
            err_clip=17.0, alpha_k=3.0, conf_k=8.0, dedup_policy="mean",
            separate_valid_hours=False, auto_lock_holdout_and_aws=True,
        )
        for j, c in enumerate(pcols):
            nm = c.removeprefix("t2_")
            pa = out[c].to_numpy(dtype=np.float64)
            b, a, ne = ew["ewma_bias"][:, j], ew["alpha"][:, j], ew["n_eff"][:, j]
            ok = np.isfinite(ne) & (ne > 0.0) & np.isfinite(b)
            out[f"fair_{tag}_{nm}"] = np.where(np.isfinite(pa), np.where(ok, pa - a * b, pa), np.nan)
        out[f"t4a_eqw_{tag}"] = (out[f"fair_{tag}_ifs"] + out[f"fair_{tag}_aifs"] + out[f"fair_{tag}_gfs"]) / 3.0
        out[f"t4b_{tag}"] = (wi * out[f"fair_{tag}_ifs"] + wa * out[f"fair_{tag}_aifs"] + wg * out[f"fair_{tag}_gfs"]) / (wi + wa + wg)
        if rubric == "official":
            out[f"t4b_debias6h_{tag}"] = (
                wi * out[f"fair_{tag}_ifs"] + wa * out[f"fair_{tag}_aifs_d6"] + wg * out[f"fair_{tag}_gfs"]
            ) / (wi + wa + wg)
            out[f"t4_ig_{tag}"] = (wi * out[f"fair_{tag}_ifs"] + wg * out[f"fair_{tag}_gfs"]) / (wi + wg)
    return out


def _predict_m3_tp07_readonly(df_panel_raw: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Load frozen read-only M3 TP07-Ext bundles purely for apples-to-apples `pred_tp07` PK comparison."""
    preds: dict[tuple[str, str], np.ndarray] = {}
    m3_models_root = M3_EXT_VARS_DIR / "models"
    if not m3_models_root.is_dir():
        return preds

    loaded: dict[tuple[str, str], Any] = {}
    for var in ("tmax", "tmin"):
        mdir = m3_models_root / f"tp07_ext_{var}"
        if not mdir.is_dir():
            continue
        for rub in ("official", "synoptic4"):
            loaded[(var, rub)] = load_m3_extrema_bundle(mdir, rubric=rub, verify_sha256=False, max_threads=2)

    for rub, obs_map in (
        ("official", {"tmax": "obs_tmax_official", "tmin": "obs_tmin_official"}),
        ("synoptic4", {"tmax": "obs_tmax4", "tmin": "obs_tmin4"}),
    ):
        if ("tmax", rub) not in loaded or ("tmin", rub) not in loaded:
            continue
        m_tx, m_tn = loaded[("tmax", rub)], loaded[("tmin", rub)]
        st_tx = compute_m3_prior_state(
            df_panel_raw, m_tx.prior, variable="tmax", rubric=rub, anchor_mode=m_tx.anchor_mode,
            delta_6h_prior=m_tx.delta_6h_prior if rub == "official" else None,
        )
        st_tn = compute_m3_prior_state(
            df_panel_raw, m_tn.prior, variable="tmin", rubric=rub, anchor_mode=m_tn.anchor_mode,
            delta_6h_prior=m_tn.delta_6h_prior if rub == "official" else None,
        )
        dtr = st_tx["y_prior_adapt"] - st_tn["y_prior_adapt"]
        for var in ("tmax", "tmin"):
            preds[(var, rub)] = loaded[(var, rub)].predict_components(
                df_panel_raw, obs_col=obs_map[var], dtr_prior_all=dtr
            )["y_hat"]
    del loaded
    gc.collect()
    return preds


def _score_final_slice(
    df_sub: pd.DataFrame,
    *,
    variable: str,
    rubric: str,
    cohort: str,
    cycle_slice: str,
    day_slice: str,
    method_cols: list[str],
    candidate_col: str,
    obs_col: str,
) -> list[dict[str, Any]]:
    sub, info = extract_common_intersection(
        df_sub, method_cols, intersection_id=f"{rubric}__{variable}__{cohort}__{cycle_slice}__{day_slice}",
        obs_col=obs_col, lead_col="lead_h_end", valid_col="obs_valid_end_utc", allow_empty=True,
    )
    if info.n_rows == 0:
        return []
    pm = cell_weighted_metrics(sub, method_cols, obs_col=obs_col, lead_col="lead_h_end", valid_col="obs_valid_end_utc", verify_unique_slots=False)
    others = [m for m in method_cols if m != candidate_col]
    boot = paired_bootstrap_ci(
        sub, candidate_col, others, obs_col=obs_col, lead_col="lead_h_end",
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, weighting="cell",
    )
    joint_boot = paired_joint_station_week_bootstrap_ci(
        sub, candidate_col, others, obs_col=obs_col, lead_col="lead_h_end",
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
    )
    obs_v = pd.to_numeric(sub[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    cand_v = pd.to_numeric(sub[candidate_col], errors="coerce").to_numpy(dtype=np.float64)
    cand_mae = float(pm["models"][candidate_col]["mae"])
    cand_err = np.abs(cand_v - obs_v)
    stns = sub["station_id"].astype(str).to_numpy()

    rows: list[dict[str, Any]] = []
    for m in method_cols:
        mm = pm["models"][m]
        mae_m = float(mm["mae"])
        if m == candidate_col:
            gain, lo, hi, ci_def = 0.0, (0.0 if info.n_weeks >= 2 else float("nan")), (0.0 if info.n_weeks >= 2 else float("nan")), bool(info.n_weeks >= 2)
            jlo, jhi, jdef = (0.0 if info.n_weeks >= 2 and info.n_stations >= 2 else float("nan")), (0.0 if info.n_weeks >= 2 and info.n_stations >= 2 else float("nan")), bool(info.n_weeks >= 2 and info.n_stations >= 2)
            imp, wor, tie = 0, 0, int(info.n_stations)
        else:
            gain = mae_m - cand_mae
            be = boot[m]
            ci_def = bool(be["ci_defined"])
            lo = -float(be["ci_hi"]) if ci_def else float("nan")
            hi = -float(be["ci_lo"]) if ci_def else float("nan")
            je = joint_boot[m]
            jdef = bool(je["ci_joint_defined"])
            jlo = float(je["ci_joint_lo"]) if jdef else float("nan")
            jhi = float(je["ci_joint_hi"]) if jdef else float("nan")
            o_err = np.abs(pd.to_numeric(sub[m], errors="coerce").to_numpy(dtype=np.float64) - obs_v)
            grp = pd.DataFrame({"s": stns, "c": cand_err, "o": o_err}).groupby("s", sort=True)[["c", "o"]].mean()
            diff = grp["o"] - grp["c"]
            imp = int((diff > WIN_RATE_TOL).sum())
            wor = int((diff < -WIN_RATE_TOL).sum())
            tie = int(len(diff) - imp - wor)
        rows.append(
            {
                "rubric": rubric,
                "variable": variable,
                "cohort": cohort,
                "cycle_slice": cycle_slice,
                "forecast_day_slice": day_slice,
                "method_id": m,
                "n_rows": int(info.n_rows),
                "n_stations": int(info.n_stations),
                "n_weeks": int(info.n_weeks),
                "slot_set_sha256": info.slot_set_sha256,
                "mae_cell": mae_m,
                "rmse_cell": float(mm["rmse"]),
                "bias_cell": float(mm["bias"]),
                "mae_row": float(mm["mae_row"]),
                "mae_station_equal": float(mm["mae_station_equal"]),
                "gain_tp08_vs_method": gain,
                "ci_lo_tp08_vs_method": lo,
                "ci_hi_tp08_vs_method": hi,
                "ci_defined": ci_def,
                "ci_joint_lo_tp08_vs_method": jlo,
                "ci_joint_hi_tp08_vs_method": jhi,
                "ci_joint_defined": jdef,
                "stns_improved": imp,
                "stns_worse": wor,
                "stns_tied": tie,
            }
        )
    return rows


def run_eval_stage(out_dir: Path) -> dict[str, Any]:
    enforce_pure_cpu(max_threads=2)
    t0 = time.perf_counter()
    ro_before = snapshot_readonly_hashes(include_v10_full_hash=False)

    print("[Final-Extrema/Eval] Loading full clean Tmax/Tmin panel for ONE-SHOT blind evaluation...", flush=True)
    df_panel, panel_meta = load_clean_tmax_tmin_panel(include_extra_aux=True, include_trajectories=True, dev_only=False)

    # Also load raw M3 panel strictly read-only to extract exact pred_tp07 (only needs M3 columns)
    from tp07_eval.ext_vars.tmax_tmin_data import load_tmax_tmin_daily_panel
    df_raw_m3, _ = load_tmax_tmin_daily_panel()
    m3_preds = _predict_m3_tp07_readonly(df_raw_m3)
    # Align m3_preds onto df_panel index cleanly via exact slot key
    m3_aligned: dict[tuple[str, str], np.ndarray] = {}
    if m3_preds:
        key_cols = ["station_id", "forecast_init_time", "forecast_day"]
        m3_k = df_raw_m3[key_cols].copy()
        for k_pair, arr in m3_preds.items():
            m3_k[f"m3_{k_pair[0]}_{k_pair[1]}"] = arr
        m3_k = m3_k.drop_duplicates(subset=key_cols, keep="last")
        merged = df_panel[key_cols].merge(m3_k, on=key_cols, how="left")
        for k_pair in m3_preds:
            m3_aligned[k_pair] = merged[f"m3_{k_pair[0]}_{k_pair[1]}"].to_numpy(dtype=np.float64)
    del df_raw_m3, m3_preds
    gc.collect()

    # Load all 8 SHA-256-verified frozen bundles & check bit-for-bit reload determinism (strictly non-vacuous!)
    models: dict[tuple[str, str, str], TP08ExtremaDualHeadModel] = {}
    reload_diffs: dict[str, float] = {}
    chk_df = df_panel[df_panel["split"].isin(["test", "holdout_test"])].iloc[:3000].reset_index(drop=True)
    for rub in ("official", "synoptic4"):
        for var in ("tmax", "tmin"):
            for hpol in ("causal_lag0", "causal_lag14"):
                bdir = bundle_dir_for(out_dir, var, rub, hpol)
                verify_bundle_sha256sums(bdir, require_complete_dir=True)
                m1 = TP08ExtremaDualHeadModel.load(bdir, verify_sha256=True)
                m2 = TP08ExtremaDualHeadModel.load(bdir, verify_sha256=True)
                p1 = m1.predict_components(chk_df, force_cold_start=True)["y_hat"]
                p2 = m2.predict_components(chk_df, force_cold_start=True)["y_hat"]
                assert np.array_equal(np.isnan(p1), np.isnan(p2))
                fin = np.isfinite(p1) & np.isfinite(p2)
                assert fin.any(), f"Vacuous all-NaN reload check for {var}/{rub}/{hpol}"
                diff = float(np.max(np.abs(p1[fin] - p2[fin])))
                assert diff == 0.0, f"Reload mismatch for {var}/{rub}/{hpol}: {diff}"
                reload_diffs[f"{var}_{rub}_{hpol}"] = diff
                models[(var, rub, hpol)] = m1
                del m2
    del chk_df
    gc.collect()

    # Predict on full unfiltered panel + enforce joint Tmax >= Tmin (0% violations!)
    cmasks = _daily_cohort_masks(df_panel)
    cyc_arr = pd.to_numeric(df_panel["init_cycle_utc"], errors="coerce").to_numpy(dtype=np.int8)
    day_arr = pd.to_numeric(df_panel["forecast_day"], errors="coerce").to_numpy(dtype=np.int8)

    h2h_rows: list[dict[str, Any]] = []
    pk_frames: list[pd.DataFrame] = []
    coherence_audit: dict[str, Any] = {}
    quantile_audit: dict[str, Any] = {}
    all_slots_audit: dict[str, Any] = {}

    for rub, obs_map in (
        ("official", {"tmax": "obs_tmax_official", "tmin": "obs_tmin_official"}),
        ("synoptic4", {"tmax": "obs_tmax4", "tmin": "obs_tmin4"}),
    ):
        baselines = {var: _compute_full_extrema_baselines(df_panel, variable=var, rubric=rub) for var in ("tmax", "tmin")}
        raw_l0 = {var: models[(var, rub, "causal_lag0")].predict_components(df_panel) for var in ("tmax", "tmin")}
        raw_l14 = {var: models[(var, rub, "causal_lag14")].predict_components(df_panel) for var in ("tmax", "tmin")}

        tx_l0, tn_l0, rep_l0 = joint_components(raw_l0["tmax"], raw_l0["tmin"])
        tx_l14, tn_l14, rep_l14 = joint_components(raw_l14["tmax"], raw_l14["tmin"])
        j_l0 = {"tmax": tx_l0, "tmin": tn_l0}
        j_l14 = {"tmax": tx_l14, "tmin": tn_l14}

        # Strict AL-10 coherence audit (unmasked across ALL finite rows!)
        for tag, tx_d, tn_d, rep in (("causal_lag0", tx_l0, tn_l0, rep_l0), ("causal_lag14", tx_l14, tn_l14, rep_l14)):
            fh = np.isfinite(tx_d["y_hat"]) & np.isfinite(tn_d["y_hat"])
            fc = np.isfinite(tx_d["y_cold"]) & np.isfinite(tn_d["y_cold"])
            vh = int(np.sum(tx_d["y_hat"][fh] < tn_d["y_hat"][fh]))
            vc = int(np.sum(tx_d["y_cold"][fc] < tn_d["y_cold"][fc]))
            assert vh == 0 and vc == 0, f"Tmax < Tmin violation in {rub}/{tag}: hat={vh}, cold={vc}"
            coherence_audit[f"{rub}_{tag}"] = {
                "checked_hat_rows": int(np.sum(fh)),
                "checked_cold_rows": int(np.sum(fc)),
                "violations_hat": vh,
                "violations_cold": vc,
                "min_tmax_minus_tmin_hat": float(np.min(tx_d["y_hat"][fh] - tn_d["y_hat"][fh])),
                "min_tmax_minus_tmin_cold": float(np.min(tx_d["y_cold"][fc] - tn_d["y_cold"][fc])),
                "pre_projection_report": rep,
            }

        for var in ("tmax", "tmin"):
            obs_c = obs_map[var]
            avail_c = "obs_syn4_avail_utc" if rub == "synoptic4" else f"obs_{var}_avail_utc"
            src_c = f"obs_{var}_source" if rub == "official" else None
            c0 = j_l0[var]
            c14 = j_l14[var]
            b_df = baselines[var]

            # Exact AL-08 check on HOLDOUT_9_IDS
            h9_m = df_panel["station_id"].astype(str).isin(HOLDOUT_9_IDS).to_numpy()
            assert float(np.max(np.abs(c0["n_eff"][h9_m]))) == 0.0
            assert_cold_start_identity(c0["y_hat"][h9_m], c0["y_cold"][h9_m], c0["n_eff"][h9_m], label=f"{var}_{rub}_h9")

            eval_df = pd.concat(
                [df_panel[["station_id", "forecast_init_time", "obs_valid_end_utc", "target_date_utc", "init_cycle_utc", "forecast_day", "lead_h_end", "split", obs_c]], b_df],
                axis=1,
            )
            eval_df["tp08_ext_cold"] = c0["y_cold"]
            eval_df["tp08_ext_lag14"] = c14["y_hat"]
            eval_df["tp08_ext"] = c0["y_hat"]
            if (var, rub) in m3_aligned:
                eval_df["tp07_ext_m3"] = m3_aligned[(var, rub)]

            mcols = [
                "raw_aifs", "raw_ifs", "raw_gfs",
                "t2_aifs", "t2_ifs", "t2_gfs",
                *(["t2_aifs_d6"] if rub == "official" else []),
                "fair_lag14_aifs", "fair_lag14_ifs", "fair_lag14_gfs",
                "fair_lag0_aifs", "fair_lag0_ifs", "fair_lag0_gfs",
                "t4a_eqw_lag14", "t4b_lag14",
                *(["t4b_debias6h_lag14"] if rub == "official" else []),
                "t4a_eqw_lag0", "t4b_lag0",
                *(["t4b_debias6h_lag0"] if rub == "official" else []),
                *(["tp07_ext_m3"] if "tp07_ext_m3" in eval_df.columns else []),
                "tp08_ext_cold", "tp08_ext_lag14", "tp08_ext",
            ]

            for cohort in ("val_core", "test_core", "test_core_27yr", "test_core_26short", "winter_core", "winter_tibet_4", "holdout_core", "winter_holdout"):
                cm = cmasks[cohort]
                slices = [("all_cycles", "all_days", cm)]
                if cohort in ("test_core_27yr", "winter_core", "holdout_core", "winter_holdout"):
                    slices.extend([
                        ("00Z", "all_days", cm & (cyc_arr == 0)),
                        ("12Z", "all_days", cm & (cyc_arr == 12)),
                        ("all_cycles", "day1", cm & (day_arr == 1)),
                        ("all_cycles", "day2", cm & (day_arr == 2)),
                        ("all_cycles", "day3", cm & (day_arr == 3)),
                    ])
                for cs, ds, sm in slices:
                    h2h_rows.extend(
                        _score_final_slice(
                            eval_df.loc[sm], variable=var, rubric=rub, cohort=cohort,
                            cycle_slice=cs, day_slice=ds, method_cols=mcols,
                            candidate_col="tp08_ext", obs_col=obs_c,
                        )
                    )

            # Quantile coverage & pinball diagnostics on test_core_27yr & holdout_core
            quantile_audit[f"{rub}_{var}"] = {}
            all_slots_audit[f"{rub}_{var}"] = {}
            for coh in ("test_core_27yr", "winter_core", "holdout_core"):
                qm = cmasks[coh] & df_panel[obs_c].notna().to_numpy() & np.isfinite(c0["y_hat"])
                yv = pd.to_numeric(df_panel.loc[qm, obs_c], errors="coerce").to_numpy(dtype=np.float64)
                quantile_audit[f"{rub}_{var}"][coh] = {
                    **interval_coverage_and_width(yv, c0["q10"][qm], c0["q90"][qm]),
                    "pinball_q10": pinball_loss(yv, c0["q10"][qm], 0.10),
                    "pinball_q50": pinball_loss(yv, c0["q50"][qm], 0.50),
                    "pinball_q90": pinball_loss(yv, c0["q90"][qm], 0.90),
                }
                pm_all = cell_weighted_metrics(
                    eval_df.loc[qm], ["tp08_ext", "tp08_ext_lag14", "tp08_ext_cold"],
                    obs_col=obs_c, lead_col="lead_h_end", valid_col="obs_valid_end_utc", verify_unique_slots=False,
                )
                all_slots_audit[f"{rub}_{var}"][coh] = {
                    "n_rows_all_slots": int(np.sum(qm)),
                    "tp08_mae_cell_all_slots": float(pm_all["models"]["tp08_ext"]["mae"]),
                    "tp08_lag14_mae_cell_all_slots": float(pm_all["models"]["tp08_ext_lag14"]["mae"]),
                    "tp08_cold_mae_cell_all_slots": float(pm_all["models"]["tp08_ext_cold"]["mae"]),
                }

            # Export §7 pk_contract v1 frames (P0-EXT-01 fix!):
            # 1) Exact 100%-finite Big-3 intersection (`{coh}_big3`) with ALL baselines 100% finite
            # 2) Full available slots (`{coh}_all`) with ONLY 100%-finite-everywhere columns populated (zero partial-NaN cols!)
            for coh, reg in (("test_core_27yr", "frozen_existing"), ("holdout_core", "frozen_cold")):
                pmask_all = cmasks[coh] & df_panel[obs_c].notna().to_numpy() & np.isfinite(c0["y_hat"]) & np.isfinite(c14["y_hat"])
                pmask_b3 = (
                    pmask_all
                    & np.isfinite(b_df["raw_aifs"].to_numpy())
                    & np.isfinite(b_df["raw_ifs"].to_numpy())
                    & np.isfinite(b_df["raw_gfs"].to_numpy())
                    & np.isfinite(b_df["fair_lag0_aifs"].to_numpy())
                    & np.isfinite(b_df["fair_lag0_ifs"].to_numpy())
                    & np.isfinite(b_df["fair_lag0_gfs"].to_numpy())
                    & np.isfinite(b_df["t4b_lag0"].to_numpy())
                )
                if rub == "official":
                    pmask_b3 &= np.isfinite(b_df["t4b_debias6h_lag0"].to_numpy())
                if (var, rub) in m3_aligned:
                    pmask_b3 &= np.isfinite(m3_aligned[(var, rub)])

                for cohort_label, pmask in ((f"{coh}_big3", pmask_b3), (f"{coh}_all", pmask_all)):
                    if not pmask.any():
                        continue
                    sub_p = df_panel.loc[pmask]
                    sub_b = b_df.loc[pmask]
                    raw_col_map: dict[str, Any] = {
                        "obs_value": pd.to_numeric(sub_p[obs_c], errors="coerce").to_numpy(dtype=np.float64),
                        "obs_available_time": sub_p[avail_c].to_numpy(),
                        "obs_source": sub_p[src_c].astype(str).to_numpy() if src_c else np.full(len(sub_p), "SYNOPTIC_4STEP"),
                        "obs_qc_flag": np.full(len(sub_p), "OK"),
                        "n_eff": c0["n_eff"][pmask],
                        "n_models_avail": c0["n_models_avail"][pmask],
                        "pred_raw_aifs": sub_b["raw_aifs"].to_numpy(),
                        "pred_raw_ifs": sub_b["raw_ifs"].to_numpy(),
                        "pred_raw_gfs": sub_b["raw_gfs"].to_numpy(),
                        "pred_tp07": m3_aligned[(var, rub)][pmask] if (var, rub) in m3_aligned else None,
                        "pred_fair_cal_aifs_lag14": sub_b["fair_lag14_aifs"].to_numpy(),
                        "pred_fair_cal_ifs_lag14": sub_b["fair_lag14_ifs"].to_numpy(),
                        "pred_fair_cal_gfs_lag14": sub_b["fair_lag14_gfs"].to_numpy(),
                        "pred_t4b_lag14": sub_b["t4b_lag14"].to_numpy(),
                        "pred_t4b_debias6h_lag14": sub_b["t4b_debias6h_lag14"].to_numpy() if rub == "official" else None,
                        "pred_fair_cal_aifs_lag0": sub_b["fair_lag0_aifs"].to_numpy(),
                        "pred_fair_cal_ifs_lag0": sub_b["fair_lag0_ifs"].to_numpy(),
                        "pred_fair_cal_gfs_lag0": sub_b["fair_lag0_gfs"].to_numpy(),
                        "pred_t4b_lag0": sub_b["t4b_lag0"].to_numpy(),
                        "pred_t4b_debias6h_lag0": sub_b["t4b_debias6h_lag0"].to_numpy() if rub == "official" else None,
                        "pred_tp08": c0["y_hat"][pmask],
                        "pred_tp08_lag14": c14["y_hat"][pmask],
                        "pred_tp08_cold": c0["y_cold"][pmask],
                        "pred_tp08_q10": c0["q10"][pmask],
                        "pred_tp08_q90": c0["q90"][pmask],
                    }
                    # Drop any partially-NaN baseline column cleanly so TP-0.9 PK scorer never sees partial NaNs!
                    col_map: dict[str, Any] = {}
                    for k_c, v_c in raw_col_map.items():
                        if k_c.startswith("pred_") and v_c is not None:
                            arr = np.asarray(v_c, dtype=np.float64)
                            col_map[k_c] = arr if np.isfinite(arr).all() else None
                        else:
                            col_map[k_c] = v_c
                    pk_frames.append(
                        build_pk_contract_frame(
                            sub_p, target_var=var, rubric=rub, cohort=cohort_label,
                            eval_regime=reg, availability_track="operational_verified",
                            history_policy="causal_lag0", column_map=col_map,
                        )
                    )
            del eval_df
        del baselines, raw_l0, raw_l14
        gc.collect()

    h2h_df = pd.DataFrame(h2h_rows)
    atomic_write_csv(h2h_df, out_dir / "tmax_tmin_head_to_head.csv")

    pk_all_combined = pd.concat(pk_frames, ignore_index=True)
    pk_big3 = pk_all_combined[pk_all_combined["cohort"].astype(str).str.endswith("_big3")].reset_index(drop=True)
    pk_full = pk_all_combined[pk_all_combined["cohort"].astype(str).str.endswith("_all")].reset_index(drop=True)
    pk_path = out_dir / "pk_slots" / "tp08_extvars_tmax_tmin_pk_v1.parquet"
    pk_all_path = out_dir / "pk_slots" / "tp08_extvars_tmax_tmin_all_slots_pk_v1.parquet"
    atomic_write_parquet(pk_big3, pk_path)
    atomic_write_parquet(pk_full, pk_all_path)
    pk_all = pk_big3

    # Live AL-01 & AL-02 (lag=0 with exact obs_tmin_avail_utc) production canaries
    can_slice = df_panel.iloc[::20].reset_index(drop=True)
    m_tx_off = models[("tmax", "official", "causal_lag0")]
    m_tn_off = models[("tmin", "official", "causal_lag0")]

    c_al01 = perturb_holdout_and_aws(
        can_slice,
        lambda d: pd.DataFrame({"tx": m_tx_off.predict(d), "tn": m_tn_off.predict(d)}),
        target_cols=["tx", "tn"], obs_col="obs_tmin_official", canary_id="TP08-EXT-AL-01-HOLDOUT",
    )
    c_al01.raise_if_failed()

    c_al02 = run_lag0_future_causality_canary(
        can_slice,
        lambda d: pd.DataFrame({"tn": m_tn_off.predict(d)}),
        t_cut="2025-11-15T00:00:00Z", target_cols=["tn"],
        obs_col="obs_tmin_official", avail_col="obs_tmin_avail_utc",
        canary_id="TP08-EXT-AL-02-TMIN-LAG0",
    )
    c_al02.raise_if_failed()

    ro_ver = assert_readonly_intact(before_snapshot=ro_before, include_v10_full_hash=False)

    # Extract concise headline metrics
    headline: dict[str, Any] = {}
    for rub in ("official", "synoptic4"):
        headline[rub] = {}
        for var in ("tmax", "tmin"):
            headline[rub][var] = {}
            for coh in ("test_core_27yr", "winter_core", "holdout_core", "winter_holdout"):
                sub_h = h2h_df[
                    (h2h_df["rubric"] == rub)
                    & (h2h_df["variable"] == var)
                    & (h2h_df["cohort"] == coh)
                    & (h2h_df["cycle_slice"] == "all_cycles")
                    & (h2h_df["forecast_day_slice"] == "all_days")
                ]
                if sub_h.empty:
                    continue
                by_m = {r["method_id"]: r for r in sub_h.to_dict(orient="records")}
                headline[rub][var][coh] = {
                    "n_rows": int(sub_h["n_rows"].iloc[0]),
                    "n_stations": int(sub_h["n_stations"].iloc[0]),
                    "n_weeks": int(sub_h["n_weeks"].iloc[0]),
                    "slot_set_sha256": str(sub_h["slot_set_sha256"].iloc[0]),
                    "methods": {
                        m: {
                            "mae_cell": float(by_m[m]["mae_cell"]),
                            "rmse_cell": float(by_m[m]["rmse_cell"]),
                            "bias_cell": float(by_m[m]["bias_cell"]),
                            "gain_tp08_vs_method": float(by_m[m]["gain_tp08_vs_method"]),
                            "ci_lo": by_m[m]["ci_lo_tp08_vs_method"],
                            "ci_hi": by_m[m]["ci_hi_tp08_vs_method"],
                            "ci_joint_lo": by_m[m]["ci_joint_lo_tp08_vs_method"],
                            "ci_joint_hi": by_m[m]["ci_joint_hi_tp08_vs_method"],
                        }
                        for m in by_m
                    },
                }

    summary = {
        "schema_version": "tp08_extvars_tmax_tmin_summary_v1",
        "generated_utc": utc_now_ns(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": current_peak_rss_mib(),
        "panel_meta": panel_meta,
        "reload_max_abs_diff": reload_diffs,
        "coherence_audit": coherence_audit,
        "quantile_audit": quantile_audit,
        "all_slots_audit": all_slots_audit,
        "pk_contract_parquet": str(pk_path),
        "pk_contract_rows": int(len(pk_all)),
        "headline_metrics": headline,
        "canaries": {
            "AL-01_holdout_aws": c_al01.to_dict(),
            "AL-02_tmin_lag0_future": c_al02.to_dict(),
        },
        "readonly_verification": {
            "groups_verified": int(ro_ver["groups_verified"]),
            "before_digest": str(ro_ver["before_digest"]),
            "after_digest": str(ro_ver["after_digest"]),
            "zero_mutations_detected": True,
        },
    }
    atomic_write_json(summary, out_dir / "tmax_tmin_summary.json")
    print(f"[Final-Extrema/Eval] COMPLETE in {summary['runtime_seconds']}s, peak_rss={summary['peak_rss_mb']} MiB.", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TP-0.8 Frozen 5-Seed Tmax/Tmin Training & One-Shot Blind Eval")
    parser.add_argument(
        "--stage",
        choices=(
            "fit_tmax_official",
            "fit_tmin_official",
            "fit_tmax_synoptic4",
            "fit_tmin_synoptic4",
            "eval",
        ),
        required=True,
    )
    parser.add_argument("--history-policy", choices=("causal_lag0", "causal_lag14", "both"), default="both")
    parser.add_argument("--out-dir", type=Path, default=TP08_FROZEN_DIR)
    args = parser.parse_args(argv)

    enforce_pure_cpu(max_threads=2)
    if args.stage == "eval":
        res = run_eval_stage(args.out_dir)
        for rub in ("official", "synoptic4"):
            for var in ("tmax", "tmin"):
                print(f"\n=== FINAL {rub.upper()} {var.upper()} ===")
                for coh, cv in res["headline_metrics"][rub][var].items():
                    ms = cv["methods"]
                    bkey = "t4b_debias6h_lag0" if rub == "official" else "t4b_lag0"
                    b14 = "t4b_debias6h_lag14" if rub == "official" else "t4b_lag14"
                    m3_str = f" M3={ms['tp07_ext_m3']['mae_cell']:.4f}" if "tp07_ext_m3" in ms else ""
                    print(
                        f"  {coh:16s} (n={cv['n_rows']:5d}): TP08={ms['tp08_ext']['mae_cell']:.4f} "
                        f"TP08_l14={ms['tp08_ext_lag14']['mae_cell']:.4f} "
                        f"T4b_l0={ms[bkey]['mae_cell']:.4f} (gain={ms[bkey]['gain_tp08_vs_method']:+.4f} "
                        f"[{ms[bkey]['ci_lo']:+.4f},{ms[bkey]['ci_hi']:+.4f}]) "
                        f"T4b_l14={ms[b14]['mae_cell']:.4f}{m3_str}"
                    )
        return

    # Fit stage strictly loads dev_only=True (ZERO test/holdout/AWS!)
    df_dev, _ = load_clean_tmax_tmin_panel(include_extra_aux=True, include_trajectories=True, dev_only=True, allow_val=False)
    stage_map = {
        "fit_tmax_official": ("tmax", "official"),
        "fit_tmin_official": ("tmin", "official"),
        "fit_tmax_synoptic4": ("tmax", "synoptic4"),
        "fit_tmin_synoptic4": ("tmin", "synoptic4"),
    }
    var, rub = stage_map[args.stage]
    hpols = ("causal_lag0", "causal_lag14") if args.history_policy == "both" else (args.history_policy,)
    for hpol in hpols:
        _fit_and_verify_single(df_dev, variable=var, rubric=rub, history_policy=hpol, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
