"""Staged 5-seed frozen training & ONE-SHOT blind final evaluation for TP-0.8 10m Wind Speed.

Frozen Winning Architecture (selected strictly on dev train/val CV `W06_full_piecewise_vec_event`, ZERO test/holdout/AWS):
- `prior_mode="piecewise_v4"` (`v_knot=4.0 m/s`, `a_l in [0.35, 1.60]`, `a_h in [0.70, 1.60]`, `b in [-0.5, 0.5]`,
  per-model support-shrunk offsets with unseen-AIFS shared fallback)
- `gate_mode="G1_protected"`, `target_transform="identity"`, `loss_type="huber"`, `huber_delta=1.0`
- `use_vector_features=True` (`u10/v10` vector consistency + upwind terrain/PBL exposure, NaN-masked)
- `enable_strong_event_head=True` (decoupled `P(v >= 6.0 m/s)` event head + OOF Platt calibration + `tau_6` under `FAR <= 0.45`)
- `obs_latency_h=3`, `learning_rate=0.07`, `max_rounds=100`, `stopping_rounds=18`, 5 seeds `(7001..7005)`
- Trains BOTH `causal_lag0` (primary) and `causal_lag14` (control) sharing one Stage-1 cold checkpoint!
- Strictly segregates 2.0m Research AWS wind appendix (`wind10m_aws_2m_appendix.csv`, `force_cold_start=True`).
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
from tp07_eval.ext_vars.run_wind10m import (
    _cohort_masks,
    _cycle_slice_masks,
    _lead_slice_masks,
)
from tp07_eval.ext_vars.wind_model import (
    TP07WindDualHeadModel as M3WindModel,
    extract_wind_model_matrices,
)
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
from tp08_extvars.data_loaders import (
    WIND_LEADS_ALL,
    load_clean_wind10m_panel,
    load_wind_aws_2m_appendix,
)
from tp08_extvars.pk_contract import (
    build_pk_contract_frame,
    interval_coverage_and_width,
    pinball_loss,
    verify_bundle_sha256sums,
)
from tp08_extvars.run_wind_ablation import compute_event_metrics
from tp08_extvars.wind_model import TP08WindConfig, TP08WindDualHeadModel, wind_train_fit
from tp08_extvars.wind_prior import TP08WindPrior, TP08WindPriorConfig, weighted_mean

SEEDS_5: tuple[int, ...] = (7001, 7002, 7003, 7004, 7005)


def make_frozen_wind_config(history_policy: Literal["causal_lag0", "causal_lag14"]) -> TP08WindConfig:
    return TP08WindConfig(
        prior_mode="piecewise_v4",
        history_policy=history_policy,
        gate_mode="G1_protected",
        gate_k=2.0,
        lambda_w_dyn=0.5,
        target_transform="identity",
        loss_type="huber",
        huber_delta=1.0,
        use_vector_features=True,
        enable_strong_event_head=True,
        far_cap=0.45,
        learning_rate=0.07,
        max_rounds=100,
        stopping_rounds=18,
        obs_latency_h=3,
        seeds=SEEDS_5,
    )


def _compute_full_wind_baselines(df_panel: pd.DataFrame, *, obs_latency_h: int = 3) -> pd.DataFrame:
    tr_df = wind_train_fit(df_panel, "obs_wind_ms")
    pr_pw = TP08WindPrior(TP08WindPriorConfig(prior_mode="piecewise_v4")).fit(tr_df, obs_col="obs_wind_ms")
    pr_lg = TP08WindPrior(TP08WindPriorConfig(prior_mode="legacy_linear")).fit(tr_df, obs_col="obs_wind_ms")
    raw_all, dz_all = extract_wind_model_matrices(df_panel)
    _, adj_pw, _, _ = pr_pw.apply_prior_arrays(df_panel, raw_all, dz_all)
    _, adj_lg, _, _ = pr_lg.apply_prior_arrays(df_panel, raw_all, dz_all)

    out = pd.DataFrame(index=df_panel.index)
    out["raw_ifs"] = raw_all[:, 0]
    out["raw_aifs"] = raw_all[:, 1]
    out["raw_gfs"] = raw_all[:, 2]
    out["prior_ifs"] = adj_pw[:, 0]
    out["prior_aifs"] = adj_pw[:, 1]
    out["prior_gfs"] = adj_pw[:, 2]

    init_adj = to_utc_ns(df_panel["forecast_init_time"]) - pd.Timedelta(hours=obs_latency_h)
    wi, wa, wg = float(TP06_PRIOR_WEIGHTS["IFS"]), float(TP06_PRIOR_WEIGHTS["AIFS"]), float(TP06_PRIOR_WEIGHTS["GFS"])

    for p_tag, adj_mat in (("", adj_pw), ("_leg", adj_lg)):
        work = pd.DataFrame(
            {
                "station_id": df_panel["station_id"].astype(str).to_numpy(),
                "forecast_valid_time": to_utc_ns(df_panel["forecast_valid_time"]).array,
                "forecast_init_time": init_adj.array,
                "forecast_lead_hours": pd.to_numeric(df_panel["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.float64),
                "obs": pd.to_numeric(df_panel["obs_wind_ms"], errors="coerce").to_numpy(dtype=np.float64),
                "p_ifs": adj_mat[:, 0],
                "p_aifs": adj_mat[:, 1],
                "p_gfs": adj_mat[:, 2],
            },
            index=df_panel.index,
        )
        for tag, lag in (("lag14", 14), ("lag0", 0)):
            ew = compute_ewma_history(
                work, ["p_ifs", "p_aifs", "p_gfs"], obs_col="obs",
                half_life_days=21.0, lag_days=lag, max_window_days=56, err_clip=15.0,
                alpha_k=3.0, conf_k=8.0, dedup_policy="mean", separate_valid_hours=True,
                auto_lock_holdout_and_aws=True,
            )
            cals = {}
            for j, nm in enumerate(("ifs", "aifs", "gfs")):
                pa = adj_mat[:, j]
                b, a, ne = ew["ewma_bias"][:, j], ew["alpha"][:, j], ew["n_eff"][:, j]
                ok = np.isfinite(ne) & (ne > 0.0) & np.isfinite(b)
                cals[nm] = np.where(np.isfinite(pa), np.where(ok, np.maximum(0.0, pa - a * b), pa), np.nan)
                if p_tag == "":
                    out[f"fair_{tag}_{nm}"] = cals[nm]
            if p_tag == "":
                out[f"t4a_eqw_{tag}"] = (cals["ifs"] + cals["aifs"] + cals["gfs"]) / 3.0
            out[f"t4b{p_tag}_{tag}"] = (wi * cals["ifs"] + wa * cals["aifs"] + wg * cals["gfs"]) / (wi + wa + wg)
            out[f"t4b{p_tag}_avail_{tag}"] = weighted_mean(
                np.column_stack([cals["ifs"], cals["aifs"], cals["gfs"]]), np.array([wi, wa, wg])
            )
    return out


def _score_wind_slice(
    df_sub: pd.DataFrame,
    *,
    cohort: str,
    cycle_slice: str,
    lead_slice: str,
    method_cols: list[str],
    candidate_col: str = "tp08_ext_wind10m",
) -> list[dict[str, Any]]:
    sub, info = extract_common_intersection(
        df_sub, method_cols, intersection_id=f"wind__{cohort}__{cycle_slice}__{lead_slice}",
        obs_col="obs_wind_ms", allow_empty=True,
    )
    if info.n_rows == 0:
        return []
    pm = cell_weighted_metrics(sub, method_cols, obs_col="obs_wind_ms", verify_unique_slots=False)
    others = [m for m in method_cols if m != candidate_col]
    boot = paired_bootstrap_ci(
        sub, candidate_col, others, obs_col="obs_wind_ms",
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, weighting="cell",
    )
    joint_boot = paired_joint_station_week_bootstrap_ci(
        sub, candidate_col, others, obs_col="obs_wind_ms",
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
    )
    obs_v = pd.to_numeric(sub["obs_wind_ms"], errors="coerce").to_numpy(dtype=np.float64)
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
                "cohort": cohort,
                "cycle_slice": cycle_slice,
                "lead_slice": lead_slice,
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


def _build_aws_2m_appendix_tp08(model: TP08WindDualHeadModel) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strictly segregated 2.0m Research AWS wind appendix (`force_cold_start=True`, zero mixing into 10m table!)."""
    _aws_pairs, aws_wide, aws_meta = load_wind_aws_2m_appendix()
    comp = model.predict_components(aws_wide, obs_col="obs_wind_2m_ms", force_cold_start=True)
    assert float(np.max(np.abs(comp["n_eff"]))) == 0.0
    aws_wide["tp08_ext_wind10m"] = comp["y_hat"]
    aws_wide["raw_aifs"] = aws_wide["w_AIFS"]
    aws_wide["raw_ifs"] = aws_wide["w_IFS"]
    aws_wide["raw_gfs"] = aws_wide["w_GFS"]
    aws_wide["prior_aifs"] = model.prior.apply_prior(aws_wide, "w_AIFS", "dz_AIFS")
    aws_wide["prior_ifs"] = model.prior.apply_prior(aws_wide, "w_IFS", "dz_IFS")
    aws_wide["prior_gfs"] = model.prior.apply_prior(aws_wide, "w_GFS", "dz_GFS")
    wi, wg = float(TP06_PRIOR_WEIGHTS["IFS"]), float(TP06_PRIOR_WEIGHTS["GFS"])
    aws_wide["t4_prior_ifs_gfs"] = (wi * aws_wide["prior_ifs"] + wg * aws_wide["prior_gfs"]) / (wi + wg)

    rows: list[dict[str, Any]] = []
    log_profiles = [
        (None, 1.0, "unscaled_10m_forecast_vs_2m_aws_obs"),
        (0.01, math.log(2.0 / 0.01) / math.log(10.0 / 0.01), "diagnostic_log_profile_z0_0.01m"),
        (0.03, math.log(2.0 / 0.03) / math.log(10.0 / 0.03), "diagnostic_log_profile_z0_0.03m"),
        (0.10, math.log(2.0 / 0.10) / math.log(10.0 / 0.10), "diagnostic_log_profile_z0_0.10m"),
    ]
    for sk, scope, sub_df, mcols in (
        ("aws_2m_ifs_gfs_matched", "all_9_matched_stns", aws_wide, ["raw_ifs", "raw_gfs", "prior_ifs", "prior_gfs", "t4_prior_ifs_gfs", "tp08_ext_wind10m"]),
        ("aws_2m_gfs_all12", "all_12_wind_aws_stns", aws_wide, ["raw_gfs", "prior_gfs", "tp08_ext_wind10m"]),
        ("aws_2m_ifs_all9", "all_9_ifs_aws_stns", aws_wide, ["raw_ifs", "prior_ifs", "tp08_ext_wind10m"]),
        ("aws_2m_aifs_single_stn", "RES_KQG_AWS_only", aws_wide, ["raw_aifs", "prior_aifs", "tp08_ext_wind10m"]),
    ):
        sub, info = extract_common_intersection(
            sub_df, mcols, intersection_id=f"tp08_aws2m__{sk}", obs_col="obs_wind_2m_ms", allow_empty=True
        )
        if info.n_rows == 0:
            continue
        obs = sub["obs_wind_2m_ms"].to_numpy(dtype=np.float64)
        for z0, fac, note in log_profiles:
            tp_p = sub["tp08_ext_wind10m"].to_numpy(dtype=np.float64) * fac
            tp_mae = float(np.mean(np.abs(tp_p - obs)))
            for m in mcols:
                pr = sub[m].to_numpy(dtype=np.float64) * fac
                err = pr - obs
                rows.append(
                    {
                        "subset_key": sk,
                        "station_scope": scope,
                        "sensor_height_m": 2.0,
                        "forecast_height_m": 10.0,
                        "single_station_warning": bool(info.n_stations <= 1),
                        "height_mismatch_note": note,
                        "method_id": m,
                        "log_profile_z0_m": float("nan") if z0 is None else float(z0),
                        "log_profile_factor": float(fac),
                        "n_rows": int(info.n_rows),
                        "n_stations": int(info.n_stations),
                        "n_weeks": int(info.n_weeks),
                        "mae_row": float(np.mean(np.abs(err))),
                        "rmse_row": float(np.sqrt(np.mean(err * err))),
                        "bias_row": float(np.mean(err)),
                        "gain_tp08_vs_method_row": float(np.mean(np.abs(err)) - tp_mae),
                    }
                )
    return pd.DataFrame(rows), aws_meta


def run_wind_eval_stage(out_dir: Path) -> dict[str, Any]:
    enforce_pure_cpu(max_threads=2)
    t0 = time.perf_counter()
    ro_before = snapshot_readonly_hashes(include_v10_full_hash=False)

    print("[Final-Wind/Eval] Loading full clean Wind10m panel for ONE-SHOT blind evaluation...", flush=True)
    df_panel, cov_meta = load_clean_wind10m_panel(dev_only=False)

    # Load SHA-256-verified frozen 5-seed bundles (lag0 + lag14) & verify bit-for-bit reload determinism (strictly non-vacuous!)
    b_l0 = out_dir / "tp08_ext_wind10m" / "causal_lag0"
    b_l14 = out_dir / "tp08_ext_wind10m" / "causal_lag14"
    verify_bundle_sha256sums(b_l0, require_complete_dir=True)
    verify_bundle_sha256sums(b_l14, require_complete_dir=True)
    m_l0 = TP08WindDualHeadModel.load(b_l0, verify_sha256=True)
    m_l0_b = TP08WindDualHeadModel.load(b_l0, verify_sha256=True)
    m_l14 = TP08WindDualHeadModel.load(b_l14, verify_sha256=True)

    chk_df = df_panel[df_panel["split"].isin(["test", "holdout_test"])].iloc[:4000].reset_index(drop=True)
    p1 = m_l0.predict_components(chk_df, force_cold_start=True)["y_hat"]
    p2 = m_l0_b.predict_components(chk_df, force_cold_start=True)["y_hat"]
    assert np.array_equal(np.isnan(p1), np.isnan(p2))
    fin = np.isfinite(p1) & np.isfinite(p2)
    assert fin.any(), "Vacuous all-NaN wind reload check"
    reload_diff = float(np.max(np.abs(p1[fin] - p2[fin])))
    assert reload_diff == 0.0, f"Wind reload determinism failed: {reload_diff}"
    del m_l0_b, chk_df
    gc.collect()

    # Read-only M3 TP07-Ext-Wind10m predictions for direct apples-to-apples pred_tp07 PK!
    m3_w_dir = M3_EXT_VARS_DIR / "models" / "tp07_ext_wind10m"
    pred_m3 = None
    if m3_w_dir.is_dir():
        m3_w = M3WindModel.load(m3_w_dir, verify_sha256=False, max_threads=2)
        pred_m3 = m3_w.predict_components(df_panel, obs_col="obs_wind_ms", separate_valid_hours=True)["y_hat"]
        del m3_w
        gc.collect()

    print("[Final-Wind/Eval] Computing baselines & TP08 5-seed predictions on full panel...", flush=True)
    b_df = _compute_full_wind_baselines(df_panel, obs_latency_h=3)
    c0 = m_l0.predict_components(df_panel, obs_col="obs_wind_ms")
    c14 = m_l14.predict_components(df_panel, obs_col="obs_wind_ms")

    # Verify AL-08 on HOLDOUT_9_IDS
    h9_m = df_panel["station_id"].astype(str).isin(HOLDOUT_9_IDS).to_numpy()
    assert float(np.max(np.abs(c0["n_eff"][h9_m]))) == 0.0
    assert_cold_start_identity(c0["y_hat"][h9_m], c0["y_cold"][h9_m], c0["n_eff"][h9_m], label="wind_h9")
    assert_cold_start_identity(c0["p_ge6"][h9_m], c0["p_ge6_cold"][h9_m], c0["n_eff"][h9_m], label="wind_h9_ev")

    eval_df = pd.concat(
        [df_panel[["station_id", "forecast_init_time", "forecast_valid_time", "init_cycle_utc", "forecast_lead_hours", "split", "obs_wind_ms"]], b_df],
        axis=1,
    )
    eval_df["tp08_ext_wind10m_cold"] = c0["y_cold"]
    eval_df["tp08_ext_wind10m_lag14"] = c14["y_hat"]
    eval_df["tp08_ext_wind10m"] = c0["y_hat"]
    eval_df["tp08_p_ge6"] = c0["p_ge6"]
    if pred_m3 is not None:
        eval_df["tp07_ext_m3"] = pred_m3

    mcols = [
        "raw_aifs", "raw_ifs", "raw_gfs",
        "prior_aifs", "prior_ifs", "prior_gfs",
        "fair_lag14_aifs", "fair_lag14_ifs", "fair_lag14_gfs",
        "fair_lag0_aifs", "fair_lag0_ifs", "fair_lag0_gfs",
        "t4a_eqw_lag14", "t4b_leg_lag14", "t4b_lag14",
        "t4a_eqw_lag0", "t4b_leg_lag0", "t4b_lag0",
        *(["tp07_ext_m3"] if pred_m3 is not None else []),
        "tp08_ext_wind10m_cold", "tp08_ext_wind10m_lag14", "tp08_ext_wind10m",
    ]

    cmasks = _cohort_masks(eval_df)
    cyc_masks = _cycle_slice_masks(eval_df)
    lead_masks = _lead_slice_masks(eval_df)

    h2h_rows: list[dict[str, Any]] = []
    for cohort in ("val_core", "test_core", "test_core_27yr", "test_core_26short", "winter_core", "winter_tibet_4", "holdout_core", "winter_holdout"):
        if cohort in ("test_core_27yr", "winter_core", "holdout_core", "winter_holdout"):
            for cs in ("00Z_plus_12Z", "00Z", "12Z", "valid_00Z", "valid_12Z"):
                h2h_rows.extend(_score_wind_slice(eval_df.loc[cmasks[cohort] & cyc_masks[cs] & lead_masks["all_12_168h"]], cohort=cohort, cycle_slice=cs, lead_slice="all_12_168h", method_cols=mcols))
            h2h_rows.extend(_score_wind_slice(eval_df.loc[cmasks[cohort] & cyc_masks["00Z"] & lead_masks["g1_24_48_72h"]], cohort=cohort, cycle_slice="00Z", lead_slice="g1_24_48_72h", method_cols=mcols))
            for lb in ("short_12_24h", "med_36_72h", "ext_96_168h"):
                h2h_rows.extend(_score_wind_slice(eval_df.loc[cmasks[cohort] & cyc_masks["00Z_plus_12Z"] & lead_masks[lb]], cohort=cohort, cycle_slice="00Z_plus_12Z", lead_slice=lb, method_cols=mcols))
        else:
            h2h_rows.extend(_score_wind_slice(eval_df.loc[cmasks[cohort] & cyc_masks["00Z_plus_12Z"] & lead_masks["all_12_168h"]], cohort=cohort, cycle_slice="00Z_plus_12Z", lead_slice="all_12_168h", method_cols=mcols))
            h2h_rows.extend(_score_wind_slice(eval_df.loc[cmasks[cohort] & cyc_masks["00Z"] & lead_masks["g1_24_48_72h"]], cohort=cohort, cycle_slice="00Z", lead_slice="g1_24_48_72h", method_cols=mcols))

    h2h_df = pd.DataFrame(h2h_rows)
    atomic_write_csv(h2h_df, out_dir / "wind10m_head_to_head.csv")

    # Strong-wind >= 6 m/s (deterministic + decoupled probabilistic head!) diagnostics
    obs_all = pd.to_numeric(eval_df["obs_wind_ms"], errors="coerce").to_numpy(dtype=np.float64)
    sv_rows: list[dict[str, Any]] = []
    strong_summary: dict[str, Any] = {}
    for cohort in ("test_core_27yr", "winter_core", "holdout_core", "winter_holdout"):
        m_sub = cmasks[cohort] & cyc_masks["00Z_plus_12Z"] & lead_masks["all_12_168h"]
        sub_i, info_i = extract_common_intersection(
            eval_df.loc[m_sub], ["raw_aifs", "raw_ifs", "raw_gfs", "t4b_leg_lag14", "t4b_leg_lag0", "t4b_lag0", "tp08_ext_wind10m"] + (["tp07_ext_m3"] if pred_m3 is not None else []),
            intersection_id=f"wind_strong_{cohort}", obs_col="obs_wind_ms", allow_empty=True,
        )
        if info_i.n_rows == 0:
            continue
        obs_s = pd.to_numeric(sub_i["obs_wind_ms"], errors="coerce").to_numpy(dtype=np.float64)
        p6_s = pd.to_numeric(sub_i["tp08_p_ge6"], errors="coerce").to_numpy(dtype=np.float64)
        st_m = obs_s >= 6.0
        strong_summary[cohort] = {"n_total": int(len(obs_s)), "n_strong_ge6": int(np.sum(st_m))}
        for mid in (["raw_aifs", "raw_ifs", "raw_gfs", "t4b_leg_lag14", "t4b_leg_lag0", "t4b_lag0", "tp08_ext_wind10m"] + (["tp07_ext_m3"] if pred_m3 is not None else [])):
            pr = pd.to_numeric(sub_i[mid], errors="coerce").to_numpy(dtype=np.float64)
            ev = compute_event_metrics(obs_s, pr >= 6.0)
            row = {
                "cohort": cohort,
                "method_id": mid,
                "decision_mode": "deterministic_ge6",
                "n_total": int(len(obs_s)),
                "n_strong_ge6": int(np.sum(st_m)),
                "ge6_mae_row": float(np.mean(np.abs(pr[st_m] - obs_s[st_m]))) if st_m.any() else float("nan"),
                "ge6_bias_row": float(np.mean(pr[st_m] - obs_s[st_m])) if st_m.any() else float("nan"),
                **ev,
            }
            sv_rows.append(row)
            strong_summary[cohort][mid] = row
        # Decoupled probabilistic event head!
        ev_prob = compute_event_metrics(obs_s, p6_s >= m_l0.tau_6)
        prob_row = {
            "cohort": cohort,
            "method_id": "tp08_ext_wind10m_prob_event_head",
            "decision_mode": f"prob_ge_tau6_{m_l0.tau_6:.4f}",
            "n_total": int(len(obs_s)),
            "n_strong_ge6": int(np.sum(st_m)),
            "ge6_mae_row": float("nan"),
            "ge6_bias_row": float("nan"),
            **ev_prob,
        }
        sv_rows.append(prob_row)
        strong_summary[cohort]["tp08_prob_event_head"] = prob_row

    sv_df = pd.DataFrame(sv_rows)
    atomic_write_csv(sv_df, out_dir / "wind10m_strong_and_vector.csv")

    # Strictly segregated 2.0m Research AWS wind appendix
    aws_df, aws_meta = _build_aws_2m_appendix_tp08(m_l0)
    atomic_write_csv(aws_df, out_dir / "wind10m_aws_2m_appendix.csv")

    # Quantile audit
    quantile_audit: dict[str, Any] = {}
    for coh in ("test_core_27yr", "winter_core", "holdout_core"):
        qm = cmasks[coh] & np.isfinite(obs_all) & np.isfinite(c0["y_hat"])
        quantile_audit[coh] = {
            **interval_coverage_and_width(obs_all[qm], c0["q10"][qm], c0["q90"][qm]),
            "pinball_q10": pinball_loss(obs_all[qm], c0["q10"][qm], 0.10),
            "pinball_q50": pinball_loss(obs_all[qm], c0["q50"][qm], 0.50),
            "pinball_q90": pinball_loss(obs_all[qm], c0["q90"][qm], 0.90),
        }

    # Export §7 pk_contract v1 Parquet (test_core_27yr frozen_existing + holdout_core frozen_cold)
    pk_frames: list[pd.DataFrame] = []
    for coh, reg in (("test_core_27yr", "frozen_existing"), ("holdout_core", "frozen_cold")):
        pmask = cmasks[coh] & np.isfinite(obs_all) & np.isfinite(c0["y_hat"]) & np.isfinite(c14["y_hat"])
        sub_p = df_panel.loc[pmask]
        sub_b = b_df.loc[pmask]
        n_mod = np.isfinite(extract_wind_model_matrices(sub_p)[0]).sum(axis=1)
        qc_arr = (
            sub_p["obs_wind_qc_flag"].astype(str).to_numpy()
            if "obs_wind_qc_flag" in sub_p.columns
            else np.full(len(sub_p), "OK")
        )
        raw_col_map: dict[str, Any] = {
            "obs_value": obs_all[pmask],
            "obs_available_time": sub_p["obs_wind_avail_utc"].to_numpy(),
            "obs_source": np.full(len(sub_p), "SURFACE_OBS_HOURLY_10M"),
            "obs_qc_flag": qc_arr,
            "n_eff": c0["n_eff"][pmask],
            "n_models_avail": n_mod,
            "pred_raw_aifs": sub_b["raw_aifs"].to_numpy(),
            "pred_raw_ifs": sub_b["raw_ifs"].to_numpy(),
            "pred_raw_gfs": sub_b["raw_gfs"].to_numpy(),
            "pred_tp07": pred_m3[pmask] if pred_m3 is not None else None,
            "pred_fair_cal_aifs_lag14": sub_b["fair_lag14_aifs"].to_numpy(),
            "pred_fair_cal_ifs_lag14": sub_b["fair_lag14_ifs"].to_numpy(),
            "pred_fair_cal_gfs_lag14": sub_b["fair_lag14_gfs"].to_numpy(),
            "pred_t4b_lag14": sub_b["t4b_lag14"].to_numpy(),
            "pred_fair_cal_aifs_lag0": sub_b["fair_lag0_aifs"].to_numpy(),
            "pred_fair_cal_ifs_lag0": sub_b["fair_lag0_ifs"].to_numpy(),
            "pred_fair_cal_gfs_lag0": sub_b["fair_lag0_gfs"].to_numpy(),
            "pred_t4b_lag0": sub_b["t4b_lag0"].to_numpy(),
            "pred_tp08": c0["y_hat"][pmask],
            "pred_tp08_lag14": c14["y_hat"][pmask],
            "pred_tp08_cold": c0["y_cold"][pmask],
            "pred_tp08_q10": c0["q10"][pmask],
            "pred_tp08_q90": c0["q90"][pmask],
            "pred_tp08_p_ge6": c0["p_ge6"][pmask],
        }
        col_map: dict[str, Any] = {}
        for k_c, v_c in raw_col_map.items():
            if k_c.startswith("pred_") and v_c is not None:
                arr = np.asarray(v_c, dtype=np.float64)
                col_map[k_c] = arr if np.isfinite(arr).all() else None
            else:
                col_map[k_c] = v_c
        pk_frames.append(
            build_pk_contract_frame(
                sub_p, target_var="wind10m", rubric="ext_12_168", cohort=coh,
                eval_regime=reg, availability_track="operational_verified",
                history_policy="causal_lag0", column_map=col_map,
            )
        )
    pk_all = pd.concat(pk_frames, ignore_index=True)
    pk_path = out_dir / "pk_slots" / "tp08_extvars_wind10m_pk_v1.parquet"
    atomic_write_parquet(pk_all, pk_path)

    # Live AL-01 & AL-02 (lag=0) production canaries
    can_slice = df_panel.iloc[::40].reset_index(drop=True)
    c_al01 = perturb_holdout_and_aws(
        can_slice,
        lambda d: pd.DataFrame({"w": m_l0.predict(d)}),
        target_cols=["w"], obs_col="obs_wind_ms", canary_id="TP08-WIND-AL-01-HOLDOUT",
    )
    c_al01.raise_if_failed()
    c_al02 = run_lag0_future_causality_canary(
        can_slice,
        lambda d: pd.DataFrame({"w": m_l0.predict(d)}),
        t_cut="2025-11-15T00:00:00Z", target_cols=["w"],
        obs_col="obs_wind_ms", avail_col="obs_wind_avail_utc",
        canary_id="TP08-WIND-AL-02-LAG0",
    )
    c_al02.raise_if_failed()

    ro_ver = assert_readonly_intact(before_snapshot=ro_before, include_v10_full_hash=False)

    # Concise headline metrics
    headline: dict[str, Any] = {}
    for coh in ("test_core_27yr", "winter_core", "holdout_core", "winter_holdout"):
        sub_h = h2h_df[
            (h2h_df["cohort"] == coh)
            & (h2h_df["cycle_slice"] == "00Z_plus_12Z")
            & (h2h_df["lead_slice"] == "all_12_168h")
        ]
        if sub_h.empty:
            continue
        by_m = {r["method_id"]: r for r in sub_h.to_dict(orient="records")}
        headline[coh] = {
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
        "schema_version": "tp08_extvars_wind10m_summary_v1",
        "generated_utc": utc_now_ns(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": current_peak_rss_mib(),
        "reload_max_abs_diff": reload_diff,
        "tau_6_lag0": float(m_l0.tau_6),
        "tau_6_lag14": float(m_l14.tau_6),
        "fit_summary_lag0": m_l0.fit_summary_,
        "fit_summary_lag14": m_l14.fit_summary_,
        "headline_metrics": headline,
        "strong_wind_summary": strong_summary,
        "quantile_audit": quantile_audit,
        "aws_2m_appendix_meta": aws_meta,
        "pk_contract_parquet": str(pk_path),
        "pk_contract_rows": int(len(pk_all)),
        "canaries": {
            "AL-01_holdout_aws": c_al01.to_dict(),
            "AL-02_wind_lag0_future": c_al02.to_dict(),
        },
        "readonly_verification": {
            "groups_verified": int(ro_ver["groups_verified"]),
            "before_digest": str(ro_ver["before_digest"]),
            "after_digest": str(ro_ver["after_digest"]),
            "zero_mutations_detected": True,
        },
    }
    atomic_write_json(summary, out_dir / "wind10m_summary.json")

    # Write top-level recursive SHA256SUMS over the entire frozen deliverable tree
    sums_path = out_dir / "SHA256SUMS"
    all_files = sorted(
        (
            p for p in out_dir.rglob("*")
            if p.is_file()
            and p.resolve() != sums_path.resolve()
            and "__pycache__" not in p.parts
            and not p.name.endswith(".pyc")
            and "_stage_ckpt" not in p.parts
        ),
        key=lambda x: x.relative_to(out_dir).as_posix(),
    )
    write_dir_sha256sums(out_dir, all_files, out_path=sums_path)
    print(f"[Final-Wind/Eval] COMPLETE in {summary['runtime_seconds']}s, peak_rss={summary['peak_rss_mb']} MiB.", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TP-0.8 Frozen 5-Seed Wind10m Training & One-Shot Blind Eval")
    parser.add_argument(
        "--stage",
        choices=("fit_cold", "fit_hist_lag0", "fit_hist_lag14", "eval"),
        required=True,
    )
    parser.add_argument("--out-dir", type=Path, default=TP08_FROZEN_DIR)
    args = parser.parse_args(argv)

    enforce_pure_cpu(max_threads=2)
    ckpt_dir = args.out_dir.parent / "_wind_stage_ckpt"

    if args.stage == "fit_cold":
        df_dev, _ = load_clean_wind10m_panel(dev_only=True, allow_val=False)
        mdl = TP08WindDualHeadModel(make_frozen_wind_config("causal_lag0"))
        mdl.fit_cold_stage(df_dev, ckpt_dir, obs_col="obs_wind_ms")
        return

    if args.stage in ("fit_hist_lag0", "fit_hist_lag14"):
        hpol: Literal["causal_lag0", "causal_lag14"] = "causal_lag0" if args.stage == "fit_hist_lag0" else "causal_lag14"
        # Update config history_policy inside cold_stage_meta for Stage 2 cleanly without mutating cold boosters!
        meta_p = ckpt_dir / "cold_stage_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["config"]["history_policy"] = hpol
        atomic_write_json(meta, meta_p)
        df_dev, _ = load_clean_wind10m_panel(dev_only=True, allow_val=False)
        mdl = TP08WindDualHeadModel.fit_hist_stage(df_dev, ckpt_dir, obs_col="obs_wind_ms")
        bdir = args.out_dir / "tp08_ext_wind10m" / hpol
        mdl.save(bdir)
        verify_bundle_sha256sums(bdir, require_complete_dir=True)
        rel = TP08WindDualHeadModel.load(bdir, verify_sha256=True)
        chk = df_dev.iloc[:2000].reset_index(drop=True)
        p1 = mdl.predict_components(chk, force_cold_start=True)["y_hat"]
        p2 = rel.predict_components(chk, force_cold_start=True)["y_hat"]
        assert np.array_equal(np.isnan(p1), np.isnan(p2))
        fin = np.isfinite(p1) & np.isfinite(p2)
        assert fin.any(), f"Vacuous all-NaN wind reload check for {hpol}"
        diff = float(np.max(np.abs(p1[fin] - p2[fin])))
        assert diff == 0.0, f"Reload diff={diff}"
        print(f"[Final-Wind] Saved & verified {bdir} (reload_diff={diff}, tau_6={mdl.tau_6:.4f}).", flush=True)
        return

    res = run_wind_eval_stage(args.out_dir)
    print("\n=== FINAL WIND10M HEADLINE ===")
    for coh, cv in res["headline_metrics"].items():
        ms = cv["methods"]
        m3_s = f" M3={ms['tp07_ext_m3']['mae_cell']:.4f}" if "tp07_ext_m3" in ms else ""
        st = res["strong_wind_summary"].get(coh, {})
        csi_p = st.get("tp08_prob_event_head", {}).get("csi", float("nan"))
        csi_t4 = st.get("t4b_leg_lag0", {}).get("csi", float("nan"))
        print(
            f"  {coh:16s} (n={cv['n_rows']:5d}): TP08={ms['tp08_ext_wind10m']['mae_cell']:.4f} "
            f"TP08_l14={ms['tp08_ext_wind10m_lag14']['mae_cell']:.4f} "
            f"T4b_l0={ms['t4b_lag0']['mae_cell']:.4f} (gain={ms['t4b_lag0']['gain_tp08_vs_method']:+.4f} "
            f"[{ms['t4b_lag0']['ci_lo']:+.4f},{ms['t4b_lag0']['ci_hi']:+.4f}]) "
            f"T4b_leg_l14={ms['t4b_leg_lag14']['mae_cell']:.4f}{m3_s} | prob_CSI={csi_p:.4f} vs T4b_CSI={csi_t4:.4f}"
        )


if __name__ == "__main__":
    main()
