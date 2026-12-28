"""Staged, checkpointed internal-CV ablation runner (`W-P0..W-P4` & `W00..W06`) for TP-0.8 10m Wind.

STRICT ANTI-LEAKAGE GUARANTEE:
- Loads ONLY `dev_only=True` (`train` < 2024-06-28 + `val` 2024-07-15..2025-06-30; ZERO `test`,
  ZERO `holdout_test`, ZERO `research_aws`).
- Fits ALL priors, ColdHeads, HistHeads, EventHeads, Platt calibrators, and `tau_6` strictly inside
  `train_fit` (zero `val_core` early stopping!).
- Evaluates both overall cell-weighted MAE AND strong-wind (`obs >= 6.0 m/s`) MAE + deterministic
  (`v_hat >= 6`) & probabilistic (`p_ge6 >= tau_6`) POD / FAR / CSI against apples-to-apples
  `fair_cal` and `t4b` baselines using the exact same `obs_latency_h=3`!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tp07.data.history import compute_ewma_history
from tp07_eval.ext_vars.wind_model import extract_wind_model_matrices
from tp08_extvars.anti_leakage import assert_no_holdout_aws_or_test_in_dev
from tp08_extvars.config import (
    TP06_PRIOR_WEIGHTS,
    TP08_ABLATIONS_DIR,
    atomic_write_csv,
    atomic_write_json,
    enforce_pure_cpu,
    to_utc_ns,
)
from tp08_extvars.cv_eval import build_dev_val_cohorts, build_train_oof_cohorts, score_dev_slice
from tp08_extvars.data_loaders import load_clean_wind10m_panel
from tp08_extvars.pk_contract import interval_coverage_and_width, pinball_loss
from tp08_extvars.wind_model import TP08WindConfig, TP08WindDualHeadModel, wind_train_fit
from tp08_extvars.wind_prior import TP08WindPrior, TP08WindPriorConfig, weighted_mean


def compute_event_metrics(obs: np.ndarray, alert_mask: np.ndarray, threshold: float = 6.0) -> dict[str, Any]:
    fin = np.isfinite(obs)
    o = obs[fin] >= threshold
    a = np.asarray(alert_mask, dtype=bool)[fin]
    hits = int(np.sum(o & a))
    misses = int(np.sum(o & (~a)))
    fa = int(np.sum((~o) & a))
    pod = float(hits / (hits + misses)) if (hits + misses) > 0 else float("nan")
    far = float(fa / (hits + fa)) if (hits + fa) > 0 else float("nan")
    csi = float(hits / (hits + misses + fa)) if (hits + misses + fa) > 0 else float("nan")
    return {"hits": hits, "misses": misses, "false_alarms": fa, "pod": pod, "far": far, "csi": csi}


def compute_dev_wind_baselines(
    df_dev: pd.DataFrame,
    *,
    prior_mode: str = "piecewise_v4",
    obs_latency_h: int = 3,
) -> pd.DataFrame:
    """Compute apples-to-apples `T2`, `fair_cal` (`lag=0` & `lag=14`, `max_window=56`), and `T4b` wind baselines."""
    tr_df = wind_train_fit(df_dev, "obs_wind_ms")
    prior = TP08WindPrior(TP08WindPriorConfig(prior_mode=prior_mode)).fit(tr_df, obs_col="obs_wind_ms")
    raw_all, dz_all = extract_wind_model_matrices(df_dev)
    _, adj_all, _, _ = prior.apply_prior_arrays(df_dev, raw_all, dz_all)

    out = pd.DataFrame(index=df_dev.index)
    out["prior_ifs"] = adj_all[:, 0]
    out["prior_aifs"] = adj_all[:, 1]
    out["prior_gfs"] = adj_all[:, 2]

    # Exact same causal `obs_latency_h` as TP08WindDualHeadModel!
    init_adj = to_utc_ns(df_dev["forecast_init_time"]) - pd.Timedelta(hours=obs_latency_h)
    work = pd.DataFrame(
        {
            "station_id": df_dev["station_id"].astype(str).to_numpy(),
            "forecast_valid_time": to_utc_ns(df_dev["forecast_valid_time"]).array,
            "forecast_init_time": init_adj.array,
            "forecast_lead_hours": pd.to_numeric(df_dev["forecast_lead_hours"], errors="coerce").to_numpy(dtype=np.float64),
            "obs": pd.to_numeric(df_dev["obs_wind_ms"], errors="coerce").to_numpy(dtype=np.float64),
            "prior_ifs": out["prior_ifs"].to_numpy(dtype=np.float64),
            "prior_aifs": out["prior_aifs"].to_numpy(dtype=np.float64),
            "prior_gfs": out["prior_gfs"].to_numpy(dtype=np.float64),
        },
        index=df_dev.index,
    )
    wi, wa, wg = float(TP06_PRIOR_WEIGHTS["IFS"]), float(TP06_PRIOR_WEIGHTS["AIFS"]), float(TP06_PRIOR_WEIGHTS["GFS"])
    for tag, lag in (("lag14", 14), ("lag0", 0)):
        ew = compute_ewma_history(
            work, ["prior_ifs", "prior_aifs", "prior_gfs"], obs_col="obs",
            half_life_days=21.0, lag_days=lag, max_window_days=56, err_clip=15.0,
            alpha_k=3.0, conf_k=8.0, dedup_policy="mean", separate_valid_hours=True,
            auto_lock_holdout_and_aws=True,
        )
        for j, nm in enumerate(("ifs", "aifs", "gfs")):
            pa = out[f"prior_{nm}"].to_numpy(dtype=np.float64)
            b, a, ne = ew["ewma_bias"][:, j], ew["alpha"][:, j], ew["n_eff"][:, j]
            ok = np.isfinite(ne) & (ne > 0.0) & np.isfinite(b)
            out[f"fair_{tag}_{nm}"] = np.where(np.isfinite(pa), np.where(ok, np.maximum(0.0, pa - a * b), pa), np.nan)
        out[f"t4_ig_{tag}"] = (wi * out[f"fair_{tag}_ifs"] + wg * out[f"fair_{tag}_gfs"]) / (wi + wg)
        out[f"t4b_big3_{tag}"] = (wi * out[f"fair_{tag}_ifs"] + wa * out[f"fair_{tag}_aifs"] + wg * out[f"fair_{tag}_gfs"]) / (wi + wa + wg)
        mat = np.column_stack([out[f"fair_{tag}_ifs"], out[f"fair_{tag}_aifs"], out[f"fair_{tag}_gfs"]])
        out[f"t4b_avail_{tag}"] = weighted_mean(mat, np.array([wi, wa, wg]))
    return out


def run_prior_screen(df_dev: pd.DataFrame, val_cohorts: dict[str, np.ndarray], out_dir: Path) -> pd.DataFrame:
    """Fast `W-P0..W-P2` prior screening (legacy_linear vs high_amin_linear vs piecewise_v4) on dev val."""
    tr_df = wind_train_fit(df_dev, "obs_wind_ms")
    raw_all, dz_all = extract_wind_model_matrices(df_dev)
    obs_all = pd.to_numeric(df_dev["obs_wind_ms"], errors="coerce").to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for tag, mode in (("W-P0_legacy_linear", "legacy_linear"), ("W-P1_high_amin", "high_amin_linear"), ("W-P2_piecewise_v4", "piecewise_v4")):
        t0 = time.perf_counter()
        pr = TP08WindPrior(TP08WindPriorConfig(prior_mode=mode)).fit(tr_df, obs_col="obs_wind_ms")
        y_pr, _, _, _ = pr.apply_prior_arrays(df_dev, raw_all, dz_all)
        base = compute_dev_wind_baselines(df_dev, prior_mode=mode, obs_latency_h=3)
        eval_df = pd.concat([df_dev[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "split", "obs_wind_ms"]], base], axis=1)
        eval_df["y_prior"] = y_pr
        for cname in ("val_core_27yr", "val_winter_27yr", "val_big3_27yr"):
            cm = val_cohorts[cname]
            sc = score_dev_slice(
                eval_df.loc[cm], method_cols=["y_prior", "t4b_avail_lag0"], candidate_col="t4b_avail_lag0",
                obs_col="obs_wind_ms", intersection_id=f"{tag}_{cname}", draws=0,
            )
            sub_m = cm & np.isfinite(obs_all) & np.isfinite(y_pr) & np.isfinite(eval_df["t4b_avail_lag0"].to_numpy())
            st_m = sub_m & (obs_all >= 6.0)
            mae_ge6_pr = float(np.mean(np.abs(y_pr[st_m] - obs_all[st_m]))) if st_m.any() else float("nan")
            mae_ge6_t4 = float(np.mean(np.abs(eval_df["t4b_avail_lag0"].to_numpy()[st_m] - obs_all[st_m]))) if st_m.any() else float("nan")
            ev_t4 = compute_event_metrics(obs_all[sub_m], eval_df["t4b_avail_lag0"].to_numpy()[sub_m] >= 6.0)
            rows.append(
                {
                    "prior_id": tag,
                    "cohort": cname,
                    "prior_mae_cell": sc["methods"]["y_prior"]["mae_cell"],
                    "t4b_lag0_mae_cell": sc["methods"]["t4b_avail_lag0"]["mae_cell"],
                    "prior_ge6_mae_row": mae_ge6_pr,
                    "t4b_lag0_ge6_mae_row": mae_ge6_t4,
                    "t4b_det_pod": ev_t4["pod"],
                    "t4b_det_far": ev_t4["far"],
                    "t4b_det_csi": ev_t4["csi"],
                    "fit_sec": round(time.perf_counter() - t0, 1),
                }
            )
        print(f"  [PriorScreen] {tag} done in {time.perf_counter()-t0:.1f}s", flush=True)
    df_p = pd.DataFrame(rows)
    atomic_write_csv(df_p, out_dir / "wind10m_prior_screen.csv")
    return df_p


def build_wind_ablation_specs(seeds: tuple[int, ...]) -> dict[str, dict[str, Any]]:
    """Systematic §5.4 ablation matrix `W01..W06`."""
    common = dict(seeds=seeds, learning_rate=0.07, max_rounds=100, stopping_rounds=18, obs_latency_h=3)
    return {
        "W01_G0_lag14_legacy_prior": {
            "desc": "Fixed Phase B/C protocol (zero val_core ES) + legacy_linear prior + G0 + lag=14",
            "cfg": dict(common, prior_mode="legacy_linear", history_policy="causal_lag14", gate_mode="G0_legacy", target_transform="identity", loss_type="huber", use_vector_features=False, enable_strong_event_head=False),
        },
        "W02_piecewise_v4_G1_lag0": {
            "desc": "Piecewise v*=4 prior + G1 protected strong baseline + causal lag=0 (no vec)",
            "cfg": dict(common, prior_mode="piecewise_v4", history_policy="causal_lag0", gate_mode="G1_protected", target_transform="identity", loss_type="huber", use_vector_features=False, enable_strong_event_head=False),
        },
        "W03_G2_direct_lag0": {
            "desc": "Piecewise v*=4 prior + G2 direct calibrated anchor + causal lag=0 + vectors",
            "cfg": dict(common, prior_mode="piecewise_v4", history_policy="causal_lag0", gate_mode="G2_direct_anchor", target_transform="identity", loss_type="huber", use_vector_features=True, enable_strong_event_head=True),
        },
        "W04a_l1_loss": {
            "desc": "Piecewise v*=4 + G1 + lag=0 + L1 loss + vectors + event head",
            "cfg": dict(common, prior_mode="piecewise_v4", history_policy="causal_lag0", gate_mode="G1_protected", target_transform="identity", loss_type="l1", use_vector_features=True, enable_strong_event_head=True),
        },
        "W04b_log1p_huber": {
            "desc": "Piecewise v*=4 + G1 + lag=0 + log1p target transform + Huber + vectors + event head",
            "cfg": dict(common, prior_mode="piecewise_v4", history_policy="causal_lag0", gate_mode="G1_protected", target_transform="log1p", loss_type="huber", use_vector_features=True, enable_strong_event_head=True),
        },
        "W04c_sqrt_huber": {
            "desc": "Piecewise v*=4 + G1 + lag=0 + sqrt target transform + Huber + vectors + event head",
            "cfg": dict(common, prior_mode="piecewise_v4", history_policy="causal_lag0", gate_mode="G1_protected", target_transform="sqrt", loss_type="huber", use_vector_features=True, enable_strong_event_head=True),
        },
        "W06_full_piecewise_vec_event": {
            "desc": "Full §5.3 main candidate: piecewise_v4 + G1 + lag=0 + Huber + u10/v10 vectors + decoupled P(v>=6) event head",
            "cfg": dict(common, prior_mode="piecewise_v4", history_policy="causal_lag0", gate_mode="G1_protected", target_transform="identity", loss_type="huber", use_vector_features=True, enable_strong_event_head=True),
        },
        "W07_G2_huber25": {
            "desc": "piecewise_v4 + G2_direct_anchor + lag=0 + Huber(delta=2.5) + u10/v10 vectors + decoupled P(v>=6) event head",
            "cfg": dict(common, prior_mode="piecewise_v4", history_policy="causal_lag0", gate_mode="G2_direct_anchor", target_transform="identity", loss_type="huber", huber_delta=2.5, use_vector_features=True, enable_strong_event_head=True),
        },
    }


def run_single_wind_exp(
    exp_id: str,
    spec: dict[str, Any],
    df_dev: pd.DataFrame,
    baselines_by_prior: dict[str, pd.DataFrame],
    val_cohorts: dict[str, np.ndarray],
    *,
    draws: int = 500,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"[Ablation-Wind] Running {exp_id}: {spec['desc']}", flush=True)
    cfg = TP08WindConfig(**spec["cfg"])
    mdl = TP08WindDualHeadModel(cfg).fit(df_dev, obs_col="obs_wind_ms")
    comp = mdl.predict_components(df_dev, obs_col="obs_wind_ms")
    print(
        f"  {exp_id}: cold_it={mdl.fit_summary_.get('cold_median_iter')}, hist_it={mdl.fit_summary_.get('hist_median_iter')}, "
        f"lambda_c={mdl.lambda_c_}, tau_6={mdl.tau_6:.4f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # Compare against BOTH legacy_linear T4b (M3 prior parity) and piecewise_v4 T4b (same-prior parity)
    base = baselines_by_prior[cfg.prior_mode]
    base_leg = baselines_by_prior["legacy_linear"]

    eval_df = pd.concat(
        [df_dev[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "split", "obs_wind_ms"]], base],
        axis=1,
    )
    eval_df["t4b_leg_avail_lag14"] = base_leg["t4b_avail_lag14"]
    eval_df["t4b_leg_avail_lag0"] = base_leg["t4b_avail_lag0"]
    eval_df["t4b_leg_big3_lag14"] = base_leg["t4b_big3_lag14"]
    eval_df["t4b_leg_big3_lag0"] = base_leg["t4b_big3_lag0"]
    eval_df["tp08_cold"] = comp["y_cold"]
    eval_df["tp08_hat"] = comp["y_hat"]
    eval_df["tp08_B"] = comp["B"]
    eval_df["tp08_p_ge6"] = comp["p_ge6"]

    # Score internal train OOF cold-start
    oof_df = mdl.oof_cold_df_
    oof_masks = build_train_oof_cohorts(oof_df, time_col="forecast_valid_time")
    oof_scores = {
        cname: score_dev_slice(
            oof_df.loc[oof_masks[cname]],
            method_cols=["y_prior_oof", "y_cold_oof"],
            candidate_col="y_cold_oof",
            obs_col="obs_wind_ms",
            intersection_id=f"{exp_id}_{cname}",
            draws=0,
        )
        for cname in ("oof_core27", "oof_core27_djf")
    }

    obs_all = pd.to_numeric(df_dev["obs_wind_ms"], errors="coerce").to_numpy(dtype=np.float64)
    val_scores: dict[str, Any] = {}
    strong_diag: dict[str, Any] = {}
    for cname, mcols in (
        ("val_core_27yr", ["prior_ifs", "prior_gfs", "fair_lag14_ifs", "fair_lag0_ifs", "t4b_leg_avail_lag14", "t4b_leg_avail_lag0", "t4b_avail_lag14", "t4b_avail_lag0", "tp08_cold", "tp08_B", "tp08_hat"]),
        ("val_winter_27yr", ["prior_ifs", "prior_gfs", "fair_lag14_ifs", "fair_lag0_ifs", "t4b_leg_avail_lag14", "t4b_leg_avail_lag0", "t4b_avail_lag14", "t4b_avail_lag0", "tp08_cold", "tp08_B", "tp08_hat"]),
        ("val_big3_27yr", ["prior_aifs", "prior_ifs", "prior_gfs", "fair_lag14_aifs", "fair_lag0_aifs", "fair_lag0_ifs", "t4b_leg_big3_lag14", "t4b_leg_big3_lag0", "t4b_big3_lag14", "t4b_big3_lag0", "tp08_cold", "tp08_B", "tp08_hat"]),
    ):
        cm = val_cohorts[cname]
        val_scores[cname] = score_dev_slice(
            eval_df.loc[cm], method_cols=mcols, candidate_col="tp08_hat",
            obs_col="obs_wind_ms", intersection_id=f"{exp_id}_{cname}", draws=draws,
        )
        t4_ref_col = "t4b_big3_lag0" if cname == "val_big3_27yr" else "t4b_avail_lag0"
        t4_leg_col = "t4b_leg_big3_lag0" if cname == "val_big3_27yr" else "t4b_leg_avail_lag0"
        sub_m = cm & np.isfinite(obs_all) & np.isfinite(comp["y_hat"]) & np.isfinite(eval_df[t4_ref_col].to_numpy())
        st_m = sub_m & (obs_all >= 6.0)
        strong_diag[cname] = {
            "n_strong_ge6": int(np.sum(st_m)),
            "tp08_ge6_mae_row": float(np.mean(np.abs(comp["y_hat"][st_m] - obs_all[st_m]))) if st_m.any() else float("nan"),
            "t4b_same_prior_ge6_mae_row": float(np.mean(np.abs(eval_df[t4_ref_col].to_numpy()[st_m] - obs_all[st_m]))) if st_m.any() else float("nan"),
            "t4b_legacy_prior_ge6_mae_row": float(np.mean(np.abs(eval_df[t4_leg_col].to_numpy()[st_m] - obs_all[st_m]))) if st_m.any() else float("nan"),
            "det_tp08": compute_event_metrics(obs_all[sub_m], comp["y_hat"][sub_m] >= 6.0),
            "prob_tp08": compute_event_metrics(obs_all[sub_m], comp["p_ge6"][sub_m] >= mdl.tau_6),
            "det_t4b_same": compute_event_metrics(obs_all[sub_m], eval_df[t4_ref_col].to_numpy()[sub_m] >= 6.0),
            "det_t4b_legacy": compute_event_metrics(obs_all[sub_m], eval_df[t4_leg_col].to_numpy()[sub_m] >= 6.0),
        }

    vm = val_cohorts["val_core_27yr"] & np.isfinite(obs_all) & np.isfinite(comp["y_hat"])
    q_diag = {
        **interval_coverage_and_width(obs_all[vm], comp["q10"][vm], comp["q90"][vm]),
        "pinball_q10": pinball_loss(obs_all[vm], comp["q10"][vm], 0.10),
        "pinball_q50": pinball_loss(obs_all[vm], comp["q50"][vm], 0.50),
        "pinball_q90": pinball_loss(obs_all[vm], comp["q90"][vm], 0.90),
    }

    res = {
        "exp_id": exp_id,
        "desc": spec["desc"],
        "wall_sec": round(time.perf_counter() - t0, 2),
        "fit_summary": mdl.fit_summary_,
        "oof_scores": oof_scores,
        "val_scores": val_scores,
        "strong_wind_diag": strong_diag,
        "val_core27_quantile_diag": q_diag,
    }
    del mdl, comp, eval_df
    gc.collect()
    return res


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TP-0.8 Wind10m Dev-Only Ablation Runner (W-P0..W-P4 & W01..W06)")
    parser.add_argument("--mode", choices=("prior_screen", "model_ablation", "all"), default="model_ablation")
    parser.add_argument("--exps", type=str, default="all", help="Comma-separated experiment IDs or 'all'")
    parser.add_argument("--seeds", type=str, default="7001")
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=TP08_ABLATIONS_DIR)
    args = parser.parse_args(argv)

    enforce_pure_cpu(max_threads=2)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    print(f"[Ablation-Wind] Loading clean dev-only Wind10m panel (mode={args.mode}, exps={args.exps})...", flush=True)
    df_dev, _ = load_clean_wind10m_panel(dev_only=True, allow_val=True)
    assert_no_holdout_aws_or_test_in_dev(df_dev, allow_val=True, context="run_wind_ablation")

    val_cohorts = build_dev_val_cohorts(
        df_dev, time_col="forecast_valid_time", big3_cols=("w_IFS", "w_AIFS", "w_GFS"), ifs_col="w_IFS"
    )

    if args.mode in ("prior_screen", "all"):
        df_p = run_prior_screen(df_dev, val_cohorts, args.out_dir)
        print("\n=== WIND10M PRIOR SCREEN (W-P0..W-P2) ===")
        print(df_p.to_string(index=False))

    if args.mode in ("model_ablation", "all"):
        all_specs = build_wind_ablation_specs(seeds)
        selected = list(all_specs.keys()) if args.exps == "all" else [e.strip() for e in args.exps.split(",") if e.strip()]
        needed_priors = {"legacy_linear", *{all_specs[e]["cfg"]["prior_mode"] for e in selected}}
        ckpt_dir = args.out_dir / "checkpoints" / "wind10m"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        baselines_by_prior: dict[str, pd.DataFrame] = {}
        for pm in sorted(needed_priors):
            b_cache = ckpt_dir / f"baselines_{pm}.parquet"
            if b_cache.is_file() and not args.force:
                bdf = pd.read_parquet(b_cache)
                if len(bdf) == len(df_dev):
                    bdf.index = df_dev.index
                    baselines_by_prior[pm] = bdf
                    continue
            bdf = compute_dev_wind_baselines(df_dev, prior_mode=pm, obs_latency_h=3)
            from tp08_extvars.config import atomic_write_parquet
            atomic_write_parquet(bdf, b_cache)
            baselines_by_prior[pm] = bdf
        for exp_id in selected:
            ckpt_p = ckpt_dir / f"{exp_id}.json"
            if ckpt_p.is_file() and not args.force:
                print(f"  [Cache hit] {ckpt_p.name}", flush=True)
                continue
            res = run_single_wind_exp(exp_id, all_specs[exp_id], df_dev, baselines_by_prior, val_cohorts, draws=args.draws)
            atomic_write_json(res, ckpt_p)

        all_done = {}
        for p in sorted(ckpt_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            all_done[d["exp_id"]] = d

        rows: list[dict[str, Any]] = []
        for eid, d in all_done.items():
            fs = d["fit_summary"]
            v27 = d["val_scores"]["val_core_27yr"]["methods"]
            vwin = d["val_scores"]["val_winter_27yr"]["methods"]
            vb3 = d["val_scores"]["val_big3_27yr"]["methods"]
            s27 = d["strong_wind_diag"]["val_core_27yr"]
            rows.append(
                {
                    "exp_id": eid,
                    "cold_it": fs.get("cold_median_iter"),
                    "hist_it": fs.get("hist_median_iter"),
                    "lambda_c": fs.get("lambda_c"),
                    "tau_6": fs.get("tau_6"),
                    "oof27_cold_mae": d["oof_scores"]["oof_core27"]["methods"]["y_cold_oof"]["mae_cell"],
                    "val27_tp08_mae": v27["tp08_hat"]["mae_cell"],
                    "val27_t4b_lag0_mae": v27["t4b_avail_lag0"]["mae_cell"],
                    "val27_gain_vs_t4b_lag0": v27["t4b_avail_lag0"]["gain_cand_vs_method"],
                    "val_win_tp08_mae": vwin["tp08_hat"]["mae_cell"],
                    "val_win_t4b_lag0_mae": vwin["t4b_avail_lag0"]["mae_cell"],
                    "val_b3_tp08_mae": vb3["tp08_hat"]["mae_cell"],
                    "val_b3_t4b_lag0_mae": vb3["t4b_big3_lag0"]["mae_cell"],
                    "ge6_tp08_mae": s27["tp08_ge6_mae_row"],
                    "ge6_t4b_leg_mae": s27["t4b_legacy_prior_ge6_mae_row"],
                    "det_csi": s27["det_tp08"]["csi"],
                    "prob_csi": s27["prob_tp08"]["csi"],
                    "prob_pod": s27["prob_tp08"]["pod"],
                    "prob_far": s27["prob_tp08"]["far"],
                    "t4b_leg_csi": s27["det_t4b_legacy"]["csi"],
                    "picp_80": d["val_core27_quantile_diag"]["picp_80"],
                }
            )
        tbl = pd.DataFrame(rows)
        atomic_write_csv(tbl, args.out_dir / "wind10m_ablation_table.csv")
        atomic_write_json({"experiments": all_done}, args.out_dir / "wind10m_ablation_summary.json")
        print("\n=== WIND10M ABLATION TABLE ===")
        print(tbl.to_string(index=False))


if __name__ == "__main__":
    main()
