"""Staged, checkpointed internal-CV ablation runner (`E00..E07`) for TP-0.8 Daily Tmax & Tmin.

STRICT ANTI-LEAKAGE GUARANTEE:
- Loads ONLY `dev_only=True` (`train` < 2024-06-28 + `val` 2024-07-15..2025-06-30; ZERO `test`,
  ZERO `holdout_test`, ZERO `research_aws`).
- Fits ALL priors, ColdHeads, HistHeads, and quantile calibrators strictly inside `train_fit`
  (zero `val_core` early stopping!).
- `val` cohorts (`val_ifs_27yr`, `val_ifs_winter_27yr`, `val_big3_27yr`, `val_big3_low_dtr12`)
  serve purely as untouched cross-model transfer confirmation for selecting the single winning
  configuration before one-shot blind final evaluation.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tp07.data.history import compute_ewma_history
from tp08_extvars.anti_leakage import assert_no_holdout_aws_or_test_in_dev
from tp08_extvars.config import (
    CORE_27_YR_IDS,
    TP06_PRIOR_WEIGHTS,
    TP08_ABLATIONS_DIR,
    atomic_write_csv,
    atomic_write_json,
    enforce_pure_cpu,
    to_utc_ns,
)
from tp08_extvars.cv_eval import build_dev_val_cohorts, build_train_oof_cohorts, score_dev_slice
from tp08_extvars.data_loaders import load_clean_tmax_tmin_panel
from tp08_extvars.pk_contract import interval_coverage_and_width, pinball_loss
from tp08_extvars.tmax_tmin_model import (
    JointMuDtrAdjuster,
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


def _compute_dev_extrema_baselines(
    df_dev: pd.DataFrame,
    *,
    variable: str,
    rubric: str,
) -> pd.DataFrame:
    """Compute apples-to-apples `T2`, `fair_cal` (`lag=0` & `lag=14`, `max_window=56`), and `T4b` baselines."""
    cfg = TP08ExtremaConfig(variable=variable, rubric=rubric)
    tr_df = df_dev.loc[train_fit_mask(df_dev)].reset_index(drop=True)
    prior = TP08ExtremaLapsePrior(
        TP08ExtremaLapsePriorConfig(variable=variable, enable_cold_pool_term=(variable == "tmin"))
    )
    spec = [(f"fc_{variable}{cfg.suffix}_{m}", f"dz_{m}", float(TP06_PRIOR_WEIGHTS[m])) for m in ("IFS", "AIFS", "GFS")]
    prior.fit(tr_df, obs_col=cfg.obs_col, model_spec=spec)

    d6 = Seasonal6hToContOffsetPrior(variable).fit(tr_df) if rubric == "official" else None
    out = pd.DataFrame(index=df_dev.index)
    for m_low, m_code in (("ifs", "IFS"), ("gfs", "GFS"), ("aifs", "AIFS")):
        fc_col = f"fc_{variable}{cfg.suffix}_{m_code}"
        out[f"raw_{m_low}"] = pd.to_numeric(df_dev[fc_col], errors="coerce").to_numpy(dtype=np.float64)
        adj, _ = prior.apply_prior(df_dev, fc_col, f"dz_{m_code}")
        out[f"t2_{m_low}"] = adj
    if rubric == "official" and d6 is not None:
        out["t2_aifs_d6"] = out["t2_aifs"] + d6.predict(df_dev)

    pcols = ["t2_ifs", "t2_gfs", "t2_aifs"] + (["t2_aifs_d6"] if rubric == "official" else [])
    end_ts = to_utc_ns(df_dev["obs_valid_end_utc"])
    avail_ts = to_utc_ns(df_dev[cfg.avail_col])
    ready = np.maximum(end_ts, avail_ts)
    work = pd.DataFrame(
        {
            "station_id": df_dev["station_id"].astype(str).to_numpy(),
            "ready": ready.array,
            "forecast_init_time": to_utc_ns(df_dev["forecast_init_time"]).array,
            "lead_h_end": pd.to_numeric(df_dev["lead_h_end"], errors="coerce").to_numpy(dtype=np.float64),
            "obs": pd.to_numeric(df_dev[cfg.obs_col], errors="coerce").to_numpy(dtype=np.float64),
            **{c: out[c].to_numpy(dtype=np.float64) for c in pcols},
        },
        index=df_dev.index,
    )
    work["ready"] = work["ready"].groupby([work["station_id"], end_ts.array], sort=False).transform("max")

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
        wi, wa, wg = float(TP06_PRIOR_WEIGHTS["IFS"]), float(TP06_PRIOR_WEIGHTS["AIFS"]), float(TP06_PRIOR_WEIGHTS["GFS"])
        out[f"t4_ig_{tag}"] = (wi * out[f"fair_{tag}_ifs"] + wg * out[f"fair_{tag}_gfs"]) / (wi + wg)
        a_key = f"fair_{tag}_aifs_d6" if rubric == "official" else f"fair_{tag}_aifs"
        out[f"t4b_{tag}"] = (wi * out[f"fair_{tag}_ifs"] + wa * out[a_key] + wg * out[f"fair_{tag}_gfs"]) / (wi + wa + wg)
    return out


def build_ablation_specs(seeds: tuple[int, ...]) -> dict[str, dict[str, Any]]:
    """Systematic §5.4 ablation matrix `E01..E07` for Official Tmax & Tmin."""
    base_common = dict(seeds=seeds, max_rounds=120, stopping_rounds=20)
    return {
        "E01_G0_lag14_clean": {
            "desc": "Fixed Phase B/C protocol + clean D6 (no 3 UTC lon proxies), G0_legacy, lag=14",
            "tmax": dict(base_common, history_policy="causal_lag14", gate_mode="G0_legacy", allow_dtr_prior=True, use_trajectories=False, use_extra_aux=False, enable_cold_pool_prior=False, lambda_gfs_align=0.0),
            "tmin": dict(base_common, history_policy="causal_lag14", gate_mode="G0_legacy", allow_dtr_prior=True, use_trajectories=False, use_extra_aux=False, enable_cold_pool_prior=False, lambda_gfs_align=0.0),
        },
        "E03a_G1_lag0_protected": {
            "desc": "G1 protected strong baseline + causal lag=0 + max_window=56 + fixed 84h",
            "tmax": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=True, use_trajectories=False, use_extra_aux=False, enable_cold_pool_prior=False, lambda_gfs_align=0.0),
            "tmin": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=True, use_trajectories=False, use_extra_aux=False, enable_cold_pool_prior=False, lambda_gfs_align=0.0),
        },
        "E03b_G2_lag0_direct": {
            "desc": "G2 direct calibrated anchor + causal lag=0 (eliminates alpha*g double shrinkage)",
            "tmax": dict(base_common, history_policy="causal_lag0", gate_mode="G2_direct_anchor", allow_dtr_prior=False, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=0.0),
            "tmin": dict(base_common, history_policy="causal_lag0", gate_mode="G2_direct_anchor", allow_dtr_prior=True, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=0.0),
        },
        "E04_no_dtr_tmax": {
            "desc": "Drop unconditional dtr_prior free splits on Tmax (G1 + lag=0)",
            "tmax": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=False, use_trajectories=False, use_extra_aux=False, enable_cold_pool_prior=False, lambda_gfs_align=0.0),
            "tmin": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=True, use_trajectories=False, use_extra_aux=False, enable_cold_pool_prior=False, lambda_gfs_align=0.0),
        },
        "E05_traj_extra_aux": {
            "desc": "Add 4-step temperature trajectories + native_minus_syn4 + local D7/D5 aux (G1 + lag=0 + no-dtr Tmax)",
            "tmax": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=False, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=False, lambda_gfs_align=0.0),
            "tmin": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=True, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=False, lambda_gfs_align=0.0),
        },
        "E06_tmin_cold_pool": {
            "desc": "E05 + Tmin independent non-positive cold-air-pooling A_pool <= 0 (G1 + lag=0)",
            "tmax": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=False, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=0.0),
            "tmin": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=True, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=0.0),
        },
        "E06b_gfs_align_05": {
            "desc": "E06 + Pure-NWP GFS->IFS alignment (lambda_gfs_align=0.5)",
            "tmax": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=False, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=0.5),
            "tmin": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=True, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=0.5),
        },
        "E06c_gfs_align_10": {
            "desc": "E06 + Pure-NWP GFS->IFS alignment (lambda_gfs_align=1.0)",
            "tmax": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=False, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=1.0),
            "tmin": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=True, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=1.0),
        },
        "E07_joint_mu_dtr": {
            "desc": "E06 + Stage-2 JointMuDtrAdjuster (mu, softplus(d)) vs independent projection",
            "tmax": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=False, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=0.0),
            "tmin": dict(base_common, history_policy="causal_lag0", gate_mode="G1_protected", allow_dtr_prior=True, use_trajectories=True, use_extra_aux=True, enable_cold_pool_prior=True, lambda_gfs_align=0.0),
            "use_joint_mu_dtr": True,
        },
        "E08_tmax_compact_protected": {
            "desc": "Flagship: Tmax G2_direct_anchor + compact_model_agnostic HistHead + OOF lambda_h 1-SE + multi-scale B; Tmin E06 + multi-scale B",
            "tmax": dict(
                base_common,
                history_policy="causal_lag0",
                gate_mode="G2_direct_anchor",
                lambda_w_dyn=0.8,
                fast_bias_weight=0.30,
                lambda_h_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
                hist_feature_mode="compact_model_agnostic",
                hist_bound_m=0.75,
                allow_dtr_prior=False,
                use_trajectories=True,
                use_extra_aux=True,
                enable_cold_pool_prior=True,
                lambda_gfs_align=0.0,
            ),
            "tmin": dict(
                base_common,
                history_policy="causal_lag0",
                gate_mode="G1_protected",
                lambda_w_dyn=0.7,
                fast_bias_weight=0.25,
                lambda_h_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
                hist_feature_mode="full",
                hist_bound_m=2.5,
                allow_dtr_prior=True,
                use_trajectories=True,
                use_extra_aux=True,
                enable_cold_pool_prior=True,
                lambda_gfs_align=0.0,
            ),
        },
        "E09_flagship": {
            "desc": "Frozen Winner: Tmax G2+compact+OOF_lambda_h+multiscale_B; Tmin E06_cold_pool+G1+full_HistHead(lambda_h=1.0)+multiscale_B",
            "tmax": dict(
                base_common,
                history_policy="causal_lag0",
                gate_mode="G2_direct_anchor",
                lambda_w_dyn=0.8,
                fast_bias_weight=0.30,
                lambda_h_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
                hist_feature_mode="compact_model_agnostic",
                hist_bound_m=0.75,
                allow_dtr_prior=False,
                use_trajectories=True,
                use_extra_aux=True,
                enable_cold_pool_prior=True,
                lambda_gfs_align=0.0,
            ),
            "tmin": dict(
                base_common,
                history_policy="causal_lag0",
                gate_mode="G1_protected",
                lambda_w_dyn=0.7,
                fast_bias_weight=0.25,
                lambda_h_grid=(1.0,),
                hist_feature_mode="full",
                hist_bound_m=2.5,
                allow_dtr_prior=True,
                use_trajectories=True,
                use_extra_aux=True,
                enable_cold_pool_prior=True,
                lambda_gfs_align=0.0,
            ),
        },
    }


def run_single_extrema_exp(
    exp_id: str,
    spec: dict[str, Any],
    df_dev: pd.DataFrame,
    baselines: dict[str, pd.DataFrame],
    val_cohorts: dict[str, np.ndarray],
    *,
    rubric: str = "official",
    draws: int = 500,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"[Ablation-Extrema/{rubric}] Running {exp_id}: {spec['desc']}", flush=True)
    models: dict[str, TP08ExtremaDualHeadModel] = {}
    comps: dict[str, dict[str, np.ndarray]] = {}
    for var in ("tmax", "tmin"):
        cfg = TP08ExtremaConfig(variable=var, rubric=rubric, **spec[var])
        mdl = TP08ExtremaDualHeadModel(cfg).fit(df_dev)
        models[var] = mdl
        comps[var] = mdl.predict_components(df_dev)
        print(
            f"  {exp_id}/{var}: cold_it={mdl.cold_median_iter_}, hist_it={mdl.hist_median_iter_}, "
            f"lambda_c={mdl.lambda_c_}, ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    cold_adj = warm_adj = None
    if spec.get("use_joint_mu_dtr", False):
        tr_idx = df_dev.index[train_fit_mask(df_dev)]
        tr_df = df_dev.loc[tr_idx].copy()
        tr_df["tmax_oof"] = models["tmax"].oof_["y_cold"].reindex(tr_idx)
        tr_df["tmin_oof"] = models["tmin"].oof_["y_cold"].reindex(tr_idx)
        cold_adj = JointMuDtrAdjuster().fit(tr_df, rubric=rubric)
        tr_df["tmax_oof"] = models["tmax"].oof_["y_hat"].reindex(tr_idx)
        tr_df["tmin_oof"] = models["tmin"].oof_["y_hat"].reindex(tr_idx)
        warm_adj = JointMuDtrAdjuster().fit(tr_df, rubric=rubric)

    tx_c, tn_c, proj_rep = joint_components(
        comps["tmax"], comps["tmin"], cold_adjuster=cold_adj, warm_adjuster=warm_adj
    )
    comps_j = {"tmax": tx_c, "tmin": tn_c}

    # Verify strict 0.0% Tmax < Tmin violations across full dev panel
    fin_both_hat = np.isfinite(tx_c["y_hat"]) & np.isfinite(tn_c["y_hat"])
    fin_both_cold = np.isfinite(tx_c["y_cold"]) & np.isfinite(tn_c["y_cold"])
    viol_hat = int(np.sum(tx_c["y_hat"][fin_both_hat] < tn_c["y_hat"][fin_both_hat]))
    viol_cold = int(np.sum(tx_c["y_cold"][fin_both_cold] < tn_c["y_cold"][fin_both_cold]))
    assert viol_hat == 0 and viol_cold == 0, f"Tmax < Tmin violation in {exp_id}: hat={viol_hat}, cold={viol_cold}"

    # Low-DTR (<= 12 C) stratum inside val_big3_27yr (exact E04 diagnostic!)
    obs_tx_c = models["tmax"].config.obs_col
    obs_tn_c = models["tmin"].config.obs_col
    dtr_raw_gfs = pd.to_numeric(df_dev["fc_tmax_GFS"], errors="coerce") - pd.to_numeric(df_dev["fc_tmin_GFS"], errors="coerce")
    low_dtr_mask = val_cohorts["val_big3_27yr"] & (dtr_raw_gfs <= 12.0).to_numpy(dtype=bool)

    result: dict[str, Any] = {
        "exp_id": exp_id,
        "rubric": rubric,
        "desc": spec["desc"],
        "wall_sec": round(time.perf_counter() - t0, 2),
        "joint_projection_report": proj_rep,
        "tmax_lt_tmin_violations_hat": viol_hat,
        "tmax_lt_tmin_violations_cold": viol_cold,
        "variables": {},
    }

    for var in ("tmax", "tmin"):
        mdl = models[var]
        obs_c = mdl.config.obs_col
        cdict = comps_j[var]
        base = baselines[var]

        # Score internal train OOF (cold spatial & warm temporal)
        tr_sub = df_dev.loc[train_fit_mask(df_dev)].copy()
        tr_sub["y_prior_oof"] = mdl.oof_["y_prior_oof"].reindex(tr_sub.index)
        tr_sub["y_cold_oof"] = mdl.oof_["y_cold"].reindex(tr_sub.index)
        tr_sub["y_hat_oof"] = mdl.oof_["y_hat"].reindex(tr_sub.index)
        oof_masks = build_train_oof_cohorts(tr_sub, time_col="target_date_utc")
        oof_scores = {
            cname: score_dev_slice(
                tr_sub.loc[oof_masks[cname]],
                method_cols=["y_prior_oof", "y_cold_oof"],
                candidate_col="y_cold_oof",
                obs_col=obs_c,
                lead_col="lead_h_end",
                valid_col="obs_valid_end_utc",
                intersection_id=f"{exp_id}_{var}_{cname}",
                draws=0,
            )
            for cname in ("oof_core27", "oof_core27_djf")
        }
        warm_oof_m = oof_masks["oof_core27"] & tr_sub["y_hat_oof"].notna().to_numpy()
        if warm_oof_m.any():
            oof_scores["oof_warm_core27"] = score_dev_slice(
                tr_sub.loc[warm_oof_m],
                method_cols=["y_prior_oof", "y_cold_oof", "y_hat_oof"],
                candidate_col="y_hat_oof",
                obs_col=obs_c,
                lead_col="lead_h_end",
                valid_col="obs_valid_end_utc",
                intersection_id=f"{exp_id}_{var}_oof_warm_core27",
                draws=0,
            )

        # Score untouched val confirmation cohorts
        eval_df = pd.concat(
            [df_dev[["station_id", "forecast_init_time", "obs_valid_end_utc", "lead_h_end", "split", obs_c]], base],
            axis=1,
        )
        eval_df["tp08_cold"] = cdict["y_cold"]
        eval_df["tp08_hat"] = cdict["y_hat"]
        eval_df["tp08_B"] = cdict["B"]

        val_scores: dict[str, Any] = {}
        val_plan = [
            ("val_ifs_27yr", val_cohorts["val_ifs_27yr"], ["t2_ifs", "t2_gfs", "fair_lag14_ifs", "fair_lag0_ifs", "t4_ig_lag14", "t4_ig_lag0", "tp08_cold", "tp08_B", "tp08_hat"]),
            ("val_ifs_winter_27yr", val_cohorts["val_ifs_winter_27yr"], ["t2_ifs", "t2_gfs", "fair_lag14_ifs", "fair_lag0_ifs", "t4_ig_lag14", "t4_ig_lag0", "tp08_cold", "tp08_B", "tp08_hat"]),
            ("val_big3_27yr", val_cohorts["val_big3_27yr"], ["t2_ifs", "t2_aifs", "fair_lag14_aifs", "fair_lag0_aifs", "fair_lag0_ifs", "t4b_lag14", "t4b_lag0", "tp08_cold", "tp08_B", "tp08_hat"] + (["t2_aifs_d6"] if rubric == "official" else [])),
            ("val_big3_low_dtr12", low_dtr_mask, ["t2_ifs", "fair_lag0_aifs", "t4b_lag0", "tp08_cold", "tp08_hat"]),
        ]
        for cname, cmask, mcols in val_plan:
            val_scores[cname] = score_dev_slice(
                eval_df.loc[cmask],
                method_cols=mcols,
                candidate_col="tp08_hat",
                obs_col=obs_c,
                lead_col="lead_h_end",
                valid_col="obs_valid_end_utc",
                intersection_id=f"{exp_id}_{var}_{cname}",
                draws=draws,
            )

        # Quantile coverage & pinball loss on val_big3_27yr
        vm = val_cohorts["val_big3_27yr"] & df_dev[obs_c].notna().to_numpy()
        y_v = pd.to_numeric(df_dev.loc[vm, obs_c], errors="coerce").to_numpy(dtype=np.float64)
        q_diag = {
            **interval_coverage_and_width(y_v, cdict["q10"][vm], cdict["q90"][vm]),
            "pinball_q10": pinball_loss(y_v, cdict["q10"][vm], 0.10),
            "pinball_q50": pinball_loss(y_v, cdict["q50"][vm], 0.50),
            "pinball_q90": pinball_loss(y_v, cdict["q90"][vm], 0.90),
        }

        result["variables"][var] = {
            "fit_summary": mdl.fit_summary_,
            "oof_scores": oof_scores,
            "val_scores": val_scores,
            "val_big3_quantile_diag": q_diag,
        }
        del eval_df, tr_sub

    del models, comps, comps_j
    gc.collect()
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TP-0.8 Extrema Dev-Only Ablation Runner (E01..E07)")
    parser.add_argument("--rubric", choices=("official", "synoptic4"), default="official")
    parser.add_argument("--exps", type=str, default="all", help="Comma-separated experiment IDs or 'all'")
    parser.add_argument("--seeds", type=str, default="7001", help="Comma-separated seeds (default 7001 for fast screening)")
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=TP08_ABLATIONS_DIR)
    args = parser.parse_args(argv)

    enforce_pure_cpu(max_threads=2)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    all_specs = build_ablation_specs(seeds)
    selected = list(all_specs.keys()) if args.exps == "all" else [e.strip() for e in args.exps.split(",") if e.strip()]

    print(f"[Ablation-Extrema] Loading clean dev-only panel (rubric={args.rubric}, exps={selected})...", flush=True)
    df_dev, _ = load_clean_tmax_tmin_panel(include_extra_aux=True, include_trajectories=True, dev_only=True, allow_val=True)
    assert_no_holdout_aws_or_test_in_dev(df_dev, allow_val=True, context="run_tmax_tmin_ablation")

    val_cohorts = build_dev_val_cohorts(
        df_dev,
        time_col="target_date_utc",
        big3_cols=("fc_tmax_IFS", "fc_tmax_AIFS", "fc_tmax_GFS") if args.rubric == "official" else ("fc_tmax4_IFS", "fc_tmax4_AIFS", "fc_tmax4_GFS"),
        ifs_col="fc_tmax_IFS" if args.rubric == "official" else "fc_tmax4_IFS",
    )
    baselines = {
        var: _compute_dev_extrema_baselines(df_dev, variable=var, rubric=args.rubric)
        for var in ("tmax", "tmin")
    }

    ckpt_dir = args.out_dir / "checkpoints" / f"extrema_{args.rubric}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for exp_id in selected:
        ckpt_p = ckpt_dir / f"{exp_id}.json"
        if ckpt_p.is_file() and not args.force:
            print(f"  [Cache hit] Loading {ckpt_p.name}", flush=True)
            results[exp_id] = json.loads(ckpt_p.read_text(encoding="utf-8"))
        else:
            res = run_single_extrema_exp(
                exp_id, all_specs[exp_id], df_dev, baselines, val_cohorts, rubric=args.rubric, draws=args.draws
            )
            atomic_write_json(res, ckpt_p)
            results[exp_id] = res

    # Also gather all existing checkpoints for a unified comparison table
    all_done: dict[str, Any] = {}
    for p in sorted(ckpt_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        all_done[d["exp_id"]] = d

    rows: list[dict[str, Any]] = []
    for eid, d in all_done.items():
        for var in ("tmax", "tmin"):
            vd = d["variables"][var]
            fs = vd["fit_summary"]
            v_ifs = vd["val_scores"]["val_ifs_27yr"]["methods"]
            v_win = vd["val_scores"]["val_ifs_winter_27yr"]["methods"]
            v_b3 = vd["val_scores"]["val_big3_27yr"]["methods"]
            v_dtr = vd["val_scores"]["val_big3_low_dtr12"]["methods"]
            rows.append(
                {
                    "exp_id": eid,
                    "variable": var,
                    "rubric": args.rubric,
                    "cold_it": fs["cold_median_iter"],
                    "hist_it": fs["hist_median_iter"],
                    "lambda_c": fs["lambda_c"],
                    "oof27_cold_mae": vd["oof_scores"]["oof_core27"]["methods"]["y_cold_oof"]["mae_cell"],
                    "oof27_djf_cold_mae": vd["oof_scores"]["oof_core27_djf"]["methods"]["y_cold_oof"]["mae_cell"],
                    "val_ifs_tp08_mae": v_ifs["tp08_hat"]["mae_cell"],
                    "val_ifs_t4ig_lag0_mae": v_ifs["t4_ig_lag0"]["mae_cell"],
                    "val_ifs_cold_mae": v_ifs["tp08_cold"]["mae_cell"],
                    "val_ifs_cold_bias": v_ifs["tp08_cold"]["bias_cell"],
                    "val_win_tp08_mae": v_win["tp08_hat"]["mae_cell"],
                    "val_win_t4ig_lag0_mae": v_win["t4_ig_lag0"]["mae_cell"],
                    "val_big3_tp08_mae": v_b3["tp08_hat"]["mae_cell"],
                    "val_big3_t4b_lag0_mae": v_b3["t4b_lag0"]["mae_cell"],
                    "val_big3_gain_vs_t4b_lag0": v_b3["t4b_lag0"]["gain_cand_vs_method"],
                    "val_big3_cold_mae": v_b3["tp08_cold"]["mae_cell"],
                    "val_big3_cold_bias": v_b3["tp08_cold"]["bias_cell"],
                    "val_low_dtr12_tp08_mae": v_dtr["tp08_hat"]["mae_cell"],
                    "val_low_dtr12_t4b_lag0_mae": v_dtr["t4b_lag0"]["mae_cell"],
                    "val_low_dtr12_cold_bias": v_dtr["tp08_cold"]["bias_cell"],
                    "picp_80": vd["val_big3_quantile_diag"]["picp_80"],
                }
            )
    tbl = pd.DataFrame(rows)
    atomic_write_csv(tbl, args.out_dir / f"tmax_tmin_{args.rubric}_ablation_table.csv")
    atomic_write_json({"rubric": args.rubric, "experiments": all_done}, args.out_dir / f"tmax_tmin_{args.rubric}_ablation_summary.json")

    print("\n=== TMAX/TMIN ABLATION TABLE ===")
    print(tbl.to_string(index=False))


if __name__ == "__main__":
    main()
