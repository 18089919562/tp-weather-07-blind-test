"""Strict internal `val`-only CV evaluator for Extended T2m (`00Z+12Z × 12–168h` & 4-Phase `6/18h` T10).

HARD SCIENTIFIC RED LINE:
- NEVER touches `test`, `holdout_test` (`HOLDOUT_9_IDS`), or `RESEARCH_AWS_30_IDS`!
- Explicit `forecast_valid_time < 2024-06-28T00:00:00Z` cutoff (`TRAIN_END_EXCLUSIVE_UTC`).
- Evaluates strictly on `val` (`2024-07-15..2025-06-30`) non-holdout stations with `separate_valid_hours=True`
  against BOTH `lag=14d` and `lag=0/56d` fair single-model (`AIFS/IFS/GFS`) and zero-ML (`T4b/T4c`) baselines.
"""

from __future__ import annotations

import gc
import time
from typing import Any

import numpy as np
import pandas as pd

from tp08_t2m.anti_leakage import TRAIN_END_EXCLUSIVE_UTC, assert_no_holdout_or_aws_or_test
from tp08_t2m.cache_enrichment import enrich_wide_with_local_v11_cache
from tp08_t2m.constants import (
    EXT_INIT_CYCLES,
    EXT_LEADS,
    LEAD_BUCKETS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp08_t2m.data_loader import (
    load_appendix_6_18h_wide,
    load_operational_wide,
    operational_cohort_masks,
)
from tp08_t2m.dual_head import ModelConfig, TP08DualHeadModel
from tp08_t2m.history import compute_single_model_t3a, compute_zero_ml_t4_baselines
from tp08_t2m.prior import AdaptiveLapseConfig, AdaptiveLapsePrior, extract_model_matrices
from tp08_t2m.runtime import to_utc_ns
from tp08_t2m.scoring import score_panel


def load_internal_ext_panels(
    *,
    include_d7_gfs: bool = True,
    include_d5_snow_lst: bool = True,
    enrich_local_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load strictly internal (`train` + `val` ONLY, zero test/holdout/AWS) Extended 12-168h & 6/18h panels."""
    wide_main = load_operational_wide(
        init_cycles=EXT_INIT_CYCLES,
        leads=EXT_LEADS,
        splits=("train", "val"),
        include_d6=True,
        include_d8_detrended=False,
        include_d7_gfs=include_d7_gfs,
        include_d5_snow_lst=include_d5_snow_lst,
        include_d7_circ_igra=False,
    )
    assert_no_holdout_or_aws_or_test(wide_main, label="ext_main_cv", forbid_test_split=True)

    wide_618 = load_appendix_6_18h_wide(
        include_all_inits_for_ewma=True,
        splits=("train", "val"),
    )
    assert_no_holdout_or_aws_or_test(wide_618, label="ext_618_cv", forbid_test_split=True)

    if enrich_local_cache:
        wide_main = enrich_wide_with_local_v11_cache(wide_main)
        wide_618 = enrich_wide_with_local_v11_cache(wide_618)

    return wide_main, wide_618


def compute_ext_fair_baselines(
    wide_main: pd.DataFrame,
    wide_618: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute fair diurnal (`separate_valid_hours=True`, `lag=14d` & `lag=0/56d`) single-model & T4 baselines."""
    m_main = operational_cohort_masks(wide_main, panel_scope="main_12_168h")
    tr_main = wide_main.loc[m_main["train_fit"]]
    prior_cfg = AdaptiveLapseConfig(
        mode="diurnal", gamma_max=0.012, gamma_anchor=0.006, train_target_mode="composite", max_iter=100, ftol=1e-7
    )
    prior_main = AdaptiveLapsePrior(prior_cfg).fit(tr_main)

    # 4-phase prior on train_fit(00Z/12Z) + clean 00/12Z x 6/18h train_fit(06Z/18Z) strictly < 2024-06-28T00:00:00Z
    tr_618_all = wide_618.loc[
        (wide_618["split"] == "train")
        & (to_utc_ns(wide_618["forecast_valid_time"]) < TRAIN_END_EXCLUSIVE_UTC)
        & (pd.to_numeric(wide_618["init_cycle_utc"]).isin([0, 12]))
        & (pd.to_numeric(wide_618["forecast_lead_hours"]).isin([6, 18]))
        & (wide_618["n_models_avail"] >= 3)
        & np.isfinite(pd.to_numeric(wide_618["observation_value"], errors="coerce"))
    ]
    shared_cols = [c for c in tr_main.columns if c in tr_618_all.columns]
    tr_4phase = pd.concat([tr_main[shared_cols], tr_618_all[shared_cols]], axis=0, ignore_index=True)
    prior_4phase = AdaptiveLapsePrior(prior_cfg).fit(tr_4phase)

    idx_map = {code: j for j, code in enumerate(TP06_MODEL_ORDER)}

    def _build_base(df_panel: pd.DataFrame, prior_obj: AdaptiveLapsePrior) -> pd.DataFrame:
        fc_mat, dz_mat = extract_model_matrices(df_panel)
        y_p, adj_mat, _ = prior_obj.apply_prior_arrays(df_panel, fc_mat, dz_mat, prior_weights=TP06_PRIOR_WEIGHTS_ARRAY)
        out = pd.DataFrame(index=df_panel.index)
        out["raw_aifs"] = fc_mat[:, idx_map["AIFS"]]
        out["raw_ifs"] = fc_mat[:, idx_map["IFS"]]
        out["raw_gfs"] = fc_mat[:, idx_map["GFS"]]
        out["t2_prior_all"] = y_p
        for lag, mw in ((14, None), (0, 56)):
            t3a, ew = compute_single_model_t3a(
                df_panel,
                adj_mat,
                half_life_days=21.0,
                lag_days=lag,
                obs_latency_hours=3.0 if lag == 0 else 0.0,
                max_window_days=mw,
                alpha_k=3.0,
                separate_valid_hours=True,
            )
            t4 = compute_zero_ml_t4_baselines(adj_mat, t3a, y_p, ew)
            out[f"t3a_lag{lag}_aifs"] = t3a[:, idx_map["AIFS"]]
            out[f"t3a_lag{lag}_ifs"] = t3a[:, idx_map["IFS"]]
            out[f"t3a_lag{lag}_gfs"] = t3a[:, idx_map["GFS"]]
            out[f"t4b_lag{lag}"] = t4["t4b_priorw_big3"]
            out[f"t4c_lag{lag}"] = t4["t4c_priorw_all"]
        return out

    return _build_base(wide_main, prior_main), _build_base(wide_618, prior_4phase)


def evaluate_ext_model_internal_cv(
    wide_main: pd.DataFrame,
    wide_618: pd.DataFrame,
    base_main: pd.DataFrame,
    base_618: pd.DataFrame,
    model_cfg: ModelConfig,
    *,
    label: str,
    train_include_06_18z: bool = True,
) -> dict[str, Any]:
    """Train extended diurnal model strictly `< 2024-06-28` and evaluate on `val` (12-168h & 6/18h)."""
    t0 = time.monotonic()
    m_main = operational_cohort_masks(wide_main, panel_scope="main_12_168h")
    m_618 = operational_cohort_masks(wide_618, panel_scope="appendix_6_18h")

    tr_main = wide_main.loc[m_main["train_fit"]].copy()
    if train_include_06_18z:
        m_tr618 = (
            (wide_618["split"] == "train")
            & (to_utc_ns(wide_618["forecast_valid_time"]) < TRAIN_END_EXCLUSIVE_UTC)
            & (pd.to_numeric(wide_618["init_cycle_utc"]).isin([0, 12]))
            & (pd.to_numeric(wide_618["forecast_lead_hours"]).isin([6, 18]))
            & (wide_618["n_models_avail"] >= 3)
            & np.isfinite(pd.to_numeric(wide_618["observation_value"], errors="coerce"))
        )
        tr_618 = wide_618.loc[m_tr618].copy()
        for c in tr_main.columns:
            if c not in tr_618.columns:
                tr_618[c] = np.nan
        tr_fit = pd.concat([tr_main, tr_618[tr_main.columns]], axis=0, ignore_index=True)
    else:
        tr_fit = tr_main

    model = TP08DualHeadModel(model_cfg).fit(tr_fit, fit_hist_head=True)
    del tr_fit
    gc.collect()

    p_main = model.predict_components(wide_main, force_cold_start=False)
    p_618 = model.predict_components(wide_618, force_cold_start=False)

    def _score_slices(df_p: pd.DataFrame, pred_df: pd.DataFrame, base_df: pd.DataFrame, masks: dict[str, np.ndarray], scope_name: str) -> dict[str, Any]:
        ev = df_p[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "observation_value"]].copy()
        ev["y_prior"] = pred_df["y_prior"].to_numpy(dtype=np.float64)
        ev["y_cold"] = pred_df["y_cold"].to_numpy(dtype=np.float64)
        ev["y_hat"] = pred_df["y_hat"].to_numpy(dtype=np.float64)
        for c in base_df.columns:
            ev[c] = base_df[c].to_numpy(dtype=np.float64)

        vh = to_utc_ns(ev["forecast_valid_time"]).dt.hour.to_numpy()
        leads = pd.to_numeric(ev["forecast_lead_hours"]).to_numpy()
        slices: list[tuple[str, np.ndarray]] = [
            ("val_core_27yr", masks["val_core_27yr"]),
            ("val_core_27yr_djf", masks["val_core_27yr_djf"]),
            ("val_core_27yr_big3_aifs", masks["val_core_27yr_big3"]),
            ("val_core_53", masks["val_core"]),
        ]
        if scope_name == "main_12_168h":
            slices.extend([
                ("val27_vh00z", masks["val_core_27yr"] & (vh == 0)),
                ("val27_vh12z", masks["val_core_27yr"] & (vh == 12)),
                ("val27_lead_12_24h", masks["val_core_27yr"] & np.isin(leads, LEAD_BUCKETS["12-24h"])),
                ("val27_lead_36_72h", masks["val_core_27yr"] & np.isin(leads, LEAD_BUCKETS["36-72h"])),
                ("val27_lead_96_168h", masks["val_core_27yr"] & np.isin(leads, LEAD_BUCKETS["96-168h"])),
            ])
        else:
            slices.extend([
                ("val27_vh06z", masks["val_core_27yr"] & (vh == 6)),
                ("val27_vh18z", masks["val_core_27yr"] & (vh == 18)),
                ("val27_lead_6h", masks["val_core_27yr"] & (leads == 6)),
                ("val27_lead_18h", masks["val_core_27yr"] & (leads == 18)),
            ])

        want_cols = [
            "y_prior", "y_cold", "y_hat",
            "t3a_lag14_aifs", "t3a_lag0_aifs",
            "t3a_lag14_ifs", "t3a_lag0_ifs",
            "t4b_lag14", "t4b_lag0",
            "t4c_lag14", "t4c_lag0",
        ]
        out_s: dict[str, Any] = {}
        for sname, sm in slices:
            sub = ev.loc[sm]
            if len(sub) == 0:
                continue
            fin_cols = [c for c in want_cols if c in sub.columns and np.all(np.isfinite(sub[c].to_numpy(dtype=np.float64)))]
            sc = score_panel(sub, fin_cols)
            out_s[sname] = {
                "n": sc["n"],
                "stations": sc["stations"],
                "models": {m: {"mae": round(v["mae"], 6), "bias": round(v["bias"], 6)} for m, v in sc["models"].items()},
            }
        return out_s

    return {
        "label": label,
        "train_include_06_18z": train_include_06_18z,
        "fit_summary": model.fit_summary_,
        "main_12_168h_val": _score_slices(wide_main, p_main, base_main, m_main, "main_12_168h"),
        "appendix_6_18h_val": _score_slices(wide_618, p_618, base_618, m_618, "appendix_6_18h"),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
