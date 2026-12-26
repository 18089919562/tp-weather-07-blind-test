"""30 Research AWS zero-history 16-stratum Fair Single-Model evaluation (`slots` & `pairs`).

Enforces all four verified M1 Research AWS rules:
1. Per-model `AdaptiveLapsePrior` conditioning uses each model's own `dz_m > 0` (correctly handling
   `RES_PYR_KALAPATTHAR`'s cross-model `dz` sign flip: `IFS/ENS <= 0` ridge vs `GFS > 0` valley).
2. Slot-anchored GFS weather aux parity (`use_weather_aux=True` primary from `aws_wide`, joined onto
   `aws_pairs` by `(SLOT_KEY, model_name)` to avoid the `3.38°C` raw-pair aux mismatch!) plus
   `use_weather_aux=False` Stage-1-only sensitivity.
3. Exact 16-stratum alignment (`EXPECTED_AWS_COHORT_COUNTS`) on both `slots` (`mean_dz_wmean`) and
   `pairs` (`dz_model_m`), plus live pure-CPU frozen TP-0.7 inference verified bit-for-bit (`0.0`)
   against BOTH `locked_aws_slots_predictions.parquet` (`108,034`) and `locked_aws_pairs_predictions.parquet` (`159,186`).
4. Explicit segregation of 1-station `AIFS` (`RES_KQG_AWS`, `single_station_warning=True`) and safe
   `n_weeks < 2` bootstrap handling (`bootstrap_valid=False`, `bootstrap_draws=0`, CI `NaN`/`null`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp07.common.checksums import sha256_file
from tp07.data.history import compute_ewma_history
from tp07.data.loader import SLOT_KEY, _pivot_long_to_wide
from tp07.data.research_aws import load_research_aws_long
from tp07.eval.cohorts import EXPECTED_AWS_COHORT_COUNTS, research_aws_cohort_masks
from tp07.gate1.evaluate import (
    compute_adapt_lapse_step_baseline,
    compute_raw_and_fix5_slot_baselines,
)
from tp07.models.adaptive_lapse import AdaptiveLapsePrior
from tp07.models.dual_head import TP07DualHeadModel
from tp07.models.features import extract_model_matrices

from tp07_eval.common.config import (
    ADAPT_LAPSE_DJF_GAMMA,
    ADAPT_LAPSE_OTHER_GAMMA,
    AWS_STRATA_ORDER,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    DEFAULT_DATA_ROOT,
    DEFAULT_MAX_THREADS,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    FROZEN_MODEL_DIR,
    LEGACY_LOCKED_AWS_PAIRS_PATH,
    LEGACY_LOCKED_AWS_SLOTS_PATH,
    MODEL_NAME_TO_SHORT,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS,
    TP06_PRIOR_WEIGHTS_ARRAY,
    enforce_pure_cpu,
    to_utc_ns,
)
from tp07_eval.common.readonly_guard import GATE1_KEY_FILE_DIGESTS
from tp07_eval.common.scoring_utils import (
    assert_common_intersection,
    cell_weighted_metrics,
    paired_bootstrap_ci,
)

AWS_BREAKDOWN_COLUMNS: tuple[str, ...] = (
    "level",
    "stratum",
    "subset_key",
    "intersection_id",
    "dz_mode",
    "use_weather_aux",
    "single_station_warning",
    "bootstrap_valid",
    "tier",
    "method_id",
    "base_model",
    "n_rows",
    "n_stations",
    "n_weeks",
    "wx_aux_cov_pct",
    "mae_row",
    "mae_station_equal",
    "bias_row",
    "bias_station_equal",
    "rmse_row",
    "gain_vs_raw_row",
    "ci_lo_vs_raw_row",
    "ci_hi_vs_raw_row",
    "gain_vs_fix5_row",
    "ci_lo_vs_fix5_row",
    "ci_hi_vs_fix5_row",
    "gain_tp07_minus_method_row",
    "ci_lo_tp07_minus_method_row",
    "ci_hi_tp07_minus_method_row",
    "gain_tp07_minus_method_stneq",
    "ci_lo_tp07_minus_method_stneq",
    "ci_hi_tp07_minus_method_stneq",
    "bootstrap_draws",
)

AWS_MODEL_CODES: tuple[str, ...] = ("GFS", "IFS", "ENS", "AIFS")


def _normalize_aws_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["station_id"] = out["station_id"].astype(str)
    out["forecast_init_time"] = to_utc_ns(out["forecast_init_time"])
    out["forecast_valid_time"] = to_utc_ns(out["forecast_valid_time"])
    out["forecast_lead_hours"] = pd.to_numeric(out["forecast_lead_hours"]).astype("int16")
    return out


def detect_cross_model_dz_sign_flips(aws_pairs: pd.DataFrame) -> dict[str, Any]:
    """Audit stations where `dz_model_m <= 0` (ridge) vs `> 0` (valley) flips across models."""
    dz = pd.to_numeric(aws_pairs["dz_model_m"], errors="coerce")
    sub = aws_pairs.loc[dz.notna(), ["station_id", "model_name"]].copy()
    sub["dz_model_m"] = dz.loc[dz.notna()].to_numpy(dtype=np.float64)
    sub["is_valley"] = sub["dz_model_m"] > 0.0

    flip_stations: list[str] = []
    details: dict[str, dict[str, Any]] = {}
    for stn, grp in sub.groupby("station_id", sort=True):
        signs = set(grp["is_valley"].unique().tolist())
        if len(signs) > 1:
            flip_stations.append(str(stn))
            per_m: dict[str, Any] = {}
            for m, mgrp in grp.groupby("model_name", sort=True):
                per_m[str(m)] = {
                    "n_rows": int(len(mgrp)),
                    "median_dz_m": float(np.median(mgrp["dz_model_m"])),
                    "regime": "valley" if float(np.median(mgrp["dz_model_m"])) > 0.0 else "ridge",
                }
            details[str(stn)] = per_m
    return {"stations": flip_stations, "details": details}


def _verify_aws_denominators(
    masks_slots: Mapping[str, np.ndarray],
    masks_pairs: Mapping[str, np.ndarray],
    aws_wide: pd.DataFrame,
    aws_pairs: pd.DataFrame,
) -> bool:
    for level, frame, masks in (
        ("slots", aws_wide, masks_slots),
        ("pairs", aws_pairs, masks_pairs),
    ):
        for stratum, exp in EXPECTED_AWS_COHORT_COUNTS[level].items():
            m = masks[stratum]
            n_rows = int(np.sum(m))
            n_stns = int(frame.loc[m, "station_id"].astype(str).nunique())
            if n_rows != exp["rows"] or n_stns != exp["stations"]:
                raise AssertionError(
                    f"AWS {level}/{stratum} denominator mismatch: got ({n_rows}, {n_stns}), "
                    f"expected ({exp['rows']}, {exp['stations']})"
                )
    return True


def _score_aws_subset_rows(
    sub_df: pd.DataFrame,
    *,
    level: str,
    stratum: str,
    subset_key: str,
    dz_mode: str,
    method_specs: list[dict[str, Any]],
    wx_aux_cov_pct: float,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Score all methods on an exact matched AWS subset with batched row & station-equal bootstraps."""
    if len(sub_df) == 0:
        return []

    intersection_id = f"{level}__{stratum}__{subset_key}"
    pair_level = level == "pairs"
    all_cols = list(dict.fromkeys([s["col"] for s in method_specs]))
    info = assert_common_intersection(
        sub_df,
        all_cols,
        intersection_id=intersection_id,
        obs_col="observation_value",
        station_col="station_id",
        init_col="forecast_init_time",
        valid_col="forecast_valid_time",
        lead_col="forecast_lead_hours",
        model_col="model_name" if pair_level else None,
        pair_level=pair_level,
    )
    panel = cell_weighted_metrics(
        sub_df,
        all_cols,
        obs_col="observation_value",
        station_col="station_id",
        lead_col="forecast_lead_hours",
        init_col="forecast_init_time",
        valid_col="forecast_valid_time",
        model_col="model_name" if pair_level else None,
        verify_unique_slots=False,
        pair_level=pair_level,
    )

    n_rows = info.n_rows
    n_stns = info.n_stations
    n_weeks = info.n_weeks
    single_stn_warn = bool(n_stns <= 1 or ("aifs" in subset_key.lower()))
    boot_valid = bool(n_weeks >= 2)

    # Batch paired bootstraps by (reference_col, weighting) for high speed & exact CRN parity
    # 1. vs raw_col (row weighting): gain = MAE(raw) - MAE(method)
    raw_groups: dict[str, list[str]] = {}
    fix5_groups: dict[str, list[str]] = {}
    for spec in method_specs:
        rc = spec.get("raw_col")
        if rc and rc != spec["col"]:
            raw_groups.setdefault(rc, []).append(spec["col"])
        fc = spec.get("fix5_col")
        if fc and fc != spec["col"]:
            fix5_groups.setdefault(fc, []).append(spec["col"])

    boot_vs_raw: dict[tuple[str, str], dict[str, Any]] = {}
    for rc, cands in raw_groups.items():
        uniq_cands = list(dict.fromkeys(cands))
        res = paired_bootstrap_ci(
            sub_df, rc, uniq_cands, obs_col="observation_value", draws=draws, seed=seed, weighting="row"
        )
        for c, val in res.items():
            boot_vs_raw[(rc, c)] = val

    boot_vs_fix5: dict[tuple[str, str], dict[str, Any]] = {}
    for fc, cands in fix5_groups.items():
        uniq_cands = list(dict.fromkeys(cands))
        res = paired_bootstrap_ci(
            sub_df, fc, uniq_cands, obs_col="observation_value", draws=draws, seed=seed, weighting="row"
        )
        for c, val in res.items():
            boot_vs_fix5[(fc, c)] = val

    # 2. TP-0.7 vs method: gain = MAE(method) - MAE(tp07_pred)
    # Note: paired_bootstrap_ci(df, base=tp07_pred, cands=methods) gives MAE(tp07) - MAE(method) = -gain!
    # Negating (gain, ci_lo, ci_hi) -> (-gain, -ci_hi, -ci_lo) is mathematically exact (by symmetry of
    # quantile(-X, [0.025, 0.975]) == -quantile(X, [0.975, 0.025])) and uses 1 batched pass per weighting!
    non_tp07_cols = list(dict.fromkeys([s["col"] for s in method_specs if s["col"] != "tp07_pred"]))
    boot_tp07_row_inv = (
        paired_bootstrap_ci(
            sub_df, "tp07_pred", non_tp07_cols, obs_col="observation_value", draws=draws, seed=seed, weighting="row"
        )
        if non_tp07_cols
        else {}
    )
    boot_tp07_stn_inv = (
        paired_bootstrap_ci(
            sub_df, "tp07_pred", non_tp07_cols, obs_col="observation_value", draws=draws, seed=seed, weighting="station"
        )
        if non_tp07_cols
        else {}
    )

    rows_out: list[dict[str, Any]] = []
    for spec in method_specs:
        col = spec["col"]
        m_stats = panel["models"][col]

        # vs raw
        rc = spec.get("raw_col")
        if rc is None:
            g_raw, lo_raw, hi_raw = np.nan, np.nan, np.nan
        elif rc == col:
            g_raw, lo_raw, hi_raw = 0.0, np.nan, np.nan
        else:
            b = boot_vs_raw[(rc, col)]
            g_raw = float(b["gain"])
            lo_raw = float(b["ci_lo"]) if b["ci_defined"] else np.nan
            hi_raw = float(b["ci_hi"]) if b["ci_defined"] else np.nan

        # vs fix5
        fc = spec.get("fix5_col")
        if fc is None:
            g_f5, lo_f5, hi_f5 = np.nan, np.nan, np.nan
        elif fc == col:
            g_f5, lo_f5, hi_f5 = 0.0, np.nan, np.nan
        else:
            b = boot_vs_fix5[(fc, col)]
            g_f5 = float(b["gain"])
            lo_f5 = float(b["ci_lo"]) if b["ci_defined"] else np.nan
            hi_f5 = float(b["ci_hi"]) if b["ci_defined"] else np.nan

        # TP-0.7 minus method (>0 means TP-0.7 beats method)
        if col == "tp07_pred":
            g_tp_row, lo_tp_row, hi_tp_row = 0.0, np.nan, np.nan
            g_tp_stn, lo_tp_stn, hi_tp_stn = 0.0, np.nan, np.nan
            n_draws_eff = 0
        else:
            br = boot_tp07_row_inv[col]
            bs = boot_tp07_stn_inv[col]
            g_tp_row = -float(br["gain"])
            lo_tp_row = -float(br["ci_hi"]) if br["ci_defined"] else np.nan
            hi_tp_row = -float(br["ci_lo"]) if br["ci_defined"] else np.nan
            g_tp_stn = -float(bs["gain"])
            lo_tp_stn = -float(bs["ci_hi"]) if bs["ci_defined"] else np.nan
            hi_tp_stn = -float(bs["ci_lo"]) if bs["ci_defined"] else np.nan
            n_draws_eff = int(br["draws"]) if boot_valid else 0

        rows_out.append(
            {
                "level": level,
                "stratum": stratum,
                "subset_key": subset_key,
                "intersection_id": intersection_id,
                "dz_mode": dz_mode,
                "use_weather_aux": bool(spec["use_weather_aux"]),
                "single_station_warning": single_stn_warn,
                "bootstrap_valid": boot_valid,
                "tier": spec["tier"],
                "method_id": spec["method_id"],
                "base_model": spec["base_model"],
                "n_rows": int(n_rows),
                "n_stations": int(n_stns),
                "n_weeks": int(n_weeks),
                "wx_aux_cov_pct": float(wx_aux_cov_pct),
                "mae_row": float(m_stats["mae_row"]),
                "mae_station_equal": float(m_stats["mae_station_equal"]),
                "bias_row": float(m_stats["bias_row"]),
                "bias_station_equal": float(m_stats["bias_station_equal"]),
                "rmse_row": float(m_stats["rmse_row"]),
                "gain_vs_raw_row": g_raw,
                "ci_lo_vs_raw_row": lo_raw,
                "ci_hi_vs_raw_row": hi_raw,
                "gain_vs_fix5_row": g_f5,
                "ci_lo_vs_fix5_row": lo_f5,
                "ci_hi_vs_fix5_row": hi_f5,
                "gain_tp07_minus_method_row": g_tp_row,
                "ci_lo_tp07_minus_method_row": lo_tp_row,
                "ci_hi_tp07_minus_method_row": hi_tp_row,
                "gain_tp07_minus_method_stneq": g_tp_stn,
                "ci_lo_tp07_minus_method_stneq": lo_tp_stn,
                "ci_hi_tp07_minus_method_stneq": hi_tp_stn,
                "bootstrap_draws": int(n_draws_eff),
            }
        )
    return rows_out


def evaluate_research_aws_fair_baselines(
    prior_frozen: AdaptiveLapsePrior,
    tp07_model: TP07DualHeadModel | None = None,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    frozen_model_dir: Path = FROZEN_MODEL_DIR,
    locked_aws_slots_path: Path = LEGACY_LOCKED_AWS_SLOTS_PATH,
    locked_aws_pairs_path: Path = LEGACY_LOCKED_AWS_PAIRS_PATH,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Run complete 30 Research AWS 16-stratum evaluation with live frozen TP-0.7 `0.0` bit-for-bit parity."""
    enforce_pure_cpu(max_threads=max_threads)

    # 1. Load 30 Research AWS with exact Selected(A+D) enrichment (enrich_d8_detrended=True only)
    aws_long = load_research_aws_long(
        data_root,
        init_cycles=None,
        leads=None,
        enrich_d5=False,
        enrich_d5_optional_sparse=False,
        enrich_d7_gfs_circ=False,
        enrich_d7_igra=False,
        enrich_d7_ifs=False,
        enrich_d8_detrended=True,
        keep_avail_timestamps=False,
    )
    aws_wide = _pivot_long_to_wide(
        aws_long,
        include_d8_detrended=True,
        include_tp06_d8_legacy=False,
        keep_avail_timestamps=False,
    )
    aws_long = _normalize_aws_keys(aws_long)
    aws_wide = _normalize_aws_keys(aws_wide)

    # 2. Live pure-CPU frozen TP-0.7 inference on AWS slots + exact bit-for-bit parity vs locked Parquets
    if tp07_model is None:
        tp07_model = TP07DualHeadModel.load(frozen_model_dir, verify_sha256=True, num_threads=max_threads)

    aws_infer_df = aws_wide.copy()
    aws_infer_df["observation_value"] = np.nan
    aws_comps = tp07_model.predict_components(aws_infer_df, force_cold_start=False)
    aws_cold_diff = float(np.max(np.abs(aws_comps["y_hat"].to_numpy() - aws_comps["y_cold"].to_numpy())))
    if aws_cold_diff != 0.0:
        raise AssertionError(f"AWS zero-history cold-start identity broken: max|y_hat - y_cold|={aws_cold_diff}")

    aws_wide["tp07_pred"] = aws_comps["y_hat"].to_numpy(dtype=np.float64)
    aws_wide["tp07_cold"] = aws_comps["y_cold"].to_numpy(dtype=np.float64)
    aws_wide["tp07_prior"] = aws_comps["y_prior_adapt"].to_numpy(dtype=np.float64)

    # Verify locked AWS slots & pairs SHA-256 and exact 0.0 bit-for-bit parity
    slots_sha = sha256_file(locked_aws_slots_path)
    pairs_sha = sha256_file(locked_aws_pairs_path)
    if slots_sha != GATE1_KEY_FILE_DIGESTS["locked_aws_slots_predictions.parquet"]:
        raise AssertionError(f"locked_aws_slots_predictions.parquet SHA-256 mismatch: {slots_sha}")
    if pairs_sha != GATE1_KEY_FILE_DIGESTS["locked_aws_pairs_predictions.parquet"]:
        raise AssertionError(f"locked_aws_pairs_predictions.parquet SHA-256 mismatch: {pairs_sha}")

    locked_slots = _normalize_aws_keys(pq.read_table(locked_aws_slots_path).to_pandas())
    locked_pairs = _normalize_aws_keys(pq.read_table(locked_aws_pairs_path).to_pandas())

    slots_check = aws_wide[[*SLOT_KEY, "tp07_pred", "tp07_cold", "tp07_prior"]].merge(
        locked_slots[[*SLOT_KEY, "tp07_pred", "tp07_cold", "tp07_prior"]],
        on=list(SLOT_KEY),
        how="inner",
        suffixes=("_live", "_locked"),
        validate="1:1",
    )
    if len(slots_check) != 108_034:
        raise AssertionError(f"AWS slots parity merge gave {len(slots_check)} != 108,034")
    slots_pred_diff = float(np.max(np.abs(slots_check["tp07_pred_live"] - slots_check["tp07_pred_locked"])))
    slots_cold_diff = float(np.max(np.abs(slots_check["tp07_cold_live"] - slots_check["tp07_cold_locked"])))
    slots_prior_diff = float(np.max(np.abs(slots_check["tp07_prior_live"] - slots_check["tp07_prior_locked"])))
    if slots_pred_diff != 0.0 or slots_cold_diff != 0.0 or slots_prior_diff != 0.0:
        raise AssertionError(
            f"AWS slots frozen TP-0.7 parity broken: pred={slots_pred_diff}, cold={slots_cold_diff}, prior={slots_prior_diff}"
        )

    # 3. Verify zero-history EWMA on AWS (`max_aws_n_eff == 0.0`)
    aws_ewma_check = compute_ewma_history(
        aws_wide[["station_id", "forecast_init_time", "forecast_valid_time", "forecast_lead_hours", "observation_value", "fc_GFS"]],
        ["fc_GFS"],
        half_life_days=21.0,
        lag_days=14,
        max_window_days=None,
        auto_lock_holdout_and_aws=True,
    )
    max_aws_n_eff = float(np.max(aws_ewma_check["n_eff"]))
    if max_aws_n_eff != 0.0:
        raise AssertionError(f"Research AWS EWMA n_eff must be 0.0, got {max_aws_n_eff}")

    # 4. Compute AWS slot baselines (T0, T1, T2_wx, T2_nowx, T4)
    raw_slot, fix5_slot = compute_raw_and_fix5_slot_baselines(aws_wide)
    aws_wide["raw_slot"] = raw_slot
    aws_wide["fix5_slot"] = fix5_slot
    aws_wide["adapt_lapse_step"] = compute_adapt_lapse_step_baseline(aws_wide, pair_level=False)

    aws_fc_mat, aws_dz_mat = extract_model_matrices(aws_wide, model_order=TP06_MODEL_ORDER)
    aws_dz_clip = np.clip(np.nan_to_num(aws_dz_mat, nan=0.0), -DZ_CLIP_M, DZ_CLIP_M)
    aws_valid_ts = to_utc_ns(aws_wide["forecast_valid_time"])
    aws_gamma_step = np.where(
        aws_valid_ts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool),
        ADAPT_LAPSE_DJF_GAMMA,
        ADAPT_LAPSE_OTHER_GAMMA,
    )

    aws_yprior_wx, aws_adj_wx, _ = prior_frozen.apply_prior_arrays(
        aws_wide, aws_fc_mat, aws_dz_mat, prior_weights=TP06_PRIOR_WEIGHTS_ARRAY, use_weather_aux=True
    )
    aws_yprior_nowx, aws_adj_nowx, _ = prior_frozen.apply_prior_arrays(
        aws_wide, aws_fc_mat, aws_dz_mat, prior_weights=TP06_PRIOR_WEIGHTS_ARRAY, use_weather_aux=False
    )
    # Verify standalone prior matches live TP-0.7 prior to 0.0
    prior_match_diff = float(np.max(np.abs(aws_yprior_wx - aws_wide["tp07_prior"].to_numpy(dtype=np.float64))))
    if prior_match_diff != 0.0:
        raise AssertionError(f"AWS standalone AdaptiveLapsePrior mismatch vs tp07_prior: {prior_match_diff}")

    aws_wide["t4c_priorw_all_wx"] = aws_yprior_wx
    aws_wide["t4c_priorw_all_nowx"] = aws_yprior_nowx

    for code in AWS_MODEL_CODES:
        j = TP06_MODEL_ORDER.index(code)
        low = code.lower()
        fc_c = aws_fc_mat[:, j]
        fin = np.isfinite(fc_c)
        aws_wide[f"raw_{low}"] = fc_c
        aws_wide[f"fix5_{low}"] = np.where(fin, fc_c + FIXED_LAPSE_GAMMA * aws_dz_clip[:, j], np.nan)
        aws_wide[f"adapt_step_{low}"] = np.where(fin, fc_c + aws_gamma_step * aws_dz_clip[:, j], np.nan)
        aws_wide[f"t2_adapt_{low}_wx"] = aws_adj_wx[:, j]
        aws_wide[f"t2_adapt_{low}_nowx"] = aws_adj_nowx[:, j]

    # IFS ∩ GFS Zero-ML bridges
    ig_fin = np.isfinite(aws_wide["t2_adapt_ifs_wx"]) & np.isfinite(aws_wide["t2_adapt_gfs_wx"])
    w_ifs = float(TP06_PRIOR_WEIGHTS["IFS"])
    w_gfs = float(TP06_PRIOR_WEIGHTS["GFS"])
    aws_wide["t4a_eqw_ifs_gfs_wx"] = np.where(
        ig_fin, 0.5 * (aws_wide["t2_adapt_ifs_wx"] + aws_wide["t2_adapt_gfs_wx"]), np.nan
    )
    aws_wide["t4b_priorw_ifs_gfs_wx"] = np.where(
        ig_fin,
        (w_ifs * aws_wide["t2_adapt_ifs_wx"] + w_gfs * aws_wide["t2_adapt_gfs_wx"]) / (w_ifs + w_gfs),
        np.nan,
    )

    # Track slot GFS weather aux coverage
    aws_wide["_has_wx_aux"] = (
        aws_wide["fc_wind_ms"].notna() & aws_wide["fc_cloud_pct"].notna() & aws_wide["fc_rh_pct"].notna()
    )

    # 5. Build exact slot-anchored AWS pairs table (`159,186` rows) & verify `0.0` parity vs locked pairs
    slot_join_cols = [
        *SLOT_KEY,
        "tp07_pred",
        "tp07_cold",
        "_has_wx_aux",
        *[f"t2_adapt_{c.lower()}_wx" for c in AWS_MODEL_CODES],
        *[f"t2_adapt_{c.lower()}_nowx" for c in AWS_MODEL_CODES],
    ]
    aws_pairs = aws_long.merge(
        aws_wide[slot_join_cols],
        on=list(SLOT_KEY),
        how="left",
        validate="m:1",
    )
    aws_pairs["raw_pair"] = pd.to_numeric(aws_pairs["forecast_value"], errors="coerce").to_numpy(dtype=np.float64)
    dz_p = np.clip(
        np.nan_to_num(pd.to_numeric(aws_pairs["dz_model_m"], errors="coerce").to_numpy(dtype=np.float64), nan=0.0),
        -DZ_CLIP_M,
        DZ_CLIP_M,
    )
    aws_pairs["fix5_pair"] = aws_pairs["raw_pair"] + FIXED_LAPSE_GAMMA * dz_p
    aws_pairs["adapt_step_pair"] = compute_adapt_lapse_step_baseline(aws_pairs, pair_level=True)

    # Map each pair row to its exact slot-anchored per-model `t2_adapt_<m>_{wx,nowx}` (avoids 3.38°C raw-pair trap!)
    short_codes = aws_pairs["model_name"].astype(str).map(MODEL_NAME_TO_SHORT)
    t2_pair_wx = np.full(len(aws_pairs), np.nan, dtype=np.float64)
    t2_pair_nowx = np.full(len(aws_pairs), np.nan, dtype=np.float64)
    for code in AWS_MODEL_CODES:
        m_mask = (short_codes == code).to_numpy(dtype=bool)
        if np.any(m_mask):
            low = code.lower()
            t2_pair_wx[m_mask] = aws_pairs.loc[m_mask, f"t2_adapt_{low}_wx"].to_numpy(dtype=np.float64)
            t2_pair_nowx[m_mask] = aws_pairs.loc[m_mask, f"t2_adapt_{low}_nowx"].to_numpy(dtype=np.float64)
    if not (np.all(np.isfinite(t2_pair_wx)) and np.all(np.isfinite(t2_pair_nowx))):
        raise AssertionError("Unexpected non-finite values in slot-anchored AWS pair T2 predictions")
    aws_pairs["t2_adapt_pair_wx"] = t2_pair_wx
    aws_pairs["t2_adapt_pair_nowx"] = t2_pair_nowx

    # Verify locked_aws_pairs_predictions.parquet parity (`159,186` rows, `0.0` diff)
    pair_key = [*SLOT_KEY, "model_name"]
    pairs_check = aws_pairs[[*pair_key, "tp07_pred", "tp07_cold"]].merge(
        locked_pairs[[*pair_key, "tp07_pred", "tp07_cold"]],
        on=pair_key,
        how="inner",
        suffixes=("_live", "_locked"),
        validate="1:1",
    )
    if len(pairs_check) != 159_186:
        raise AssertionError(f"AWS pairs parity merge gave {len(pairs_check)} != 159,186")
    pairs_pred_diff = float(np.max(np.abs(pairs_check["tp07_pred_live"] - pairs_check["tp07_pred_locked"])))
    if pairs_pred_diff != 0.0:
        raise AssertionError(f"AWS pairs frozen TP-0.7 parity broken: max_abs_diff={pairs_pred_diff}")

    # 6. Audit cross-model dz sign flips & verify exact 16-stratum denominators
    sign_flip_audit = detect_cross_model_dz_sign_flips(aws_pairs)
    masks_slots = research_aws_cohort_masks(aws_wide, dz_col="mean_dz_wmean")
    masks_pairs = research_aws_cohort_masks(aws_pairs, dz_col="dz_model_m")
    denoms_ok = _verify_aws_denominators(masks_slots, masks_pairs, aws_wide, aws_pairs)

    # 7. Evaluate all 16 strata × {slots, pairs} × subsets
    all_rows: list[dict[str, Any]] = []

    for stratum in AWS_STRATA_ORDER:
        # ---- SLOTS level ----
        s_base = aws_wide.loc[masks_slots[stratum]]
        if len(s_base) > 0:
            # (a) all_avail
            wx_cov = float(100.0 * s_base["_has_wx_aux"].mean())
            all_rows.extend(
                _score_aws_subset_rows(
                    s_base,
                    level="slots",
                    stratum=stratum,
                    subset_key="all_avail",
                    dz_mode="slot_mean_dz_wmean",
                    wx_aux_cov_pct=wx_cov,
                    draws=draws,
                    seed=seed,
                    method_specs=[
                        {"tier": "T0", "method_id": "raw_slot", "col": "raw_slot", "base_model": "ALL_AVAIL", "use_weather_aux": False, "raw_col": "raw_slot", "fix5_col": "fix5_slot"},
                        {"tier": "T1", "method_id": "fix5_slot", "col": "fix5_slot", "base_model": "ALL_AVAIL", "use_weather_aux": False, "raw_col": "raw_slot", "fix5_col": "fix5_slot"},
                        {"tier": "T1", "method_id": "adapt_lapse_step", "col": "adapt_lapse_step", "base_model": "ALL_AVAIL", "use_weather_aux": False, "raw_col": "raw_slot", "fix5_col": "fix5_slot"},
                        {"tier": "T4c", "method_id": "t4c_priorw_all_wx", "col": "t4c_priorw_all_wx", "base_model": "ALL_AVAIL", "use_weather_aux": True, "raw_col": "raw_slot", "fix5_col": "fix5_slot"},
                        {"tier": "T4c_nowx", "method_id": "t4c_priorw_all_nowx", "col": "t4c_priorw_all_nowx", "base_model": "ALL_AVAIL", "use_weather_aux": False, "raw_col": "raw_slot", "fix5_col": "fix5_slot"},
                        {"tier": "T5", "method_id": "tp07_pred", "col": "tp07_pred", "base_model": "TP07", "use_weather_aux": True, "raw_col": "raw_slot", "fix5_col": "fix5_slot"},
                    ],
                )
            )

            # (b) ifs_gfs matched intersection
            s_ig = s_base.loc[s_base["raw_ifs"].notna() & s_base["raw_gfs"].notna()]
            if len(s_ig) > 0:
                wx_cov_ig = float(100.0 * s_ig["_has_wx_aux"].mean())
                all_rows.extend(
                    _score_aws_subset_rows(
                        s_ig,
                        level="slots",
                        stratum=stratum,
                        subset_key="ifs_gfs",
                        dz_mode="slot_mean_dz_wmean",
                        wx_aux_cov_pct=wx_cov_ig,
                        draws=draws,
                        seed=seed,
                        method_specs=[
                            {"tier": "T0", "method_id": "raw_ifs", "col": "raw_ifs", "base_model": "IFS", "use_weather_aux": False, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T0", "method_id": "raw_gfs", "col": "raw_gfs", "base_model": "GFS", "use_weather_aux": False, "raw_col": "raw_gfs", "fix5_col": "fix5_gfs"},
                            {"tier": "T1", "method_id": "fix5_ifs", "col": "fix5_ifs", "base_model": "IFS", "use_weather_aux": False, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T1", "method_id": "fix5_gfs", "col": "fix5_gfs", "base_model": "GFS", "use_weather_aux": False, "raw_col": "raw_gfs", "fix5_col": "fix5_gfs"},
                            {"tier": "T1", "method_id": "adapt_step_ifs", "col": "adapt_step_ifs", "base_model": "IFS", "use_weather_aux": False, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T1", "method_id": "adapt_step_gfs", "col": "adapt_step_gfs", "base_model": "GFS", "use_weather_aux": False, "raw_col": "raw_gfs", "fix5_col": "fix5_gfs"},
                            {"tier": "T2_wx", "method_id": "t2_adapt_ifs_wx", "col": "t2_adapt_ifs_wx", "base_model": "IFS", "use_weather_aux": True, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T2_wx", "method_id": "t2_adapt_gfs_wx", "col": "t2_adapt_gfs_wx", "base_model": "GFS", "use_weather_aux": True, "raw_col": "raw_gfs", "fix5_col": "fix5_gfs"},
                            {"tier": "T2_nowx", "method_id": "t2_adapt_ifs_nowx", "col": "t2_adapt_ifs_nowx", "base_model": "IFS", "use_weather_aux": False, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T2_nowx", "method_id": "t2_adapt_gfs_nowx", "col": "t2_adapt_gfs_nowx", "base_model": "GFS", "use_weather_aux": False, "raw_col": "raw_gfs", "fix5_col": "fix5_gfs"},
                            {"tier": "T4a", "method_id": "t4a_eqw_ifs_gfs_wx", "col": "t4a_eqw_ifs_gfs_wx", "base_model": "IFS_GFS", "use_weather_aux": True, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T4b", "method_id": "t4b_priorw_ifs_gfs_wx", "col": "t4b_priorw_ifs_gfs_wx", "base_model": "IFS_GFS", "use_weather_aux": True, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T4c", "method_id": "t4c_priorw_all_wx", "col": "t4c_priorw_all_wx", "base_model": "ALL_AVAIL", "use_weather_aux": True, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T5", "method_id": "tp07_pred", "col": "tp07_pred", "base_model": "TP07", "use_weather_aux": True, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                        ],
                    )
                )

            # (c) Single-model slices: gfs, ifs, ens, segregated aifs_1stn
            for code, skey in (("GFS", "gfs"), ("IFS", "ifs"), ("ENS", "ens"), ("AIFS", "aifs_1stn")):
                low = code.lower()
                s_m = s_base.loc[s_base[f"raw_{low}"].notna()]
                if len(s_m) == 0:
                    continue
                wx_cov_m = float(100.0 * s_m["_has_wx_aux"].mean())
                all_rows.extend(
                    _score_aws_subset_rows(
                        s_m,
                        level="slots",
                        stratum=stratum,
                        subset_key=skey,
                        dz_mode="slot_mean_dz_wmean",
                        wx_aux_cov_pct=wx_cov_m,
                        draws=draws,
                        seed=seed,
                        method_specs=[
                            {"tier": "T0", "method_id": f"raw_{low}", "col": f"raw_{low}", "base_model": code, "use_weather_aux": False, "raw_col": f"raw_{low}", "fix5_col": f"fix5_{low}"},
                            {"tier": "T1", "method_id": f"fix5_{low}", "col": f"fix5_{low}", "base_model": code, "use_weather_aux": False, "raw_col": f"raw_{low}", "fix5_col": f"fix5_{low}"},
                            {"tier": "T1", "method_id": f"adapt_step_{low}", "col": f"adapt_step_{low}", "base_model": code, "use_weather_aux": False, "raw_col": f"raw_{low}", "fix5_col": f"fix5_{low}"},
                            {"tier": "T2_wx", "method_id": f"t2_adapt_{low}_wx", "col": f"t2_adapt_{low}_wx", "base_model": code, "use_weather_aux": True, "raw_col": f"raw_{low}", "fix5_col": f"fix5_{low}"},
                            {"tier": "T2_nowx", "method_id": f"t2_adapt_{low}_nowx", "col": f"t2_adapt_{low}_nowx", "base_model": code, "use_weather_aux": False, "raw_col": f"raw_{low}", "fix5_col": f"fix5_{low}"},
                            {"tier": "T4c", "method_id": "t4c_priorw_all_wx", "col": "t4c_priorw_all_wx", "base_model": "ALL_AVAIL", "use_weather_aux": True, "raw_col": f"raw_{low}", "fix5_col": f"fix5_{low}"},
                            {"tier": "T5", "method_id": "tp07_pred", "col": "tp07_pred", "base_model": "TP07", "use_weather_aux": True, "raw_col": f"raw_{low}", "fix5_col": f"fix5_{low}"},
                        ],
                    )
                )

            # (d) Segregated 1-station AIFS ∩ IFS ∩ GFS slice
            s_aig = s_base.loc[
                s_base["raw_aifs"].notna() & s_base["raw_ifs"].notna() & s_base["raw_gfs"].notna()
            ]
            if len(s_aig) > 0:
                wx_cov_aig = float(100.0 * s_aig["_has_wx_aux"].mean())
                all_rows.extend(
                    _score_aws_subset_rows(
                        s_aig,
                        level="slots",
                        stratum=stratum,
                        subset_key="aifs_ifs_gfs_1stn",
                        dz_mode="slot_mean_dz_wmean",
                        wx_aux_cov_pct=wx_cov_aig,
                        draws=draws,
                        seed=seed,
                        method_specs=[
                            {"tier": "T0", "method_id": "raw_aifs", "col": "raw_aifs", "base_model": "AIFS", "use_weather_aux": False, "raw_col": "raw_aifs", "fix5_col": "fix5_aifs"},
                            {"tier": "T0", "method_id": "raw_ifs", "col": "raw_ifs", "base_model": "IFS", "use_weather_aux": False, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T0", "method_id": "raw_gfs", "col": "raw_gfs", "base_model": "GFS", "use_weather_aux": False, "raw_col": "raw_gfs", "fix5_col": "fix5_gfs"},
                            {"tier": "T1", "method_id": "fix5_aifs", "col": "fix5_aifs", "base_model": "AIFS", "use_weather_aux": False, "raw_col": "raw_aifs", "fix5_col": "fix5_aifs"},
                            {"tier": "T1", "method_id": "adapt_step_aifs", "col": "adapt_step_aifs", "base_model": "AIFS", "use_weather_aux": False, "raw_col": "raw_aifs", "fix5_col": "fix5_aifs"},
                            {"tier": "T2_wx", "method_id": "t2_adapt_aifs_wx", "col": "t2_adapt_aifs_wx", "base_model": "AIFS", "use_weather_aux": True, "raw_col": "raw_aifs", "fix5_col": "fix5_aifs"},
                            {"tier": "T2_nowx", "method_id": "t2_adapt_aifs_nowx", "col": "t2_adapt_aifs_nowx", "base_model": "AIFS", "use_weather_aux": False, "raw_col": "raw_aifs", "fix5_col": "fix5_aifs"},
                            {"tier": "T2_wx", "method_id": "t2_adapt_ifs_wx", "col": "t2_adapt_ifs_wx", "base_model": "IFS", "use_weather_aux": True, "raw_col": "raw_ifs", "fix5_col": "fix5_ifs"},
                            {"tier": "T2_wx", "method_id": "t2_adapt_gfs_wx", "col": "t2_adapt_gfs_wx", "base_model": "GFS", "use_weather_aux": True, "raw_col": "raw_gfs", "fix5_col": "fix5_gfs"},
                            {"tier": "T4c", "method_id": "t4c_priorw_all_wx", "col": "t4c_priorw_all_wx", "base_model": "ALL_AVAIL", "use_weather_aux": True, "raw_col": "raw_aifs", "fix5_col": "fix5_aifs"},
                            {"tier": "T5", "method_id": "tp07_pred", "col": "tp07_pred", "base_model": "TP07", "use_weather_aux": True, "raw_col": "raw_aifs", "fix5_col": "fix5_aifs"},
                        ],
                    )
                )

        # ---- PAIRS level ----
        p_base = aws_pairs.loc[masks_pairs[stratum]]
        if len(p_base) > 0:
            pair_subsets: list[tuple[str, str, pd.DataFrame]] = [
                ("all_pairs", "ALL_PAIRS", p_base),
            ]
            p_short = p_base["model_name"].astype(str).map(MODEL_NAME_TO_SHORT)
            for code, skey in (("GFS", "gfs"), ("IFS", "ifs"), ("ENS", "ens"), ("AIFS", "aifs_1stn")):
                sub_p = p_base.loc[(p_short == code).to_numpy(dtype=bool)]
                if len(sub_p) > 0:
                    pair_subsets.append((skey, code, sub_p))

            for skey, base_lbl, sub_p in pair_subsets:
                wx_cov_p = float(100.0 * sub_p["_has_wx_aux"].mean())
                all_rows.extend(
                    _score_aws_subset_rows(
                        sub_p,
                        level="pairs",
                        stratum=stratum,
                        subset_key=skey,
                        dz_mode="pair_dz_model_m",
                        wx_aux_cov_pct=wx_cov_p,
                        draws=draws,
                        seed=seed,
                        method_specs=[
                            {"tier": "T0", "method_id": "raw_pair", "col": "raw_pair", "base_model": base_lbl, "use_weather_aux": False, "raw_col": "raw_pair", "fix5_col": "fix5_pair"},
                            {"tier": "T1", "method_id": "fix5_pair", "col": "fix5_pair", "base_model": base_lbl, "use_weather_aux": False, "raw_col": "raw_pair", "fix5_col": "fix5_pair"},
                            {"tier": "T1", "method_id": "adapt_step_pair", "col": "adapt_step_pair", "base_model": base_lbl, "use_weather_aux": False, "raw_col": "raw_pair", "fix5_col": "fix5_pair"},
                            {"tier": "T2_wx", "method_id": "t2_adapt_pair_wx", "col": "t2_adapt_pair_wx", "base_model": base_lbl, "use_weather_aux": True, "raw_col": "raw_pair", "fix5_col": "fix5_pair"},
                            {"tier": "T2_nowx", "method_id": "t2_adapt_pair_nowx", "col": "t2_adapt_pair_nowx", "base_model": base_lbl, "use_weather_aux": False, "raw_col": "raw_pair", "fix5_col": "fix5_pair"},
                            {"tier": "T5", "method_id": "tp07_pred", "col": "tp07_pred", "base_model": "TP07", "use_weather_aux": True, "raw_col": "raw_pair", "fix5_col": "fix5_pair"},
                        ],
                    )
                )

    aws_df = pd.DataFrame(all_rows, columns=list(AWS_BREAKDOWN_COLUMNS))
    # Assert unique primary key
    pk_cols = ["level", "stratum", "subset_key", "tier", "method_id"]
    if aws_df.duplicated(subset=pk_cols).any():
        raise AssertionError("Duplicate primary keys detected in fair_baseline_aws_breakdown.csv")

    # Build concise AWS summary for fair_baseline_summary.json
    aifs_all_n = int(aws_wide["raw_aifs"].notna().sum())
    aifs_g1_n = int(aws_wide.loc[masks_slots["aws_g1"], "raw_aifs"].notna().sum())
    aifs_g1_djf_n = int(aws_wide.loc[masks_slots["aws_g1_djf"], "raw_aifs"].notna().sum())
    aifs_stns = sorted(aws_wide.loc[aws_wide["raw_aifs"].notna(), "station_id"].astype(str).unique().tolist())

    key_strata_slots: dict[str, Any] = {}
    for st in ("aws_all", "aws_all_ge4500", "aws_all_ge5000", "aws_g1", "aws_g1_djf", "aws_g1_djf_ridge", "aws_g1_djf_valley"):
        st_dict: dict[str, Any] = {}
        for skey in ("all_avail", "ifs_gfs", "gfs", "ifs", "aifs_1stn"):
            sub = aws_df[(aws_df["level"] == "slots") & (aws_df["stratum"] == st) & (aws_df["subset_key"] == skey)]
            if len(sub) == 0:
                continue
            st_dict[skey] = {
                "n_rows": int(sub["n_rows"].iloc[0]),
                "n_stations": int(sub["n_stations"].iloc[0]),
                "n_weeks": int(sub["n_weeks"].iloc[0]),
                "single_station_warning": bool(sub["single_station_warning"].iloc[0]),
                "methods": {
                    str(r.method_id): {
                        "tier": str(r.tier),
                        "mae_row": float(r.mae_row),
                        "mae_station_equal": float(r.mae_station_equal),
                        "bias_row": float(r.bias_row),
                        "gain_tp07_minus_method_row": float(r.gain_tp07_minus_method_row),
                        "ci_lo_tp07_minus_method_row": None if pd.isna(r.ci_lo_tp07_minus_method_row) else float(r.ci_lo_tp07_minus_method_row),
                        "ci_hi_tp07_minus_method_row": None if pd.isna(r.ci_hi_tp07_minus_method_row) else float(r.ci_hi_tp07_minus_method_row),
                    }
                    for r in sub.itertuples(index=False)
                },
            }
        key_strata_slots[st] = st_dict

    key_strata_pairs: dict[str, Any] = {}
    for st in ("aws_all", "aws_all_ge4500", "aws_all_ge5000", "aws_g1", "aws_g1_djf", "aws_g1_djf_ridge", "aws_g1_djf_valley"):
        st_dict = {}
        for skey in ("all_pairs", "gfs", "ifs", "aifs_1stn"):
            sub = aws_df[(aws_df["level"] == "pairs") & (aws_df["stratum"] == st) & (aws_df["subset_key"] == skey)]
            if len(sub) == 0:
                continue
            st_dict[skey] = {
                "n_rows": int(sub["n_rows"].iloc[0]),
                "n_stations": int(sub["n_stations"].iloc[0]),
                "n_weeks": int(sub["n_weeks"].iloc[0]),
                "single_station_warning": bool(sub["single_station_warning"].iloc[0]),
                "methods": {
                    str(r.method_id): {
                        "tier": str(r.tier),
                        "mae_row": float(r.mae_row),
                        "mae_station_equal": float(r.mae_station_equal),
                        "bias_row": float(r.bias_row),
                        "gain_tp07_minus_method_row": float(r.gain_tp07_minus_method_row),
                    }
                    for r in sub.itertuples(index=False)
                },
            }
        key_strata_pairs[st] = st_dict

    aws_parity = {
        "aws_slots_rows_checked": 108_034,
        "aws_slots_tp07_pred_max_abs_diff": slots_pred_diff,
        "aws_slots_tp07_cold_max_abs_diff": slots_cold_diff,
        "aws_slots_tp07_prior_max_abs_diff": slots_prior_diff,
        "aws_pairs_rows_checked": 159_186,
        "aws_pairs_tp07_pred_max_abs_diff": pairs_pred_diff,
        "aws_cold_identity_max_abs_diff": aws_cold_diff,
    }
    aws_summary = {
        "denominators_verified": denoms_ok,
        "zero_history_verified": True,
        "max_aws_n_eff": max_aws_n_eff,
        "cross_model_dz_sign_flip_stations": sign_flip_audit["stations"],
        "cross_model_dz_sign_flip_details": sign_flip_audit["details"],
        "aifs_single_station_caveat": {
            "station_id": aifs_stns[0] if len(aifs_stns) == 1 else ",".join(aifs_stns),
            "n_stations": len(aifs_stns),
            "n_slots_all": aifs_all_n,
            "n_slots_g1": aifs_g1_n,
            "n_slots_g1_djf": aifs_g1_djf_n,
        },
        "key_strata_slots": key_strata_slots,
        "key_strata_pairs": key_strata_pairs,
    }
    return aws_df, aws_summary, aws_parity


__all__ = [
    "AWS_BREAKDOWN_COLUMNS",
    "detect_cross_model_dz_sign_flips",
    "evaluate_research_aws_fair_baselines",
]
