"""Exact operational & Research AWS cohort masks, denominator verifiers, and evaluators.

Locks all TP06 Gate 1 denominators (`train_fit=27,664`, `val_all=22,826`, `val_core=10,816`,
`test_all=21,494`, `test_core=7,962 = 7,325 [27-yr] + 637 [26-short]`, `winter_core=1,419`,
`winter_tibet_4=213`, `holdout_core=2,164`, `winter_holdout=478`, `Leave-Tibet-Out`) and all
16 Research AWS strata (pair-level `159,186` / `12,834` & slot-level `108,034` / `6,668`).
"""

from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.common.constants import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    GATE1_LEADS,
    GATE1_MIN_MODELS,
    HOLDOUT_9_IDS,
    RESEARCH_AWS_GE4500_18_IDS,
    RESEARCH_AWS_GE5000_9_IDS,
    TEST_VALID_MIN_UTC,
    TIBET_14_IDS,
    TIBET_WINTER_4_IDS,
    TRAIN_VALID_MAX_UTC,
    WINTER_2526_END_UTC,
    WINTER_2526_START_UTC,
)
from tp07.common.runtime import to_utc_ns
from tp07.eval.scoring import score_paired_comparison, score_single_model

# Exact verified Gate-1 operational cohort denominators: {cohort: (rows, stations, cells)}
EXPECTED_OP_COHORT_COUNTS: dict[str, dict[str, int]] = {
    "train_fit": {"rows": 27_664, "stations": 127, "cells": 370},
    "val_all": {"rows": 22_826, "stations": 123, "cells": 363},
    "val_core": {"rows": 10_816, "stations": 53, "cells": 159},
    "test_all": {"rows": 21_494, "stations": 120, "cells": 360},
    "test_core": {"rows": 7_962, "stations": 53, "cells": 159},
    "test_core_27yr": {"rows": 7_325, "stations": 27, "cells": 81},
    "test_core_26short": {"rows": 637, "stations": 26, "cells": 78},
    "winter_core": {"rows": 1_419, "stations": 27, "cells": 81},
    "winter_tibet_4": {"rows": 213, "stations": 4, "cells": 12},
    "djf_all_core": {"rows": 1_538, "stations": 27, "cells": 81},
    "holdout_core": {"rows": 2_164, "stations": 9, "cells": 27},
    "winter_holdout": {"rows": 478, "stations": 9, "cells": 27},
    "djf_all_holdout": {"rows": 485, "stations": 9, "cells": 27},
    "lto_val_tibet_djf": {"rows": 533, "stations": 10, "cells": 30},
    "lto_test_tibet_all": {"rows": 1_299, "stations": 10, "cells": 30},
    "lto_test_tibet_win": {"rows": 213, "stations": 4, "cells": 12},
}

# Exact verified Research AWS cohort denominators at pair level & unique slot level
EXPECTED_AWS_COHORT_COUNTS: dict[str, dict[str, dict[str, int]]] = {
    "pairs": {
        "aws_all": {"rows": 159_186, "stations": 30},
        "aws_all_ge4500": {"rows": 96_697, "stations": 18},
        "aws_all_ge5000": {"rows": 45_212, "stations": 9},
        "aws_all_djf": {"rows": 35_081, "stations": 16},
        "aws_all_djf_ge4500": {"rows": 20_996, "stations": 9},
        "aws_all_djf_ge5000": {"rows": 10_250, "stations": 4},
        "aws_all_djf_ridge": {"rows": 7_969, "stations": 3},
        "aws_all_djf_valley": {"rows": 27_112, "stations": 14},
        "aws_g1": {"rows": 12_834, "stations": 29},
        "aws_g1_ge4500": {"rows": 7_708, "stations": 17},
        "aws_g1_ge5000": {"rows": 3_455, "stations": 8},
        "aws_g1_djf": {"rows": 2_897, "stations": 15},
        "aws_g1_djf_ge4500": {"rows": 1_715, "stations": 8},
        "aws_g1_djf_ge5000": {"rows": 796, "stations": 3},
        "aws_g1_djf_ridge": {"rows": 678, "stations": 3},
        "aws_g1_djf_valley": {"rows": 2_219, "stations": 13},
    },
    "slots": {
        "aws_all": {"rows": 108_034, "stations": 30},
        "aws_all_ge4500": {"rows": 65_306, "stations": 18},
        "aws_all_ge5000": {"rows": 30_432, "stations": 9},
        "aws_all_djf": {"rows": 22_957, "stations": 16},
        "aws_all_djf_ge4500": {"rows": 13_629, "stations": 9},
        "aws_all_djf_ge5000": {"rows": 6_794, "stations": 4},
        "aws_all_djf_ridge": {"rows": 5_031, "stations": 3},
        "aws_all_djf_valley": {"rows": 17_926, "stations": 14},
        "aws_g1": {"rows": 6_668, "stations": 29},
        "aws_g1_ge4500": {"rows": 4_004, "stations": 17},
        "aws_g1_ge5000": {"rows": 1_827, "stations": 8},
        "aws_g1_djf": {"rows": 1_420, "stations": 15},
        "aws_g1_djf_ge4500": {"rows": 834, "stations": 8},
        "aws_g1_djf_ge5000": {"rows": 405, "stations": 3},
        "aws_g1_djf_ridge": {"rows": 343, "stations": 3},
        "aws_g1_djf_valley": {"rows": 1_077, "stations": 13},
    },
}

DEFAULT_EVAL_COHORTS: tuple[str, ...] = (
    "val_core",
    "test_core",
    "test_core_27yr",
    "test_core_26short",
    "winter_core",
    "winter_tibet_4",
    "holdout_core",
    "winter_holdout",
)


def _pick_col(df: pd.DataFrame, candidates: Sequence[str], *, required: bool = True) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"None of required columns {list(candidates)} present in DataFrame")
    return None


def _normalize_eval_frame(df: pd.DataFrame) -> dict[str, Any]:
    """Extract normalized station/timestamp/lead/split arrays without copying feature columns."""
    stn_c = _pick_col(df, ("station_id", "station"))
    valid_c = _pick_col(df, ("forecast_valid_time", "valid"))
    init_c = _pick_col(df, ("forecast_init_time", "init"))
    lead_c = _pick_col(df, ("forecast_lead_hours", "lead"))
    split_c = _pick_col(df, ("split",), required=False)

    assert stn_c is not None and valid_c is not None and init_c is not None and lead_c is not None
    stations = df[stn_c].astype(str).to_numpy()
    valid_ts = to_utc_ns(df[valid_c])
    init_ts = to_utc_ns(df[init_c])
    leads = pd.to_numeric(df[lead_c]).to_numpy(dtype=np.int64)
    splits = df[split_c].astype(str).to_numpy() if split_c is not None else np.full(len(df), "", dtype=object)

    return {
        "station_col": stn_c,
        "valid_col": valid_c,
        "init_col": init_c,
        "lead_col": lead_c,
        "stations": stations,
        "valid_ts": valid_ts,
        "init_ts": init_ts,
        "leads": leads,
        "splits": splits,
    }


def operational_cohort_masks(
    df: pd.DataFrame,
    *,
    n_models_col: str | None = None,
    min_models: int = GATE1_MIN_MODELS,
) -> dict[str, np.ndarray]:
    """Build exact boolean cohort masks for operational Gate-1 evaluation and diagnostics."""
    norm = _normalize_eval_frame(df)
    stations = norm["stations"]
    valid_ts = norm["valid_ts"]
    leads = norm["leads"]
    splits = norm["splits"]

    nm_col = (
        n_models_col
        if (n_models_col is not None and n_models_col in df.columns)
        else _pick_col(df, ("n_models_avail", "d8_n_models_avail", "n_models"), required=False)
    )
    if nm_col is not None:
        elig_models = pd.to_numeric(df[nm_col], errors="coerce").fillna(0).to_numpy() >= int(min_models)
    else:
        # Predictions CSV (46,484 rows) is already pre-filtered to n_models >= 3
        elig_models = np.ones(len(df), dtype=bool)

    gate1_grid = (valid_ts.dt.hour.to_numpy() == 0) & np.isin(leads, GATE1_LEADS)
    elig = elig_models & gate1_grid

    ts_train_max = pd.Timestamp(TRAIN_VALID_MAX_UTC)
    ts_test_min = pd.Timestamp(TEST_VALID_MIN_UTC)
    ts_win_start = pd.Timestamp(WINTER_2526_START_UTC)
    ts_win_end = pd.Timestamp(WINTER_2526_END_UTC)

    in_win_2526 = ((valid_ts >= ts_win_start) & (valid_ts <= ts_win_end)).to_numpy(dtype=bool)
    in_djf = valid_ts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
    is_core53 = np.isin(stations, CORE_53_IDS)
    is_core27 = np.isin(stations, CORE_27_YR_IDS)
    is_core26 = np.isin(stations, CORE_26_SHORT_IDS)
    is_holdout9 = np.isin(stations, HOLDOUT_9_IDS)
    is_tibet14 = np.isin(stations, TIBET_14_IDS)
    is_tibet_w4 = np.isin(stations, TIBET_WINTER_4_IDS)

    train_fit = elig & (splits == "train") & (valid_ts <= ts_train_max).to_numpy(dtype=bool)
    val_all = elig & (splits == "val")
    val_core = val_all & is_core53
    test_all = elig & (splits == "test")
    test_core = test_all & is_core53
    test_core_27yr = test_core & is_core27
    test_core_26short = test_core & is_core26
    winter_core = test_core & in_win_2526
    winter_tibet_4 = winter_core & is_tibet_w4
    djf_all_core = test_core & in_djf

    # CRITICAL: filter holdout_core strictly on forecast_valid_time >= 2025-07-15 (2,164 rows)
    holdout_core = (
        elig
        & (splits == "holdout_test")
        & is_holdout9
        & (valid_ts >= ts_test_min).to_numpy(dtype=bool)
    )
    winter_holdout = holdout_core & in_win_2526
    djf_all_holdout = holdout_core & in_djf

    lto_val_tibet_djf = val_core & is_tibet14 & in_djf
    lto_test_tibet_all = test_core & is_tibet14
    lto_test_tibet_win = winter_core & is_tibet14

    return {
        "train_fit": train_fit,
        "val_all": val_all,
        "val_core": val_core,
        "test_all": test_all,
        "test_core": test_core,
        "test_core_27yr": test_core_27yr,
        "test_core_26short": test_core_26short,
        "winter_core": winter_core,
        "winter_tibet_4": winter_tibet_4,
        "djf_all_core": djf_all_core,
        "holdout_core": holdout_core,
        "winter_holdout": winter_holdout,
        "djf_all_holdout": djf_all_holdout,
        "lto_val_tibet_djf": lto_val_tibet_djf,
        "lto_test_tibet_all": lto_test_tibet_all,
        "lto_test_tibet_win": lto_test_tibet_win,
    }


def research_aws_cohort_masks(
    df: pd.DataFrame,
    *,
    dz_col: str = "dz_model_m",
) -> dict[str, np.ndarray]:
    """Build exact boolean cohort masks for all 16 Research AWS strata."""
    norm = _normalize_eval_frame(df)
    stations = norm["stations"]
    valid_ts = norm["valid_ts"]
    init_ts = norm["init_ts"]
    leads = norm["leads"]

    # Resolve elevation (>=4500m / >=5000m)
    if "station_elev_m" in df.columns:
        elev = pd.to_numeric(df["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
        ge4500 = elev >= 4500.0
        ge5000 = elev >= 5000.0
    elif "elevation" in df.columns:
        elev = pd.to_numeric(df["elevation"], errors="coerce").to_numpy(dtype=np.float64)
        ge4500 = elev >= 4500.0
        ge5000 = elev >= 5000.0
    else:
        ge4500 = np.isin(stations, RESEARCH_AWS_GE4500_18_IDS)
        ge5000 = np.isin(stations, RESEARCH_AWS_GE5000_9_IDS)

    # Resolve dz column for DJF ridge (dz <= 0) vs valley (dz > 0)
    resolved_dz = (
        dz_col
        if dz_col in df.columns
        else _pick_col(df, ("dz_model_m", "mean_dz_wmean", "dz_GFS"), required=True)
    )
    assert resolved_dz is not None
    dz = pd.to_numeric(df[resolved_dz], errors="coerce").to_numpy(dtype=np.float64)
    is_ridge = np.isfinite(dz) & (dz <= 0.0)
    is_valley = np.isfinite(dz) & (dz > 0.0)

    is_djf = valid_ts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
    if "init_cycle_utc" in df.columns:
        is_00z = pd.to_numeric(df["init_cycle_utc"], errors="coerce").to_numpy() == 0
    else:
        is_00z = init_ts.dt.hour.to_numpy() == 0
    is_g1 = is_00z & np.isin(leads, GATE1_LEADS)

    all_m = np.ones(len(df), dtype=bool)
    return {
        "aws_all": all_m,
        "aws_all_ge4500": ge4500,
        "aws_all_ge5000": ge5000,
        "aws_all_djf": is_djf,
        "aws_all_djf_ge4500": is_djf & ge4500,
        "aws_all_djf_ge5000": is_djf & ge5000,
        "aws_all_djf_ridge": is_djf & is_ridge,
        "aws_all_djf_valley": is_djf & is_valley,
        "aws_g1": is_g1,
        "aws_g1_ge4500": is_g1 & ge4500,
        "aws_g1_ge5000": is_g1 & ge5000,
        "aws_g1_djf": is_g1 & is_djf,
        "aws_g1_djf_ge4500": is_g1 & is_djf & ge4500,
        "aws_g1_djf_ge5000": is_g1 & is_djf & ge5000,
        "aws_g1_djf_ridge": is_g1 & is_djf & is_ridge,
        "aws_g1_djf_valley": is_g1 & is_djf & is_valley,
    }


def leave_tibet_out_masks(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return `(train_non_tibet_mask, eval_tibet_mask)` guaranteeing zero Tibet/holdout/AWS in train."""
    norm = _normalize_eval_frame(df)
    stations = norm["stations"]
    splits = norm["splits"]
    valid_ts = norm["valid_ts"]

    is_tibet = np.isin(stations, TIBET_14_IDS)
    is_holdout = np.isin(stations, HOLDOUT_9_IDS)
    is_aws = np.array([s.startswith("RES_") for s in stations], dtype=bool)

    train_base = (splits == "train") & (valid_ts <= pd.Timestamp(TRAIN_VALID_MAX_UTC)).to_numpy(dtype=bool)
    train_non_tibet = train_base & (~is_tibet) & (~is_holdout) & (~is_aws)
    eval_tibet = is_tibet & (~is_holdout) & (~is_aws)
    return train_non_tibet, eval_tibet


def verify_operational_cohort_denominators(
    df: pd.DataFrame,
    cohorts: Sequence[str] | None = None,
    *,
    n_models_col: str | None = None,
) -> dict[str, dict[str, int]]:
    """Verify exact `(rows, stations, cells)` against `EXPECTED_OP_COHORT_COUNTS`."""
    norm = _normalize_eval_frame(df)
    masks = operational_cohort_masks(df, n_models_col=n_models_col)
    keys = list(cohorts) if cohorts is not None else list(EXPECTED_OP_COHORT_COUNTS.keys())

    observed: dict[str, dict[str, int]] = {}
    errors: list[str] = []
    stn_c = norm["station_col"]
    lead_c = norm["lead_col"]

    for k in keys:
        if k not in EXPECTED_OP_COHORT_COUNTS:
            raise KeyError(f"Unknown operational cohort {k!r}")
        m = masks[k]
        sub = df.loc[m]
        n_rows = int(len(sub))
        n_stns = int(sub[stn_c].astype(str).nunique())
        n_cells = int(sub[[stn_c, lead_c]].drop_duplicates().shape[0])
        observed[k] = {"rows": n_rows, "stations": n_stns, "cells": n_cells}
        exp = EXPECTED_OP_COHORT_COUNTS[k]
        if observed[k] != exp:
            errors.append(f"{k}: got {observed[k]} != expected {exp}")

    if errors:
        raise ValueError("Operational cohort denominator mismatch: " + "; ".join(errors))
    return observed


def verify_aws_cohort_denominators(
    df: pd.DataFrame,
    *,
    level: Literal["pairs", "slots"] = "pairs",
    dz_col: str = "dz_model_m",
    cohorts: Sequence[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Verify exact Research AWS `(rows, stations)` against `EXPECTED_AWS_COHORT_COUNTS[level]`."""
    if level not in EXPECTED_AWS_COHORT_COUNTS:
        raise ValueError(f"level must be 'pairs' or 'slots', got {level!r}")
    norm = _normalize_eval_frame(df)
    masks = research_aws_cohort_masks(df, dz_col=dz_col)
    exp_table = EXPECTED_AWS_COHORT_COUNTS[level]
    keys = list(cohorts) if cohorts is not None else list(exp_table.keys())

    observed: dict[str, dict[str, int]] = {}
    errors: list[str] = []
    stn_c = norm["station_col"]

    for k in keys:
        if k not in exp_table:
            raise KeyError(f"Unknown AWS cohort {k!r}")
        m = masks[k]
        sub = df.loc[m]
        n_rows = int(len(sub))
        n_stns = int(sub[stn_c].astype(str).nunique())
        observed[k] = {"rows": n_rows, "stations": n_stns}
        exp = exp_table[k]
        if observed[k] != exp:
            errors.append(f"{k}: got {observed[k]} != expected {exp}")

    if errors:
        raise ValueError(f"AWS ({level}) cohort denominator mismatch: " + "; ".join(errors))
    return observed


def evaluate_operational_cohorts(
    df: pd.DataFrame,
    pred_col: str,
    obs_col: str = "observation_value",
    *,
    baseline_cols: Mapping[str, str] | None = None,
    cohorts: Sequence[str] | None = None,
    bootstrap: bool = True,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    n_models_col: str | None = None,
) -> dict[str, Any]:
    """Evaluate `pred_col` across operational cohorts with mandatory 27-yr / 26-short split reporting."""
    norm = _normalize_eval_frame(df)
    masks = operational_cohort_masks(df, n_models_col=n_models_col)

    req = list(cohorts) if cohorts is not None else list(DEFAULT_EVAL_COHORTS)
    # Mandatory split reporting rule: test_core MUST always be accompanied by 27-yr & 26-short
    if "test_core" in req:
        for must_have in ("test_core_27yr", "test_core_26short"):
            if must_have not in req:
                req.append(must_have)

    obs_c = obs_col if obs_col in df.columns else _pick_col(df, ("observation_value", "obs"))
    assert obs_c is not None
    baselines = dict(baseline_cols) if baseline_cols is not None else {}

    out: dict[str, Any] = {}
    for cohort_name in req:
        if cohort_name not in masks:
            raise KeyError(f"Unknown operational cohort {cohort_name!r}")
        sub = df.loc[masks[cohort_name]]
        entry = score_single_model(
            sub,
            pred_col,
            obs_col=obs_c,
            station_col=norm["station_col"],
            lead_col=norm["lead_col"],
            init_col=norm["init_col"],
            valid_col=norm["valid_col"],
        )
        comparisons: dict[str, Any] = {}
        for label, b_col in baselines.items():
            if b_col in sub.columns:
                comparisons[label] = score_paired_comparison(
                    sub,
                    b_col,
                    pred_col,
                    obs_col=obs_c,
                    station_col=norm["station_col"],
                    lead_col=norm["lead_col"],
                    init_col=norm["init_col"],
                    draws=draws if bootstrap else 0,
                    seed=seed,
                    weighting="cell",
                )
        entry["vs_baselines"] = comparisons
        out[cohort_name] = entry
    return out


def evaluate_research_aws_cohorts(
    df: pd.DataFrame,
    pred_col: str,
    obs_col: str = "observation_value",
    *,
    raw_col: str = "forecast_value",
    fix5_col: str | None = None,
    dz_col: str = "dz_model_m",
    cohorts: Sequence[str] | None = None,
    bootstrap: bool = True,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate `pred_col` across Research AWS strata with row-weighted, station-equal & paired CIs."""
    work = df.copy()
    norm = _normalize_eval_frame(work)
    obs_c = obs_col if obs_col in work.columns else _pick_col(work, ("observation_value", "obs"))
    assert obs_c is not None

    resolved_dz = (
        dz_col
        if dz_col in work.columns
        else _pick_col(work, ("dz_model_m", "mean_dz_wmean", "dz_GFS"), required=True)
    )
    assert resolved_dz is not None

    # Auto-compute fixed -0.005 * clip(dz, -2000, 2000) baseline if raw_col exists and fix5_col not provided
    actual_fix5_col = fix5_col
    if actual_fix5_col is None and raw_col in work.columns:
        actual_fix5_col = "_aws_fix5_baseline"
        dz_c = np.nan_to_num(
            pd.to_numeric(work[resolved_dz], errors="coerce").to_numpy(dtype=np.float64),
            nan=0.0,
        ).clip(-DZ_CLIP_M, DZ_CLIP_M)
        raw_v = pd.to_numeric(work[raw_col], errors="coerce").to_numpy(dtype=np.float64)
        work[actual_fix5_col] = raw_v + FIXED_LAPSE_GAMMA * dz_c

    masks = research_aws_cohort_masks(work, dz_col=resolved_dz)
    req = list(cohorts) if cohorts is not None else list(masks.keys())

    out: dict[str, Any] = {}
    for cname in req:
        if cname not in masks:
            raise KeyError(f"Unknown AWS cohort {cname!r}")
        sub = work.loc[masks[cname]]
        if sub.empty:
            out[cname] = {"n": 0, "stations": 0}
            continue
        entry = score_single_model(
            sub,
            pred_col,
            obs_col=obs_c,
            station_col=norm["station_col"],
            lead_col=norm["lead_col"],
            init_col=norm["init_col"],
            valid_col=norm["valid_col"],
        )
        comparisons: dict[str, Any] = {}
        for label, b_col in (("raw", raw_col), ("fix5", actual_fix5_col)):
            if b_col is not None and b_col in sub.columns:
                pair_ok = (
                    pd.to_numeric(sub[b_col], errors="coerce").notna()
                    & pd.to_numeric(sub[pred_col], errors="coerce").notna()
                    & pd.to_numeric(sub[obs_c], errors="coerce").notna()
                )
                sub_pair = sub.loc[pair_ok]
                if sub_pair.empty:
                    continue
                comparisons[f"{label}_row"] = score_paired_comparison(
                    sub_pair,
                    b_col,
                    pred_col,
                    obs_col=obs_c,
                    station_col=norm["station_col"],
                    lead_col=norm["lead_col"],
                    init_col=norm["init_col"],
                    draws=draws if bootstrap else 0,
                    seed=seed,
                    weighting="row",
                )
                comparisons[f"{label}_station_equal"] = score_paired_comparison(
                    sub_pair,
                    b_col,
                    pred_col,
                    obs_col=obs_c,
                    station_col=norm["station_col"],
                    lead_col=norm["lead_col"],
                    init_col=norm["init_col"],
                    draws=draws if bootstrap else 0,
                    seed=seed,
                    weighting="station",
                )
        entry["vs_baselines"] = comparisons
        out[cname] = entry
    return out
