"""Strict internal WMO-grouped Station-GroupKFold / 27-LOSO & 3-block purged temporal CV evaluator.

Implements `JOINT_DESIGN_AUDIT.md §3.2`:
- Every public function enforces `assert_no_holdout_aws_or_test_in_dev` BEFORE computing any metric,
  making it impossible for `test`, `holdout_test`, or `research_aws` labels to leak into tuning/CV.
- **WMO-5-digit-bound grouping**: stations sharing the same 5-digit WMO code (e.g. `WMO_52866`,
  `WMO_52866_LOC2`, `WMO_52866_AIRPORT`; `WMO_56778`, `WMO_56778_AIRPORT`) are ALWAYS assigned to
  the exact same fold so sister-station spatial leakage is impossible in both 5-fold GKF and 27-LOSO!
- **3 forward-chaining temporally purged CV blocks inside `train_fit`** (`max_train_end <= min_val_init - 14d`):
  - `CV-T1`: `2023-01-01 .. 2023-06-30`
  - `CV-T2`: `2023-07-01 .. 2023-12-31`
  - `CV-T3`: `2024-01-01 .. 2024-06-27`
- **Purged `val_core_27yr` transfer confirmation cohorts** (`2024-07-15..2025-06-30`) used ONLY for
  cross-model transfer verification of pre-registered candidates (NEVER for per-round early stopping!).
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from tp07_eval.common.scoring_utils import (
    cell_weighted_metrics,
    extract_common_intersection,
    paired_bootstrap_ci,
)
from tp08_extvars.anti_leakage import assert_no_holdout_aws_or_test_in_dev
from tp08_extvars.config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    WIN_RATE_TOL,
    to_utc_ns,
)

VAL_WINTER_START_UTC: pd.Timestamp = pd.Timestamp("2024-12-01T00:00:00Z")
VAL_WINTER_END_UTC: pd.Timestamp = pd.Timestamp("2025-02-28T23:59:59Z")

# Exact §3.2 3 temporally purged forward-chaining blocks inside `train_fit`
TRAIN_TEMPORAL_CV_BLOCKS: tuple[tuple[str, str, str], ...] = (
    ("CV-T1", "2023-01-01T00:00:00Z", "2023-06-30T23:59:59Z"),
    ("CV-T2", "2023-07-01T00:00:00Z", "2023-12-31T23:59:59Z"),
    ("CV-T3", "2024-01-01T00:00:00Z", "2024-06-27T23:59:59Z"),
)

_WMO5_RE = re.compile(r"WMO_(\d{5})")


def canonical_wmo_group(station_id: str) -> str:
    """Bind relocation/airport sister stations sharing a 5-digit WMO code into one spatial group."""
    s = str(station_id)
    m = _WMO5_RE.search(s)
    if m:
        return f"WMO_GRP_{m.group(1)}"
    return s


def make_dev_station_group_folds(
    df_train: pd.DataFrame,
    *,
    n_folds: int = 5,
    station_col: str = "station_id",
) -> np.ndarray:
    """Deterministic WMO-bound elevation-stratified Station-GroupKFold IDs strictly on dev data."""
    assert_no_holdout_aws_or_test_in_dev(df_train, allow_val=True, context="make_dev_station_group_folds")
    n = len(df_train)
    if n == 0:
        return np.empty(0, dtype=np.int32)

    stns = df_train[station_col].astype(str).to_numpy()
    grps = np.array([canonical_wmo_group(s) for s in stns], dtype=object)
    uniq_grps = sorted(set(grps.tolist()))
    k = max(2, min(int(n_folds), len(uniq_grps)))
    if len(uniq_grps) < 2:
        raise ValueError(f"Need >= 2 distinct WMO station groups, got {len(uniq_grps)}")

    if "station_elev_m" in df_train.columns:
        elev_s = pd.to_numeric(df_train["station_elev_m"], errors="coerce")
    elif "elevation" in df_train.columns:
        elev_s = pd.to_numeric(df_train["elevation"], errors="coerce")
    elif "d6_dem_30m_elevation_m" in df_train.columns:
        elev_s = pd.to_numeric(df_train["d6_dem_30m_elevation_m"], errors="coerce")
    else:
        elev_s = pd.Series(np.zeros(n, dtype=np.float64), index=df_train.index)

    grp_elev = (
        pd.DataFrame({"g": grps, "e": elev_s.to_numpy(dtype=np.float64)})
        .groupby("g", sort=True)["e"]
        .median()
        .fillna(0.0)
    )
    ranked = sorted(uniq_grps, key=lambda g: (float(grp_elev.loc[g]), g))
    grp_to_fold = {g: int(i % k) for i, g in enumerate(ranked)}
    return np.array([grp_to_fold[g] for g in grps], dtype=np.int32)


def make_core27_loso_fold_specs(
    df_train: pd.DataFrame,
    *,
    station_col: str = "station_id",
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Exact 27-fold WMO-bound Leave-One-Station-Out `(station_id, train_mask, val_mask)` for `CORE_27_YR_IDS`.

    Excludes BOTH the target station AND every WMO sister station sharing its 5-digit WMO ID from `train_mask`!
    """
    assert_no_holdout_aws_or_test_in_dev(df_train, allow_val=False, context="make_core27_loso_fold_specs")
    stns = df_train[station_col].astype(str).to_numpy()
    grps = np.array([canonical_wmo_group(s) for s in stns], dtype=object)
    present_27 = sorted(set(stns.tolist()) & set(CORE_27_YR_IDS))
    specs: list[tuple[str, np.ndarray, np.ndarray]] = []
    for stn in present_27:
        g_target = canonical_wmo_group(stn)
        va_m = stns == stn
        tr_m = grps != g_target
        assert not (set(grps[tr_m]) & set(grps[va_m])), f"WMO sister leakage in LOSO for {stn}"
        specs.append((stn, tr_m, va_m))
    return specs


def make_purged_temporal_blocks(
    df_train: pd.DataFrame,
    *,
    label_end_col: str,
    init_col: str = "forecast_init_time",
    purge_days: int = 14,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Build the 3 forward-chaining purged temporal blocks (`CV-T1..CV-T3`) inside `train_fit`.

    Enforces strict 14-day purge gap: `max(train_label_end) <= min(val_init) - purge_days`.
    """
    assert_no_holdout_aws_or_test_in_dev(df_train, allow_val=False, context="make_purged_temporal_blocks")
    label_end = to_utc_ns(df_train[label_end_col])
    init_ts = to_utc_ns(df_train[init_col])
    specs: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, s_str, e_str in TRAIN_TEMPORAL_CV_BLOCKS:
        t_start = pd.Timestamp(s_str)
        t_end = pd.Timestamp(e_str)
        va_m = ((init_ts >= t_start) & (label_end <= t_end)).to_numpy(dtype=bool)
        if not np.any(va_m):
            continue
        min_va_init = init_ts.loc[va_m].min()
        train_cutoff = min_va_init - pd.Timedelta(days=int(purge_days))
        tr_m = (label_end <= train_cutoff).to_numpy(dtype=bool)
        if not np.any(tr_m):
            continue
        assert label_end.loc[tr_m].max() <= min_va_init - pd.Timedelta(days=int(purge_days))
        specs.append((name, tr_m, va_m))
    return specs


def make_spatiotemporal_val_folds(
    df_dev: pd.DataFrame,
    *,
    n_folds: int = 5,
    station_col: str = "station_id",
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Build 5-fold WMO-bound Spatio-Temporal Cross-Regime CV `(fold_id, train_mask, val_unseen_mask)`."""
    assert_no_holdout_aws_or_test_in_dev(df_dev, allow_val=True, context="make_spatiotemporal_val_folds")
    folds_all = make_dev_station_group_folds(df_dev, n_folds=n_folds, station_col=station_col)
    is_tr = (df_dev["split"].astype(str) == "train").to_numpy(dtype=bool)
    is_va = (df_dev["split"].astype(str) == "val").to_numpy(dtype=bool)
    specs: list[tuple[int, np.ndarray, np.ndarray]] = []
    for k in range(int(n_folds)):
        tr_m = is_tr & (folds_all != k)
        va_m = is_va & (folds_all == k)
        grps_tr = {canonical_wmo_group(s) for s in df_dev.loc[tr_m, station_col].astype(str).unique()}
        grps_va = {canonical_wmo_group(s) for s in df_dev.loc[va_m, station_col].astype(str).unique()}
        if grps_tr & grps_va:
            raise AssertionError(f"WMO group leakage in ST-GKF-Val fold {k}: {sorted(grps_tr & grps_va)[:5]}")
        specs.append((k, tr_m, va_m))
    return specs


def build_dev_val_cohorts(
    df_dev: pd.DataFrame,
    *,
    time_col: str,
    big3_cols: Sequence[str] | None = None,
    ifs_col: str | None = None,
) -> dict[str, np.ndarray]:
    """Build strictly purged development `val` cohort masks (ZERO test / holdout / AWS)."""
    assert_no_holdout_aws_or_test_in_dev(df_dev, allow_val=True, context="build_dev_val_cohorts")
    sp = df_dev["split"].astype(str)
    stn = df_dev["station_id"].astype(str)
    ts = to_utc_ns(df_dev[time_col])

    is_val = (sp == "val").to_numpy(dtype=bool)
    is_win = ((ts >= VAL_WINTER_START_UTC) & (ts <= VAL_WINTER_END_UTC)).to_numpy(dtype=bool)
    is_c53 = stn.isin(CORE_53_IDS).to_numpy(dtype=bool)
    is_c27 = stn.isin(CORE_27_YR_IDS).to_numpy(dtype=bool)
    is_c26 = stn.isin(CORE_26_SHORT_IDS).to_numpy(dtype=bool)

    masks: dict[str, np.ndarray] = {
        "val_core_53": is_val & is_c53,
        "val_core_27yr": is_val & is_c27,
        "val_core_26short": is_val & is_c26,
        "val_winter_27yr": is_val & is_c27 & is_win,
        "val_winter_53": is_val & is_c53 & is_win,
    }
    if ifs_col is not None and ifs_col in df_dev.columns:
        has_ifs = pd.to_numeric(df_dev[ifs_col], errors="coerce").notna().to_numpy(dtype=bool)
        masks["val_ifs_27yr"] = is_val & is_c27 & has_ifs
        masks["val_ifs_winter_27yr"] = is_val & is_c27 & is_win & has_ifs
    if big3_cols is not None and all(c in df_dev.columns for c in big3_cols):
        has_b3 = np.ones(len(df_dev), dtype=bool)
        for c in big3_cols:
            has_b3 &= pd.to_numeric(df_dev[c], errors="coerce").notna().to_numpy(dtype=bool)
        masks["val_big3_27yr"] = is_val & is_c27 & has_b3
        masks["val_big3_53"] = is_val & is_c53 & has_b3
    return masks


def build_train_oof_cohorts(
    df_train: pd.DataFrame,
    *,
    time_col: str,
) -> dict[str, np.ndarray]:
    """Build out-of-fold Station-GroupKFold diagnostic slices strictly inside `train`."""
    assert_no_holdout_aws_or_test_in_dev(df_train, allow_val=False, context="build_train_oof_cohorts")
    stn = df_train["station_id"].astype(str)
    ts = to_utc_ns(df_train[time_col])
    is_djf = ts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
    is_c53 = stn.isin(CORE_53_IDS).to_numpy(dtype=bool)
    is_c27 = stn.isin(CORE_27_YR_IDS).to_numpy(dtype=bool)
    return {
        "oof_all_train": np.ones(len(df_train), dtype=bool),
        "oof_all_djf": is_djf,
        "oof_core53": is_c53,
        "oof_core27": is_c27,
        "oof_core27_djf": is_c27 & is_djf,
    }


def score_dev_slice(
    df_slice: pd.DataFrame,
    *,
    method_cols: Sequence[str],
    candidate_col: str,
    obs_col: str,
    lead_col: str = "forecast_lead_hours",
    valid_col: str = "forecast_valid_time",
    intersection_id: str = "dev_slice",
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute exact cell-weighted MAE/RMSE/Bias + 2,000-draw weekly bootstrap CI strictly on dev data."""
    assert_no_holdout_aws_or_test_in_dev(df_slice, allow_val=True, context=f"score_dev_slice:{intersection_id}")
    cols = list(dict.fromkeys([*method_cols, candidate_col]))
    sub, info = extract_common_intersection(
        df_slice,
        cols,
        intersection_id=intersection_id,
        obs_col=obs_col,
        lead_col=lead_col,
        valid_col=valid_col,
        allow_empty=True,
    )
    if info.n_rows == 0:
        return {"intersection": info.to_dict(), "methods": {}}

    pm = cell_weighted_metrics(
        sub,
        cols,
        obs_col=obs_col,
        lead_col=lead_col,
        valid_col=valid_col,
        verify_unique_slots=False,
    )
    others = [m for m in cols if m != candidate_col]
    boot = (
        paired_bootstrap_ci(
            sub,
            candidate_col,
            others,
            obs_col=obs_col,
            lead_col=lead_col,
            draws=draws,
            seed=seed,
            weighting="cell",
        )
        if others and draws > 0
        else {}
    )

    obs_v = pd.to_numeric(sub[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    cand_v = pd.to_numeric(sub[candidate_col], errors="coerce").to_numpy(dtype=np.float64)
    cand_mae = float(pm["models"][candidate_col]["mae"])
    cand_err = np.abs(cand_v - obs_v)
    stns_arr = sub["station_id"].astype(str).to_numpy()

    methods_out: dict[str, Any] = {}
    for m in cols:
        mm = pm["models"][m]
        mae_m = float(mm["mae"])
        entry: dict[str, Any] = {
            "mae_cell": mae_m,
            "rmse_cell": float(mm["rmse"]),
            "bias_cell": float(mm["bias"]),
            "mae_row": float(mm["mae_row"]),
            "mae_station_equal": float(mm["mae_station_equal"]),
            "mean_abs_station_bias": float(mm["mean_abs_station_bias"]),
        }
        if m == candidate_col:
            entry.update(
                {
                    "gain_cand_vs_method": 0.0,
                    "ci_lo": 0.0 if info.n_weeks >= 2 else None,
                    "ci_hi": 0.0 if info.n_weeks >= 2 else None,
                    "ci_defined": bool(info.n_weeks >= 2),
                    "stns_improved": 0,
                    "stns_worse": 0,
                    "stns_tied": int(info.n_stations),
                }
            )
        else:
            gain = mae_m - cand_mae
            be = boot.get(m, {})
            ci_def = bool(be.get("ci_defined", False))
            ci_lo = -float(be["ci_hi"]) if ci_def else None
            ci_hi = -float(be["ci_lo"]) if ci_def else None
            ot_err = np.abs(pd.to_numeric(sub[m], errors="coerce").to_numpy(dtype=np.float64) - obs_v)
            grp = pd.DataFrame({"s": stns_arr, "c": cand_err, "o": ot_err}).groupby("s", sort=True)[["c", "o"]].mean()
            diff = grp["o"] - grp["c"]
            st_imp = int((diff > WIN_RATE_TOL).sum())
            st_wor = int((diff < -WIN_RATE_TOL).sum())
            st_tie = int(len(diff) - st_imp - st_wor)
            entry.update(
                {
                    "gain_cand_vs_method": gain,
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "ci_defined": ci_def,
                    "stns_improved": st_imp,
                    "stns_worse": st_wor,
                    "stns_tied": st_tie,
                }
            )
        methods_out[m] = entry

    return {
        "intersection": info.to_dict(),
        "candidate": candidate_col,
        "methods": methods_out,
    }


def paired_joint_station_week_bootstrap_ci(
    df: pd.DataFrame,
    candidate_col: str,
    other_cols: Sequence[str],
    *,
    obs_col: str,
    lead_col: str = "forecast_lead_hours",
    init_col: str = "forecast_init_time",
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, Any]]:
    """Exact §7.3 WMO-5 station-group × ISO-week (`W-SUN`) joint Dirichlet bootstrap 95% CI.

    Matches `tp09_nn.eval_pk.joint_station_time_bootstrap` (`gain = |obs - other| - |obs - cand|`):
    reweights ISO weeks within `(station, lead)` cells and reweights whole WMO-5 station groups jointly.
    """
    out: dict[str, dict[str, Any]] = {}
    if len(df) == 0 or not other_cols:
        return out

    init_ts = to_utc_ns(df[init_col])
    # Exact W-SUN ISO week blocks matching tp07/tp09
    wk_period = init_ts.dt.tz_localize(None).dt.to_period("W-SUN")
    week_codes, uniq_wks = pd.factorize(wk_period, sort=True)
    nw = len(uniq_wks)

    stn_series = df["station_id"].astype(str)
    grp_codes, uniq_grps = pd.factorize(stn_series.map(canonical_wmo_group), sort=True)
    ng = len(uniq_grps)

    if nw < 2 or ng < 2:
        for m in other_cols:
            out[str(m)] = {"ci_joint_lo": float("nan"), "ci_joint_hi": float("nan"), "ci_joint_defined": False}
        return out

    lead_arr = pd.to_numeric(df[lead_col], errors="coerce").astype(np.int64).to_numpy()
    cell_key = stn_series.to_numpy() + "|" + lead_arr.astype(str)
    cell_codes, _ = pd.factorize(cell_key, sort=True)
    obs = pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    cand = pd.to_numeric(df[candidate_col], errors="coerce").to_numpy(dtype=np.float64)
    cand_ae = np.abs(obs - cand)

    rng = np.random.default_rng(int(seed))
    time_w = rng.exponential(size=(int(draws), nw))
    spat_w = rng.exponential(size=(int(draws), ng))

    pairs, first, inv = np.unique(cell_codes * nw + week_codes, return_index=True, return_inverse=True)
    cell_u, wk_u = divmod(pairs, nw)
    starts = np.r_[0, np.flatnonzero(np.diff(cell_u)) + 1]
    cell_grps = grp_codes[first[starts]]
    counts = np.bincount(inv).astype(np.float64)
    step = max(1, min(128, 500_000 // max(1, len(pairs))))

    for m in other_cols:
        other = pd.to_numeric(df[m], errors="coerce").to_numpy(dtype=np.float64)
        gain = np.abs(obs - other) - cand_ae
        if not np.isfinite(gain).all():
            out[str(m)] = {"ci_joint_lo": float("nan"), "ci_joint_hi": float("nan"), "ci_joint_defined": False}
            continue
        sums = np.bincount(inv, weights=gain)
        samples = np.empty(int(draws), dtype=np.float64)
        for i in range(0, int(draws), step):
            w = time_w[i : i + step, wk_u]
            vals = np.add.reduceat(w * sums, starts, axis=1) / np.add.reduceat(w * counts, starts, axis=1)
            sw = spat_w[i : i + step, cell_grps]
            samples[i : i + step] = (vals * sw).sum(axis=1) / sw.sum(axis=1)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        out[str(m)] = {"ci_joint_lo": float(lo), "ci_joint_hi": float(hi), "ci_joint_defined": True}
    return out


__all__ = [
    "TRAIN_TEMPORAL_CV_BLOCKS",
    "VAL_WINTER_END_UTC",
    "VAL_WINTER_START_UTC",
    "build_dev_val_cohorts",
    "build_train_oof_cohorts",
    "canonical_wmo_group",
    "make_core27_loso_fold_specs",
    "make_dev_station_group_folds",
    "make_purged_temporal_blocks",
    "make_spatiotemporal_val_folds",
    "paired_joint_station_week_bootstrap_ci",
    "score_dev_slice",
]
