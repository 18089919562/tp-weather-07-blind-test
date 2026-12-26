"""Executable TP-Weather 0.6 baseline reproduction & v1.1 cross-join audit (`python -m tp07.eval.repro_audit`).

Genuinely loads frozen `baseline_tp06_readonly/TP06/outputs/` AND cross-joins against
`operational_strict_dataset_v1.1.parquet` via `tp07.data.loader`, scores live via
`tp07.eval.scoring` & `tp07.eval.cohorts`, verifies exact denominators and metrics within
`<= 1e-4 C` (plus bootstrap CIs & 120d equal-weight `fixed_cal` parity), and atomically writes
`/home/antigravity/tp_weather_07/artifacts/m1_baseline_check/tp06_repro_audit.json`.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tp07.common.checksums import (
    verify_all_readonly_inputs,
    verify_tp06_readonly,
    verify_v11_22_files,
    write_sha256sums,
)
from tp07.common.constants import (
    ARTIFACTS_ROOT,
    BASELINE_TP06_DIR,
    D6_STATIC_44_COLS,
    DEFAULT_DATA_ROOT,
    GATE1_INIT_CYCLES,
    GATE1_LEADS,
    PROJECT_ROOT,
    TIBET_WINTER_4_IDS,
    TP06_MODEL_ORDER,
)
from tp07.common.runtime import enforce_pure_cpu, to_utc_ns
from tp07.data.history import (
    compute_ewma_history,
    compute_tp06_equal_weight_history,
    compute_tp06_fixed_cal,
)
from tp07.data.loader import load_operational_wide
from tp07.eval.anti_leakage import run_full_anti_leakage_suite
from tp07.eval.cohorts import (
    operational_cohort_masks,
    verify_operational_cohort_denominators,
)
from tp07.eval.scoring import (
    score_paired_comparison,
    score_panel,
)

DEFAULT_AUDIT_DIR: Path = ARTIFACTS_ROOT / "m1_baseline_check"
DEFAULT_AUDIT_OUT: Path = DEFAULT_AUDIT_DIR / "tp06_repro_audit.json"
DEFAULT_AL_AUDIT_OUT: Path = DEFAULT_AUDIT_DIR / "al01_al06_audit.json"
METRIC_TOL_C: float = 1e-4


def _atomic_write_json(payload: dict[str, Any], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _run_m1_anti_leakage_audit(
    wide_v11: pd.DataFrame,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> dict[str, Any]:
    """Run full AL-01..AL-06 + live +9999 C perturbation canaries + 3-lead dedup check on M1."""
    masks = operational_cohort_masks(wide_v11)
    train_df = wide_v11.loc[masks["train_fit"]]
    val_df = wide_v11.loc[masks["val_all"]]
    test_df = wide_v11.loc[masks["test_all"]]

    # Representative Cold-Start & History feature schemas verified against AL-03 & AL-04
    cold_start_feats = [
        "forecast_lead_hours",
        "station_elev_m",
        "mean_dz_wmean",
        "d8_model_spread_std",
        "d8_model_spread_iqr",
        "d8_model_diff_ifs_gfs",
        "d8_model_diff_ifs_aifs",
        "fc_rh_pct",
        "fc_cloud_pct",
        "fc_wind_ms",
        *[f"fc_{m}" for m in TP06_MODEL_ORDER],
        *[f"dz_{m}" for m in TP06_MODEL_ORDER],
        *D6_STATIC_44_COLS,
    ]
    all_feats = [
        *cold_start_feats,
        "ewma_bias_21d",
        "ewma_stdev_21d",
        "n_eff_21d",
        "d5_ims_freshness_w",
        "d7_gfs_freshness_w",
    ]

    # Live +9999 C holdout & future perturbation canary on a representative non-holdout + holdout slice
    fc_cols_canary = ["fc_IFS", "fc_AIFS", "fc_GFS"]
    canary_mask = masks["winter_core"] | masks["winter_holdout"] | (
        (wide_v11["split"] == "train")
        & (wide_v11["forecast_valid_time"] >= pd.Timestamp("2024-04-01T00:00:00Z"))
    )
    canary_df = wide_v11.loc[
        canary_mask,
        [
            "station_id",
            "split",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "observation_value",
            *fc_cols_canary,
        ],
    ].copy()

    def _ewma_canary_fn(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        res = compute_ewma_history(
            frame,
            fc_cols_canary,
            half_life_days=21.0,
            lag_days=14,
            max_window_days=120,
        )
        return {
            "n_eff": res["n_eff"],
            "ewma_bias": res["ewma_bias"],
            "ewma_stdev": res["ewma_stdev"],
            "alpha": res["alpha"],
        }

    def _dedup_history_fn(frame: pd.DataFrame) -> pd.DataFrame:
        res = compute_ewma_history(
            frame,
            ["fc_GFS"],
            half_life_days=21.0,
            lag_days=14,
            max_window_days=21,
        )
        return pd.DataFrame(
            {
                "n_eff": res["n_eff"][:, 0],
                "hist_bias": res["ewma_bias"][:, 0],
            },
            index=frame.index,
        )

    # Check v1.1 causality on a 24h test+holdout slice containing all D5/D7/D8 avail & freshness cols
    op_audit_df = load_operational_wide(
        data_root,
        init_cycles=GATE1_INIT_CYCLES,
        leads=(24,),
        splits=("test", "holdout_test"),
        include_d5=True,
        include_d7=True,
        include_d6=True,
        include_d8_detrended=True,
        include_tp06_d8_legacy=False,
        keep_avail_timestamps=True,
    )

    suite = run_full_anti_leakage_suite(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        op_df=op_audit_df,
        cold_start_features=cold_start_feats,
        all_features=all_feats,
        canary_df=canary_df,
        canary_fn=_ewma_canary_fn,
        canary_target_cols=["n_eff", "ewma_bias", "ewma_stdev", "alpha"],
        canary_t_cut="2025-12-31T00:00:00Z",
        history_dedup_fn=_dedup_history_fn,
        src_dirs=[PROJECT_ROOT / "src" / "tp07"],
        governance_log={"selection_cohorts": ["train_fit", "val_core", "lto_val_tibet_djf"]},
        include_v10_full_hash=False,
        include_d1_d3=True,
        include_tp06=True,
    )
    if not suite["all_passed"]:
        raise AssertionError(
            f"M1 AL-01..AL-06 anti-leakage audit FAILED: {suite['failed_checks']}"
        )
    return suite


def run_tp06_repro_audit(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    baseline_tp06_dir: Path = BASELINE_TP06_DIR,
    output_path: Path | None = DEFAULT_AUDIT_OUT,
    run_anti_leakage: bool = True,
    max_threads: int = 2,
) -> dict[str, Any]:
    """Execute full live TP06 reproduction, v1.1 cross-join & AL-01..AL-06 audit."""
    t0 = time.monotonic()
    cpu_info = enforce_pure_cpu(max_threads=max_threads)

    # 1. Verify read-only TP06 mirror, D4_D8_v1.1 & all frozen input checksums
    readonly_reports = verify_all_readonly_inputs(
        include_v10_full_hash=False,
        include_d1_d3=True,
        include_tp06=True,
        v11_root=Path(data_root) / "D4_D8_v1.1",
        staging_root=Path(data_root),
        tp06_root=baseline_tp06_dir,
    )
    for rep in readonly_reports.values():
        rep.raise_if_failed()
    tp06_rep = readonly_reports["baseline_tp06_readonly"]
    v11_rep = readonly_reports["d4_d8_v1.1"]

    tp06_dir = Path(tp06_rep.details["tp06_dir"])
    out_dir = tp06_dir / "outputs"

    # 2. Load frozen TP06 artifacts & live v1.1 Gate-1 wide panel
    pred_df = pd.read_csv(out_dir / "predictions.csv.gz")
    split_df = pd.read_csv(out_dir / "split.csv.gz")
    metrics_ref = pd.read_csv(out_dir / "metrics.csv", encoding="utf-8-sig")
    gains_ref = pd.read_csv(out_dir / "gains.csv", encoding="utf-8-sig")
    stations_ref = pd.read_csv(out_dir / "stations.csv", encoding="utf-8-sig")
    raw_pairs_ref = pd.read_csv(out_dir / "raw_pairs.csv", encoding="utf-8-sig")
    coverage_ref = pd.read_csv(tp06_dir / "verification" / "coverage.csv", encoding="utf-8-sig")

    pred_df["valid"] = to_utc_ns(pred_df["valid"])
    pred_df["init"] = to_utc_ns(pred_df["init"])
    pred_df["lead"] = pd.to_numeric(pred_df["lead"]).astype("int16")
    pred_df["station"] = pred_df["station"].astype(str)

    split_df["valid"] = to_utc_ns(split_df["valid"])
    split_df["init"] = to_utc_ns(split_df["init"])
    split_df["lead"] = pd.to_numeric(split_df["lead"]).astype("int16")
    split_df["station"] = split_df["station"].astype(str)

    wide_v11 = load_operational_wide(
        data_root,
        init_cycles=GATE1_INIT_CYCLES,
        leads=GATE1_LEADS,
        include_d5=False,
        include_d7=False,
        include_d6=False,
        include_d8_detrended=False,
        include_tp06_d8_legacy=False,
        keep_avail_timestamps=False,
    )

    # 3. Verify exact 1:1 join between v1.1 Gate-1 wide panel (108,858) and TP06 split.csv.gz (108,858)
    v11_keys = wide_v11[
        ["station_id", "forecast_valid_time", "forecast_init_time", "forecast_lead_hours", "split", "observation_value"]
    ].rename(
        columns={
            "station_id": "station",
            "forecast_valid_time": "valid",
            "forecast_init_time": "init",
            "forecast_lead_hours": "lead",
            "split": "split_v11",
            "observation_value": "obs_v11",
        }
    )
    split_join = v11_keys.merge(
        split_df[["station", "valid", "init", "lead", "split", "used_fit", "evaluated"]],
        on=["station", "valid", "init", "lead"],
        how="outer",
        indicator=True,
    )
    n_both_split = int((split_join["_merge"] == "both").sum())
    n_left_split = int((split_join["_merge"] == "left_only").sum())
    n_right_split = int((split_join["_merge"] == "right_only").sum())
    if not (n_both_split == 108_858 and n_left_split == 0 and n_right_split == 0):
        raise AssertionError(
            f"v1.1 vs TP06 split.csv.gz outer join failed: both={n_both_split}, left={n_left_split}, right={n_right_split}"
        )
    if not bool((split_join["split_v11"].astype(str) == split_join["split"].astype(str)).all()):
        raise AssertionError("v1.1 split column disagrees with TP06 split.csv.gz!")

    # Verify all operational cohort denominators directly on v1.1 wide panel
    v11_denoms = verify_operational_cohort_denominators(wide_v11)

    # 4. Exact 1:1 cross-join of evaluated v1.1 (46,484) with TP06 predictions.csv.gz (46,484)
    fc_cols = [f"fc_{code}" for code in TP06_MODEL_ORDER]
    dz_cols = [f"dz_{code}" for code in TP06_MODEL_ORDER]
    v11_eval_src = wide_v11[
        [
            "station_id",
            "forecast_valid_time",
            "forecast_init_time",
            "forecast_lead_hours",
            "split",
            "observation_value",
            "n_models_avail",
            *fc_cols,
        ]
    ].rename(
        columns={
            "station_id": "station",
            "forecast_valid_time": "valid",
            "forecast_init_time": "init",
            "forecast_lead_hours": "lead",
            "split": "split_v11",
            "observation_value": "obs_v11",
        }
    )
    # Filter v1.1 to evaluated predicate
    eval_mask_v11 = (v11_eval_src["n_models_avail"] >= 3) & (
        v11_eval_src["split_v11"].isin(["val", "test"])
        | ((v11_eval_src["split_v11"] == "holdout_test") & (v11_eval_src["valid"] >= pd.Timestamp("2025-07-15T00:00:00Z")))
    )
    v11_eval = v11_eval_src.loc[eval_mask_v11].copy()
    joined = v11_eval.merge(
        pred_df,
        on=["station", "valid", "init", "lead"],
        how="outer",
        indicator=True,
    )
    n_both_eval = int((joined["_merge"] == "both").sum())
    n_left_eval = int((joined["_merge"] == "left_only").sum())
    n_right_eval = int((joined["_merge"] == "right_only").sum())
    if not (n_both_eval == 46_484 and n_left_eval == 0 and n_right_eval == 0):
        raise AssertionError(
            f"v1.1 vs TP06 predictions.csv.gz outer join failed: both={n_both_eval}, left={n_left_eval}, right={n_right_eval}"
        )

    obs_max_diff = float(np.max(np.abs(joined["obs_v11"].to_numpy() - joined["obs"].to_numpy())))
    raw_model_max_diff = 0.0
    for code in TP06_MODEL_ORDER:
        a = joined[f"fc_{code}"].to_numpy(dtype=np.float64)
        b = joined[code].to_numpy(dtype=np.float64)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f"Raw forecast NaN mask mismatch between v1.1 and TP06 for {code}")
        fin = np.isfinite(a)
        if np.any(fin):
            raw_model_max_diff = max(raw_model_max_diff, float(np.max(np.abs(a[fin] - b[fin]))))

    # 5. Live 120d equal-weight history + fixed_cal reproduction directly from v1.1 wide panel
    hist120 = compute_tp06_equal_weight_history(
        wide_v11,
        fc_cols,
        window_days=120,
        lag_days=14,
        zero_fill_empty=True,
    )
    raw_mat = wide_v11[fc_cols].to_numpy(dtype=np.float64)
    dz_mat_v11 = wide_v11[dz_cols].to_numpy(dtype=np.float64)
    fixed_cal_v11, _ = compute_tp06_fixed_cal(
        raw_mat,
        dz_mat_v11,
        hist120["bias"],
        hist120["alpha"],
    )
    # TP06 (v1.0) had NaN->0 dz on the 4 periphery stations with raw elevation=NaN (ELEV_NAN_4_IDS);
    # v1.1 fixes this via station_elev_m = COALESCE(elevation, d6_dem_30m_elevation_m).
    elev_is_nan = wide_v11["elevation"].isna().to_numpy(dtype=bool)
    dz_mat_tp06_compat = np.where(elev_is_nan[:, None], 0.0, dz_mat_v11)
    fixed_cal_tp06_compat, _ = compute_tp06_fixed_cal(
        raw_mat,
        dz_mat_tp06_compat,
        hist120["bias"],
        hist120["alpha"],
    )
    fc_check = wide_v11[
        ["station_id", "forecast_valid_time", "forecast_init_time", "forecast_lead_hours", "elevation"]
    ].rename(
        columns={
            "station_id": "station",
            "forecast_valid_time": "valid",
            "forecast_init_time": "init",
            "forecast_lead_hours": "lead",
        }
    )
    fc_check["fixed_cal_v11"] = fixed_cal_v11
    fc_check["fixed_cal_tp06_compat"] = fixed_cal_tp06_compat
    fc_merged = joined[["station", "valid", "init", "lead", "fixed_cal"]].merge(
        fc_check, on=["station", "valid", "init", "lead"], how="inner"
    )
    non_nan_elev = fc_merged["elevation"].notna().to_numpy(dtype=bool)
    fixed_cal_repro_max_diff = float(
        np.max(
            np.abs(
                fc_merged["fixed_cal_tp06_compat"].to_numpy()
                - fc_merged["fixed_cal"].to_numpy()
            )
        )
    )
    fixed_cal_v11_non_elev_nan4_max_diff = float(
        np.max(
            np.abs(
                fc_merged.loc[non_nan_elev, "fixed_cal_v11"].to_numpy()
                - fc_merged.loc[non_nan_elev, "fixed_cal"].to_numpy()
            )
        )
    )
    fixed_cal_v11_elev_nan4_max_diff = float(
        np.max(
            np.abs(
                fc_merged.loc[~non_nan_elev, "fixed_cal_v11"].to_numpy()
                - fc_merged.loc[~non_nan_elev, "fixed_cal"].to_numpy()
            )
        )
    )
    if fixed_cal_repro_max_diff > METRIC_TOL_C or fixed_cal_v11_non_elev_nan4_max_diff > METRIC_TOL_C:
        raise AssertionError(
            f"v1.1 120d equal-weight fixed_cal diff exceeded tol: "
            f"tp06_compat_all46484={fixed_cal_repro_max_diff:.6g}, "
            f"v11_non_elev_nan4={fixed_cal_v11_non_elev_nan4_max_diff:.6g} > {METRIC_TOL_C}"
        )

    # 6. Live scoring via tp07.eval.scoring & cohorts using v1.1 observation_value (`obs_v11`)
    masks = operational_cohort_masks(joined, n_models_col="n_models_avail")
    key_models = ["D111", "D100", "D101", "D000", "fixed_cal", "V04", "AIFS"]
    metrics_models = set(metrics_ref["model"].astype(str).unique())

    def _ref_metric(panel: str, model: str, col: str = "mae") -> float:
        row = metrics_ref[(metrics_ref["panel"] == panel) & (metrics_ref["lead"] == 0) & (metrics_ref["model"] == model)]
        return float(row[col].iloc[0])

    def _ref_raw_pair_mae(panel: str, product: str) -> float:
        row = raw_pairs_ref[(raw_pairs_ref["panel"] == panel) & (raw_pairs_ref["product"] == product)]
        return float(row["raw"].iloc[0])

    def _ref_cov(cohort: str, weight: str, model: str) -> float:
        row = coverage_ref[(coverage_ref["cohort"] == cohort) & (coverage_ref["weight"] == weight)]
        return float(row[model].iloc[0])

    def _ref_gain(panel: str, base: str, cand: str) -> dict[str, Any]:
        if cand != "D111":
            raise ValueError(f"TP06 gains.csv only records candidate='D111', got {cand!r}")
        row = gains_ref[
            (gains_ref["panel"] == panel) & (gains_ref["baseline"] == base)
        ].iloc[0]
        return {
            "gain": float(row["gain"]),
            "gain_pct": float(row["gain_pct"]),
            "lo": float(row["lo"]),
            "hi": float(row["hi"]),
            "improved": int(row["improved"]),
            "worse": int(row["worse"]),
        }

    cohort_results: dict[str, Any] = {}
    max_metric_diff = 0.0
    max_ci_diff = 0.0

    for cname in ("val_all", "val_core", "test_all", "test_core", "test_core_27yr", "test_core_26short", "winter_core", "holdout_core", "winter_holdout"):
        sub = joined.loc[masks[cname]]
        # AIFS is absent on early val_all/val_core rows; evaluate finite models per panel
        finite_models = [m for m in key_models if m in sub.columns and bool(np.isfinite(sub[m].to_numpy()).all())]
        res = score_panel(
            sub,
            finite_models,
            obs_col="obs_v11",
            station_col="station",
            lead_col="lead",
            init_col="init",
            valid_col="valid",
        )
        cohort_results[cname] = {
            "n": res["n"],
            "stations": res["stations"],
            "cells": res["cells"],
            "weeks": res["weeks"],
            "models": {
                m: {
                    "mae": round(res["models"][m]["mae"], 6),
                    "mae_row": round(res["models"][m]["mae_row"], 6),
                    "bias": round(res["models"][m]["bias"], 6),
                    "rmse": round(res["models"][m]["rmse"], 6),
                    "mean_abs_station_bias": round(res["models"][m]["mean_abs_station_bias"], 6),
                    "max_abs_station_bias": round(res["models"][m]["max_abs_station_bias"], 6),
                }
                for m in finite_models
            },
        }
        # Cross-check against TP06 metrics.csv (and raw_pairs.csv for AIFS) for the 6 panels
        if cname in ("val_core", "test_all", "test_core", "winter_core", "holdout_core", "winter_holdout"):
            for m in finite_models:
                if m in metrics_models:
                    for col_key in ("mae", "bias", "rmse", "mean_abs_station_bias"):
                        got = res["models"][m][col_key]
                        ref = _ref_metric(cname, m, col_key)
                        d = abs(got - ref)
                        max_metric_diff = max(max_metric_diff, d)
                        if d > METRIC_TOL_C:
                            raise AssertionError(
                                f"Metric diff exceeded tol on {cname}.{m}.{col_key}: got={got}, ref={ref}, diff={d}"
                            )
                elif m == "AIFS":
                    got = res["models"][m]["mae"]
                    ref = _ref_raw_pair_mae(cname, "AIFS")
                    d = abs(got - ref)
                    max_metric_diff = max(max_metric_diff, d)
                    if d > METRIC_TOL_C:
                        raise AssertionError(
                            f"AIFS raw_pairs diff exceeded tol on {cname}: got={got}, ref={ref}, diff={d}"
                        )
        elif cname == "test_core_27yr":
            for m in ("D111", "D100", "D101", "fixed_cal", "V04", "AIFS"):
                d_cell = abs(res["models"][m]["mae"] - _ref_cov("winter_sites", "cell", m))
                d_row = abs(res["models"][m]["mae_row"] - _ref_cov("winter_sites", "row", m))
                max_metric_diff = max(max_metric_diff, d_cell, d_row)
                if max(d_cell, d_row) > METRIC_TOL_C:
                    raise AssertionError(f"27-yr coverage diff > tol on {m}: cell={d_cell}, row={d_row}")
        elif cname == "test_core_26short":
            for m in ("D111", "D100", "fixed_cal", "V04", "AIFS"):
                d_cell = abs(res["models"][m]["mae"] - _ref_cov("short", "cell", m))
                d_row = abs(res["models"][m]["mae_row"] - _ref_cov("short", "row", m))
                max_metric_diff = max(max_metric_diff, d_cell, d_row)
                if max(d_cell, d_row) > METRIC_TOL_C:
                    raise AssertionError(f"26-short coverage diff > tol on {m}: cell={d_cell}, row={d_row}")

    # 7. Exact Bootstrap CI Comparisons vs TP06/outputs/gains.csv
    bootstrap_checks: dict[str, Any] = {}
    pairs_to_check = [
        ("test_core", "V04", "D111"),
        ("winter_core", "V04", "D111"),
        ("holdout_core", "fixed_cal", "D111"),
        ("winter_holdout", "V04", "D111"),
    ]
    for panel, base_m, cand_m in pairs_to_check:
        sub = joined.loc[masks[panel]]
        got = score_paired_comparison(
            sub,
            base_m,
            cand_m,
            obs_col="obs_v11",
            station_col="station",
            lead_col="lead",
            init_col="init",
        )
        ref = _ref_gain(panel, base_m, cand_m)
        d_gain = abs(got["gain"] - ref["gain"])
        d_lo = abs(got["lo"] - ref["lo"])
        d_hi = abs(got["hi"] - ref["hi"])
        max_ci_diff = max(max_ci_diff, d_gain, d_lo, d_hi)
        if max(d_gain, d_lo, d_hi) > METRIC_TOL_C:
            raise AssertionError(
                f"Bootstrap CI diff > tol on {panel} {base_m}->{cand_m}: d_gain={d_gain}, d_lo={d_lo}, d_hi={d_hi}"
            )
        if got["improved"] != ref["improved"] or got["worse"] != ref["worse"]:
            raise AssertionError(
                f"Win/loss count mismatch on {panel} {base_m}->{cand_m}: got={got}, ref={ref}"
            )
        bootstrap_checks[f"{panel}__{cand_m}_vs_{base_m}"] = {
            "gain": round(got["gain"], 6),
            "gain_pct": round(got["gain_pct"], 4),
            "ci_lo": round(got["lo"], 6),
            "ci_hi": round(got["hi"], 6),
            "improved": got["improved"],
            "worse": got["worse"],
            "stations": got["stations"],
            "ref_ci_lo": round(ref["lo"], 6),
            "ref_ci_hi": round(ref["hi"], 6),
            "max_abs_diff": float(max(d_gain, d_lo, d_hi)),
        }

    # 8. 4 Tibet Core Winter Stations (`winter_core`) exact parity
    win_sub = joined.loc[masks["winter_core"]]
    tibet4_audit: dict[str, Any] = {}
    d100_gains_pct: list[float] = []
    d111_gains_pct: list[float] = []
    for sid in TIBET_WINTER_4_IDS:
        st_sub = win_sub[win_sub["station"] == sid]
        st_scores = score_panel(
            st_sub,
            ["V04", "fixed_cal", "D100", "D111"],
            obs_col="obs_v11",
            station_col="station",
            lead_col="lead",
            init_col="init",
            valid_col="valid",
        )
        v04_mae = st_scores["models"]["V04"]["mae"]
        d100_mae = st_scores["models"]["D100"]["mae"]
        d111_mae = st_scores["models"]["D111"]["mae"]
        d100_pct = 100.0 * (v04_mae - d100_mae) / v04_mae
        d111_pct = 100.0 * (v04_mae - d111_mae) / v04_mae
        d100_gains_pct.append(d100_pct)
        d111_gains_pct.append(d111_pct)

        for m_name in ("V04", "fixed_cal", "D100", "D111"):
            ref_val = float(
                stations_ref[
                    (stations_ref["panel"] == "winter_core")
                    & (stations_ref["station"] == sid)
                    & (stations_ref["model"] == m_name)
                ]["mae"].iloc[0]
            )
            diff_m = abs(st_scores["models"][m_name]["mae"] - ref_val)
            max_metric_diff = max(max_metric_diff, diff_m)
            if diff_m > METRIC_TOL_C:
                raise AssertionError(f"Tibet winter station {sid}.{m_name} diff={diff_m} > {METRIC_TOL_C}")

        tibet4_audit[sid] = {
            "n": st_scores["n"],
            "V04_mae": round(v04_mae, 6),
            "fixed_cal_mae": round(st_scores["models"]["fixed_cal"]["mae"], 6),
            "D100_mae": round(d100_mae, 6),
            "D100_gain_pct_vs_V04": round(d100_pct, 4),
            "D111_mae": round(d111_mae, 6),
            "D111_gain_pct_vs_V04": round(d111_pct, 4),
        }

    # Key 4-decimal gate assertions matching TP06 published targets
    key_targets = {
        "test_core_D111": (cohort_results["test_core"]["models"]["D111"]["mae"], 1.3093),
        "test_core_27yr_D111": (cohort_results["test_core_27yr"]["models"]["D111"]["mae"], 1.4446),
        "winter_core_D111": (cohort_results["winter_core"]["models"]["D111"]["mae"], 1.9645),
        "holdout_core_D111": (cohort_results["holdout_core"]["models"]["D111"]["mae"], 2.0532),
        "holdout_core_fixed_cal": (cohort_results["holdout_core"]["models"]["fixed_cal"]["mae"], 1.7178),
        "winter_holdout_D111": (cohort_results["winter_holdout"]["models"]["D111"]["mae"], 2.9546),
        "winter_holdout_V04": (cohort_results["winter_holdout"]["models"]["V04"]["mae"], 2.6193),
    }
    for kname, (val, exp4) in key_targets.items():
        if abs(round(val, 4) - exp4) > 1e-4:
            raise AssertionError(f"Key TP06 target {kname}: got {val:.6f}, expected {exp4:.4f}")

    # 9. Full AL-01..AL-06 anti-leakage & live perturbation canary certification
    al_suite: dict[str, Any] | None = None
    if run_anti_leakage:
        al_suite = _run_m1_anti_leakage_audit(wide_v11, data_root=data_root)

    # 10. Assemble complete JSON audit artifact
    audit: dict[str, Any] = {
        "schema_version": "tp07_m1_repro_audit_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pure_cpu_env": cpu_info,
        "readonly_verification": {
            "all_passed": all(r.passed for r in readonly_reports.values()),
            "tp06_passed": tp06_rep.passed,
            "tp06_files_total": tp06_rep.details["files_total"],
            "tp06_sha256_checked": tp06_rep.checked_count,
            "v11_passed": v11_rep.passed,
            "v11_files_checked": v11_rep.checked_count,
            "v11_total_bytes": v11_rep.total_bytes,
            "all_readonly_sets": {
                k: {
                    "passed": r.passed,
                    "checked_count": r.checked_count,
                    "total_bytes": r.total_bytes,
                }
                for k, r in readonly_reports.items()
            },
        },
        "v11_tp06_cross_join_parity": {
            "split_csv_gz_rows": n_both_split,
            "split_left_only": n_left_split,
            "split_right_only": n_right_split,
            "predictions_csv_gz_rows": n_both_eval,
            "predictions_left_only": n_left_eval,
            "predictions_right_only": n_right_eval,
            "obs_max_abs_diff": obs_max_diff,
            "raw_15_models_max_abs_diff": raw_model_max_diff,
            "v11_120d_fixed_cal_repro_max_abs_diff": fixed_cal_repro_max_diff,
            "v11_120d_fixed_cal_non_elev_nan4_max_abs_diff": fixed_cal_v11_non_elev_nan4_max_diff,
            "v11_120d_fixed_cal_elev_nan4_dem30_delta_max_c": fixed_cal_v11_elev_nan4_max_diff,
        },
        "denominators_verified": {
            "used_fit": v11_denoms["train_fit"]["rows"],
            "val_all": v11_denoms["val_all"]["rows"],
            "val_core": v11_denoms["val_core"]["rows"],
            "test_all": v11_denoms["test_all"]["rows"],
            "test_core": v11_denoms["test_core"]["rows"],
            "test_core_27yr": v11_denoms["test_core_27yr"]["rows"],
            "test_core_26short": v11_denoms["test_core_26short"]["rows"],
            "winter_core": v11_denoms["winter_core"]["rows"],
            "winter_tibet_4": v11_denoms["winter_tibet_4"]["rows"],
            "holdout_core": v11_denoms["holdout_core"]["rows"],
            "winter_holdout": v11_denoms["winter_holdout"]["rows"],
            "all_16_cohorts": v11_denoms,
        },
        "cohorts": cohort_results,
        "bootstrap_checks": bootstrap_checks,
        "tibet_4_winter_stations": {
            "stations": tibet4_audit,
            "D100_gain_pct_range": [round(min(d100_gains_pct), 4), round(max(d100_gains_pct), 4)],
            "D111_gain_pct_range": [round(min(d111_gains_pct), 4), round(max(d111_gains_pct), 4)],
        },
        "anti_leakage": (
            {
                "all_passed": al_suite["all_passed"],
                "checks_run": al_suite["checks_run"],
                "failed_checks": al_suite["failed_checks"],
                "invariants": sorted(al_suite["results"].keys()),
            }
            if al_suite is not None
            else None
        ),
        "parity_summary": {
            "tolerance_c": METRIC_TOL_C,
            "max_metric_abs_diff_c": max_metric_diff,
            "max_bootstrap_ci_abs_diff_c": max_ci_diff,
            "all_passed": True,
            "al01_to_al06_passed": bool(al_suite["all_passed"]) if al_suite is not None else None,
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    if output_path is not None:
        out_p = Path(output_path)
        written: list[Path] = [_atomic_write_json(audit, out_p)]
        if al_suite is not None:
            al_out = out_p.parent / "al01_al06_audit.json"
            written.append(_atomic_write_json(al_suite, al_out))
        write_sha256sums(out_p.parent, written, out_p.parent / "SHA256SUMS")
    return audit


def main() -> None:
    audit = run_tp06_repro_audit()
    print(
        json.dumps(
            {
                "all_passed": audit["parity_summary"]["all_passed"],
                "al01_to_al06_passed": audit["parity_summary"]["al01_to_al06_passed"],
                "max_metric_abs_diff_c": audit["parity_summary"]["max_metric_abs_diff_c"],
                "max_bootstrap_ci_abs_diff_c": audit["parity_summary"]["max_bootstrap_ci_abs_diff_c"],
                "fixed_cal_repro_max_abs_diff": audit["v11_tp06_cross_join_parity"]["v11_120d_fixed_cal_repro_max_abs_diff"],
                "denominators": {
                    k: audit["denominators_verified"][k]
                    for k in (
                        "used_fit",
                        "val_all",
                        "val_core",
                        "test_core",
                        "test_core_27yr",
                        "test_core_26short",
                        "winter_core",
                        "holdout_core",
                        "winter_holdout",
                    )
                },
                "tibet_4_D100_range_pct": audit["tibet_4_winter_stations"]["D100_gain_pct_range"],
                "tibet_4_D111_range_pct": audit["tibet_4_winter_stations"]["D111_gain_pct_range"],
                "output_path": str(DEFAULT_AUDIT_OUT),
                "elapsed_seconds": audit["elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
