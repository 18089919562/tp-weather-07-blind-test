"""Reusable live anti-leakage perturbation, 3-lead dedup invariance, LTO, and integrity canaries.

Shared across Milestones M1 (Fair Baselines: `FB-AL-01..05`), M2 (Extended T2m), and M3 (Wind & Tmax/Tmin).
Fixes the verified infinite-tail EWMA `count_cap` over-tight bug in `tp07/eval/anti_leakage.py:717`
by computing the exact single-lead geometric EWMA weight sum ceiling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.eval.anti_leakage import AntiLeakageError

from tp07_eval.common.config import (
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    RESEARCH_AWS_30_IDS,
    TIBET_14_IDS,
    json_sanitize,
    to_utc_ns,
)
from tp07_eval.common.readonly_guard import assert_readonly_intact


@dataclass(frozen=True)
class CanaryResult:
    canary_id: str
    passed: bool
    max_abs_diff: float
    checked_rows: int
    mutated_rows: int
    nan_mask_identical: bool
    violations: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize(asdict(self))

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise AntiLeakageError(
                f"Canary[{self.canary_id}] FAILED (max_abs_diff={self.max_abs_diff:.6g}): "
                + "; ".join(self.violations[:5])
            )


def _extract_output_arrays(
    output: Any,
    target_cols: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Normalize DataFrame / ndarray / Mapping output into `{key: float64 ndarray}`."""
    if isinstance(output, pd.DataFrame):
        cols = (
            list(target_cols)
            if target_cols is not None
            else [c for c in output.columns if pd.api.types.is_numeric_dtype(output[c])]
        )
        return {str(c): pd.to_numeric(output[c], errors="coerce").to_numpy(dtype=np.float64) for c in cols}
    if isinstance(output, Mapping):
        keys = list(target_cols) if target_cols is not None else sorted(output.keys())
        out: dict[str, np.ndarray] = {}
        for k in keys:
            v = output[k]
            if isinstance(v, pd.Series):
                out[str(k)] = pd.to_numeric(v, errors="coerce").to_numpy(dtype=np.float64)
            else:
                out[str(k)] = np.asarray(v, dtype=np.float64)
        return out
    arr = np.asarray(output, dtype=np.float64)
    return {"output": arr}


def _compare_outputs(
    out_base: Any,
    out_mut: Any,
    *,
    target_cols: Sequence[str] | None = None,
    evaluate_mask: np.ndarray | None = None,
    tol: float = 0.0,
) -> tuple[bool, float, bool, int, list[str], dict[str, float]]:
    """Compare baseline vs mutated outputs with exact NaN-mask identity and tolerance enforcement."""
    base_map = _extract_output_arrays(out_base, target_cols=target_cols)
    mut_map = _extract_output_arrays(out_mut, target_cols=target_cols)
    violations: list[str] = []
    per_col_diff: dict[str, float] = {}

    if set(base_map.keys()) != set(mut_map.keys()):
        violations.append(f"Output keys mismatch: {sorted(base_map.keys())} != {sorted(mut_map.keys())}")
        return False, float("inf"), False, 0, violations, per_col_diff

    max_diff = 0.0
    nan_ident = True
    checked_rows = 0

    for k in sorted(base_map.keys()):
        a = base_map[k]
        b = mut_map[k]
        if a.shape != b.shape:
            violations.append(f"Key {k!r} shape mismatch: {a.shape} != {b.shape}")
            nan_ident = False
            max_diff = float("inf")
            continue

        if evaluate_mask is not None and a.ndim >= 1 and a.shape[0] == len(evaluate_mask):
            a_sub = a[evaluate_mask]
            b_sub = b[evaluate_mask]
        else:
            a_sub = a
            b_sub = b

        n_elems = int(a_sub.shape[0]) if a_sub.ndim >= 1 else 1
        checked_rows = max(checked_rows, n_elems)

        na_a = np.isnan(a_sub)
        na_b = np.isnan(b_sub)
        if not np.array_equal(na_a, na_b):
            nan_ident = False
            n_flip = int(np.sum(na_a != na_b))
            violations.append(f"Key {k!r} NaN mask changed on {n_flip} elements")

        both_fin = np.isfinite(a_sub) & np.isfinite(b_sub)
        if np.any(both_fin):
            diff = float(np.max(np.abs(a_sub[both_fin] - b_sub[both_fin])))
        else:
            violations.append(f"Key {k!r} has zero finite elements (vacuous all-NaN)")
            diff = 0.0

        # Detect finite <-> inf transitions as infinite diff
        inf_mismatch = (np.isinf(a_sub) != np.isinf(b_sub)) | (
            np.isinf(a_sub) & np.isinf(b_sub) & (np.sign(a_sub) != np.sign(b_sub))
        )
        if np.any(inf_mismatch):
            diff = float("inf")
            violations.append(f"Key {k!r} Inf sign/presence mismatch")

        per_col_diff[k] = diff
        if diff > max_diff:
            max_diff = diff
        if diff > tol:
            violations.append(f"Key {k!r} max_abs_diff={diff:.6g} > tol={tol:.6g}")

    passed = len(violations) == 0 and nan_ident and (max_diff <= tol)
    return passed, max_diff, nan_ident, checked_rows, violations, per_col_diff


def _holdout_and_aws_mask(df: pd.DataFrame, station_col: str) -> np.ndarray:
    stns = df[station_col].astype(str)
    holdout_set = set(HOLDOUT_9_IDS)
    wmo_set = set(HOLDOUT_9_WMOS)
    aws_set = set(RESEARCH_AWS_30_IDS)

    def _is_locked_stn(s: str) -> bool:
        if s in holdout_set or s in aws_set or s.startswith("RES_"):
            return True
        if s.startswith("WMO_") and s[4:] in wmo_set:
            return True
        return s in wmo_set

    mask = stns.map(_is_locked_stn).to_numpy(dtype=bool, copy=True)
    if "split" in df.columns:
        mask = mask | df["split"].astype(str).isin(["holdout_test", "research_aws"]).to_numpy(dtype=bool)
    return mask


def perturb_holdout_and_aws(
    df: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], Any],
    *,
    target_cols: Sequence[str] | None = None,
    obs_col: str = "observation_value",
    station_col: str = "station_id",
    delta: float = 9999.0,
    evaluate_mask: np.ndarray | None = None,
    canary_id: str = "FB-AL-01",
    raise_on_fail: bool = False,
) -> CanaryResult:
    """`FB-AL-01`: Perturb all HOLDOUT_9 and Research AWS observations by `+9999` and assert `max_abs_diff == 0.0`."""
    mut_mask = _holdout_and_aws_mask(df, station_col=station_col)
    obs_vals = pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_mut = mut_mask & np.isfinite(obs_vals)
    n_mut = int(np.sum(finite_mut))
    if n_mut == 0:
        res = CanaryResult(
            canary_id=canary_id,
            passed=False,
            max_abs_diff=float("inf"),
            checked_rows=0,
            mutated_rows=0,
            nan_mask_identical=False,
            violations=("Vacuous canary: 0 finite holdout/AWS observation rows found to perturb",),
            metrics={"delta": float(delta), "obs_col": obs_col},
        )
        if raise_on_fail:
            res.raise_if_failed()
        return res

    df_base = df.copy(deep=True)
    df_mut = df.copy(deep=True)
    df_mut.loc[finite_mut, obs_col] = obs_vals[finite_mut] + float(delta)

    out_base = compute_fn(df_base)
    out_mut = compute_fn(df_mut)

    passed, max_diff, nan_ident, checked_rows, violations, per_col = _compare_outputs(
        out_base,
        out_mut,
        target_cols=target_cols,
        evaluate_mask=evaluate_mask,
        tol=0.0,
    )
    res = CanaryResult(
        canary_id=canary_id,
        passed=passed,
        max_abs_diff=max_diff,
        checked_rows=checked_rows,
        mutated_rows=n_mut,
        nan_mask_identical=nan_ident,
        violations=tuple(violations),
        metrics={"delta": float(delta), "obs_col": obs_col, "per_col_max_abs_diff": per_col},
    )
    if raise_on_fail:
        res.raise_if_failed()
    return res


def perturb_future_obs(
    df: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], Any],
    *,
    t_cut: str | pd.Timestamp,
    target_cols: Sequence[str] | None = None,
    obs_col: str = "observation_value",
    init_col: str = "forecast_init_time",
    valid_col: str = "forecast_valid_time",
    delta: float = 9999.0,
    canary_id: str = "FB-AL-02",
    raise_on_fail: bool = False,
) -> CanaryResult:
    """`FB-AL-02`: Perturb all future obs (`valid_time > t_cut`) by `+9999` and assert `init_time <= t_cut` diff == 0.0."""
    cut_ts = to_utc_ns(pd.Series([t_cut])).iloc[0]
    init_ts = to_utc_ns(df[init_col])
    valid_ts = to_utc_ns(df[valid_col])

    obs_vals = pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    future_mask = (valid_ts > cut_ts).to_numpy(dtype=bool) & np.isfinite(obs_vals)
    eval_mask = (init_ts <= cut_ts).to_numpy(dtype=bool)
    n_mut = int(np.sum(future_mask))
    n_eval = int(np.sum(eval_mask))

    if n_mut == 0 or n_eval == 0:
        res = CanaryResult(
            canary_id=canary_id,
            passed=False,
            max_abs_diff=float("inf"),
            checked_rows=n_eval,
            mutated_rows=n_mut,
            nan_mask_identical=False,
            violations=(f"Vacuous future canary at t_cut={cut_ts}: n_future={n_mut}, n_eval={n_eval}",),
            metrics={"t_cut_utc": str(cut_ts), "delta": float(delta), "obs_col": obs_col},
        )
        if raise_on_fail:
            res.raise_if_failed()
        return res

    df_base = df.copy(deep=True)
    df_mut = df.copy(deep=True)
    df_mut.loc[future_mask, obs_col] = obs_vals[future_mask] + float(delta)

    out_base = compute_fn(df_base)
    out_mut = compute_fn(df_mut)

    passed, max_diff, nan_ident, checked_rows, violations, per_col = _compare_outputs(
        out_base,
        out_mut,
        target_cols=target_cols,
        evaluate_mask=eval_mask,
        tol=0.0,
    )
    res = CanaryResult(
        canary_id=canary_id,
        passed=passed,
        max_abs_diff=max_diff,
        checked_rows=checked_rows,
        mutated_rows=n_mut,
        nan_mask_identical=nan_ident,
        violations=tuple(violations),
        metrics={
            "t_cut_utc": cut_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "eval_rows": n_eval,
            "delta": float(delta),
            "obs_col": obs_col,
            "per_col_max_abs_diff": per_col,
        },
    )
    if raise_on_fail:
        res.raise_if_failed()
    return res


def build_synthetic_3lead_dedup_panel(
    *,
    n_days: int = 40,
    leads: Sequence[int] = (24, 48, 72),
    valid_hours: Sequence[int] = (0,),
    seed: int = 12345,
    include_holdout: bool = True,
    existing_station: str = "WMO_55591",
    holdout_station: str = HOLDOUT_9_IDS[0],
    model_cols: Sequence[str] = ("fc_GFS",),
    obs_col: str = "observation_value",
    start_utc: str = "2025-01-01T00:00:00Z",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build deterministic `(df_1lead, df_3lead)` synthetic panels with identical obs/forecasts per `(station, valid)`."""
    rng = np.random.default_rng(seed)
    base_start = pd.Timestamp(start_utc)
    if base_start.tzinfo is None:
        base_start = base_start.tz_localize("UTC")
    else:
        base_start = base_start.tz_convert("UTC")

    stations = [existing_station]
    if include_holdout:
        stations.append(holdout_station)

    min_lead = int(min(leads))
    rows_1: list[dict[str, Any]] = []
    rows_3: list[dict[str, Any]] = []

    for stn_idx, stn in enumerate(stations):
        split_val = "holdout_test" if stn == holdout_station else "test"
        for day_idx in range(n_days):
            for vh in valid_hours:
                valid_ts = base_start + pd.Timedelta(days=day_idx, hours=int(vh))
                # Inject distinct diurnal baseline if multiple valid_hours are tested
                diurnal_offset = 4.0 if int(vh) == 12 else -2.0
                obs_val = float(-5.0 + diurnal_offset + 0.1 * day_idx + rng.normal(0.0, 1.5))
                fc_vals = {
                    mc: float(obs_val + (1.5 if int(vh) == 0 else -1.8) + 0.3 * m_idx + rng.normal(0.0, 0.4))
                    for m_idx, mc in enumerate(model_cols)
                }
                for lead in sorted(int(l) for l in leads):
                    init_ts = valid_ts - pd.Timedelta(hours=lead)
                    rec: dict[str, Any] = {
                        "station_id": stn,
                        "forecast_valid_time": valid_ts,
                        "forecast_init_time": init_ts,
                        "forecast_lead_hours": np.int16(lead),
                        "split": split_val,
                        obs_col: obs_val,
                    }
                    rec.update(fc_vals)
                    rows_3.append(rec)
                    if lead == min_lead:
                        rows_1.append(dict(rec))

    df_1 = pd.DataFrame(rows_1)
    df_3 = pd.DataFrame(rows_3)
    for frame in (df_1, df_3):
        frame["forecast_valid_time"] = to_utc_ns(frame["forecast_valid_time"])
        frame["forecast_init_time"] = to_utc_ns(frame["forecast_init_time"])
        frame["forecast_lead_hours"] = frame["forecast_lead_hours"].astype("int16")
    return df_1, df_3


def compute_exact_dedup_count_cap(
    *,
    n_days: int,
    lag_days: int,
    half_life_days: float | None = 21.0,
    max_window_days: int | None = None,
    window_days: int | None = None,
    n_valid_hours_pooled: int = 1,
) -> float:
    """Exact theoretical daily-dedup upper bound (fixes `tp07/eval/anti_leakage.py:717` infinite-tail bug)."""
    k_causal = max(0, int(n_days) - int(lag_days))
    if window_days is not None:
        return float(min(int(window_days), k_causal) * n_valid_hours_pooled)
    assert half_life_days is not None and half_life_days > 0.0
    k_eff = k_causal if max_window_days is None else min(int(max_window_days), k_causal)
    # Single-lead geometric EWMA ceiling per valid-hour series
    geom = sum(2.0 ** (-k / float(half_life_days)) for k in range(k_eff))
    return float(geom * n_valid_hours_pooled)


def run_three_lead_dedup_canary(
    history_fn: Callable[[pd.DataFrame], pd.DataFrame | Mapping[str, np.ndarray]],
    *,
    n_days: int = 40,
    lag_days: int = 14,
    half_life_days: float = 21.0,
    max_window_days: int | None = None,
    window_days: int | None = None,
    leads: Sequence[int] = (24, 48, 72),
    valid_hours: Sequence[int] = (0,),
    count_col: str = "n_eff",
    value_cols: Sequence[str] = ("hist_bias",),
    model_cols: Sequence[str] = ("fc_GFS",),
    tol: float = 1e-12,
    canary_id: str = "FB-AL-03",
    raise_on_fail: bool = False,
) -> CanaryResult:
    """`FB-AL-03`: Verify 3-lead (`24/48/72h`) daily deduplication invariance, no 3x count inflation, holdout=0, and causality."""
    existing_stn = "WMO_55591"
    holdout_stn = HOLDOUT_9_IDS[0]
    df_1, df_3 = build_synthetic_3lead_dedup_panel(
        n_days=n_days,
        leads=leads,
        valid_hours=valid_hours,
        include_holdout=True,
        existing_station=existing_stn,
        holdout_station=holdout_stn,
        model_cols=model_cols,
    )

    out_1_map = _extract_output_arrays(history_fn(df_1), target_cols=[count_col, *value_cols])
    out_3_map = _extract_output_arrays(history_fn(df_3), target_cols=[count_col, *value_cols])

    violations: list[str] = []
    min_lead = int(min(leads))
    mask_3_min = (df_3["forecast_lead_hours"].to_numpy() == min_lead)
    holdout_mask_3 = (df_3["station_id"].astype(str).to_numpy() == holdout_stn)
    existing_mask_3 = (df_3["station_id"].astype(str).to_numpy() == existing_stn)

    # 1. Exact count ceiling (never 3x inflated!)
    count_cap = compute_exact_dedup_count_cap(
        n_days=n_days,
        lag_days=lag_days,
        half_life_days=half_life_days,
        max_window_days=max_window_days,
        window_days=window_days,
        n_valid_hours_pooled=len(valid_hours),
    )
    cnt_3 = out_3_map[count_col]
    max_cnt_existing = float(np.nanmax(cnt_3[existing_mask_3])) if np.any(existing_mask_3) else 0.0
    if max_cnt_existing > count_cap + 1e-9:
        violations.append(
            f"Count inflation detected in {count_col!r}: max={max_cnt_existing:.6f} > cap={count_cap:.6f}"
        )

    # 2. Exact 1-lead vs 3-lead (min_lead slice) invariance
    max_1v3_diff = 0.0
    nan_ident = True
    for col in (count_col, *value_cols):
        a = out_1_map[col]
        b = out_3_map[col][mask_3_min]
        if a.shape != b.shape:
            violations.append(f"1-lead vs 3-lead shape mismatch on {col!r}: {a.shape} vs {b.shape}")
            nan_ident = False
            max_1v3_diff = float("inf")
            continue
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            nan_ident = False
            violations.append(f"1-lead vs 3-lead NaN mask mismatch on {col!r}")
        fin = np.isfinite(a) & np.isfinite(b)
        diff = float(np.max(np.abs(a[fin] - b[fin]))) if np.any(fin) else 0.0
        max_1v3_diff = max(max_1v3_diff, diff)
        if diff > tol:
            violations.append(f"1-lead vs 3-lead diff on {col!r} = {diff:.6g} > tol={tol:.6g}")

    # 3. Holdout station must have count == 0.0 and NaN bias everywhere
    max_holdout_cnt = float(np.nanmax(np.abs(cnt_3[holdout_mask_3]))) if np.any(holdout_mask_3) else 0.0
    if max_holdout_cnt > 0.0:
        violations.append(f"Holdout station count non-zero: max={max_holdout_cnt:.6g}")
    for col in value_cols:
        h_vals = out_3_map[col][holdout_mask_3]
        if not np.all(np.isnan(h_vals)):
            n_non_nan = int(np.sum(~np.isnan(h_vals)))
            violations.append(f"Holdout station {col!r} has {n_non_nan} non-NaN values (expected all NaN)")

    # 4. Embedded future perturbation check at midpoint of synthetic panel
    mid_valid = sorted(df_3["forecast_valid_time"].unique())[n_days // 2]
    fut_res = perturb_future_obs(
        df_3,
        history_fn,
        t_cut=mid_valid,
        target_cols=[count_col, *value_cols],
        canary_id=f"{canary_id}:future",
        raise_on_fail=False,
    )
    if not fut_res.passed:
        violations.extend(f"embedded_future: {v}" for v in fut_res.violations)

    passed = len(violations) == 0 and nan_ident and fut_res.passed
    res = CanaryResult(
        canary_id=canary_id,
        passed=passed,
        max_abs_diff=max(max_1v3_diff, fut_res.max_abs_diff),
        checked_rows=int(len(df_1)),
        mutated_rows=int(fut_res.mutated_rows),
        nan_mask_identical=nan_ident and fut_res.nan_mask_identical,
        violations=tuple(violations),
        metrics={
            "max_1lead_vs_3lead_diff": max_1v3_diff,
            "max_count_existing": max_cnt_existing,
            "count_cap": count_cap,
            "max_holdout_count": max_holdout_cnt,
            "embedded_future_max_abs_diff": fut_res.max_abs_diff,
            "embedded_future_passed": fut_res.passed,
        },
    )
    if raise_on_fail:
        res.raise_if_failed()
    return res


def perturb_tibet_obs(
    df: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], Any],
    *,
    target_cols: Sequence[str] | None = None,
    obs_col: str = "observation_value",
    station_col: str = "station_id",
    delta: float = 9999.0,
    evaluate_mask: np.ndarray | None = None,
    tibet_ids: Sequence[str] = TIBET_14_IDS,
    canary_id: str = "FB-AL-04",
    raise_on_fail: bool = False,
) -> CanaryResult:
    """`FB-AL-04`: Perturb all `TIBET_14_IDS` observations by `+9999` and assert LTO fit + predictions diff == 0.0."""
    tibet_set = set(tibet_ids)
    obs_vals = pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64)
    mut_mask = df[station_col].astype(str).isin(tibet_set).to_numpy(dtype=bool) & np.isfinite(obs_vals)
    n_mut = int(np.sum(mut_mask))

    if n_mut == 0:
        res = CanaryResult(
            canary_id=canary_id,
            passed=False,
            max_abs_diff=float("inf"),
            checked_rows=0,
            mutated_rows=0,
            nan_mask_identical=False,
            violations=("Vacuous LTO canary: 0 finite Tibet observation rows found to perturb",),
            metrics={"delta": float(delta), "obs_col": obs_col},
        )
        if raise_on_fail:
            res.raise_if_failed()
        return res

    df_base = df.copy(deep=True)
    df_mut = df.copy(deep=True)
    df_mut.loc[mut_mask, obs_col] = obs_vals[mut_mask] + float(delta)

    out_base = compute_fn(df_base)
    out_mut = compute_fn(df_mut)

    passed, max_diff, nan_ident, checked_rows, violations, per_col = _compare_outputs(
        out_base,
        out_mut,
        target_cols=target_cols,
        evaluate_mask=evaluate_mask,
        tol=0.0,
    )
    res = CanaryResult(
        canary_id=canary_id,
        passed=passed,
        max_abs_diff=max_diff,
        checked_rows=checked_rows,
        mutated_rows=n_mut,
        nan_mask_identical=nan_ident,
        violations=tuple(violations),
        metrics={"delta": float(delta), "obs_col": obs_col, "per_col_max_abs_diff": per_col},
    )
    if raise_on_fail:
        res.raise_if_failed()
    return res


def run_readonly_integrity_canary(
    *,
    before_snapshot: Mapping[str, Any] | None = None,
    include_v10_full_hash: bool = False,
    canary_id: str = "FB-AL-05",
    raise_on_fail: bool = False,
) -> CanaryResult:
    """`FB-AL-05`: Verify all 11 read-only red-line SHA-256 groups and wrap into a uniform `CanaryResult`."""
    try:
        ver = assert_readonly_intact(
            before_snapshot=before_snapshot,
            include_v10_full_hash=include_v10_full_hash,
        )
        res = CanaryResult(
            canary_id=canary_id,
            passed=True,
            max_abs_diff=0.0,
            checked_rows=int(ver["groups_verified"]),
            mutated_rows=0,
            nan_mask_identical=True,
            violations=(),
            metrics={
                "groups_verified": int(ver["groups_verified"]),
                "before_digest": ver["before_digest"],
                "after_digest": ver["after_digest"],
                "zero_mutations_detected": True,
                "include_v10_full_hash": bool(include_v10_full_hash),
            },
        )
    except AssertionError as exc:
        res = CanaryResult(
            canary_id=canary_id,
            passed=False,
            max_abs_diff=float("inf"),
            checked_rows=0,
            mutated_rows=0,
            nan_mask_identical=False,
            violations=(str(exc),),
            metrics={"include_v10_full_hash": bool(include_v10_full_hash)},
        )
        if raise_on_fail:
            res.raise_if_failed()
    return res


__all__ = [
    "AntiLeakageError",
    "CanaryResult",
    "build_synthetic_3lead_dedup_panel",
    "compute_exact_dedup_count_cap",
    "perturb_future_obs",
    "perturb_holdout_and_aws",
    "perturb_tibet_obs",
    "run_readonly_integrity_canary",
    "run_three_lead_dedup_canary",
]
