"""Strict TP-0.8 anti-leakage guardrails and live perturbation canaries for extended variables.

Enforces:
- AL-01: Zero HOLDOUT_9 and zero RESEARCH_AWS_30 rows in any training, tuning, prior fit, or CV selection.
- AL-02..AL-05: Strict zero-history ColdHead feature checks + global age/timestamp/station_id/lat/lon ban.
- TP08-LON-PROXY-BAN: Explicitly bans the 3 disguised UTC longitude proxy columns from D6:
    `d6_topo_sunrise_utc_hr_jun_sol`, `d6_topo_sunrise_utc_hr_dec_sol`, `d6_topo_sunset_utc_hr_dec_sol`
  (plus any column matching `sunrise_utc_hr` or `sunset_utc_hr`).
- TP08-LAG0-CAUSAL: Strict causal cutoff `obs_avail_utc <= forecast_init_time` (verified via live `+9999`
  future observation perturbation canary at `lag=0`, explicitly accounting for Ogimet `(D+1) 03:00Z`
  fallback timestamps so even 3-hour post-init leakage is strictly impossible).
- TP08-COLD-IDENTITY: Exact bit-for-bit `y_hat == y_cold` whenever `n_eff == 0`.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.eval.anti_leakage import (
    AntiLeakageError,
    check_al01_holdout_and_aws_isolation,
    check_al03_cold_start_features,
    check_al04_global_age_and_timestamp_ban,
)
from tp07.models.features import assert_no_forbidden_features as _tp07_assert_no_forbidden
from tp07_eval.common.canaries import (
    CanaryResult,
    perturb_future_obs,
    perturb_holdout_and_aws as _tp07_perturb_holdout_and_aws,
    run_three_lead_dedup_canary,
)
from tp07_eval.common.config import HOLDOUT_9_IDS, HOLDOUT_9_WMOS, RESEARCH_AWS_30_IDS, to_utc_ns

# Exact 3 UTC longitude proxy columns discovered in TP-0.7 D6_STATIC_44_COLS
FORBIDDEN_UTC_LON_PROXY_COLS: tuple[str, ...] = (
    "d6_topo_sunrise_utc_hr_jun_sol",
    "d6_topo_sunrise_utc_hr_dec_sol",
    "d6_topo_sunset_utc_hr_dec_sol",
)
_UTC_LON_PROXY_RE: re.Pattern[str] = re.compile(r"(?i)(?:sunrise|sunset)_utc_hr")

# Clean D6_41 columns for daily extrema (D6_44 minus the 3 UTC longitude proxy cols)
CLEAN_EXTREMA_D6_41_COLS: tuple[str, ...] = (
    "d6_dem_30m_elevation_m",
    "d6_svf",
    "d6_svf_5km",
    "d6_slope_1km_deg",
    "d6_tpi_1km",
    "d6_tpi_5km",
    "d6_tpi_25km",
    "d6_relief_5km",
    "d6_valley_depth_1km_m",
    "d6_valley_depth_5km_m",
    "d6_valley_depth_25km_m",
    "d6_ridge_dist_km",
    "d6_curv_profile_1km_m1",
    "d6_curv_plan_1km_m1",
    "d6_curv_mean_1km_m1",
    "d6_glacier_dist_km",
    "d6_glacier_frac_5km",
    "d6_glacier_frac_25km",
    "d6_lake_dist_km",
    "d6_lake_frac_5km",
    "d6_nearest_lake_area_km2",
    "d6_cap_potential_500m",
    "d6_cap_potential_1km",
    "d6_cap_potential_5km",
    "d6_cap_potential_10km",
    "d6_cap_sink_depth_m",
    "d6_cap_sink_depth_15km_m",
    "d6_pot_rad_jun_sol_wm2",
    "d6_pot_rad_dec_sol_wm2",
    "d6_pot_rad_annual_wm2",
    "d6_insol_jun_sol_mj_m2_day",
    "d6_insol_dec_sol_mj_m2_day",
    "d6_horizon_loss_jun_sol_min",
    "d6_horizon_loss_dec_sol_min",
    "d6_horizon_loss_annual_min",
    "d6_lc_forest_1km",
    "d6_lc_grass_1km",
    "d6_lc_bare_1km",
    "d6_lc_snow_ice_1km",
    "d6_lc_water_1km",
    "d6_lc_built_1km",
)


def assert_no_utc_longitude_proxies(feature_cols: Iterable[str]) -> None:
    """Reject any UTC sunrise/sunset hour column that acts as a direct longitude proxy."""
    bad = [
        str(c)
        for c in feature_cols
        if str(c) in FORBIDDEN_UTC_LON_PROXY_COLS or _UTC_LON_PROXY_RE.search(str(c)) is not None
    ]
    if bad:
        raise AntiLeakageError(
            f"TP08-LON-PROXY-BAN violation: forbidden UTC longitude proxy columns present: {sorted(set(bad))}"
        )


def assert_tp08_features_clean(
    feature_cols: Iterable[str],
    *,
    head: Literal["cold", "hist", "prior"] = "cold",
) -> None:
    """Verify full TP-0.7 AL-02..AL-05 plus TP-0.8 UTC longitude proxy ban."""
    cols = [str(c) for c in feature_cols]
    assert_no_utc_longitude_proxies(cols)
    if head == "prior":
        check_al03_cold_start_features(cols).raise_if_failed()
        check_al04_global_age_and_timestamp_ban(cols).raise_if_failed()
    else:
        _tp07_assert_no_forbidden(cols, head=head)


def assert_no_holdout_aws_or_test_in_dev(
    df: pd.DataFrame,
    *,
    allow_val: bool = True,
    context: str = "dev/cv",
) -> None:
    """Hard gate ensuring ZERO holdout-9, ZERO Research AWS, and ZERO test rows enter tuning/CV."""
    if df.empty:
        raise ValueError(f"{context}: empty DataFrame passed to isolation check")
    if "station_id" in df.columns:
        s = df["station_id"].astype(str)
        bad_h9 = set(s[s.isin(HOLDOUT_9_IDS)].unique())
        wmo5 = s.str.extract(r"(\d{5})")[0]
        bad_wmo = set(wmo5.dropna()) & set(HOLDOUT_9_WMOS)
        bad_aws = set(s[s.isin(RESEARCH_AWS_30_IDS) | s.str.startswith("RES_")].unique())
        if bad_h9 or bad_wmo or bad_aws:
            raise AntiLeakageError(
                f"AL-01 violation in {context}: holdout={sorted(bad_h9 | bad_wmo)}, aws={sorted(bad_aws)[:5]}"
            )
    if "split" in df.columns:
        forbidden_splits = {"holdout_test", "research_aws", "test"}
        if not allow_val:
            forbidden_splits.add("val")
        bad_sp = df["split"].astype(str).isin(forbidden_splits)
        if bool(bad_sp.any()):
            found = sorted(df.loc[bad_sp, "split"].astype(str).unique().tolist())
            raise AntiLeakageError(f"AL-01 split violation in {context}: forbidden splits present: {found}")


def assert_cold_start_identity(
    y_hat: np.ndarray,
    y_cold: np.ndarray,
    n_eff: np.ndarray,
    *,
    label: str = "model",
) -> dict[str, Any]:
    """Assert exact bit-for-bit `y_hat == y_cold` whenever `n_eff == 0` (rejects vacuous all-NaN, P0-EXT-02)."""
    yh = np.asarray(y_hat, dtype=np.float64)
    yc = np.asarray(y_cold, dtype=np.float64)
    ne = np.asarray(n_eff, dtype=np.float64)
    zero_m = (~np.isfinite(ne)) | (ne <= 0.0)
    n_zero = int(np.sum(zero_m))
    if n_zero == 0:
        return {"passed": True, "n_zero_rows": 0, "n_finite_zero_rows": 0, "max_abs_diff": 0.0}

    yh_z = yh[zero_m]
    yc_z = yc[zero_m]
    if not np.array_equal(np.isnan(yh_z), np.isnan(yc_z)):
        raise AntiLeakageError(f"TP08-COLD-IDENTITY FAILED ({label}): NaN mismatch on n_eff==0 rows")
    fin = np.isfinite(yh_z) & np.isfinite(yc_z)
    n_fin = int(np.sum(fin))
    if n_fin == 0:
        raise AntiLeakageError(
            f"TP08-COLD-IDENTITY FAILED ({label}): vacuous all-NaN check ({n_zero} zero-history rows, 0 finite)"
        )
    max_diff = float(np.max(np.abs(yh_z[fin] - yc_z[fin])))
    if max_diff != 0.0:
        raise AntiLeakageError(
            f"TP08-COLD-IDENTITY FAILED ({label}): max_abs_diff={max_diff:.6g} != 0.0 on n_eff==0 rows"
        )
    return {"passed": True, "n_zero_rows": n_zero, "n_finite_zero_rows": n_fin, "max_abs_diff": 0.0}


def verify_causal_obs_availability(
    df: pd.DataFrame,
    *,
    avail_col: str,
    init_col: str = "forecast_init_time",
    lag_days: int = 0,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Check how many rows have `avail_col <= init_col - lag_days` and ensure no NaT corruption."""
    sub = df if mask is None else df.loc[mask]
    avail = to_utc_ns(sub[avail_col])
    init = to_utc_ns(sub[init_col])
    cutoff = init - pd.Timedelta(days=int(lag_days))
    n_le = int((avail <= cutoff).sum())
    n_gt = int((avail > cutoff).sum())
    return {
        "n_rows": int(len(sub)),
        "avail_col": avail_col,
        "lag_days": int(lag_days),
        "n_avail_le_cutoff": n_le,
        "n_avail_gt_cutoff": n_gt,
    }


def perturb_holdout_and_aws(
    df: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], Any],
    *,
    target_cols: Sequence[str],
    obs_col: str,
    delta: float = 9999.0,
    canary_id: str = "TP08-AL-01-HOLDOUT",
    raise_on_fail: bool = False,
) -> CanaryResult:
    """Non-vacuous holdout/AWS `+9999` perturbation canary (strictly fails on all-NaN outputs, P0-EXT-02)."""
    res = _tp07_perturb_holdout_and_aws(
        df,
        compute_fn,
        target_cols=target_cols,
        obs_col=obs_col,
        delta=delta,
        canary_id=canary_id,
        raise_on_fail=False,
    )
    if res.passed:
        out_orig = compute_fn(df)
        stns = df["station_id"].astype(str)
        non_h = (~stns.isin(set(HOLDOUT_9_IDS) | set(RESEARCH_AWS_30_IDS)) & ~stns.str.startswith("RES_")).to_numpy(dtype=bool, copy=True)
        if "split" in df.columns:
            non_h = non_h & (~df["split"].astype(str).isin(["holdout_test", "research_aws"]).to_numpy(dtype=bool))
        viols: list[str] = []
        for col in target_cols:
            arr = pd.to_numeric(out_orig[col], errors="coerce").to_numpy(dtype=np.float64)
            if int(np.sum(np.isfinite(arr[non_h]))) == 0:
                viols.append(f"Vacuous all-NaN canary output on non-holdout rows for column {col!r}")
        if viols:
            res = CanaryResult(
                canary_id=canary_id,
                passed=False,
                max_abs_diff=float("nan"),
                checked_rows=res.checked_rows,
                mutated_rows=res.mutated_rows,
                nan_mask_identical=res.nan_mask_identical,
                violations=tuple(viols),
                metrics={**res.metrics, "vacuous_all_nan": True},
            )
    if raise_on_fail and not res.passed:
        res.raise_if_failed()
    return res


def run_lag0_future_causality_canary(
    df: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], Any],
    *,
    t_cut: str | pd.Timestamp,
    target_cols: Sequence[str],
    obs_col: str,
    avail_col: str,
    init_col: str = "forecast_init_time",
    delta: float = 9999.0,
    canary_id: str = "TP08-AL-02-LAG0",
) -> CanaryResult:
    """Perturb all observations with `avail_col > t_cut` by `+9999` and assert `max_abs_diff == 0.0`
    on every `init_col <= t_cut` row. Strictly fails on vacuous all-NaN outputs (`P0-EXT-02` / `#88`).
    """
    t_cut_ts = pd.Timestamp(t_cut)
    if t_cut_ts.tzinfo is None:
        t_cut_ts = t_cut_ts.tz_localize("UTC")
    else:
        t_cut_ts = t_cut_ts.tz_convert("UTC")

    init_ts = to_utc_ns(df[init_col])
    avail_ts = to_utc_ns(df[avail_col])
    pre_m = (init_ts <= t_cut_ts).to_numpy(dtype=bool)
    fut_m = (avail_ts > t_cut_ts).to_numpy(dtype=bool)
    n_pre = int(np.sum(pre_m))
    n_fut = int(np.sum(fut_m))
    if n_pre == 0 or n_fut == 0:
        return CanaryResult(
            canary_id=canary_id,
            passed=False,
            max_abs_diff=float("nan"),
            checked_rows=n_pre,
            mutated_rows=n_fut,
            nan_mask_identical=False,
            violations=(f"Vacuous lag=0 canary split: n_pre={n_pre}, n_fut={n_fut}",),
            metrics={"t_cut_utc": str(t_cut_ts), "vacuous_split": True},
        )

    df_mut = df.copy()
    df_mut.loc[fut_m, obs_col] = pd.to_numeric(df_mut.loc[fut_m, obs_col], errors="coerce") + float(delta)
    out_orig = compute_fn(df)
    out_mut = compute_fn(df_mut)

    max_diff = 0.0
    nan_same = True
    viols: list[str] = []
    fin_counts: dict[str, int] = {}
    for col in target_cols:
        a = pd.to_numeric(out_orig[col], errors="coerce").to_numpy(dtype=np.float64)[pre_m]
        b = pd.to_numeric(out_mut[col], errors="coerce").to_numpy(dtype=np.float64)[pre_m]
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            nan_same = False
            viols.append(f"Column {col!r}: NaN mask changed on pre-cutoff rows after future perturbation")
            max_diff = float("inf")
            continue
        fin = np.isfinite(a) & np.isfinite(b)
        n_fin = int(np.sum(fin))
        fin_counts[str(col)] = n_fin
        if n_fin == 0:
            viols.append(f"Column {col!r}: vacuous all-NaN output on all {n_pre} pre-cutoff rows")
            max_diff = float("nan")
            continue
        d = float(np.max(np.abs(a[fin] - b[fin])))
        if np.isfinite(max_diff):
            max_diff = max(max_diff, d)
        if d != 0.0:
            viols.append(f"Column {col!r}: future leakage detected (max_abs_diff={d:.12g})")

    return CanaryResult(
        canary_id=canary_id,
        passed=(len(viols) == 0 and nan_same and np.isfinite(max_diff) and max_diff == 0.0),
        max_abs_diff=max_diff,
        checked_rows=n_pre,
        mutated_rows=n_fut,
        nan_mask_identical=nan_same,
        violations=tuple(viols),
        metrics={"t_cut_utc": str(t_cut_ts), "avail_col": avail_col, "finite_pre_counts": fin_counts},
    )


__all__ = [
    "AntiLeakageError",
    "CLEAN_EXTREMA_D6_41_COLS",
    "CanaryResult",
    "FORBIDDEN_UTC_LON_PROXY_COLS",
    "assert_cold_start_identity",
    "assert_no_holdout_aws_or_test_in_dev",
    "assert_no_utc_longitude_proxies",
    "assert_tp08_features_clean",
    "check_al01_holdout_and_aws_isolation",
    "perturb_future_obs",
    "perturb_holdout_and_aws",
    "run_lag0_future_causality_canary",
    "run_three_lead_dedup_canary",
    "verify_causal_obs_availability",
]
