"""Exact TP06/TP07-parity cell-weighted scoring & 2,000-draw ISO-week Dirichlet bootstrap engine."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from tp08_t2m.constants import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    BOOTSTRAP_WEEK_FREQ,
    WIN_RATE_TOL,
)
from tp08_t2m.runtime import to_utc_ns


def _resolve_col(df: pd.DataFrame, preferred: str | None, candidates: Sequence[str]) -> str:
    if preferred is not None and preferred in df.columns:
        return preferred
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {list(candidates)} (preferred={preferred!r}) found in DataFrame")


def _cells(df: pd.DataFrame, station_col: str, lead_col: str) -> tuple[np.ndarray, np.ndarray, pd.Index, pd.Index]:
    frame = pd.DataFrame(
        {
            "station": df[station_col].astype(str).to_numpy(),
            "lead": pd.to_numeric(df[lead_col]).to_numpy(),
        }
    )
    idx = pd.MultiIndex.from_frame(frame)
    code, pairs = pd.factorize(idx, sort=True)
    n = np.bincount(code)
    return code, n, pairs.get_level_values(0), pairs.get_level_values(1)


def _by_cell(code: np.ndarray, n: np.ndarray, values: np.ndarray) -> np.ndarray:
    n_cells = len(n)
    out = np.empty((n_cells, values.shape[1]), dtype=np.float64)
    n_f = n.astype(np.float64)
    for j in range(values.shape[1]):
        out[:, j] = np.bincount(code, weights=values[:, j], minlength=n_cells) / n_f
    return out


def _week_blocks(df: pd.DataFrame, init_col: str, week_freq: str = BOOTSTRAP_WEEK_FREQ) -> tuple[np.ndarray, int]:
    init_naive = to_utc_ns(df[init_col]).dt.tz_localize(None)
    periods = init_naive.dt.to_period(week_freq)
    wk, labels = pd.factorize(periods, sort=True)
    return wk.astype(np.int64), len(labels)


def score_panel(
    df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    valid_col: str | None = None,
) -> dict[str, Any]:
    """Compute exact TP06/TP07 cell-weighted, row-equal, and station-equal metrics."""
    models = list(model_cols)
    obs_c = _resolve_col(df, obs_col, ("observation_value", "obs"))
    stn_c = _resolve_col(df, station_col, ("station_id", "station"))
    lead_c = _resolve_col(df, lead_col, ("forecast_lead_hours", "lead"))
    init_c = _resolve_col(df, init_col, ("forecast_init_time", "init"))
    valid_c = _resolve_col(df, valid_col, ("forecast_valid_time", "valid"))

    if len(df) == 0:
        return {"n": 0, "cells": 0, "stations": 0, "weeks": 0, "models": {}}

    obs = pd.to_numeric(df[obs_c], errors="coerce").to_numpy(dtype=np.float64)
    preds = np.column_stack(
        [pd.to_numeric(df[m], errors="coerce").to_numpy(dtype=np.float64) for m in models]
    )
    if not np.all(np.isfinite(obs)):
        raise ValueError(f"Non-finite values in obs column {obs_c!r}")
    if not np.all(np.isfinite(preds)):
        bad = [m for j, m in enumerate(models) if not np.all(np.isfinite(preds[:, j]))]
        raise ValueError(f"Non-finite values in prediction columns: {bad}")

    code, cell_n, sites, _ = _cells(df, stn_c, lead_c)
    err = preds - obs[:, None]
    abs_err = np.abs(err)
    sq_err = err * err

    cell_mae = _by_cell(code, cell_n, abs_err)
    cell_bias = _by_cell(code, cell_n, err)
    cell_rmse = np.sqrt(_by_cell(code, cell_n, sq_err))

    site_code, uniq_sites = pd.factorize(sites, sort=True)
    site_cell_counts = np.bincount(site_code)
    site_mae = _by_cell(site_code, site_cell_counts, cell_mae)
    site_bias = _by_cell(site_code, site_cell_counts, cell_bias)

    row_site_code, _ = pd.factorize(df[stn_c].astype(str), sort=True)
    row_site_n = np.bincount(row_site_code)
    row_site_mae = _by_cell(row_site_code, row_site_n, abs_err)
    row_site_bias = _by_cell(row_site_code, row_site_n, err)

    _, n_weeks = _week_blocks(df, init_c)

    models_dict: dict[str, dict[str, float]] = {}
    for j, m in enumerate(models):
        models_dict[m] = {
            "mae": float(cell_mae[:, j].mean()),
            "bias": float(cell_bias[:, j].mean()),
            "rmse": float(cell_rmse[:, j].mean()),
            "mean_abs_station_bias": float(np.abs(site_bias[:, j]).mean()),
            "max_abs_station_bias": float(np.abs(site_bias[:, j]).max()),
            "mae_row": float(abs_err[:, j].mean()),
            "bias_row": float(err[:, j].mean()),
            "rmse_row": float(np.sqrt(sq_err[:, j].mean())),
            "mae_station_equal": float(row_site_mae[:, j].mean()),
            "bias_station_equal": float(row_site_bias[:, j].mean()),
        }

    return {
        "n": int(len(df)),
        "cells": int(len(cell_n)),
        "stations": int(len(uniq_sites)),
        "weeks": int(n_weeks),
        "models": models_dict,
        "site_names": tuple(str(s) for s in uniq_sites),
        "site_mae_matrix": site_mae,
        "site_bias_matrix": site_bias,
    }


def weekly_dirichlet_bootstrap(
    df: pd.DataFrame,
    base_col: str,
    cand_cols: Sequence[str],
    *,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    week_freq: str = BOOTSTRAP_WEEK_FREQ,
    weighting: str = "cell",
) -> dict[str, dict[str, Any]]:
    """Exact ISO-week (`W-SUN`) `Exp(1)` Dirichlet bootstrap for paired MAE gain (`base - cand`)."""
    cands = list(cand_cols)
    obs_c = _resolve_col(df, obs_col, ("observation_value", "obs"))
    stn_c = _resolve_col(df, station_col, ("station_id", "station"))
    lead_c = _resolve_col(df, lead_col, ("forecast_lead_hours", "lead"))
    init_c = _resolve_col(df, init_col, ("forecast_init_time", "init"))

    if len(df) == 0:
        return {c: {"gain": np.nan, "lo": np.nan, "hi": np.nan, "draws": 0, "weeks": 0} for c in cands}

    obs = pd.to_numeric(df[obs_c], errors="coerce").to_numpy(dtype=np.float64)
    base = pd.to_numeric(df[base_col], errors="coerce").to_numpy(dtype=np.float64)
    cand_mat = np.column_stack(
        [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in cands]
    )
    loss_base = np.abs(base - obs)
    loss_cand = np.abs(cand_mat - obs[:, None])
    diff = loss_base[:, None] - loss_cand  # positive = candidate improves over baseline

    if weighting == "cell":
        code, cell_n, sites, _ = _cells(df, stn_c, lead_c)
        cell_base = _by_cell(code, cell_n, loss_base[:, None])[:, 0]
        cell_cand = _by_cell(code, cell_n, loss_cand)
        mae_base = float(cell_base.mean())
        mae_cands = cell_cand.mean(axis=0)
        site_code, uniq_sites = pd.factorize(sites, sort=True)
        site_counts = np.bincount(site_code)
        site_base = _by_cell(site_code, site_counts, cell_base[:, None])[:, 0]
        site_cand = _by_cell(site_code, site_counts, cell_cand)
        n_groups = len(cell_n)
    elif weighting == "station":
        code, uniq_sites = pd.factorize(df[stn_c].astype(str), sort=True)
        cell_n_counts = np.bincount(code)
        site_base = _by_cell(code, cell_n_counts, loss_base[:, None])[:, 0]
        site_cand = _by_cell(code, cell_n_counts, loss_cand)
        mae_base = float(site_base.mean())
        mae_cands = site_cand.mean(axis=0)
        n_groups = len(cell_n_counts)
    elif weighting == "row":
        code = np.zeros(len(df), dtype=np.int64)
        mae_base = float(loss_base.mean())
        mae_cands = loss_cand.mean(axis=0)
        site_code, uniq_sites = pd.factorize(df[stn_c].astype(str), sort=True)
        site_counts = np.bincount(site_code)
        site_base = _by_cell(site_code, site_counts, loss_base[:, None])[:, 0]
        site_cand = _by_cell(site_code, site_counts, loss_cand)
        n_groups = 1
    else:
        raise ValueError(f"Unsupported weighting={weighting!r}")

    wk, nw = _week_blocks(df, init_c, week_freq=week_freq)
    if nw < 2 or draws <= 0:
        lo_arr = np.full(len(cands), np.nan)
        hi_arr = np.full(len(cands), np.nan)
        actual_draws = 0
    else:
        item, pack = np.unique(code * nw + wk, return_inverse=True)
        cell, slot = divmod(item, nw)
        sizes = np.bincount(pack).astype(np.float64)
        sums = np.empty((len(item), len(cands)), dtype=np.float64)
        for j in range(len(cands)):
            sums[:, j] = np.bincount(pack, weights=diff[:, j], minlength=len(item))
        first = np.r_[0, 1 + np.flatnonzero(np.diff(cell))]

        rng = np.random.default_rng(int(seed))
        w = rng.exponential(size=(int(draws), nw))
        step = max(1, min(128, 700_000 // max(1, len(item))))
        boot = np.empty((int(draws), len(cands)), dtype=np.float64)
        for start in range(0, int(draws), step):
            end = min(start + step, int(draws))
            a = w[start:end, slot].copy()
            den = np.add.reduceat(a * sizes[None, :], first, axis=1)
            a /= den[:, cell]
            boot[start:end] = np.einsum("ij,jk->ik", a, sums, optimize=False) / float(n_groups)
        q = np.quantile(boot, [0.025, 0.975], axis=0)
        lo_arr, hi_arr = q[0], q[1]
        actual_draws = int(draws)

    n_sites = len(uniq_sites)
    results: dict[str, dict[str, Any]] = {}
    for j, c in enumerate(cands):
        gain = float(mae_base - mae_cands[j])
        gain_pct = float(100.0 * gain / mae_base) if mae_base > 0.0 else np.nan
        bysite = site_base - site_cand[:, j]
        improved = int((bysite > WIN_RATE_TOL).sum())
        worse = int((bysite < -WIN_RATE_TOL).sum())
        results[c] = {
            "gain": gain,
            "gain_pct": gain_pct,
            "lo": float(lo_arr[j]) if np.isfinite(lo_arr[j]) else np.nan,
            "hi": float(hi_arr[j]) if np.isfinite(hi_arr[j]) else np.nan,
            "draws": actual_draws,
            "weeks": int(nw),
            "improved": improved,
            "worse": worse,
            "tied": int(n_sites - improved - worse),
            "stations": int(n_sites),
            "mae_base": mae_base,
            "mae_cand": float(mae_cands[j]),
        }
    return results


def joint_station_week_bootstrap(
    df: pd.DataFrame,
    base_col: str,
    cand_cols: Sequence[str],
    *,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    week_freq: str = BOOTSTRAP_WEEK_FREQ,
) -> dict[str, dict[str, Any]]:
    """Joint WMO-5 station-group x ISO-week (`W-SUN`) Dirichlet bootstrap 95% CI per JOINT_DESIGN_AUDIT §7.3."""
    cands = list(cand_cols)
    obs_c = _resolve_col(df, obs_col, ("observation_value", "obs"))
    stn_c = _resolve_col(df, station_col, ("station_id", "station"))
    lead_c = _resolve_col(df, lead_col, ("forecast_lead_hours", "lead"))
    init_c = _resolve_col(df, init_col, ("forecast_init_time", "init"))
    if len(df) == 0:
        return {c: {"ci_joint_lo": np.nan, "ci_joint_hi": np.nan, "wmo_groups": 0, "weeks": 0} for c in cands}

    obs = pd.to_numeric(df[obs_c], errors="coerce").to_numpy(dtype=np.float64)
    base = pd.to_numeric(df[base_col], errors="coerce").to_numpy(dtype=np.float64)
    cand_mat = np.column_stack([pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in cands])
    diff = np.abs(base - obs)[:, None] - np.abs(cand_mat - obs[:, None])

    code, _, sites, _ = _cells(df, stn_c, lead_c)
    s_ser = pd.Series(sites.astype(str))
    wmo5_sites = s_ser.str.extract(r"(\d{5})")[0].fillna(s_ser).to_numpy()
    grp_of_cell, uniq_grp = pd.factorize(wmo5_sites, sort=True)
    ng = len(uniq_grp)
    wk, nw = _week_blocks(df, init_c, week_freq=week_freq)

    if nw < 2 or ng < 2 or draws <= 0:
        return {c: {"ci_joint_lo": np.nan, "ci_joint_hi": np.nan, "wmo_groups": int(ng), "weeks": int(nw)} for c in cands}

    item, pack = np.unique(code * nw + wk, return_inverse=True)
    cell, slot = divmod(item, nw)
    sizes = np.bincount(pack).astype(np.float64)
    sums = np.empty((len(item), len(cands)), dtype=np.float64)
    for j in range(len(cands)):
        sums[:, j] = np.bincount(pack, weights=diff[:, j], minlength=len(item))
    first = np.r_[0, 1 + np.flatnonzero(np.diff(cell))]
    cell_grp = grp_of_cell[cell]

    rng = np.random.default_rng(int(seed) + 17)
    w_wk = rng.exponential(size=(int(draws), nw))
    w_grp = rng.exponential(size=(int(draws), ng))
    # Normalize group weights over cells
    cell_w_grp_full = w_grp[:, grp_of_cell]
    cell_w_norm = cell_w_grp_full / np.sum(cell_w_grp_full, axis=1, keepdims=True)

    step = max(1, min(128, 700_000 // max(1, len(item))))
    boot = np.empty((int(draws), len(cands)), dtype=np.float64)
    for start in range(0, int(draws), step):
        end = min(start + step, int(draws))
        a = w_wk[start:end, slot].copy()
        den = np.add.reduceat(a * sizes[None, :], first, axis=1)
        a = (a / den[:, cell]) * cell_w_norm[start:end, cell]
        boot[start:end] = np.einsum("ij,jk->ik", a, sums, optimize=False)

    q = np.quantile(boot, [0.025, 0.975], axis=0)
    return {
        c: {
            "ci_joint_lo": float(q[0, j]),
            "ci_joint_hi": float(q[1, j]),
            "wmo_groups": int(ng),
            "weeks": int(nw),
        }
        for j, c in enumerate(cands)
    }


def compute_quantile_pinball_metrics(
    obs: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
) -> dict[str, float]:
    """Compute exact 80% interval PICP, MPIW, Winkler score, and q10/q50/q90 Pinball losses (§7.3)."""
    y = np.asarray(obs, dtype=np.float64)
    lo = np.asarray(q10, dtype=np.float64)
    mid = np.asarray(q50, dtype=np.float64)
    hi = np.asarray(q90, dtype=np.float64)
    if len(y) == 0:
        return {}
    width = hi - lo
    picp = float(np.mean((lo <= y) & (y <= hi)))
    winkler = float(np.mean(width + 10.0 * (np.maximum(0.0, lo - y) + np.maximum(0.0, y - hi))))

    def _pb(q: float, p: np.ndarray) -> float:
        e = y - p
        return float(np.mean(np.maximum(q * e, (q - 1.0) * e)))

    return {
        "q80_coverage": round(picp, 4),
        "q80_width_c": round(float(np.mean(width)), 4),
        "winkler_80": round(winkler, 6),
        "pinball_q10": round(_pb(0.10, lo), 6),
        "pinball_q50": round(_pb(0.50, mid), 6),
        "pinball_q90": round(_pb(0.90, hi), 6),
    }
