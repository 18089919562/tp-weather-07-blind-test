"""Exact TP06-parity cell-weighted scoring & ISO-week Exp(1) Dirichlet bootstrap engine.

Reproduces `TP06/src/scoring.py` mathematically:
  - Signed error `e = pred - obs` (positive = forecast warmer than observation).
  - Cell-equal `(station, lead)` MAE, signed bias, and arithmetic mean of per-cell RMSEs:
      RMSE_cell = (1/|C|) * sum_{c in C} sqrt((1/n_c) * sum_{i in I_c} e_i^2).
  - Per-station aggregation across available leads, `mean_abs_station_bias`, `max_abs_station_bias`.
  - Row-equal MAE/bias/RMSE and station-equal MAE/bias/RMSE.
  - Exact ISO-week (`W-SUN` of UTC-naive `init`) `Exp(1)` Dirichlet bootstrap
    (`np.random.default_rng(60624)`, `DRAWS=2000`, per-cell weight re-normalization, `np.quantile([0.025, 0.975])`).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from tp07.common.constants import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    BOOTSTRAP_WEEK_FREQ,
    WIN_RATE_TOL,
)
from tp07.common.runtime import to_utc_ns


def _resolve_col(df: pd.DataFrame, preferred: str | None, candidates: Sequence[str]) -> str:
    """Resolve canonical v1.1 or TP06 short column name from a DataFrame."""
    if preferred is not None and preferred in df.columns:
        return preferred
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of columns {list(candidates)} (preferred={preferred!r}) found in DataFrame")


def _cells(
    df: pd.DataFrame,
    station_col: str,
    lead_col: str,
) -> tuple[np.ndarray, np.ndarray, pd.Index, pd.Index]:
    """Partition rows into lexicographically sorted `(station, lead)` cells (TP06 exact)."""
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
    """Compute per-cell arithmetic means across all columns of `values` `(N, M)` -> `(|C|, M)`."""
    n_cells = len(n)
    out = np.empty((n_cells, values.shape[1]), dtype=np.float64)
    n_f = n.astype(np.float64)
    for j in range(values.shape[1]):
        out[:, j] = np.bincount(code, weights=values[:, j], minlength=n_cells) / n_f
    return out


def _week_blocks(df: pd.DataFrame, init_col: str, week_freq: str = BOOTSTRAP_WEEK_FREQ) -> tuple[np.ndarray, int]:
    """Factorize UTC-naive `init` timestamps into sorted ISO-week (`W-SUN`) block indices."""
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
    by_lead: bool = False,
) -> dict[str, Any]:
    """Compute exact TP06 cell-weighted, row-equal, and per-station metrics for `model_cols`."""
    models = list(model_cols)
    if not models:
        raise ValueError("model_cols must be non-empty")

    obs_c = _resolve_col(df, obs_col, ("observation_value", "obs"))
    stn_c = _resolve_col(df, station_col, ("station_id", "station"))
    lead_c = _resolve_col(df, lead_col, ("forecast_lead_hours", "lead"))
    init_c = _resolve_col(df, init_col, ("forecast_init_time", "init"))
    valid_c = _resolve_col(df, valid_col, ("forecast_valid_time", "valid"))

    n_rows = len(df)
    if n_rows == 0:
        return {
            "n": 0,
            "cells": 0,
            "stations": 0,
            "dates": 0,
            "station_days": 0,
            "leads": 0,
            "init_dates": 0,
            "weeks": 0,
            "models": {},
            "station_table": pd.DataFrame(),
            "by_lead": {},
        }

    obs = pd.to_numeric(df[obs_c], errors="coerce").to_numpy(dtype=np.float64)
    preds = np.column_stack(
        [pd.to_numeric(df[m], errors="coerce").to_numpy(dtype=np.float64) for m in models]
    )
    if not np.all(np.isfinite(obs)):
        raise ValueError(f"Non-finite values in observation column {obs_c!r}")
    if not np.all(np.isfinite(preds)):
        bad = [m for j, m in enumerate(models) if not np.all(np.isfinite(preds[:, j]))]
        raise ValueError(f"Non-finite values in evaluated prediction columns: {bad}")

    code, cell_n, sites, leads = _cells(df, stn_c, lead_c)
    err = preds - obs[:, None]  # pred - obs (positive = forecast warmer than obs)
    abs_err = np.abs(err)
    sq_err = err * err

    cell_mae = _by_cell(code, cell_n, abs_err)
    cell_bias = _by_cell(code, cell_n, err)
    cell_rmse = np.sqrt(_by_cell(code, cell_n, sq_err))

    # Per-station aggregation: equal-weight average across leads present at each station
    site_code, uniq_sites = pd.factorize(sites, sort=True)
    site_cell_counts = np.bincount(site_code)
    site_mae = _by_cell(site_code, site_cell_counts, cell_mae)
    site_bias = _by_cell(site_code, site_cell_counts, cell_bias)
    site_rmse = _by_cell(site_code, site_cell_counts, cell_rmse)

    # Pure station-equal aggregation across all rows of each station (for Research AWS parity)
    row_site_code, row_uniq_sites = pd.factorize(df[stn_c].astype(str), sort=True)
    row_site_n = np.bincount(row_site_code)
    row_site_mae = _by_cell(row_site_code, row_site_n, abs_err)
    row_site_bias = _by_cell(row_site_code, row_site_n, err)
    row_site_rmse = np.sqrt(_by_cell(row_site_code, row_site_n, sq_err))

    # Panel counts matching TP06/src/scoring.py
    valid_ts = to_utc_ns(df[valid_c])
    init_ts = to_utc_ns(df[init_c])
    _, n_weeks = _week_blocks(df, init_c)
    n_dates = int(valid_ts.nunique())
    n_init_dates = int(init_ts.nunique())
    n_leads = int(pd.Series(leads).nunique())
    n_station_days = int(
        pd.DataFrame({"s": df[stn_c].astype(str).to_numpy(), "v": valid_ts.to_numpy()})
        .drop_duplicates()
        .shape[0]
    )

    overall_mae = cell_mae.mean(axis=0)
    overall_bias = cell_bias.mean(axis=0)
    overall_rmse = cell_rmse.mean(axis=0)
    overall_masb = np.abs(site_bias).mean(axis=0)
    overall_maxsb = np.abs(site_bias).max(axis=0)

    row_mae = abs_err.mean(axis=0)
    row_bias = err.mean(axis=0)
    row_rmse = np.sqrt(sq_err.mean(axis=0))

    stneq_mae = row_site_mae.mean(axis=0)
    stneq_bias = row_site_bias.mean(axis=0)
    stneq_rmse = row_site_rmse.mean(axis=0)

    models_dict: dict[str, dict[str, float]] = {}
    for j, m in enumerate(models):
        models_dict[m] = {
            "mae": float(overall_mae[j]),
            "bias": float(overall_bias[j]),
            "rmse": float(overall_rmse[j]),
            "mean_abs_station_bias": float(overall_masb[j]),
            "max_abs_station_bias": float(overall_maxsb[j]),
            "mae_row": float(row_mae[j]),
            "bias_row": float(row_bias[j]),
            "rmse_row": float(row_rmse[j]),
            "mae_station_equal": float(stneq_mae[j]),
            "bias_station_equal": float(stneq_bias[j]),
            "rmse_station_equal": float(stneq_rmse[j]),
        }

    # Build per-station summary table matching TP06 stations.csv layout
    stn_n = np.bincount(site_code, weights=cell_n).astype(int)
    stn_dates = (
        pd.DataFrame({"s": df[stn_c].astype(str).to_numpy(), "v": valid_ts.to_numpy()})
        .groupby("s")["v"]
        .nunique()
        .reindex(uniq_sites)
        .to_numpy(dtype=int)
    )
    station_rows: list[dict[str, Any]] = []
    for si, sid in enumerate(uniq_sites):
        for j, m in enumerate(models):
            station_rows.append(
                {
                    "station": str(sid),
                    "lead": 0,
                    "model": m,
                    "n": int(stn_n[si]),
                    "cells": int(site_cell_counts[si]),
                    "stations": 1,
                    "dates": int(stn_dates[si]),
                    "mae": float(site_mae[si, j]),
                    "bias": float(site_bias[si, j]),
                    "rmse": float(site_rmse[si, j]),
                }
            )
    station_table = pd.DataFrame(station_rows)

    by_lead_dict: dict[int, dict[str, dict[str, float]]] = {}
    if by_lead:
        leads_arr = leads.to_numpy()
        for h in sorted(int(x) for x in np.unique(leads_arr)):
            mask_c = leads_arr == h
            row_h = pd.to_numeric(df[lead_c]).to_numpy() == h
            sub_dict: dict[str, dict[str, float]] = {}
            for j, m in enumerate(models):
                sub_dict[m] = {
                    "n": int(row_h.sum()),
                    "cells": int(mask_c.sum()),
                    "stations": int(mask_c.sum()),
                    "mae": float(cell_mae[mask_c, j].mean()),
                    "bias": float(cell_bias[mask_c, j].mean()),
                    "rmse": float(cell_rmse[mask_c, j].mean()),
                    "mean_abs_station_bias": float(np.abs(cell_bias[mask_c, j]).mean()),
                    "max_abs_station_bias": float(np.abs(cell_bias[mask_c, j]).max()),
                    "mae_row": float(abs_err[row_h, j].mean()),
                }
            by_lead_dict[h] = sub_dict

    return {
        "n": int(n_rows),
        "cells": int(len(cell_n)),
        "stations": int(len(uniq_sites)),
        "dates": n_dates,
        "station_days": n_station_days,
        "leads": n_leads,
        "init_dates": n_init_dates,
        "weeks": int(n_weeks),
        "models": models_dict,
        "station_table": station_table,
        "site_names": tuple(str(s) for s in uniq_sites),
        "site_mae_matrix": site_mae,
        "site_bias_matrix": site_bias,
        "by_lead": by_lead_dict,
    }


def score_single_model(
    df: pd.DataFrame,
    pred_col: str,
    *,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    valid_col: str | None = None,
    by_lead: bool = False,
) -> dict[str, Any]:
    """Score a single prediction column and return a clean flat dictionary + per-station map."""
    res = score_panel(
        df,
        [pred_col],
        obs_col=obs_col,
        station_col=station_col,
        lead_col=lead_col,
        init_col=init_col,
        valid_col=valid_col,
        by_lead=by_lead,
    )
    m_stats = res["models"].get(pred_col, {})
    per_station: dict[str, dict[str, float]] = {}
    if not res["station_table"].empty:
        for row in res["station_table"].itertuples(index=False):
            per_station[str(row.station)] = {
                "n": int(row.n),
                "cells": int(row.cells),
                "dates": int(row.dates),
                "mae": float(row.mae),
                "bias": float(row.bias),
                "rmse": float(row.rmse),
            }
    out: dict[str, Any] = {
        "n": res["n"],
        "cells": res["cells"],
        "stations": res["stations"],
        "dates": res["dates"],
        "station_days": res["station_days"],
        "leads": res["leads"],
        "init_dates": res["init_dates"],
        "weeks": res["weeks"],
        **m_stats,
        "per_station": per_station,
    }
    if by_lead:
        out["by_lead"] = {h: vals[pred_col] for h, vals in res["by_lead"].items()}
    return out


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
    """Exact ISO-week (`W-SUN`) `Exp(1)` Dirichlet bootstrap for paired MAE gain (`base - cand`).

    `weighting="cell"` (default) reproduces `TP06/src/scoring.py:36-73` bit-for-bit:
      - Re-normalizes weekly weights inside every `(station, lead)` cell so sparse stations never drop out.
      - Uses `np.random.default_rng(seed).exponential(size=(draws, n_weeks))` (`PCG64`, scale=1.0).
      - Computes `np.quantile(draws_vec, [0.025, 0.975])`.
    `weighting="row"` computes row-equal weekly bootstrap (used alongside cell-equal for Research AWS).
    `weighting="station"` re-normalizes weekly weights inside every unique station (for Research AWS).
    """
    cands = list(cand_cols)
    if not cands:
        raise ValueError("cand_cols must be non-empty")

    obs_c = _resolve_col(df, obs_col, ("observation_value", "obs"))
    stn_c = _resolve_col(df, station_col, ("station_id", "station"))
    lead_c = _resolve_col(df, lead_col, ("forecast_lead_hours", "lead"))
    init_c = _resolve_col(df, init_col, ("forecast_init_time", "init"))

    if len(df) == 0:
        return {
            c: {
                "gain": np.nan,
                "gain_pct": np.nan,
                "lo": np.nan,
                "hi": np.nan,
                "ci_lo": np.nan,
                "ci_hi": np.nan,
                "draws": 0,
                "weeks": 0,
                "improved": 0,
                "worse": 0,
                "tied": 0,
                "stations": 0,
                "mae_base": np.nan,
                "mae_cand": np.nan,
            }
            for c in cands
        }

    obs = pd.to_numeric(df[obs_c], errors="coerce").to_numpy(dtype=np.float64)
    base = pd.to_numeric(df[base_col], errors="coerce").to_numpy(dtype=np.float64)
    cand_mat = np.column_stack(
        [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in cands]
    )
    if not np.all(np.isfinite(obs)):
        raise ValueError(f"Non-finite values in observation column {obs_c!r}")
    if not np.all(np.isfinite(base)):
        raise ValueError(f"Non-finite values in baseline column {base_col!r}")
    if not np.all(np.isfinite(cand_mat)):
        bad = [c for j, c in enumerate(cands) if not np.all(np.isfinite(cand_mat[:, j]))]
        raise ValueError(f"Non-finite values in candidate columns: {bad}")

    loss_base = np.abs(base - obs)
    loss_cand = np.abs(cand_mat - obs[:, None])
    diff = loss_base[:, None] - loss_cand  # positive = candidate beats baseline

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
        code, cell_n = pd.factorize(df[stn_c].astype(str), sort=True)
        uniq_sites = cell_n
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
        raise ValueError(f"Unsupported weighting={weighting!r}; expected 'cell', 'station', or 'row'")

    wk, nw = _week_blocks(df, init_c, week_freq=week_freq)

    if nw < 2 or draws <= 0:
        lo_arr = np.full(len(cands), np.nan, dtype=np.float64)
        hi_arr = np.full(len(cands), np.nan, dtype=np.float64)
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
        lo_arr = q[0]
        hi_arr = q[1]
        actual_draws = int(draws)

    n_sites = len(uniq_sites)
    results: dict[str, dict[str, Any]] = {}
    for j, c in enumerate(cands):
        gain = float(mae_base - mae_cands[j])
        gain_pct = float(100.0 * gain / mae_base) if mae_base > 0.0 else np.nan
        bysite = site_base - site_cand[:, j]
        improved = int((bysite > WIN_RATE_TOL).sum())
        worse = int((bysite < -WIN_RATE_TOL).sum())
        tied = int(n_sites - improved - worse)
        lo = float(lo_arr[j]) if np.isfinite(lo_arr[j]) else np.nan
        hi = float(hi_arr[j]) if np.isfinite(hi_arr[j]) else np.nan
        results[c] = {
            "gain": gain,
            "gain_pct": gain_pct,
            "lo": lo,
            "hi": hi,
            "ci_lo": lo,
            "ci_hi": hi,
            "draws": actual_draws,
            "weeks": int(nw),
            "improved": improved,
            "worse": worse,
            "tied": tied,
            "stations": int(n_sites),
            "mae_base": mae_base,
            "mae_cand": float(mae_cands[j]),
        }
    return results


def score_paired_comparison(
    df: pd.DataFrame,
    base_col: str,
    cand_col: str,
    *,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    week_freq: str = BOOTSTRAP_WEEK_FREQ,
    weighting: str = "cell",
) -> dict[str, Any]:
    """Convenience single-pair wrapper around `weekly_dirichlet_bootstrap`."""
    return weekly_dirichlet_bootstrap(
        df,
        base_col,
        [cand_col],
        obs_col=obs_col,
        station_col=station_col,
        lead_col=lead_col,
        init_col=init_col,
        draws=draws,
        seed=seed,
        week_freq=week_freq,
        weighting=weighting,
    )[cand_col]


def score_panel_tp06_tables(
    df: pd.DataFrame,
    panel_name: str,
    model_cols: Sequence[str],
    *,
    gain_pairs: Sequence[tuple[str, str]] | None = None,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    valid_col: str | None = None,
    with_intervals: bool = True,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Emit `(metrics_df, gains_df, stations_df)` matching `TP06/outputs/{metrics,gains,stations}.csv`."""
    res = score_panel(
        df,
        model_cols,
        obs_col=obs_col,
        station_col=station_col,
        lead_col=lead_col,
        init_col=init_col,
        valid_col=valid_col,
        by_lead=True,
    )

    m_rows: list[dict[str, Any]] = []
    for m in model_cols:
        ms = res["models"][m]
        m_rows.append(
            {
                "panel": panel_name,
                "n": res["n"],
                "cells": res["cells"],
                "stations": res["stations"],
                "dates": res["dates"],
                "station_days": res["station_days"],
                "leads": res["leads"],
                "init_dates": res["init_dates"],
                "weeks": res["weeks"],
                "lead": 0,
                "model": m,
                "mae": ms["mae"],
                "bias": ms["bias"],
                "rmse": ms["rmse"],
                "mean_abs_station_bias": ms["mean_abs_station_bias"],
            }
        )
    for h, lead_map in sorted(res["by_lead"].items()):
        for m in model_cols:
            ls = lead_map[m]
            m_rows.append(
                {
                    "panel": panel_name,
                    "n": ls["n"],
                    "cells": ls["cells"],
                    "stations": ls["stations"],
                    "dates": res["dates"],
                    "station_days": res["station_days"],
                    "leads": 1,
                    "init_dates": res["init_dates"],
                    "weeks": res["weeks"],
                    "lead": int(h),
                    "model": m,
                    "mae": ls["mae"],
                    "bias": ls["bias"],
                    "rmse": ls["rmse"],
                    "mean_abs_station_bias": ls["mean_abs_station_bias"],
                }
            )
    metrics_df = pd.DataFrame(m_rows)

    stations_df = res["station_table"].copy()
    if not stations_df.empty:
        stations_df.insert(0, "panel", panel_name)

    g_rows: list[dict[str, Any]] = []
    if gain_pairs:
        by_base: dict[str, list[str]] = {}
        for base_m, cand_m in gain_pairs:
            by_base.setdefault(base_m, []).append(cand_m)
        for base_m, cands in by_base.items():
            boot = weekly_dirichlet_bootstrap(
                df,
                base_m,
                cands,
                obs_col=obs_col,
                station_col=station_col,
                lead_col=lead_col,
                init_col=init_col,
                draws=draws if with_intervals else 0,
                seed=seed,
                weighting="cell",
            )
            for cand_m in cands:
                b = boot[cand_m]
                g_rows.append(
                    {
                        "panel": panel_name,
                        "base": base_m,
                        "candidate": cand_m,
                        "gain": b["gain"],
                        "gain_pct": b["gain_pct"],
                        "lo": b["lo"],
                        "hi": b["hi"],
                        "draws": b["draws"],
                        "improved": b["improved"],
                        "worse": b["worse"],
                        "stations": b["stations"],
                    }
                )
    gains_df = pd.DataFrame(g_rows)
    return metrics_df, gains_df, stations_df
