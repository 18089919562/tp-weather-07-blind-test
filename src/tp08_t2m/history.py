"""Daily-deduplicated causal rolling & multi-window EWMA engine (strict lag=0 & lag=14d support).

Enforces strict operational causality:
    obs_valid_time <= forecast_init_time - lag_days
with daily deduplication per unique `(station_id[, valid_hour], valid_time_utc, model)`
BEFORE rolling/EWMA aggregation, hard-locks holdout-9 / Research AWS / excluded stations,
and tracks both bias, stdev, and EWMA MAE (for dynamic skill-based multi-model weighting).
"""

from __future__ import annotations

import math
from typing import Iterable, Literal, Sequence

import numpy as np
import pandas as pd

from tp08_t2m.constants import (
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    MODEL_IDX,
    RESEARCH_AWS_30_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp08_t2m.runtime import to_utc_ns

_DAY_NS = 86_400_000_000_000
_NAT = pd.NaT.value


def _subtract_ns(times: np.ndarray, offset: int) -> np.ndarray:
    """Keep NaT and underflows inadmissible instead of wrapping to future dates."""
    out = np.full_like(times, _NAT)
    np.subtract(times, offset, out=out, where=times > _NAT + offset)
    return out


def _resolve_locked_mask(
    df: pd.DataFrame,
    stations: np.ndarray,
    *,
    excluded_stations: Iterable[str] | None = None,
    locked_mask: np.ndarray | pd.Series | None = None,
    auto_lock_holdout_and_aws: bool = True,
) -> np.ndarray:
    """Build boolean mask of rows forbidden from contributing to OR querying station history."""
    n = len(df)
    locked = np.zeros(n, dtype=bool)
    if locked_mask is not None:
        arr = np.asarray(locked_mask, dtype=bool)
        if arr.shape != (n,):
            raise ValueError(f"locked_mask shape {arr.shape} != ({n},)")
        locked |= arr
    if auto_lock_holdout_and_aws:
        st_s = pd.Series(stations)
        wmo5 = st_s.str.extract(r"(\d{5})")[0]
        locked |= np.isin(stations, HOLDOUT_9_IDS)
        locked |= wmo5.isin(HOLDOUT_9_WMOS).to_numpy(dtype=bool)
        locked |= np.isin(stations, RESEARCH_AWS_30_IDS)
        locked |= np.array([s.startswith(("RES_", "T22_", "TARGET")) for s in stations], dtype=bool)
        if "split" in df.columns:
            locked |= df["split"].astype(str).isin(["holdout_test", "research_aws"]).to_numpy(dtype=bool)
    if excluded_stations is not None:
        excl = [str(s) for s in excluded_stations]
        if excl:
            locked |= np.isin(stations, excl)
    return locked


def _dedup_station_daily(
    t_obs: np.ndarray,
    lead_obs: np.ndarray,
    e_obs: np.ndarray,
    *,
    avail_obs: np.ndarray | None = None,
    dedup_policy: Literal["mean", "shortest_lead"] = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate clipped error matrix `e_obs` per unique valid timestamp `t_obs`,
    tracking each valid-day group's conservative max availability timestamp `a_day`."""
    if len(t_obs) == 0:
        a_empty = np.empty(0, dtype=np.float64) if avail_obs is None else avail_obs
        return t_obs, e_obs, a_empty
    a_arr = t_obs if avail_obs is None else avail_obs
    order = np.lexsort((lead_obs, t_obs))
    t_sorted = t_obs[order]
    e_sorted = e_obs[order]
    a_sorted = a_arr[order]

    uniq_t, first_idx, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    if len(uniq_t) == len(t_sorted):
        return uniq_t, e_sorted, a_sorted

    n_groups = len(uniq_t)
    n_models = e_sorted.shape[1]
    a_group_max = np.maximum.reduceat(a_sorted, first_idx)

    if dedup_policy == "mean":
        fin = np.isfinite(e_sorted)
        e_zero = np.where(fin, e_sorted, 0.0)
        sum_e = np.add.reduceat(e_zero, first_idx, axis=0)
        cnt_e = np.add.reduceat(fin.astype(np.float64), first_idx, axis=0)
        out = np.where(cnt_e > 0.0, sum_e / np.where(cnt_e > 0.0, cnt_e, 1.0), np.nan)
        return uniq_t, out, a_group_max

    if dedup_policy == "shortest_lead":
        out = np.full((n_groups, n_models), np.nan, dtype=np.float64)
        single = counts == 1
        if np.any(single):
            out[single] = e_sorted[first_idx[single]]
        for g in np.flatnonzero(~single):
            s_i = first_idx[g]
            block = e_sorted[s_i : s_i + counts[g]]
            fin = np.isfinite(block)
            has_any = fin.any(axis=0)
            if np.any(has_any):
                cols = np.flatnonzero(has_any)
                first_row = np.argmax(fin[:, cols], axis=0)
                out[g, cols] = block[first_row, cols]
        return uniq_t, out, a_group_max

    raise ValueError(f"Unsupported dedup_policy={dedup_policy!r}")


def _group_keys(
    df: pd.DataFrame,
    stations: np.ndarray,
    valid_col: str,
    separate_valid_hours: bool,
) -> np.ndarray:
    if not separate_valid_hours:
        return stations
    vh = to_utc_ns(df[valid_col]).dt.hour.fillna(-1).to_numpy(dtype=np.int16)
    return np.array([f"{s}|H{h:02d}" for s, h in zip(stations, vh)], dtype=object)


def compute_ewma_history(
    df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    station_col: str = "station_id",
    valid_col: str = "forecast_valid_time",
    init_col: str = "forecast_init_time",
    lead_col: str = "forecast_lead_hours",
    obs_col: str = "observation_value",
    obs_avail_col: str | None = "obs_available_time",
    fc_avail_cols: Sequence[str] = ("actual_available_time", "fc_available_time"),
    cutoff_col: str | None = "cutoff_utc",
    excluded_stations: Iterable[str] | None = None,
    locked_mask: np.ndarray | pd.Series | None = None,
    half_life_days: float = 21.0,
    lag_days: int = 0,
    obs_latency_hours: float = 3.0,
    max_window_days: int | None = None,
    err_clip: float = 17.0,
    alpha_k: float = 3.0,
    conf_k: float = 8.0,
    dedup_policy: Literal["mean", "shortest_lead"] = "mean",
    min_weight: float = 1e-12,
    separate_valid_hours: bool = False,
    auto_lock_holdout_and_aws: bool = True,
) -> dict[str, np.ndarray]:
    """Compute overflow-free O(D_s + Q_s) daily-deduplicated causal EWMA forecast-error history.

    Strictly asserts (fail-closed on NaT cutoff_utc / obs_available_time / actual_available_time):
      max(obs_valid_time, obs_available_time, fc_available_time) <= min(forecast_init_time, cutoff_utc) - lag_days
    Deduplicate by valid time before sorting by group-max availability. Out-of-order
    reports cannot block newer, already available days.
    """
    if half_life_days <= 0.0 or not np.isfinite(half_life_days):
        raise ValueError(f"half_life_days must be > 0, got {half_life_days}")
    if lag_days < 0 or obs_latency_hours < 0.0:
        raise ValueError(f"lag_days ({lag_days}) and obs_latency_hours ({obs_latency_hours}) must be >= 0")
    if max_window_days is not None and max_window_days < 1:
        raise ValueError(f"max_window_days must be >= 1, got {max_window_days}")

    n_rows = len(df)
    n_models = len(model_cols)
    n_days_out = np.zeros((n_rows, n_models), dtype=np.float64)
    n_eff_out = np.zeros((n_rows, n_models), dtype=np.float64)
    bias_out = np.full((n_rows, n_models), np.nan, dtype=np.float64)
    stdev_out = np.full((n_rows, n_models), np.nan, dtype=np.float64)
    mae_out = np.full((n_rows, n_models), np.nan, dtype=np.float64)
    alpha_out = np.zeros((n_rows, n_models), dtype=np.float64)
    conf_out = np.zeros((n_rows, n_models), dtype=np.float64)

    if n_rows == 0 or n_models == 0:
        return {
            "n_days": n_days_out,
            "n_eff": n_eff_out,
            "ewma_bias": bias_out,
            "ewma_stdev": stdev_out,
            "ewma_mae": mae_out,
            "alpha": alpha_out,
            "conf": conf_out,
        }

    stations = df[station_col].astype(str).to_numpy()
    locked = _resolve_locked_mask(
        df,
        stations,
        excluded_stations=excluded_stations,
        locked_mask=locked_mask,
        auto_lock_holdout_and_aws=auto_lock_holdout_and_aws,
    )

    def ns(col: str) -> np.ndarray:
        return to_utc_ns(df[col]).array.asi8

    valid_ns = ns(valid_col)
    init_ns = ns(init_col)
    reference_ns = init_ns
    if cutoff_col is not None and cutoff_col in df.columns:
        reference_ns = np.minimum(init_ns, ns(cutoff_col))
    cutoff_ns = _subtract_ns(reference_ns, int(lag_days * _DAY_NS))

    # Explicit observation availability already includes any reporting latency.
    donor_ok = valid_ns != _NAT
    if obs_avail_col is not None and obs_avail_col in df.columns:
        obs_ns = ns(obs_avail_col)
        donor_ok &= obs_ns != _NAT
        avail_ns = np.maximum(valid_ns, obs_ns)
    else:
        latency_ns = int(obs_latency_hours * 3_600_000_000_000)
        donor_ok &= valid_ns <= np.iinfo(np.int64).max - latency_ns
        avail_ns = np.full_like(valid_ns, _NAT)
        np.add(valid_ns, latency_ns, out=avail_ns, where=donor_ok)

    for fcol in fc_avail_cols:
        if fcol in df.columns:
            fc_ns = ns(fcol)
            donor_ok &= fc_ns != _NAT
            avail_ns = np.maximum(avail_ns, fc_ns)

    if lead_col in df.columns:
        lead_arr = pd.to_numeric(df[lead_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        lead_arr = np.zeros(n_rows, dtype=np.float64)

    raw = np.column_stack(
        [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in model_cols]
    )
    obs = pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    obs[locked | ~donor_ok] = np.nan

    grp_keys = _group_keys(df, stations, valid_col, separate_valid_hours)
    active_idx = np.flatnonzero(~locked)
    if len(active_idx) == 0:
        return {
            "n_days": n_days_out,
            "n_eff": n_eff_out,
            "ewma_bias": bias_out,
            "ewma_stdev": stdev_out,
            "ewma_mae": mae_out,
            "alpha": alpha_out,
            "conf": conf_out,
        }

    lam = math.log(2.0) / float(half_life_days)
    win_span = int((max_window_days - 1) * _DAY_NS) if max_window_days is not None else None
    key_series = pd.Series(grp_keys[active_idx])

    for _, local_pos in key_series.groupby(key_series, sort=False).indices.items():
        q_idx = active_idx[local_pos]
        obs_local = obs[q_idx]
        obs_ok = np.isfinite(obs_local)
        if not np.any(obs_ok):
            continue

        hist_rows = q_idx[obs_ok]
        e_row = np.clip(raw[hist_rows] - obs[hist_rows, None], -err_clip, err_clip)
        _, e_hist, a_day = _dedup_station_daily(
            valid_ns[hist_rows],
            lead_arr[hist_rows],
            e_row,
            avail_obs=avail_ns[hist_rows],
            dedup_policy=dedup_policy,
        )
        order = np.argsort(a_day, kind="stable")
        s_avail_ns = a_day[order]
        c_q = cutoff_ns[q_idx]
        hi = np.searchsorted(s_avail_ns, c_q, side="right")
        lo = (np.zeros_like(hi) if win_span is None else
              np.searchsorted(s_avail_ns, _subtract_ns(c_q, win_span), side="left"))
        pos = hi > lo
        if not np.any(pos):
            continue

        r_idx = hi[pos] - 1
        if not np.all(s_avail_ns[r_idx] <= c_q[pos]):
            raise AssertionError("Causal violation detected in compute_ewma_history")

        # Float days are used only for decay, after exact integer admission.
        d_len = int(hi.max())
        e_hist = e_hist[order[:d_len]]
        avail_d = s_avail_ns[:d_len].astype(np.float64) / _DAY_NS
        fin = np.isfinite(e_hist)
        m_mat = fin.astype(np.float64)
        e0 = np.where(fin, e_hist, 0.0)
        x_mat = np.concatenate([m_mat, e0, e0 * e0, np.abs(e0)], axis=1)

        s_mat = np.empty((d_len, 4 * n_models), dtype=np.float64)
        s_mat[0] = x_mat[0]
        if d_len > 1:
            rho = np.exp(-lam * np.diff(avail_d))
            for k in range(1, d_len):
                s_mat[k] = rho[k - 1] * s_mat[k - 1] + x_mat[k]

        ps_n = np.zeros((d_len + 1, n_models), dtype=np.float64)
        np.cumsum(m_mat, axis=0, out=ps_n[1:])

        q_pos_rows = q_idx[pos]
        cnt = ps_n[hi[pos]] - ps_n[lo[pos]]
        init_d = init_ns[q_pos_rows].astype(np.float64) / _DAY_NS
        decay_r = np.exp(-lam * np.maximum(0.0, init_d - avail_d[r_idx]))[:, None]

        if win_span is None:
            acc = decay_r * s_mat[r_idx]
        else:
            l_idx = lo[pos]
            raw_s = s_mat[r_idx].copy()
            has_l = l_idx > 0
            if np.any(has_l):
                dt_tail = avail_d[r_idx[has_l]] - avail_d[l_idx[has_l] - 1]
                raw_s[has_l] -= np.exp(-lam * dt_tail)[:, None] * s_mat[l_idx[has_l] - 1]
            acc = decay_r * raw_s

        sw = acc[:, :n_models]
        se = acc[:, n_models : 2 * n_models]
        se2 = acc[:, 2 * n_models : 3 * n_models]
        sabs = acc[:, 3 * n_models :]

        has_cnt = cnt > 0.0
        sw = np.where(has_cnt, np.maximum(0.0, sw), 0.0)
        se = np.where(has_cnt, se, 0.0)
        se2 = np.where(has_cnt, np.maximum(0.0, se2), 0.0)
        sabs = np.where(has_cnt, np.maximum(0.0, sabs), 0.0)

        valid_w = has_cnt & (sw > float(min_weight))
        den = np.where(valid_w, sw, 1.0)
        ewma_b = np.where(valid_w, se / den, np.nan)
        ewma_var = np.where(
            valid_w,
            np.maximum(0.0, se2 / den - np.where(valid_w, ewma_b * ewma_b, 0.0)),
            np.nan,
        )
        ewma_sd = np.where(valid_w, np.sqrt(np.where(valid_w, ewma_var, 0.0)), np.nan)
        ewma_m = np.where(valid_w, sabs / den, np.nan)

        neff_q = np.where(valid_w, sw, 0.0)
        n_days_out[q_pos_rows] = cnt
        n_eff_out[q_pos_rows] = neff_q
        bias_out[q_pos_rows] = ewma_b
        stdev_out[q_pos_rows] = ewma_sd
        mae_out[q_pos_rows] = ewma_m
        alpha_out[q_pos_rows] = np.where(valid_w, neff_q / (neff_q + float(alpha_k)), 0.0)
        conf_out[q_pos_rows] = np.where(valid_w, neff_q / (neff_q + float(conf_k)), 0.0)

    return {
        "n_days": n_days_out,
        "n_eff": n_eff_out,
        "ewma_bias": bias_out,
        "ewma_stdev": stdev_out,
        "ewma_mae": mae_out,
        "alpha": alpha_out,
        "conf": conf_out,
    }


def compute_single_model_t3a(
    df: pd.DataFrame,
    adj_mat: np.ndarray,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
    half_life_days: float = 21.0,
    lag_days: int = 14,
    obs_latency_hours: float = 3.0,
    max_window_days: int | None = None,
    alpha_k: float = 3.0,
    separate_valid_hours: bool = False,
    excluded_stations: Iterable[str] | None = None,
    locked_mask: np.ndarray | pd.Series | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute fair single-model T3a/T3d (residual EWMA on lapse-adjusted forecasts) matrix `(N, M)`."""
    work = pd.DataFrame(
        {
            "station_id": df["station_id"].astype(str).to_numpy(),
            "forecast_valid_time": df["forecast_valid_time"].to_numpy(),
            "forecast_init_time": df["forecast_init_time"].to_numpy(),
            "forecast_lead_hours": pd.to_numeric(df["forecast_lead_hours"]).to_numpy(),
            "observation_value": pd.to_numeric(df["observation_value"], errors="coerce").to_numpy(dtype=np.float64),
        },
        index=df.index,
    )
    for opt_c in ("split", "obs_available_time", "cutoff_utc", "actual_available_time", "fc_available_time"):
        if opt_c in df.columns:
            work[opt_c] = df[opt_c].astype(str).to_numpy() if opt_c == "split" else df[opt_c].to_numpy()
    cols = []
    for j, code in enumerate(model_order):
        c = f"_adj_{code}"
        work[c] = adj_mat[:, j]
        cols.append(c)

    ewma = compute_ewma_history(
        work,
        cols,
        half_life_days=half_life_days,
        lag_days=lag_days,
        obs_latency_hours=obs_latency_hours,
        max_window_days=max_window_days,
        alpha_k=alpha_k,
        separate_valid_hours=separate_valid_hours,
        excluded_stations=excluded_stations,
        locked_mask=locked_mask,
        auto_lock_holdout_and_aws=True,
    )
    has_h = (ewma["n_eff"] > 0.0) & np.isfinite(ewma["ewma_bias"])
    corr = np.where(has_h, ewma["alpha"] * np.where(has_h, ewma["ewma_bias"], 0.0), 0.0)
    t3a_mat = np.where(np.isfinite(adj_mat), adj_mat - corr, np.nan)
    return t3a_mat, ewma


def compute_zero_ml_t4_baselines(
    adj_mat: np.ndarray,
    t3a_mat: np.ndarray,
    y_prior_adapt: np.ndarray,
    ewma_resid: dict[str, np.ndarray],
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
) -> dict[str, np.ndarray]:
    """Compute zero-ML multi-model fusion baselines `t4a_eqw_big3`, `t4b_priorw_big3`, `t4c_priorw_all`, `t4c_skill_all`."""
    idx_map = {code: j for j, code in enumerate(model_order)}
    j_aifs, j_ifs, j_gfs = idx_map["AIFS"], idx_map["IFS"], idx_map["GFS"]
    pw = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)

    all3 = (
        np.isfinite(adj_mat[:, j_aifs])
        & np.isfinite(adj_mat[:, j_ifs])
        & np.isfinite(adj_mat[:, j_gfs])
    )
    t4a = np.where(all3, (t3a_mat[:, j_aifs] + t3a_mat[:, j_ifs] + t3a_mat[:, j_gfs]) / 3.0, np.nan)
    w3_sum = pw[j_aifs] + pw[j_ifs] + pw[j_gfs]
    t4b = np.where(
        all3,
        (pw[j_aifs] * t3a_mat[:, j_aifs] + pw[j_ifs] * t3a_mat[:, j_ifs] + pw[j_gfs] * t3a_mat[:, j_gfs])
        / w3_sum,
        np.nan,
    )

    avail = np.isfinite(adj_mat)
    w_avail = pw[None, :] * avail
    w_sum = w_avail.sum(axis=1, keepdims=True)
    has_any = w_sum[:, 0] > 0.0
    w_norm = np.where(w_sum > 0.0, w_avail / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)
    has_hist = (ewma_resid["n_eff"] > 0.0).any(axis=1)

    t4c_raw = np.where(has_any, np.nansum(t3a_mat * w_norm, axis=1), np.nan)
    t4c = np.where(has_hist, t4c_raw, y_prior_adapt)

    # Dynamic skill-weighted zero-ML fusion using causal EWMA residual MAE (shrunk to 2.0C)
    conf_m = ewma_resid["conf"]
    mae_m = np.where(np.isfinite(ewma_resid["ewma_mae"]), ewma_resid["ewma_mae"], 2.0)
    eff_mae = conf_m * mae_m + (1.0 - conf_m) * 2.0
    skill = np.power(0.8 + eff_mae, -2.0)
    w_dyn_raw = skill * w_norm
    w_dyn_sum = w_dyn_raw.sum(axis=1, keepdims=True)
    w_dyn = np.where(w_dyn_sum > 0.0, w_dyn_raw / np.where(w_dyn_sum > 0.0, w_dyn_sum, 1.0), w_norm)
    t4c_skill_raw = np.where(has_any, np.nansum(t3a_mat * w_dyn, axis=1), np.nan)
    t4c_skill = np.where(has_hist, t4c_skill_raw, y_prior_adapt)

    return {
        "t4a_eqw_big3": t4a,
        "t4b_priorw_big3": t4b,
        "t4c_priorw_all": t4c,
        "t4c_skill_all": t4c_skill,
    }
