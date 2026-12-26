"""Daily-deduplicated causal rolling & overflow-free EWMA forecast-error history engine.

Fixes the TP06 3-lead assertion/triple-counting bug (`TP06/src/model06.py:18`) by strictly
deduplicating per unique `(station_id, valid_time_utc, model_name)` BEFORE rolling or EWMA
aggregation, enforces `valid_time <= init_time - lag_days`, hard-masks holdout-9 / Research AWS /
excluded stations, and provides exact pandas 3.x unit-proof UTC day arithmetic.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Literal, Sequence

import numpy as np
import pandas as pd

from tp07.common.constants import (
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp07.common.runtime import to_utc_ns


_DAY_NS = 86_400_000_000_000
_WMO_ID = re.compile(r"^WMO_(\d{5})(?:$|_)")


def _is_locked_station(station: str) -> bool:
    if station in HOLDOUT_9_IDS or station.startswith(("RES_", "T22_", "TARGET")):
        return True
    match = _WMO_ID.match(station)
    return bool(match and match.group(1) in HOLDOUT_9_WMOS)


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
        locked |= np.array([_is_locked_station(s) for s in stations], dtype=bool)
        if "split" in df.columns:
            locked |= df["split"].isin(["holdout_test", "research_aws"]).to_numpy()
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
    dedup_policy: Literal["mean", "shortest_lead"] = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate clipped error matrix `e_obs` per unique valid timestamp `t_obs`.

    Ensures each unique `(station_id, valid_time_utc, model_name)` contributes total weight
    `<= 1.0` regardless of how many lead times (`24/48/72h`) target the same valid timestamp.
    """
    if len(t_obs) == 0:
        return t_obs, e_obs

    order = np.lexsort((lead_obs, t_obs))
    t_sorted = t_obs[order]
    e_sorted = e_obs[order]

    uniq_t, first_idx, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    if len(uniq_t) == len(t_sorted):
        return uniq_t, e_sorted

    n_groups = len(uniq_t)
    n_models = e_sorted.shape[1]

    if dedup_policy == "mean":
        fin = np.isfinite(e_sorted)
        e_zero = np.where(fin, e_sorted, 0.0)
        sum_e = np.add.reduceat(e_zero, first_idx, axis=0)
        cnt_e = np.add.reduceat(fin.astype(np.float64), first_idx, axis=0)
        out = np.where(cnt_e > 0.0, sum_e / np.where(cnt_e > 0.0, cnt_e, 1.0), np.nan)
        return uniq_t, out

    if dedup_policy == "shortest_lead":
        out = np.full((n_groups, n_models), np.nan, dtype=np.float64)
        single = counts == 1
        if np.any(single):
            out[single] = e_sorted[first_idx[single]]
        multi_idx = np.flatnonzero(~single)
        for g in multi_idx:
            s_i = first_idx[g]
            e_i = s_i + counts[g]
            block = e_sorted[s_i:e_i]
            fin = np.isfinite(block)
            has_any = fin.any(axis=0)
            if np.any(has_any):
                first_row = np.argmax(fin[:, has_any], axis=0)
                cols = np.flatnonzero(has_any)
                out[g, cols] = block[first_row, cols]
        return uniq_t, out

    raise ValueError(f"Unsupported dedup_policy={dedup_policy!r}; expected 'mean' or 'shortest_lead'")


def _subtract_days_ns(times: np.ndarray, days: int) -> np.ndarray:
    """Keep NaT at the lower bound instead of overflowing to a future cutoff."""
    duration = int(days) * _DAY_NS
    return np.maximum(times, pd.NaT.value + duration) - duration


def _history_times_ns(
    df: pd.DataFrame, valid_col: str, init_col: str, lag_days: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = to_utc_ns(df[valid_col]).array.asi8
    cutoff = _subtract_days_ns(to_utc_ns(df[init_col]).array.asi8, lag_days)
    available = valid
    if "obs_first_seen_utc" in df:
        seen = to_utc_ns(df["obs_first_seen_utc"]).array.asi8
        known = (valid != pd.NaT.value) & (seen != pd.NaT.value)
        available = np.where(known, np.maximum(valid, seen), pd.NaT.value)
    return valid, available, cutoff


def _available_daily_errors(
    valid: np.ndarray,
    available: np.ndarray,
    leads: np.ndarray,
    errors: np.ndarray,
    dedup_policy: Literal["mean", "shortest_lead"],
) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate by valid time before sorting by arrival, preserving concurrent reports."""
    times, daily = _dedup_station_daily(valid, leads, errors, dedup_policy=dedup_policy)
    if np.array_equal(valid, available):
        return times, daily
    # A merged error is safe only once all its constituent observations have arrived.
    np.maximum.at(times, np.searchsorted(times, valid), available)
    order = np.argsort(times, kind="stable")
    return times[order], daily[order]


def _group_keys(
    df: pd.DataFrame,
    stations: np.ndarray,
    valid_col: str,
    separate_valid_hours: bool,
) -> np.ndarray:
    """Return grouping key per row: station_id or (station_id, valid_hour_utc)."""
    if not separate_valid_hours:
        return stations
    vh = to_utc_ns(df[valid_col]).dt.hour.fillna(-1).to_numpy(dtype=np.int16)
    return np.array([f"{s}|H{h:02d}" for s, h in zip(stations, vh)], dtype=object)


def compute_tp06_equal_weight_history(
    df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    station_col: str = "station_id",
    valid_col: str = "forecast_valid_time",
    init_col: str = "forecast_init_time",
    lead_col: str = "forecast_lead_hours",
    obs_col: str = "observation_value",
    excluded_stations: Iterable[str] | None = None,
    locked_mask: np.ndarray | pd.Series | None = None,
    window_days: int = 120,
    lag_days: int = 14,
    err_clip: float = 17.0,
    alpha_k: float = 3.0,
    conf_k: float = 8.0,
    dedup_policy: Literal["mean", "shortest_lead"] = "mean",
    zero_fill_empty: bool = False,
    separate_valid_hours: bool = False,
    auto_lock_holdout_and_aws: bool = True,
) -> dict[str, np.ndarray]:
    """Compute daily-deduplicated causal equal-weight rolling history (TP06 120d comparator).

    Matches `TP06/src/model06.py` bit-for-bit on 5-day-stride archive data when
    `zero_fill_empty=True`, while preventing crash / 3x triple-counting on daily 3-lead panels.
    """
    if window_days < 1:
        raise ValueError(f"window_days must be >= 1, got {window_days}")
    if lag_days < 0:
        raise ValueError(f"lag_days must be >= 0, got {lag_days}")

    n_rows = len(df)
    n_models = len(model_cols)
    empty_fill = 0.0 if zero_fill_empty else np.nan

    n_days_out = np.zeros((n_rows, n_models), dtype=np.float64)
    bias_out = np.full((n_rows, n_models), empty_fill, dtype=np.float64)
    stdev_out = np.full((n_rows, n_models), empty_fill, dtype=np.float64)
    alpha_out = np.zeros((n_rows, n_models), dtype=np.float64)
    conf_out = np.zeros((n_rows, n_models), dtype=np.float64)

    if n_rows == 0 or n_models == 0:
        return {
            "n_days": n_days_out,
            "bias": bias_out,
            "stdev": stdev_out,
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

    valid_ns, available_ns, cutoff_ns = _history_times_ns(df, valid_col, init_col, lag_days)
    if lead_col in df.columns:
        lead_arr = pd.to_numeric(df[lead_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        lead_arr = np.zeros(n_rows, dtype=np.float64)

    raw = np.column_stack(
        [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in model_cols]
    )
    obs = pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    obs[locked | (available_ns == pd.NaT.value)] = np.nan

    grp_keys = _group_keys(df, stations, valid_col, separate_valid_hours)
    active_idx = np.flatnonzero(~locked)
    if len(active_idx) == 0:
        return {
            "n_days": n_days_out,
            "bias": bias_out,
            "stdev": stdev_out,
            "alpha": alpha_out,
            "conf": conf_out,
        }

    # Group non-locked row indices by station (or station|valid_hour)
    key_series = pd.Series(grp_keys[active_idx])
    win_days = window_days - 1

    for _, local_pos in key_series.groupby(key_series, sort=False).indices.items():
        q_idx = active_idx[local_pos]
        obs_local = obs[q_idx]
        obs_ok = np.isfinite(obs_local)
        if not np.any(obs_ok):
            continue

        hist_rows = q_idx[obs_ok]
        e_row = np.clip(raw[hist_rows] - obs[hist_rows, None], -err_clip, err_clip)
        t_hist, e_hist = _available_daily_errors(
            valid_ns[hist_rows],
            available_ns[hist_rows],
            lead_arr[hist_rows],
            e_row,
            dedup_policy=dedup_policy,
        )
        d_len = len(t_hist)
        if d_len == 0:
            continue

        fin = np.isfinite(e_hist)
        e0 = np.where(fin, e_hist, 0.0)
        ps_n = np.zeros((d_len + 1, n_models), dtype=np.float64)
        ps_e = np.zeros((d_len + 1, n_models), dtype=np.float64)
        ps_e2 = np.zeros((d_len + 1, n_models), dtype=np.float64)
        np.cumsum(fin.astype(np.float64), axis=0, out=ps_n[1:])
        np.cumsum(e0, axis=0, out=ps_e[1:])
        np.cumsum(e0 * e0, axis=0, out=ps_e2[1:])

        c_q = cutoff_ns[q_idx]
        lo = np.searchsorted(t_hist, _subtract_days_ns(c_q, win_days), side="left")
        hi = np.searchsorted(t_hist, c_q, side="right")

        # Strict causal assertion: latest included valid_time <= init_time - lag_days
        has_hi = hi > 0
        if np.any(has_hi):
            if not np.all(t_hist[hi[has_hi] - 1] <= c_q[has_hi]):
                raise AssertionError("Causal violation detected in compute_tp06_equal_weight_history")

        cnt = ps_n[hi] - ps_n[lo]
        sum_e = ps_e[hi] - ps_e[lo]
        sum_e2 = ps_e2[hi] - ps_e2[lo]

        pos = cnt > 0.0
        den = np.where(pos, cnt, 1.0)
        bias_q = np.where(pos, sum_e / den, empty_fill)
        var_q = np.where(pos, np.maximum(0.0, sum_e2 / den - np.where(pos, bias_q * bias_q, 0.0)), np.nan)
        stdev_q = np.where(pos, np.sqrt(np.where(pos, var_q, 0.0)), empty_fill)

        n_days_out[q_idx] = cnt
        bias_out[q_idx] = bias_q
        stdev_out[q_idx] = stdev_q
        alpha_out[q_idx] = cnt / (cnt + float(alpha_k))
        conf_out[q_idx] = cnt / (cnt + float(conf_k))

    return {
        "n_days": n_days_out,
        "bias": bias_out,
        "stdev": stdev_out,
        "alpha": alpha_out,
        "conf": conf_out,
    }


def compute_ewma_history(
    df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    station_col: str = "station_id",
    valid_col: str = "forecast_valid_time",
    init_col: str = "forecast_init_time",
    lead_col: str = "forecast_lead_hours",
    obs_col: str = "observation_value",
    excluded_stations: Iterable[str] | None = None,
    locked_mask: np.ndarray | pd.Series | None = None,
    half_life_days: float = 21.0,
    lag_days: int = 14,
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

    Supports configurable half-life (`14 / 21 / 30` days), lag (`lag_days`), and optional
    finite truncation window (`max_window_days`). Guarantees exact cold-start identity:
    whenever `n_days == 0` (including all holdout/AWS/excluded stations), `n_eff == 0.0`,
    `alpha == 0.0`, `conf == 0.0`, and `ewma_bias = ewma_stdev = NaN`.
    """
    if half_life_days <= 0.0 or not np.isfinite(half_life_days):
        raise ValueError(f"half_life_days must be finite and > 0, got {half_life_days}")
    if lag_days < 0:
        raise ValueError(f"lag_days must be >= 0, got {lag_days}")
    if max_window_days is not None and max_window_days < 1:
        raise ValueError(f"max_window_days must be >= 1 when set, got {max_window_days}")

    n_rows = len(df)
    n_models = len(model_cols)

    n_days_out = np.zeros((n_rows, n_models), dtype=np.float64)
    n_eff_out = np.zeros((n_rows, n_models), dtype=np.float64)
    bias_out = np.full((n_rows, n_models), np.nan, dtype=np.float64)
    stdev_out = np.full((n_rows, n_models), np.nan, dtype=np.float64)
    alpha_out = np.zeros((n_rows, n_models), dtype=np.float64)
    conf_out = np.zeros((n_rows, n_models), dtype=np.float64)

    if n_rows == 0 or n_models == 0:
        return {
            "n_days": n_days_out,
            "n_eff": n_eff_out,
            "ewma_bias": bias_out,
            "ewma_stdev": stdev_out,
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

    valid_ns, available_ns, cutoff_ns = _history_times_ns(df, valid_col, init_col, lag_days)
    if lead_col in df.columns:
        lead_arr = pd.to_numeric(df[lead_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        lead_arr = np.zeros(n_rows, dtype=np.float64)

    raw = np.column_stack(
        [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in model_cols]
    )
    obs = pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    obs[locked | (available_ns == pd.NaT.value)] = np.nan

    grp_keys = _group_keys(df, stations, valid_col, separate_valid_hours)
    active_idx = np.flatnonzero(~locked)
    if len(active_idx) == 0:
        return {
            "n_days": n_days_out,
            "n_eff": n_eff_out,
            "ewma_bias": bias_out,
            "ewma_stdev": stdev_out,
            "alpha": alpha_out,
            "conf": conf_out,
        }

    lam = math.log(2.0) / float(half_life_days)
    win_days = max_window_days - 1 if max_window_days is not None else None
    key_series = pd.Series(grp_keys[active_idx])

    for _, local_pos in key_series.groupby(key_series, sort=False).indices.items():
        q_idx = active_idx[local_pos]
        obs_local = obs[q_idx]
        obs_ok = np.isfinite(obs_local)
        if not np.any(obs_ok):
            continue

        hist_rows = q_idx[obs_ok]
        e_row = np.clip(raw[hist_rows] - obs[hist_rows, None], -err_clip, err_clip)
        t_hist, e_hist = _available_daily_errors(
            valid_ns[hist_rows],
            available_ns[hist_rows],
            lead_arr[hist_rows],
            e_row,
            dedup_policy=dedup_policy,
        )
        d_len = len(t_hist)
        if d_len == 0:
            continue

        fin = np.isfinite(e_hist)
        m_mat = fin.astype(np.float64)
        e0 = np.where(fin, e_hist, 0.0)
        x_mat = np.concatenate([m_mat, e0, e0 * e0], axis=1)  # (D, 3*M)

        # Overflow-free forward recurrence: all rho_k = exp(-lam * dt_k) strictly in (0, 1)
        s_mat = np.empty((d_len, 3 * n_models), dtype=np.float64)
        s_mat[0] = x_mat[0]
        if d_len > 1:
            rho = np.exp(-lam * (np.diff(t_hist) / _DAY_NS))
            for k in range(1, d_len):
                s_mat[k] = rho[k - 1] * s_mat[k - 1] + x_mat[k]

        ps_n = np.zeros((d_len + 1, n_models), dtype=np.float64)
        np.cumsum(m_mat, axis=0, out=ps_n[1:])

        c_q = cutoff_ns[q_idx]
        hi = np.searchsorted(t_hist, c_q, side="right")
        if win_days is None:
            lo = np.zeros_like(hi)
        else:
            lo = np.searchsorted(t_hist, _subtract_days_ns(c_q, win_days), side="left")

        pos = hi > lo
        if not np.any(pos):
            continue

        r_idx = hi[pos] - 1
        # Strict causal assertion: latest included valid_time <= init_time - lag_days
        if not np.all(t_hist[r_idx] <= c_q[pos]):
            raise AssertionError("Causal violation detected in compute_ewma_history")

        q_pos_rows = q_idx[pos]
        cnt = ps_n[hi[pos]] - ps_n[lo[pos]]
        decay_r = np.exp(-lam * ((c_q[pos] - t_hist[r_idx]) / _DAY_NS))[:, None]

        if win_days is None:
            acc = decay_r * s_mat[r_idx]
        else:
            l_idx = lo[pos]
            raw_s = s_mat[r_idx].copy()
            has_l = l_idx > 0
            if np.any(has_l):
                dt_tail = t_hist[r_idx[has_l]] - t_hist[l_idx[has_l] - 1]
                raw_s[has_l] -= np.exp(-lam * (dt_tail / _DAY_NS))[:, None] * s_mat[l_idx[has_l] - 1]
            acc = decay_r * raw_s

        sw = acc[:, :n_models]
        se = acc[:, n_models : 2 * n_models]
        se2 = acc[:, 2 * n_models :]

        has_cnt = cnt > 0.0
        sw = np.where(has_cnt, np.maximum(0.0, sw), 0.0)
        se = np.where(has_cnt, se, 0.0)
        se2 = np.where(has_cnt, np.maximum(0.0, se2), 0.0)

        valid_w = has_cnt & (sw > float(min_weight))
        den = np.where(valid_w, sw, 1.0)
        ewma_b = np.where(valid_w, se / den, np.nan)
        ewma_var = np.where(
            valid_w,
            np.maximum(0.0, se2 / den - np.where(valid_w, ewma_b * ewma_b, 0.0)),
            np.nan,
        )
        ewma_sd = np.where(valid_w, np.sqrt(np.where(valid_w, ewma_var, 0.0)), np.nan)

        neff_q = np.where(valid_w, sw, 0.0)
        n_days_out[q_pos_rows] = cnt
        n_eff_out[q_pos_rows] = neff_q
        bias_out[q_pos_rows] = ewma_b
        stdev_out[q_pos_rows] = ewma_sd
        alpha_out[q_pos_rows] = np.where(valid_w, neff_q / (neff_q + float(alpha_k)), 0.0)
        conf_out[q_pos_rows] = np.where(valid_w, neff_q / (neff_q + float(conf_k)), 0.0)

    return {
        "n_days": n_days_out,
        "n_eff": n_eff_out,
        "ewma_bias": bias_out,
        "ewma_stdev": stdev_out,
        "alpha": alpha_out,
        "conf": conf_out,
    }


def compute_tp06_fixed_cal(
    raw: np.ndarray,
    dz: np.ndarray,
    bias: np.ndarray,
    alpha: np.ndarray,
    *,
    prior_weights: Sequence[float] = TP06_PRIOR_WEIGHTS_ARRAY,
    gamma: float = FIXED_LAPSE_GAMMA,
    dz_clip: float = DZ_CLIP_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute TP06 physical-prior-blended `fixed_cal` and per-model adjusted forecasts.

    Canonical sign convention:
      `dz = model_grid_elevation_m - station_elev_m`
      `phys_err = -gamma * clip(dz, -dz_clip, dz_clip)`
      `correction = alpha * bias + (1 - alpha) * phys_err`
      `adjusted = raw - correction`
    Returns `(fixed_cal, adjusted)` with `fixed_cal` shape `(N,)` and `adjusted` shape `(N, M)`.
    """
    raw_arr = np.asarray(raw, dtype=np.float64)
    dz_arr = np.nan_to_num(np.asarray(dz, dtype=np.float64), nan=0.0).clip(-dz_clip, dz_clip)
    bias_arr = np.nan_to_num(np.asarray(bias, dtype=np.float64), nan=0.0)
    alpha_arr = np.asarray(alpha, dtype=np.float64)
    pw = np.asarray(prior_weights, dtype=np.float64)

    if raw_arr.ndim != 2 or pw.shape != (raw_arr.shape[1],):
        raise ValueError(f"Shape mismatch: raw={raw_arr.shape}, prior_weights={pw.shape}")

    phys = -float(gamma) * dz_arr
    correction = alpha_arr * bias_arr + (1.0 - alpha_arr) * phys
    adjusted = raw_arr - correction

    avail = np.isfinite(raw_arr)
    w = pw[None, :] * avail
    w_sum = w.sum(axis=1, keepdims=True)
    has_any = w_sum[:, 0] > 0.0
    w_norm = np.where(w_sum > 0.0, w / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)
    fixed_cal = np.where(has_any, np.nansum(adjusted * w_norm, axis=1), np.nan)
    return fixed_cal, adjusted
