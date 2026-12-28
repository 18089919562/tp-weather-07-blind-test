"""Fast vectorized fold-isolated D8 elevation-detrended spatial residual builder (T09 / R1 Gap B fix).

Computes strictly causal, WMO-5-isolated, non-holdout, non-AWS elevation-detrended spatial residuals:
- `d8_detrended_elev_band_id`
- `d8_detrended_bias_elev_band` (30d causal donor elevation-band mean, min 5 samples)
- `d8_detrended_neighbor_err_7d` (7d causal IDW top-5 active non-same-WMO5 donors)
- `d8_detrended_neighbor_err_30d` (30d causal IDW top-5 active non-same-WMO5 donors)

HARD ZERO-LEAKAGE GUARANTEE:
- Excludes ALL `HOLDOUT_9_IDS` / `HOLDOUT_9_WMOS` / `RES_*` / `split == "holdout_test"` from donors.
- Excludes ALL stations in `excluded_wmo5` from donors.
- For EVERY target station `i`, ALSO excludes station `i` itself AND all co-located stations sharing
  station `i`'s 5-digit WMO prefix (`wmo5`) from its neighbor & elevation-band donor pool!
- Strictly enforces `donor_valid_time <= target_init_time - obs_latency_hours`.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from tp08_t2m.constants import (
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    RESEARCH_AWS_30_IDS,
    TP06_PRIOR_WEIGHTS_ARRAY,
)
from tp08_t2m.prior import extract_model_matrices
from tp08_t2m.runtime import to_days_float


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0088
    p1 = np.radians(lat1)[:, None]
    p2 = np.radians(lat2)[None, :]
    dp = p2 - p1
    dl = np.radians(lon2)[None, :] - np.radians(lon1)[:, None]
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def rebuild_fold_isolated_d8_detrended(
    df_target: pd.DataFrame,
    df_donor_pool: pd.DataFrame,
    *,
    excluded_wmo5: Iterable[str] | None = None,
    k_neighbors: int = 5,
    elev_band_min_samples: int = 5,
    obs_latency_hours: float = 0.0,
) -> pd.DataFrame:
    """Recompute strictly causal, WMO-5-isolated D8 detrended spatial columns for `df_target`."""
    n_t = len(df_target)
    t_stns = df_target["station_id"].astype(str)
    t_wmo5 = t_stns.str.extract(r"(\d{5})")[0].fillna(t_stns)
    t_elev = pd.to_numeric(df_target["station_elev_m"], errors="coerce").to_numpy(dtype=np.float64)
    t_band = np.digitize(t_elev, [2500.0, 3500.0, 4500.0], right=False).astype(np.int8)

    out_eb = np.full(n_t, np.nan, dtype=np.float32)
    out_n7 = np.full(n_t, np.nan, dtype=np.float32)
    out_n30 = np.full(n_t, np.nan, dtype=np.float32)

    if n_t == 0 or df_donor_pool.empty:
        return pd.DataFrame(
            {
                "d8_detrended_elev_band_id": t_band,
                "d8_detrended_bias_elev_band": out_eb,
                "d8_detrended_neighbor_err_7d": out_n7,
                "d8_detrended_neighbor_err_30d": out_n30,
            },
            index=df_target.index,
        )

    # Hard non-holdout, non-AWS, non-excluded donor filter
    d = df_donor_pool.copy()
    d_stns = d["station_id"].astype(str)
    d_wmo5 = d_stns.str.extract(r"(\d{5})")[0].fillna(d_stns)
    keep = (
        (~d_stns.isin(HOLDOUT_9_IDS))
        & (~d_wmo5.isin(HOLDOUT_9_WMOS))
        & (~d_stns.isin(RESEARCH_AWS_30_IDS))
        & (~d_stns.str.startswith("RES_"))
    )
    if "split" in d.columns:
        keep &= ~d["split"].astype(str).isin(["holdout_test", "research_aws"])
    if excluded_wmo5 is not None:
        excl = set(str(x) for x in excluded_wmo5)
        if excl:
            keep &= ~d_wmo5.isin(excl)
    d = d.loc[keep].reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(
            {
                "d8_detrended_elev_band_id": t_band,
                "d8_detrended_bias_elev_band": out_eb,
                "d8_detrended_neighbor_err_7d": out_n7,
                "d8_detrended_neighbor_err_30d": out_n30,
            },
            index=df_target.index,
        )

    # Compute donor detrended error (prior-weighted Fixed-5 C/km forecast minus obs)
    fc_d, dz_d = extract_model_matrices(d)
    dz_c = np.clip(np.nan_to_num(dz_d, nan=0.0), -DZ_CLIP_M, DZ_CLIP_M)
    fin = np.isfinite(fc_d)
    pw = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    w_m = fin * pw[None, :]
    ws = w_m.sum(axis=1)
    has = ws > 0.0
    fix5 = np.full(len(d), np.nan, dtype=np.float64)
    fix5[has] = np.nansum(np.where(fin[has], (fc_d[has] + FIXED_LAPSE_GAMMA * dz_c[has]) * pw[None, :], 0.0), axis=1) / ws[has]
    obs_d = pd.to_numeric(d["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
    err_d = np.clip(fix5 - obs_d, -17.0, 17.0)
    ok_d = np.isfinite(err_d)
    d = d.loc[ok_d].copy()
    d["_err"] = err_d[ok_d]
    d["_vday"] = to_days_float(d["forecast_valid_time"])
    d["_stn"] = d["station_id"].astype(str)
    d["_wmo5"] = d["_stn"].str.extract(r"(\d{5})")[0].fillna(d["_stn"])

    # Daily-deduplicate donor errors per (station, valid_day)
    d_day = d.groupby(["_stn", "_vday"], as_index=False)["_err"].mean()
    d_meta = d.groupby("_stn", as_index=False).agg(
        lat=("latitude", "first"),
        lon=("longitude", "first"),
        elev=("station_elev_m", "first"),
        wmo5=("_wmo5", "first"),
    ).sort_values("_stn").reset_index(drop=True)
    d_sids = d_meta["_stn"].tolist()
    d_sid2i = {s: i for i, s in enumerate(d_sids)}
    d_wmo5_arr = d_meta["wmo5"].to_numpy()
    d_band_arr = np.digitize(d_meta["elev"].to_numpy(dtype=np.float64), [2500.0, 3500.0, 4500.0], right=False).astype(np.int8)
    n_d = len(d_sids)

    d_day["_di"] = d_day["_stn"].map(d_sid2i).to_numpy(dtype=np.int32)
    d_day = d_day.sort_values("_vday", kind="mergesort").reset_index(drop=True)
    dv = d_day["_vday"].to_numpy(dtype=np.float64)
    di = d_day["_di"].to_numpy(dtype=np.int32)
    de = d_day["_err"].to_numpy(dtype=np.float64)

    # Target station metadata & Haversine matrix (strictly masking self & same-WMO5 donors!)
    t_meta = (
        pd.DataFrame(
            {
                "stn": t_stns.to_numpy(),
                "wmo5": t_wmo5.to_numpy(),
                "lat": pd.to_numeric(df_target["latitude"], errors="coerce").to_numpy(dtype=np.float64),
                "lon": pd.to_numeric(df_target["longitude"], errors="coerce").to_numpy(dtype=np.float64),
            }
        )
        .drop_duplicates("stn", keep="first")
        .sort_values("stn")
        .reset_index(drop=True)
    )
    t_sids = t_meta["stn"].tolist()
    t_sid2i = {s: i for i, s in enumerate(t_sids)}
    dist = _haversine_km(
        t_meta["lat"].to_numpy(), t_meta["lon"].to_numpy(),
        d_meta["lat"].to_numpy(), d_meta["lon"].to_numpy(),
    )
    same_wmo = t_meta["wmo5"].to_numpy()[:, None] == d_wmo5_arr[None, :]
    dist = np.where(same_wmo, np.inf, dist)
    order_td = np.argsort(dist, axis=1, kind="mergesort")
    w_td = np.where(np.isfinite(dist), 1.0 / np.maximum(1.0, dist), 0.0)

    t_init_d = to_days_float(df_target["forecast_init_time"]) - float(obs_latency_hours) / 24.0
    t_sidx = t_stns.map(t_sid2i).to_numpy(dtype=np.int32)
    t_wmo5_np = t_wmo5.to_numpy()

    uniq_c, inv = np.unique(t_init_d, return_inverse=True)
    ord_inv = np.argsort(inv, kind="mergesort")
    inv_s = inv[ord_inv]
    starts = np.searchsorted(inv_s, np.arange(len(uniq_c)), side="left")
    ends = np.searchsorted(inv_s, np.arange(len(uniq_c)), side="right")

    lo30_all = np.searchsorted(dv, uniq_c - 30.0, side="right")
    lo7_all = np.searchsorted(dv, uniq_c - 7.0, side="right")
    hi_all = np.searchsorted(dv, uniq_c, side="right")

    for ui in range(len(uniq_c)):
        h = int(hi_all[ui])
        l30 = int(lo30_all[ui])
        if h <= l30:
            continue
        di30 = di[l30:h]
        de30 = de[l30:h]
        cnt30 = np.bincount(di30, minlength=n_d)
        sum30 = np.bincount(di30, weights=de30, minlength=n_d)
        act30 = cnt30 > 0
        mean30 = np.where(act30, sum30 / np.maximum(1, cnt30), 0.0)

        # Band stats per station-excluded donor set
        b_cnt = np.bincount(d_band_arr[di30], minlength=4)
        b_sum = np.bincount(d_band_arr[di30], weights=de30, minlength=4)

        l7 = int(lo7_all[ui])
        if h > l7:
            di7 = di[l7:h]
            de7 = de[l7:h]
            cnt7 = np.bincount(di7, minlength=n_d)
            sum7 = np.bincount(di7, weights=de7, minlength=n_d)
            act7 = cnt7 > 0
            mean7 = np.where(act7, sum7 / np.maximum(1, cnt7), 0.0)
        else:
            act7 = np.zeros(n_d, dtype=bool)
            mean7 = np.zeros(n_d, dtype=np.float64)

        rows_u = ord_inv[starts[ui] : ends[ui]]
        for r_idx in rows_u:
            ti = int(t_sidx[r_idx])
            tb = int(t_band[r_idx])
            tw = t_wmo5_np[r_idx]

            # Subtract any same-wmo5 donors from elev band mean (100% WMO5 atomic!)
            same_d = np.flatnonzero(d_wmo5_arr == tw)
            ec = int(b_cnt[tb])
            es = float(b_sum[tb])
            for sd_i in same_d:
                if d_band_arr[sd_i] == tb:
                    ec -= int(cnt30[sd_i])
                    es -= float(sum30[sd_i])
            if ec >= elev_band_min_samples:
                out_eb[r_idx] = np.float32(es / ec)

            ord_d = order_td[ti]
            # 30d top-K active non-same-WMO5 neighbors
            a30_ord = ord_d[act30[ord_d] & (w_td[ti, ord_d] > 0.0)]
            if len(a30_ord) > 0:
                top30 = a30_ord[:k_neighbors]
                wt30 = w_td[ti, top30]
                out_n30[r_idx] = np.float32(np.dot(wt30, mean30[top30]) / wt30.sum())

            if np.any(act7):
                a7_ord = ord_d[act7[ord_d] & (w_td[ti, ord_d] > 0.0)]
                if len(a7_ord) > 0:
                    top7 = a7_ord[:k_neighbors]
                    wt7 = w_td[ti, top7]
                    out_n7[r_idx] = np.float32(np.dot(wt7, mean7[top7]) / wt7.sum())

    return pd.DataFrame(
        {
            "d8_detrended_elev_band_id": t_band,
            "d8_detrended_bias_elev_band": out_eb,
            "d8_detrended_neighbor_err_7d": out_n7,
            "d8_detrended_neighbor_err_30d": out_n30,
        },
        index=df_target.index,
    )
