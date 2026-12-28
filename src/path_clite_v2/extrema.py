"""Feature F13: Ogimet SYNOP Section 3 (`333`) Decoder, 24h Forecast Extrema Aggregation & Universal Wind Clamping.

Covers:
1. `decode_fm12_section3_extrema(synop_text, obs_t2m_c=None)`:
   - Strictly parses WMO FM-12 Section 3 (`333 1snTxTxTx 2snTnTnTn`) AFTER `"AAXX"` and `"333"`,
     stopping at `"444"`, `"555"`, `"="`, `"NIL"`, or any group starting with digits `'3'..'9'`.
   - Zero collision with Section 1 `1snTTT`; handles slash-missing `1////`/`10///`, bounds `[-60, 50]°C`,
     `Tx >= Tn` QC, and simultaneous `obs_t2m_c` consistency.
2. `clamp_wind_non_negative(...)`:
   - Universally clamps every non-spread 10m wind forecast to `>= 0.0 m/s`, preserves raw unclamped
     values in `fc_wind_raw_ms`, and returns structured clipping audit statistics.
3. `aggregate_24h_forecast_extrema(...)`:
   - Strictly for `lead_h >= 24` (`(L-24h, L]` trailing 24h window matching CMA Region II SYNOP `333`):
     - IFS `0p1`/`0p25`: native `mx2t3/mn2t3` (`L <= 144h`, `"native_3h_agg_24h"`) AND
       `mx2t6/mn2t6` (`L > 144h`, `"native_6h_agg_24h"`).
     - GFS & NAEFS BC: 4 consecutive 6h blocks `{L-18, L-12, L-6, L}` (`"native_6h_agg_24h"`).
     - DWD MOSMIX_L: 2 consecutive 12h blocks `max(TX(valid-12h), TX(valid))` &
       `min(TN(valid-12h), TN(valid))` (`"native_12h_agg_24h"`), optional 24-step hourly `TTT`
       fallback (`"discrete_1h_t2m_maxmin"`).
     - AIFS / AIFS-ENS / AI-GFS / CMA / ICON / GEFS / Open-Meteo: strict 4-step 6h `2t` max/min
       (`"discrete_6h_t2m_maxmin"`, `NaN` if any constituent step is missing or excluded by cutoff!).
4. Live Range-GET helpers `fetch_ifs_extrema_steps(...)` & `fetch_gfs_extrema_blocks(...)` guarded
   100% by M4 `validate_single_grib2_message`.
"""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Final, Sequence

import numpy as np
import pandas as pd
import requests

from tp07_eval.official_pp.collectors import (
    ECMWF_MIRRORS,
    NOAA_GFS_MIRRORS,
    PayloadArrival,
    ecmwf_payload_arrivals,
    ifs_extrema_intervals_valid,
    group_timestamp_columns,
    payload_group_arrivals,
    _ecmwf_source_for_url,
    _fetch_ecmwf_entries_parallel,
    _fetch_ecmwf_index_with_failover,
    parse_noaa_idx_ranges,
)
from tp07_eval.official_pp.http_utils import (
    MAX_HTTP_THREADS,
    build_http_session,
    decode_regular_ll_grib2_message,
    matches_extrema_interval,
    matches_grib_field,
    parse_http_last_modified,
    request_with_retry,
    split_grib2_messages,
    utc_now,
    validate_single_grib2_message,
)

from path_clite_v2.schemas import (
    NATIVE_12H_MOSMIX_MODELS, NATIVE_IFS_MODELS, canonicalize_live_models,
    combine_arrivals, exact_extrema_window_hours, expected_native_extrema_window,
    forecast_group_arrival, to_utc_ns, valid_native_extrema,
)

T_EXTREMA_MIN_C: Final[float] = -60.0
T_EXTREMA_MAX_C: Final[float] = 50.0


# ---------------------------------------------------------------------------
# 1. WMO FM-12 Section 3 (`333 1snTxTxTx 2snTnTnTn`) Pure Offline Decoder
# ---------------------------------------------------------------------------


def _decode_signed_tenths(group: str, expected_prefix: str) -> float | None:
    if len(group) != 5 or group[0] != expected_prefix:
        return None
    sn = group[1]
    digits = group[2:5]
    if sn not in ("0", "1") or not digits.isdigit():
        return None
    val = int(digits) / 10.0
    return -val if sn == "1" else val


def decode_fm12_section3_extrema(
    synop_text: str | None,
    *,
    obs_t2m_c: float | None = None,
) -> dict[str, Any]:
    """Decode WMO FM-12 Section 3 (`333 1snTxTxTx 2snTnTnTn`) 24-hour Tmax/Tmin.

    Strictly isolates Section 3 tokens AFTER `"AAXX"` and `"333"`, stopping at `"444"`,
    `"555"`, `"NIL"`, `"="`, or any 5-char group starting with `'3'..'9'` so Section 1
    `1snTTT` and trailing regional groups can NEVER contaminate `obs_tmax_24h_c` / `obs_tmin_24h_c`.
    """
    out: dict[str, Any] = {
        "obs_tmax_24h_c": None,
        "obs_tmin_24h_c": None,
        "obs_extrema_window_hours": None,
        "obs_extrema_qc_flag": "no_section_3",
    }
    if not synop_text or not isinstance(synop_text, str):
        return out

    cleaned = synop_text.strip()
    if "=" in cleaned:
        cleaned = cleaned.split("=", 1)[0].strip()
    tokens = cleaned.split()
    if not tokens:
        return out

    try:
        aaxx_idx = tokens.index("AAXX")
    except ValueError:
        return out

    after_aaxx = tokens[aaxx_idx + 1 :]
    # Match exact delimiters only. Header groups such as station 55591 are five digits.
    for sec3_rel, token in enumerate(after_aaxx):
        if token.upper() in ("444", "555", "NIL"):
            return out
        if token == "333":
            break
    else:
        return out

    sec3_tokens = after_aaxx[sec3_rel + 1 :]
    if not sec3_tokens:
        return out

    tx_val: float | None = None
    tn_val: float | None = None
    tx_seen = False
    tn_seen = False
    slash_missing = False
    out_of_range = False
    seen_higher = False

    for tok in sec3_tokens:
        up = tok.upper()
        if tok in ("444", "555") or up == "NIL":
            break
        if len(tok) != 5:
            continue
        ch0 = tok[0]
        if ch0 in ("3", "4", "5", "6", "7", "8", "9"):
            seen_higher = True
            continue
        if seen_higher:
            continue

        if ch0 == "1" and not tx_seen:
            tx_seen = True
            val = _decode_signed_tenths(tok, "1")
            if val is None:
                slash_missing = True
            elif T_EXTREMA_MIN_C <= val <= T_EXTREMA_MAX_C:
                tx_val = round(val, 1)
            else:
                out_of_range = True
        elif ch0 == "2" and not tn_seen:
            tn_seen = True
            val = _decode_signed_tenths(tok, "2")
            if val is None:
                slash_missing = True
            elif T_EXTREMA_MIN_C <= val <= T_EXTREMA_MAX_C:
                tn_val = round(val, 1)
            else:
                out_of_range = True

    if tx_val is None and tn_val is None:
        if out_of_range:
            out["obs_extrema_qc_flag"] = "out_of_range"
        elif slash_missing:
            out["obs_extrema_qc_flag"] = "missing_slash"
        else:
            out["obs_extrema_qc_flag"] = "no_extrema_groups"
        return out

    # Cross-consistency check: Tx >= Tn
    if tx_val is not None and tn_val is not None and tx_val < tn_val - 1e-9:
        out["obs_extrema_qc_flag"] = "qc_fail_tx_lt_tn"
        return out

    qc_flag = "pass"
    if (
        obs_t2m_c is not None
        and isinstance(obs_t2m_c, (int, float, np.number))
        and not isinstance(obs_t2m_c, (bool, np.bool_))
        and math.isfinite(float(obs_t2m_c))
    ):
        t2 = float(obs_t2m_c)
        tx_bad = tx_val is not None and (tx_val < t2 - 0.5)
        tn_bad = tn_val is not None and (tn_val > t2 + 0.5)
        if tx_bad or tn_bad:
            # Severe (>2.0°C) physical contradiction nulls the offending value; minor (0.5..2.0°C) flags suspect
            if (tx_val is not None and tx_val < t2 - 2.0) or (tn_val is not None and tn_val > t2 + 2.0):
                out["obs_extrema_qc_flag"] = "qc_fail_t2m_mismatch"
                return out
            qc_flag = "suspect_t2m_mismatch"

    if out_of_range and (tx_val is None or tn_val is None) and qc_flag == "pass":
        qc_flag = "partial_out_of_range"
    elif slash_missing and (tx_val is None or tn_val is None) and qc_flag == "pass":
        qc_flag = "partial_missing_slash"

    out["obs_tmax_24h_c"] = tx_val
    out["obs_tmin_24h_c"] = tn_val
    out["obs_extrema_window_hours"] = 24
    out["obs_extrema_qc_flag"] = qc_flag
    return out


# ---------------------------------------------------------------------------
# 2. Universal Non-Negative Wind Clamping & Clipping Audit
# ---------------------------------------------------------------------------


def clamp_wind_non_negative(
    df: pd.DataFrame,
    *,
    raw_col: str = "fc_wind_raw_ms",
    out_col: str = "fc_wind_ms",
    spread_col: str = "is_spread",
    model_col: str = "model_name",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clamp all non-spread wind forecasts to `>= 0.0 m/s`, preserving raw values & returning audit stats."""
    out = df.copy()
    if len(out) == 0:
        return out, {
            "wind_clipped_count": 0,
            "min_raw_wind_ms": None,
            "post_clamp_min_wind_ms": None,
            "clipped_by_model": {},
        }

    is_spread = (
        out[spread_col].fillna(False).astype(bool).to_numpy()
        if spread_col in out.columns
        else np.zeros(len(out), dtype=bool)
    )
    raw_arr = (
        pd.to_numeric(out[raw_col], errors="coerce").to_numpy(dtype=np.float64)
        if raw_col in out.columns
        else np.full(len(out), np.nan, dtype=np.float64)
    )
    cur_arr = (
        pd.to_numeric(out[out_col], errors="coerce").to_numpy(dtype=np.float64)
        if out_col in out.columns
        else np.full(len(out), np.nan, dtype=np.float64)
    )
    raw_eff = np.where(np.isfinite(raw_arr), raw_arr, cur_arr)
    non_spread = ~is_spread
    non_spread_fin = non_spread & np.isfinite(raw_eff)
    neg_mask = non_spread_fin & (raw_eff < 0.0)

    # Map non-finite (+/-inf, NaN) on non-spread rows to NaN and canonicalize IEEE -0.0 -> +0.0
    clamped_non_spread = np.where(non_spread_fin, np.maximum(0.0, raw_eff) + 0.0, np.nan)
    clamped = np.where(non_spread, clamped_non_spread, cur_arr)
    out[raw_col] = raw_eff
    out[out_col] = clamped

    clipped_by_model: dict[str, dict[str, Any]] = {}
    if bool(np.any(neg_mask)):
        models = (
            out[model_col].astype(str).to_numpy()
            if model_col in out.columns
            else np.full(len(out), "unknown", dtype=object)
        )
        for m in sorted(set(models[neg_mask].tolist())):
            m_mask = neg_mask & (models == m)
            clipped_by_model[str(m)] = {
                "count": int(np.sum(m_mask)),
                "min_raw_ms": round(float(np.min(raw_eff[m_mask])), 6),
            }

    min_raw = float(np.min(raw_eff[non_spread_fin])) if bool(np.any(non_spread_fin)) else None
    post_fin = (~is_spread) & np.isfinite(clamped)
    post_min = float(np.min(clamped[post_fin])) if bool(np.any(post_fin)) else None

    audit = {
        "wind_clipped_count": int(np.sum(neg_mask)),
        "min_raw_wind_ms": round(min_raw, 6) if min_raw is not None else None,
        "post_clamp_min_wind_ms": round(post_min, 6) if post_min is not None else None,
        "clipped_by_model": clipped_by_model,
    }
    return out, audit


# ---------------------------------------------------------------------------
# 3. 24-Hour Forecast Extrema Aggregation (`lead_h >= 24`, Strictly Causal)
# ---------------------------------------------------------------------------

def required_extrema_substeps_for_model(
    model_name: str,
    extrema_leads: Sequence[int],
) -> list[int]:
    """Return sorted unique lead hours required to compute trailing 24h extrema for `extrema_leads`."""
    req: set[int] = set()
    for lh in extrema_leads:
        L = int(lh)
        if L < 24:
            continue
        if model_name in NATIVE_IFS_MODELS:
            if L <= 144:
                for step in range(L - 21, L + 1, 3):
                    if step >= 3:
                        req.add(step)
            else:
                for step in (L - 18, L - 12, L - 6, L):
                    if step >= 6:
                        req.add(step)
        else:
            for step in (L - 18, L - 12, L - 6, L):
                if step >= 6:
                    req.add(step)
    return sorted(req)


def aggregate_24h_forecast_extrema(
    admitted_df: pd.DataFrame,
    *,
    target_leads: Sequence[int] = (24, 48, 72, 120, 168),
    allow_mosmix_1h_fallback: bool = True,
    include_arrival_components: bool = False,
) -> pd.DataFrame:
    """Aggregate strictly cutoff-admitted forecasts into trailing 24h `(L-24h, L]` `tmax_24h_c` / `tmin_24h_c`.

    Returns DataFrame with columns:
      `station_id`, `model_name`, `forecast_init_time_utc`, `forecast_lead_hours`,
      `forecast_valid_time_utc`, `fc_tmax_24h_c`, `fc_tmin_24h_c`, `extrema_method`,
      `is_official_agency`, `provenance_class`, `max_input_effective_avail_utc`.

    Invariants:
    - Strictly emits ONLY for `lead_h >= 24` (`L in target_leads`).
    - Requires 100% of constituent steps inside `(L-24h, L]` to be present and finite;
      if ANY step is missing or excluded by cutoff -> row is NOT emitted (never biased partial window!).
    - Computes exact `max_input_effective_avail_utc` across ALL constituent steps!
    """
    out_cols = [
        "station_id",
        "model_name",
        "forecast_init_time_utc",
        "forecast_lead_hours",
        "forecast_valid_time_utc",
        "fc_tmax_24h_c",
        "fc_tmin_24h_c",
        "extrema_method",
        "is_official_agency",
        "provenance_class",
        "max_input_effective_avail_utc",
    ]
    if include_arrival_components:
        out_cols.extend(["upstream_last_modified_utc", "wall_clock_first_seen_utc", "availability_tier"])
    if admitted_df is None or len(admitted_df) == 0:
        return pd.DataFrame(columns=out_cols)

    valid_targets = sorted({int(L) for L in target_leads if int(L) >= 24})
    if not valid_targets:
        return pd.DataFrame(columns=out_cols)

    df = canonicalize_live_models(admitted_df)
    if "is_spread" in df.columns:
        df = df.loc[~df["is_spread"].fillna(False).astype(bool)].copy()
    if "missing_reason" in df.columns:
        df = df.loc[df["missing_reason"].astype(str) == "ok"].copy()
    if len(df) == 0:
        return pd.DataFrame(columns=out_cols)

    df["forecast_init_time_utc"] = to_utc_ns(df["forecast_init_time_utc"])
    df["forecast_valid_time_utc"] = to_utc_ns(df["forecast_valid_time_utc"])
    df["forecast_lead_hours"] = pd.to_numeric(df["forecast_lead_hours"]).astype(np.int16)
    df["_native_ok"] = valid_native_extrema(df, admitted=True)
    rows: list[dict[str, Any]] = []

    for (mname, init_ts), grp in df.groupby(["model_name", "forecast_init_time_utc"], sort=True):
        # Keep each step's measurements and provenance together, including native
        # extrema-only stations that have no instantaneous 2t at any lead.
        by_station: dict[str, dict[int, dict[str, Any]]] = {}
        for record in grp.to_dict("records"):
            station = str(record["station_id"])
            step = int(record["forecast_lead_hours"])
            by_station.setdefault(station, {}).setdefault(step, record)

        for lead in valid_targets:
            native_hours = expected_native_extrema_window(mname, lead)

            # Try complete alternatives in preference order. Each native block
            # must span exactly its stride, so their union covers the full day.
            candidates = [(24, "fc_tmax_24h_c", "fc_tmin_24h_c", "native_pre_agg_24h")]
            if native_hours:
                candidates.append((native_hours, "fc_tmax_c", "fc_tmin_c", f"native_{native_hours}h_agg_24h"))
            if mname in NATIVE_12H_MOSMIX_MODELS and allow_mosmix_1h_fallback:
                candidates.append((1, "forecast_t2m_c", "forecast_t2m_c", "discrete_1h_t2m_maxmin"))
            candidates.append((6, "forecast_t2m_c", "forecast_t2m_c", "discrete_6h_t2m_maxmin"))

            for sid, records in sorted(by_station.items()):
                if lead not in records:
                    continue
                end = records[lead]
                for stride, tx_col, tn_col, method in candidates:
                    steps = range(lead - 24 + stride, lead + 1, stride)
                    if not all(step in records for step in steps):
                        continue
                    inputs = [records[step] for step in steps]
                    if tx_col == "fc_tmax_c" and not all(r["_native_ok"] for r in inputs):
                        continue
                    group = "t2m" if tx_col == tn_col else "extrema"
                    if group == "extrema" and any(
                        exact_extrema_window_hours(r.get("fc_extrema_window_hours"), int16_bounds=True) != stride
                        for r in inputs
                    ):
                        continue
                    if not all(
                        pd.notna(val := r.get(col)) and math.isfinite(val)
                        for r in inputs for col in (tx_col, tn_col)
                    ):
                        continue
                    tx = max(r[tx_col] for r in inputs)
                    tn = min(r[tn_col] for r in inputs)
                    if tx < tn - 1e-9:
                        break
                    if stride == 24 and pd.notna(end.get("extrema_method")):
                        method = str(end["extrema_method"])
                    eff, lm, fs, tier = combine_arrivals([forecast_group_arrival(r, group) for r in inputs])
                    rows.append({
                        "station_id": sid,
                        "model_name": mname,
                        "forecast_init_time_utc": init_ts,
                        "forecast_lead_hours": lead,
                        "forecast_valid_time_utc": init_ts + pd.Timedelta(hours=lead),
                        "fc_tmax_24h_c": float(tx),
                        "fc_tmin_24h_c": float(tn),
                        "extrema_method": method,
                        "is_official_agency": bool(end.get("is_official_agency", True)),
                        "provenance_class": str(end.get("provenance_class", "official_raw_nwp")),
                        "max_input_effective_avail_utc": eff,
                        "upstream_last_modified_utc": lm,
                        "wall_clock_first_seen_utc": fs,
                        "availability_tier": tier,
                    })
                    break

    return pd.DataFrame(rows, columns=out_cols)


# ---------------------------------------------------------------------------
# 4. Live Native Extrema Sub-Step Fetchers (IFS mx2t3/mx2t6 & GFS 6h TMAX/TMIN)
# ---------------------------------------------------------------------------


def fetch_ifs_extrema_steps(
    stations_df: pd.DataFrame,
    init_utc: pd.Timestamp | str,
    steps: Sequence[int],
    *,
    resolution: str = "0p25",
    max_workers: int = MAX_HTTP_THREADS,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch native IFS `mx2t3/mn2t3` (`step <= 144`) AND `mx2t6/mn2t6` (`step > 144`) + `2t` at `steps`.

    Directly supports BOTH `ecmwf_ifs_hres` (`0p25`) and `ecmwf_ifs_0p1_hres` (`0p1`), guarded 100%
    by M4 `validate_single_grib2_message`.
    """
    init_ts = to_utc_ns(init_utc)
    ymd = init_ts.strftime("%Y%m%d")
    cc = init_ts.strftime("%H")
    res = str(resolution).strip().lower()
    if res == "0p1":
        model_name = "ecmwf_ifs_0p1_hres"
        model_short = "IFS01"
        prov = "official_highres_nwp"
        rel_tpl = f"{ymd}/{cc}z/ifs/0p1/oper/{ymd}{cc}0000-{{h}}h-oper-fc-sfc"
    else:
        model_name = "ecmwf_ifs_hres"
        model_short = "IFS"
        prov = "official_raw_nwp"
        rel_tpl = f"{ymd}/{cc}z/ifs/0p25/oper/{ymd}{cc}0000-{{h}}h-oper-fc"

    slats = stations_df["latitude"].to_numpy(dtype=np.float64)
    slons = stations_df["longitude"].to_numpy(dtype=np.float64)
    own_sess = session is None
    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS))
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=workers)
    rows: list[dict[str, Any]] = []
    step_errors: dict[int, str] = {}

    try:
        for h in sorted({int(s) for s in steps if int(s) >= 3}):
            vts = pd.Timestamp(init_ts + pd.Timedelta(hours=h)).as_unit("ns")
            rel_base = rel_tpl.format(h=h)
            src, _base, idx_rec, entries = _fetch_ecmwf_index_with_failover(sess, rel_base)
            m_idx = next((i for i, m in enumerate(ECMWF_MIRRORS) if m[0] == src), 0)
            if idx_rec.error_reason != "ok" or not entries:
                step_errors[h] = str(idx_rec.error_reason or "empty_index")
                continue

            # IFS uses mx2t3/mn2t3 for step <= 144h and mx2t6/mn2t6 for step > 144h!
            tx_key, tn_key, win_h = ("mx2t3", "mn2t3", 3) if h <= 144 else ("mx2t6", "mn2t6", 6)
            want = {"2t", tx_key, tn_key}
            sel = [e for e in entries if e.get("param") in want and e.get("levtype") == "sfc"]
            if not sel:
                step_errors[h] = "missing_extrema_param"
                continue

            pairs, lm_ts, seen_ts, reason, grib_url = _fetch_ecmwf_entries_parallel(
                sess,
                rel_base=rel_base,
                primary_mirror_idx=m_idx,
                selected_entries=sel,
                slats=slats,
                slons=slons,
                max_workers=workers,
            )
            pdict = {str(e["param"]): vals for e, vals in pairs}
            if reason != "ok" or not want.intersection(pdict):
                step_errors[h] = str(reason if reason != "ok" else "decode_error")
                continue
            if not ifs_extrema_intervals_valid(pairs, h):
                step_errors[h] = "invalid_extrema_window"
                pdict.pop(tx_key, None)
                pdict.pop(tn_key, None)
            elif any(k not in pdict or not np.isfinite(pdict[k]).all() for k in (tx_key, tn_key)):
                step_errors[h] = "partial_extrema"
            payload_src = _ecmwf_source_for_url(grib_url, fallback=src)
            groups, _ = ecmwf_payload_arrivals([e for e, _ in pairs])
            stamps = group_timestamp_columns(groups)

            done = utc_now()
            for i, (_, srow) in enumerate(stations_df.iterrows()):
                t2 = float(pdict["2t"][i] - 273.15) if "2t" in pdict and np.isfinite(pdict["2t"][i]) else np.nan
                tx = float(pdict[tx_key][i] - 273.15) if tx_key in pdict and np.isfinite(pdict[tx_key][i]) else np.nan
                tn = float(pdict[tn_key][i] - 273.15) if tn_key in pdict and np.isfinite(pdict[tn_key][i]) else np.nan
                lm_ts, seen_ts, tier = groups["t2m" if np.isfinite(t2) else "extrema"]
                rows.append(
                    {
                        "station_id": str(srow["station_id"]),
                        "model_name": model_name,
                        "model_short": model_short,
                        "provenance_class": prov,
                        "provenance_class_code": 1,
                        "is_official_agency": True,
                        "elevation_adjusted": False,
                        "is_spread": False,
                        "forecast_init_time_utc": init_ts,
                        "forecast_lead_hours": int(h),
                        "forecast_valid_time_utc": vts,
                        "upstream_last_modified_utc": lm_ts,
                        "wall_clock_first_seen_utc": seen_ts,
                        "availability_tier": tier,
                        **stamps,
                        "collector_fetch_done_utc": done,
                        "missing_reason": "ok",
                        "forecast_t2m_c": t2,
                        "fc_tmax_c": tx,
                        "fc_tmin_c": tn,
                        "fc_extrema_window_hours": int(win_h) if (np.isfinite(tx) or np.isfinite(tn)) else None,
                        "latitude": float(srow["latitude"]),
                        "longitude": float(srow["longitude"]),
                        "station_elev_m": float(srow["station_elev_m"]),
                        "source": payload_src,
                        "source_url": grib_url,
                    }
                )
    finally:
        if own_sess:
            sess.close()

    out = pd.DataFrame(rows)
    out.attrs["step_errors"] = step_errors
    return out


def fetch_gfs_extrema_blocks(
    stations_df: pd.DataFrame,
    init_utc: pd.Timestamp | str,
    steps: Sequence[int],
    *,
    max_workers: int = MAX_HTTP_THREADS,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch NOAA GFS 0.25° 6h native `TMAX`/`TMIN` blocks (`:{TMAX,TMIN}:2 m above ground:{s-6}-{s} hour {max,min} fcst:`) + `TMP`."""
    init_ts = to_utc_ns(init_utc)
    ymd = init_ts.strftime("%Y%m%d")
    cc = init_ts.strftime("%H")
    slats = stations_df["latitude"].to_numpy(dtype=np.float64)
    slons = stations_df["longitude"].to_numpy(dtype=np.float64)

    own_sess = session is None
    workers = max(1, min(int(max_workers), MAX_HTTP_THREADS))
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=workers)
    rows: list[dict[str, Any]] = []
    step_errors: dict[int, str] = {}

    def _fetch_one_step(h: int) -> tuple[list[dict[str, Any]], str | None]:
        hhh = f"{h:03d}"
        rel_grib = f"gfs.{ymd}/{cc}/atmos/gfs.t{cc}z.pgrb2.0p25.f{hhh}"
        rel_idx = f"{rel_grib}.idx"
        idx_rec = None
        last_err = "network_error"
        used_src, used_base = NOAA_GFS_MIRRORS[0]
        for src_tag, base in NOAA_GFS_MIRRORS:
            rec = request_with_retry(sess, "GET", f"{base}/{rel_idx}", timeout=(10.0, 25.0))
            if rec.error_reason == "ok" and rec.content:
                idx_rec = rec
                used_src, used_base = src_tag, base
                break
            last_err = str(rec.error_reason or "network_error")
        if idx_rec is None:
            return [], last_err

        idx_entries = parse_noaa_idx_ranges(idx_rec.content.decode("utf-8", errors="replace"))
        # Match TMP (instantaneous), TMAX ({h-6}-{h} hour max fcst), TMIN ({h-6}-{h} hour min fcst)
        want_specs = {
            "2t": ("TMP", "2 m above ground", f"{h} hour fcst"),
            "tmax": ("TMAX", "2 m above ground", f"{h - 6}-{h} hour max fcst"),
            "tmin": ("TMIN", "2 m above ground", f"{h - 6}-{h} hour min fcst"),
        }
        matched: dict[str, dict[str, Any]] = {}
        for k, (var, lvl, fcst_str) in want_specs.items():
            for ent in idx_entries:
                if ent["var"] == var and ent["level"] == lvl and ent["fcst"] == fcst_str:
                    matched[k] = ent
                    break
        if "tmax" not in matched and "tmin" not in matched:
            return [], "partial_extrema"

        grib_url = f"{used_base}/{rel_grib}"
        times: dict[str, PayloadArrival] = {}
        interp: dict[str, np.ndarray] = {}
        range_errs: list[str] = []
        for k, ent in matched.items():
            rng = f"bytes={ent['start_byte']}-{ent['end_byte']}" if ent["end_byte"] is not None else f"bytes={ent['start_byte']}-"
            rec = request_with_retry(sess, "GET", grib_url, headers={"Range": rng}, timeout=(10.0, 35.0))
            if rec.error_reason != "ok" or not rec.content:
                range_errs.append(str(rec.error_reason or "network_error"))
                continue
            frames = split_grib2_messages(rec.content)
            if not frames:
                range_errs.append("decode_error")
                continue
            try:
                clean = validate_single_grib2_message(frames[0])
                vals_interp, _meta = decode_regular_ll_grib2_message(clean, slats, slons)
                # Older NOAA samplers expose units only. Real decodes always carry identity keys.
                if k in ("tmax", "tmin") and _meta.keys() - {"units"} and not matches_grib_field(_meta, k):
                    return [], "decode_error"
                if k in ("tmax", "tmin") and not matches_extrema_interval(_meta, h, 6):
                    return [], "invalid_extrema_window"
                interp[k] = vals_interp
                times[k] = parse_http_last_modified(rec.headers.get("Last-Modified")), rec.wall_clock_seen_utc
            except Exception:
                range_errs.append("decode_error")
                continue

        # Preserve a usable component, but signal an incomplete pair to the poller.
        err = None
        if any(k not in interp or not np.isfinite(interp[k]).all() for k in ("tmax", "tmin")):
            retry_pref = ("http_404_not_published", "timeout", "network_error", "http_429_rate_limited")
            err = next((e for e in retry_pref if e in range_errs), "partial_extrema")
        if "tmax" not in interp and "tmin" not in interp:
            return [], err

        vts = pd.Timestamp(init_ts + pd.Timedelta(hours=h)).as_unit("ns")
        done = utc_now()
        groups = payload_group_arrivals(times)
        stamps = group_timestamp_columns(groups)
        step_rows: list[dict[str, Any]] = []
        for i, (_, srow) in enumerate(stations_df.iterrows()):
            t2 = float(interp["2t"][i] - 273.15) if "2t" in interp and np.isfinite(interp["2t"][i]) else np.nan
            tx = float(interp["tmax"][i] - 273.15) if "tmax" in interp and np.isfinite(interp["tmax"][i]) else np.nan
            tn = float(interp["tmin"][i] - 273.15) if "tmin" in interp and np.isfinite(interp["tmin"][i]) else np.nan
            lm_ts, first_seen, tier = groups["t2m" if np.isfinite(t2) else "extrema"]
            step_rows.append(
                {
                    "station_id": str(srow["station_id"]),
                    "model_name": "noaa_gfs",
                    "model_short": "GFS",
                    "provenance_class": "official_raw_nwp",
                    "provenance_class_code": 1,
                    "is_official_agency": True,
                    "elevation_adjusted": False,
                    "is_spread": False,
                    "forecast_init_time_utc": init_ts,
                    "forecast_lead_hours": int(h),
                    "forecast_valid_time_utc": vts,
                    "upstream_last_modified_utc": lm_ts,
                    "wall_clock_first_seen_utc": first_seen,
                    "availability_tier": tier,
                    **stamps,
                    "collector_fetch_done_utc": done,
                    "missing_reason": "ok",
                    "forecast_t2m_c": t2,
                    "fc_tmax_c": tx,
                    "fc_tmin_c": tn,
                    "fc_extrema_window_hours": 6 if (np.isfinite(tx) or np.isfinite(tn)) else None,
                    "latitude": float(srow["latitude"]),
                    "longitude": float(srow["longitude"]),
                    "station_elev_m": float(srow["station_elev_m"]),
                    "source": used_src,
                    "source_url": grib_url,
                }
            )
        return step_rows, err

    try:
        clean_steps = sorted({int(s) for s in steps if int(s) >= 6 and int(s) % 6 == 0})
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for sh, (part, err) in zip(clean_steps, ex.map(_fetch_one_step, clean_steps)):
                rows.extend(part)
                if err is not None:
                    step_errors[sh] = err
    finally:
        if own_sess:
            sess.close()

    out = pd.DataFrame(rows)
    out.attrs["step_errors"] = step_errors
    return out
