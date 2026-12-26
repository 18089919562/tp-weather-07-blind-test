"""Polite strictly-serial Ogimet `getsynop` WMO FM-12 Section 1 (`1snTTT`) & Section 3 (`333`) Class-5 backfill.

Empirically verified design:
- Strictly serial (`>= 4.2s` inter-request spacing, 1 socket, bounded by the global `<= 4` HTTP semaphore).
- Priority-ordered resumable chunks (`2025-06-01 .. 2026-12-20`, blocks `55, 56, 52, 57, 51`):
    Tier 1: Winter 2025/26 + 21d warmup (`2025-11-01 .. 2026-03-05`) FIRST!
    Tier 2: Post-ISD test (`2025-08-25 .. 2025-10-31` & `2026-03-06 .. 2026-12-20`) SECOND!
    Tier 3: Early test + pre-test warmup curing NOAA `SFLAG=2` (`2025-06-01 .. 2025-08-24`) THIRD!
- Exact relocation-safe station mapping (zero airport conflation, zero duplication):
    - `52866` -> `WMO_52866_LOC2` (active 2025–2026 `CORE_27_YR` Xining site at 2,434.2 m, barometer-verified
      759.1 hPa matching Ogimet 761.7 hPa; old `WMO_52866` ended 2023-12-31; `WMO_52866_AIRPORT` excluded).
    - `55591` -> `WMO_55591` (`WMO_55591_AIRPORT` excluded).
    - `56778` -> `WMO_56778` (`WMO_56778_AIRPORT` excluded).
- Decodes BOTH Section 1 `1snTTT` (restoring missing `06Z/18Z` on IGRA-only `CORE_27_YR` stations) AND
  Section 3 `333 1snTxTxTx 2snTnTnTn` (`(D+1) 00:00Z` primary UTC day `[D 00Z .. (D+1) 00Z]`, controlled
  fallback flagged `is_fallback_hour=True`, plus diagnostic `bjt20` and `gsod_compat` windows).
- Graceful degradation on Ogimet rate-limit/soft-error/HTTP `429/5xx`: retry `30s`, `60s`, halt cleanly on
  3rd consecutive failure and persist all completed chunks with `degraded=True`.
"""

from __future__ import annotations

import datetime as dt
import gc
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07_eval.common.config import MASTER_STATIONS_CSV_PATH, atomic_write_parquet, to_utc_ns
from tp07_eval.ext_vars.backfill_common import (
    OGIMET_GETSYNOP_URL,
    default_checkpoint_root,
    enforce_pure_cpu,
    http_get_with_semaphore,
    make_http_session,
    utc_now_ns,
    write_checkpoint_json,
    write_checkpoint_parquet,
)

OGIMET_TARGET_BLOCKS: tuple[str, ...] = ("55", "56", "52", "57", "51")
OGIMET_MIN_SPACING_SEC: float = 4.2

_SOFT_ERROR_PATTERNS: tuple[str, ...] = (
    "sorry",
    "quota",
    "too many",
    "rate limit",
    "limit exceeded",
    "wait some",
    "blocked",
    "<html",
    "<!doctype",
)

# Relocation-safe explicit overrides for 2025-2026 active operational sites (1-to-1, zero duplication)
WMO5_ACTIVE_2025_2026_OVERRIDES: dict[str, str] = {
    "52866": "WMO_52866_LOC2",  # Active CORE_27_YR 2025-2026 site (2434.2m); WMO_52866 ended 2023-12-31
    "55591": "WMO_55591",       # Urban Lhasa (3650m); NEVER WMO_55591_AIRPORT
    "56778": "WMO_56778",       # Urban Kunming (1892m); NEVER WMO_56778_AIRPORT
}
EXCLUDED_AIRPORT_AND_LEGACY_IDS: frozenset[str] = frozenset(
    {"WMO_52866", "WMO_52866_AIRPORT", "WMO_55591_AIRPORT", "WMO_56778_AIRPORT"}
)

_EXACT_WMO5_STATION_RE = re.compile(r"^WMO_(\d{5})$")
_SYNOP_LINE_RE = re.compile(r"^(\d{5}),(\d{4}),(\d{2}),(\d{2}),(\d{2}),(\d{2}),(.*)$")
_SECTION_STOP_TOKENS: frozenset[str] = frozenset({"222", "333", "444", "555", "NIL"})
_SEC3_STOP_TOKENS: frozenset[str] = frozenset({"444", "555", "NIL"})


def map_station_id_to_wmo5(station_id: str) -> str | None:
    """Map canonical `station_id` to its exact active 5-digit WMO ID, or `None` for excluded airports/non-WMO."""
    sid = str(station_id).strip()
    if sid in EXCLUDED_AIRPORT_AND_LEGACY_IDS:
        return None
    if sid == "WMO_52866_LOC2":
        return "52866"
    m = _EXACT_WMO5_STATION_RE.match(sid)
    if m:
        return m.group(1)
    return None


def build_ogimet_wmo_station_map(
    master_csv_path: Path = MASTER_STATIONS_CSV_PATH,
    *,
    blocks: Sequence[str] = OGIMET_TARGET_BLOCKS,
) -> dict[str, str]:
    """Return exact 1-to-1 `{wmo5 -> canonical_station_id}` map for Chinese WMO blocks with zero airport spoofing."""
    block_set = {str(b) for b in blocks}
    ms = pd.read_csv(master_csv_path, usecols=["station_id"])
    wmo_to_stn: dict[str, str] = {}

    for sid in sorted(ms["station_id"].astype(str).unique().tolist()):
        wmo5 = map_station_id_to_wmo5(sid)
        if wmo5 is None:
            continue
        if wmo5[:2] not in block_set:
            continue
        if wmo5 in WMO5_ACTIVE_2025_2026_OVERRIDES:
            wmo_to_stn[wmo5] = WMO5_ACTIVE_2025_2026_OVERRIDES[wmo5]
        else:
            if wmo5 in wmo_to_stn and wmo_to_stn[wmo5] != sid:
                raise ValueError(f"Ambiguous WMO5 mapping for {wmo5}: {wmo_to_stn[wmo5]} vs {sid}")
            wmo_to_stn[wmo5] = sid

    # Verify overrides exist in master_stations
    all_sids = set(ms["station_id"].astype(str))
    for wmo5, target_sid in WMO5_ACTIVE_2025_2026_OVERRIDES.items():
        if wmo5[:2] in block_set and target_sid in all_sids:
            wmo_to_stn[wmo5] = target_sid

    return wmo_to_stn


def detect_ogimet_soft_error(text: str) -> str | None:
    """Return error reason if Ogimet response body contains a soft-error / quota / HTML message, else `None`."""
    if not text or not text.strip():
        return None  # empty body can legitimately mean 0 reports in a sparse window
    head_lines = text.splitlines()[:25]
    for line in head_lines:
        low = line.strip().lower()
        if low.startswith("#") or low.startswith("<"):
            for pat in _SOFT_ERROR_PATTERNS:
                if pat in low:
                    return f"soft_error:{pat}:{line.strip()[:120]}"
            if "error" in low and not low.startswith("# obs"):
                return f"soft_error:error:{line.strip()[:120]}"
    return None


def _decode_signed_tenths(tok: str, expected_prefix: str) -> float | None:
    if len(tok) != 5 or tok[0] != expected_prefix:
        return None
    if tok[1] not in ("0", "1"):
        return None
    if not tok[2:5].isdigit():
        return None
    sign = -1.0 if tok[1] == "1" else 1.0
    val = sign * int(tok[2:5]) / 10.0
    if val < -60.0 or val > 50.0:
        return None
    return val


def decode_fm12_sec1_and_sec3(bulletin: str) -> dict[str, float | None]:
    """Decode FM-12 SYNOP Section 1 `1snTTT` and Section 3 `333 1snTxTxTx 2snTnTnTn` with strict section guards."""
    clean = bulletin.split("=", 1)[0].strip()
    if not clean:
        return {"t2m_c": None, "tmax_c": None, "tmin_c": None}

    tokens = clean.split()
    try:
        aaxx_idx = tokens.index("AAXX")
    except ValueError:
        return {"t2m_c": None, "tmax_c": None, "tmin_c": None}

    # Standard FM-12 AAXX header: AAXX YYGGi IIiii iihVV Nddff [00fff] <Section 1 groups...>
    # Skip AAXX, YYGGi, IIiii, iihVV, Nddff (5 tokens)
    sec1_start = aaxx_idx + 5
    if sec1_start < len(tokens) and tokens[sec1_start].startswith("00") and len(tokens[sec1_start]) == 5:
        sec1_start += 1  # optional 00fff high wind group

    t2m_c: float | None = None
    sec3_idx: int | None = None

    # Parse Section 1 strictly BEFORE any 222/333/444/555 marker
    for idx in range(sec1_start, len(tokens)):
        tok = tokens[idx]
        if tok in _SECTION_STOP_TOKENS:
            if tok == "333":
                sec3_idx = idx
            break
        if t2m_c is None and len(tok) == 5 and tok[0] == "1":
            cand = _decode_signed_tenths(tok, "1")
            if cand is not None:
                t2m_c = cand

    # If 222 appeared before 333, find 333 strictly before 444/555
    if sec3_idx is None:
        for idx in range(sec1_start, len(tokens)):
            tok = tokens[idx]
            if tok == "333":
                sec3_idx = idx
                break
            if tok in _SEC3_STOP_TOKENS:
                break

    tmax_c: float | None = None
    tmin_c: float | None = None
    if sec3_idx is not None:
        for tok in tokens[sec3_idx + 1 :]:
            if tok in _SEC3_STOP_TOKENS:
                break
            if len(tok) == 5 and tok[0] in ("3", "4", "5", "6", "7", "8", "9"):
                # WMO FM-12 Section 3 groups are strictly ordered 0..9; stop before 3xxxx..9xxxx
                # to prevent radiation sub-groups (e.g., `55100 10999 21999`) from leaking into Tmax/Tmin.
                break
            if tmax_c is None and len(tok) == 5 and tok[0] == "1":
                cand = _decode_signed_tenths(tok, "1")
                if cand is not None:
                    tmax_c = cand
            elif tmin_c is None and len(tok) == 5 and tok[0] == "2":
                cand = _decode_signed_tenths(tok, "2")
                if cand is not None:
                    tmin_c = cand

    # Drop physically inverted single-report pairs
    if tmax_c is not None and tmin_c is not None and tmax_c < tmin_c:
        tmax_c = None
        tmin_c = None

    return {"t2m_c": t2m_c, "tmax_c": tmax_c, "tmin_c": tmin_c}


def parse_ogimet_getsynop_text(
    text: str,
    wmo_to_station: Mapping[str, str],
    *,
    source_url: str,
    fetch_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Parse raw Ogimet `getsynop` CSV-like lines into per-report decoded observations."""
    rows: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SYNOP_LINE_RE.match(line)
        if not m:
            continue
        wmo5, yr, mo, dy, hr, mn, body = m.groups()
        stn_id = wmo_to_station.get(wmo5)
        if stn_id is None:
            continue
        try:
            obs_ts = pd.Timestamp(
                year=int(yr),
                month=int(mo),
                day=int(dy),
                hour=int(hr),
                minute=int(mn),
                tz="UTC",
            ).as_unit("ns")
        except ValueError:
            continue

        decoded = decode_fm12_sec1_and_sec3(body)
        if decoded["t2m_c"] is None and decoded["tmax_c"] is None and decoded["tmin_c"] is None:
            continue
        rows.append(
            {
                "station_id": stn_id,
                "wmo_id": wmo5,
                "wmo_block": wmo5[:2],
                "obs_time_utc": obs_ts,
                "t2m_c": decoded["t2m_c"],
                "tmax_24h_c": decoded["tmax_c"],
                "tmin_24h_c": decoded["tmin_c"],
                "source_url": source_url,
                "fetch_utc": fetch_utc,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "station_id",
                "wmo_id",
                "wmo_block",
                "obs_time_utc",
                "t2m_c",
                "tmax_24h_c",
                "tmin_24h_c",
                "source_url",
                "fetch_utc",
            ]
        )
    df = pd.DataFrame(rows)
    df["obs_time_utc"] = to_utc_ns(df["obs_time_utc"])
    df["fetch_utc"] = to_utc_ns(df["fetch_utc"])
    df = df.drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last").reset_index(drop=True)
    return df


def aggregate_ogimet_reports_to_utc_daily(
    reports_df: pd.DataFrame,
    *,
    date_min_utc: pd.Timestamp | None = None,
    date_max_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate 3-hourly decoded Ogimet SYNOP reports into canonical UTC-day `[D 00Z .. (D+1) 00Z]` rows.

    Primary UTC day `D`:
    - `tmax_c`, `tmin_c`: `(D+1) 00:00Z` report (`source_hour_utc=24`, `is_fallback_hour=False`).
    - Controlled fallback ONLY when `(D+1) 00:00Z` is absent:
        `tmax_c`: `D 21:00Z` (hour=21) then `D 18:00Z` (hour=18);
        `tmin_c`: `(D+1) 03:00Z` (hour=27) then `D 21:00Z` (hour=21);
        flagged `is_fallback_hour=True`.
    - Diagnostic windows: `tmax_bjt20_c/tmin_bjt20_c` (`D 12:00Z`), `tmax_gsod_compat_c/tmin_gsod_compat_c`
      (`max/min` over `D 00..21Z`).
    - Section 1 instantaneous 6h: `obs_t2m_{00,06,12,18,24}z_c`, `n_synop_4step_06_24`, `tmax4_06_24_c`,
      `tmin4_06_24_c`, `n_synop_3h`.
    """
    cols = [
        "station_id",
        "wmo_id",
        "wmo_block",
        "target_date_utc",
        "tmax_c",
        "tmin_c",
        "tmax_source_hour_utc",
        "tmin_source_hour_utc",
        "is_fallback_hour",
        "tmax_bjt20_c",
        "tmin_bjt20_c",
        "tmax_gsod_compat_c",
        "tmin_gsod_compat_c",
        "obs_t2m_00z_c",
        "obs_t2m_06z_c",
        "obs_t2m_12z_c",
        "obs_t2m_18z_c",
        "obs_t2m_24z_c",
        "n_synop_4step_06_24",
        "tmax4_06_24_c",
        "tmin4_06_24_c",
        "n_synop_3h",
        "provenance_class",
        "source",
        "source_url",
        "fetch_utc",
    ]
    if reports_df.empty:
        return pd.DataFrame(
            {
                "station_id": pd.Series(dtype="object"),
                "wmo_id": pd.Series(dtype="object"),
                "wmo_block": pd.Series(dtype="object"),
                "target_date_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                "tmax_c": pd.Series(dtype="float64"),
                "tmin_c": pd.Series(dtype="float64"),
                "tmax_source_hour_utc": pd.Series(dtype="float64"),
                "tmin_source_hour_utc": pd.Series(dtype="float64"),
                "is_fallback_hour": pd.Series(dtype="bool"),
                "tmax_bjt20_c": pd.Series(dtype="float64"),
                "tmin_bjt20_c": pd.Series(dtype="float64"),
                "tmax_gsod_compat_c": pd.Series(dtype="float64"),
                "tmin_gsod_compat_c": pd.Series(dtype="float64"),
                "obs_t2m_00z_c": pd.Series(dtype="float64"),
                "obs_t2m_06z_c": pd.Series(dtype="float64"),
                "obs_t2m_12z_c": pd.Series(dtype="float64"),
                "obs_t2m_18z_c": pd.Series(dtype="float64"),
                "obs_t2m_24z_c": pd.Series(dtype="float64"),
                "n_synop_4step_06_24": pd.Series(dtype="int8"),
                "tmax4_06_24_c": pd.Series(dtype="float64"),
                "tmin4_06_24_c": pd.Series(dtype="float64"),
                "n_synop_3h": pd.Series(dtype="int8"),
                "provenance_class": pd.Series(dtype="int8"),
                "source": pd.Series(dtype="object"),
                "source_url": pd.Series(dtype="object"),
                "fetch_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            }
        )[cols]

    rep = reports_df.copy()
    rep["obs_time_utc"] = to_utc_ns(rep["obs_time_utc"])
    rep["fetch_utc"] = to_utc_ns(rep["fetch_utc"])
    rep = rep[rep["obs_time_utc"].dt.minute == 0].copy()
    rep = rep.drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last")

    # Map each station's exact timestamps for O(1) lookup
    out_rows: list[dict[str, Any]] = []
    for (stn_id, wmo_id, wmo_block), grp in rep.groupby(["station_id", "wmo_id", "wmo_block"], sort=True):
        ts_map: dict[pd.Timestamp, tuple[float | None, float | None, float | None, str, pd.Timestamp]] = {}
        day_candidates: set[pd.Timestamp] = set()
        for r in grp.itertuples(index=False):
            ts = r.obs_time_utc
            t2 = None if pd.isna(r.t2m_c) else float(r.t2m_c)
            tx = None if pd.isna(r.tmax_24h_c) else float(r.tmax_24h_c)
            tn = None if pd.isna(r.tmin_24h_c) else float(r.tmin_24h_c)
            ts_map[ts] = (t2, tx, tn, str(r.source_url), r.fetch_utc)
            d_floor = ts.floor("D")
            day_candidates.add(d_floor)
            if ts.hour in (0, 3):
                day_candidates.add(d_floor - pd.Timedelta(days=1))

        for target_d in sorted(day_candidates):
            if date_min_utc is not None and target_d < date_min_utc:
                continue
            if date_max_utc is not None and target_d > date_max_utc:
                continue

            # Collect 3h reports on day D (00..21Z) + (D+1) 00Z + (D+1) 03Z
            rec_at = {
                hr: ts_map.get(target_d + pd.Timedelta(hours=hr))
                for hr in (0, 3, 6, 9, 12, 15, 18, 21, 24, 27)
            }
            n_synop_3h = sum(
                1 for hr in (0, 3, 6, 9, 12, 15, 18, 21) if rec_at[hr] is not None and rec_at[hr][0] is not None
            )

            # Primary Tmax: 24Z -> fallback 21Z -> fallback 18Z
            tmax_c = np.nan
            tmax_hr = np.nan
            fb_tx = False
            for hr, is_fb in ((24, False), (21, True), (18, True)):
                r = rec_at[hr]
                if r is not None and r[1] is not None:
                    tmax_c = r[1]
                    tmax_hr = float(hr)
                    fb_tx = is_fb
                    break

            # Primary Tmin: 24Z -> fallback 27Z ((D+1) 03Z) -> fallback 21Z
            tmin_c = np.nan
            tmin_hr = np.nan
            fb_tn = False
            for hr, is_fb in ((24, False), (27, True), (21, True)):
                r = rec_at[hr]
                if r is not None and r[2] is not None:
                    tmin_c = r[2]
                    tmin_hr = float(hr)
                    fb_tn = is_fb
                    break

            # Enforce physical sanity on primary pair
            if np.isfinite(tmax_c) and np.isfinite(tmin_c):
                if tmax_c < tmin_c or (tmax_c - tmin_c) > 45.0:
                    tmax_c = np.nan
                    tmin_c = np.nan
                    tmax_hr = np.nan
                    tmin_hr = np.nan
                    fb_tx = False
                    fb_tn = False

            # Diagnostic CMA 20-20 BJT (D 12:00Z)
            r12 = rec_at[12]
            tmax_bjt20 = r12[1] if (r12 is not None and r12[1] is not None) else np.nan
            tmin_bjt20 = r12[2] if (r12 is not None and r12[2] is not None) else np.nan

            # Diagnostic GSOD-compat (max Tx / min Tn over D 00..21Z)
            tx_day_vals = [rec_at[hr][1] for hr in (0, 3, 6, 9, 12, 15, 18, 21) if rec_at[hr] is not None and rec_at[hr][1] is not None]
            tn_day_vals = [rec_at[hr][2] for hr in (0, 3, 6, 9, 12, 15, 18, 21) if rec_at[hr] is not None and rec_at[hr][2] is not None]
            tmax_gsod_compat = float(max(tx_day_vals)) if tx_day_vals else np.nan
            tmin_gsod_compat = float(min(tn_day_vals)) if tn_day_vals else np.nan

            # Section 1 6h instantaneous temperatures
            t00 = rec_at[0][0] if (rec_at[0] is not None and rec_at[0][0] is not None) else np.nan
            t06 = rec_at[6][0] if (rec_at[6] is not None and rec_at[6][0] is not None) else np.nan
            t12 = rec_at[12][0] if (rec_at[12] is not None and rec_at[12][0] is not None) else np.nan
            t18 = rec_at[18][0] if (rec_at[18] is not None and rec_at[18][0] is not None) else np.nan
            t24 = rec_at[24][0] if (rec_at[24] is not None and rec_at[24][0] is not None) else np.nan
            vals_4 = [v for v in (t06, t12, t18, t24) if np.isfinite(v)]
            n_4step = len(vals_4)
            tmax4 = float(max(vals_4)) if n_4step == 4 else np.nan
            tmin4 = float(min(vals_4)) if n_4step == 4 else np.nan

            if (
                not np.isfinite(tmax_c)
                and not np.isfinite(tmin_c)
                and n_4step == 0
                and n_synop_3h == 0
            ):
                continue

            # Representative source_url and fetch_utc (prefer 24Z report)
            rep_rec = rec_at[24] or next((rec_at[h] for h in (18, 12, 6, 0, 21, 15, 9, 3, 27) if rec_at[h] is not None), None)
            assert rep_rec is not None

            out_rows.append(
                {
                    "station_id": str(stn_id),
                    "wmo_id": str(wmo_id),
                    "wmo_block": str(wmo_block),
                    "target_date_utc": target_d,
                    "tmax_c": float(tmax_c) if np.isfinite(tmax_c) else np.nan,
                    "tmin_c": float(tmin_c) if np.isfinite(tmin_c) else np.nan,
                    "tmax_source_hour_utc": tmax_hr,
                    "tmin_source_hour_utc": tmin_hr,
                    "is_fallback_hour": bool(fb_tx or fb_tn),
                    "tmax_bjt20_c": float(tmax_bjt20) if np.isfinite(tmax_bjt20) else np.nan,
                    "tmin_bjt20_c": float(tmin_bjt20) if np.isfinite(tmin_bjt20) else np.nan,
                    "tmax_gsod_compat_c": tmax_gsod_compat,
                    "tmin_gsod_compat_c": tmin_gsod_compat,
                    "obs_t2m_00z_c": float(t00) if np.isfinite(t00) else np.nan,
                    "obs_t2m_06z_c": float(t06) if np.isfinite(t06) else np.nan,
                    "obs_t2m_12z_c": float(t12) if np.isfinite(t12) else np.nan,
                    "obs_t2m_18z_c": float(t18) if np.isfinite(t18) else np.nan,
                    "obs_t2m_24z_c": float(t24) if np.isfinite(t24) else np.nan,
                    "n_synop_4step_06_24": np.int8(n_4step),
                    "tmax4_06_24_c": tmax4,
                    "tmin4_06_24_c": tmin4,
                    "n_synop_3h": np.int8(n_synop_3h),
                    "provenance_class": np.int8(5),
                    "source": "OGIMET_SYNOP",
                    "source_url": rep_rec[3],
                    "fetch_utc": rep_rec[4],
                }
            )

    if not out_rows:
        return aggregate_ogimet_reports_to_utc_daily(pd.DataFrame())

    df = pd.DataFrame(out_rows)[cols]
    df["station_id"] = df["station_id"].astype(str)
    df["wmo_id"] = df["wmo_id"].astype(str)
    df["wmo_block"] = df["wmo_block"].astype(str)
    df["target_date_utc"] = to_utc_ns(df["target_date_utc"])
    df["is_fallback_hour"] = df["is_fallback_hour"].astype("bool")
    df["n_synop_4step_06_24"] = df["n_synop_4step_06_24"].astype("int8")
    df["n_synop_3h"] = df["n_synop_3h"].astype("int8")
    df["provenance_class"] = df["provenance_class"].astype("int8")
    df["source"] = df["source"].astype(str)
    df["source_url"] = df["source_url"].astype(str)
    df["fetch_utc"] = to_utc_ns(df["fetch_utc"])
    df = df.drop_duplicates(subset=["station_id", "target_date_utc"], keep="last")
    df = df.sort_values(["target_date_utc", "station_id"], kind="mergesort").reset_index(drop=True)
    return df


@dataclass(frozen=True)
class OgimetChunkSpec:
    tier: int
    block: str
    start_date: str  # YYYY-MM-DD
    end_date: str    # YYYY-MM-DD (inclusive target date)

    @property
    def chunk_id(self) -> str:
        return f"t{self.tier}_b{self.block}_{self.start_date.replace('-', '')}_{self.end_date.replace('-', '')}"

    def build_url(self) -> str:
        d0 = dt.date.fromisoformat(self.start_date)
        d1 = dt.date.fromisoformat(self.end_date) + dt.timedelta(days=1)
        begin_s = f"{d0.strftime('%Y%m%d')}0000"
        end_s = f"{d1.strftime('%Y%m%d')}0300"
        return f"{OGIMET_GETSYNOP_URL}?block={self.block}&begin={begin_s}&end={end_s}"


def build_ogimet_chunk_schedule(
    *,
    blocks: Sequence[str] = OGIMET_TARGET_BLOCKS,
) -> list[OgimetChunkSpec]:
    """Build priority-ordered resumable Ogimet chunk schedule (Winter 2025/26 Tier 1 FIRST)."""
    tier_windows: list[tuple[int, str, str]] = [
        # Tier 1: Winter 2025/26 + 21d warmup FIRST
        (1, "2025-11-01", "2026-03-05"),
        # Tier 2: Post-ISD test (Sep-Oct 2025 & Mar-Dec 2026)
        (2, "2025-08-25", "2025-10-31"),
        (2, "2026-03-06", "2026-12-20"),
        # Tier 3: Early test + pre-test warmup curing SFLAG=2
        (3, "2025-06-01", "2025-08-24"),
    ]
    schedule: list[OgimetChunkSpec] = []
    for tier, s_iso, e_iso in tier_windows:
        d_start = dt.date.fromisoformat(s_iso)
        d_end = dt.date.fromisoformat(e_iso)
        for blk in blocks:
            span_days = 15 if str(blk) == "56" else 28
            cur = d_start
            while cur <= d_end:
                nxt = min(d_end, cur + dt.timedelta(days=span_days - 1))
                schedule.append(
                    OgimetChunkSpec(
                        tier=tier,
                        block=str(blk),
                        start_date=cur.isoformat(),
                        end_date=nxt.isoformat(),
                    )
                )
                cur = nxt + dt.timedelta(days=1)
    return schedule


def run_ogimet_synop_333_backfill(
    *,
    out_path: Path,
    master_csv_path: Path = MASTER_STATIONS_CSV_PATH,
    min_spacing_sec: float = OGIMET_MIN_SPACING_SEC,
    checkpoint_dir: Path | None = None,
    resume: bool = True,
    deadline_mono: float | None = None,
) -> dict[str, Any]:
    """Execute strictly-serial polite Ogimet SYNOP `333` + `1snTTT` backfill with graceful degradation."""
    enforce_pure_cpu(max_threads=2)
    t0 = time.perf_counter()

    spacing = max(4.0, float(min_spacing_sec))
    wmo_to_stn = build_ogimet_wmo_station_map(master_csv_path=master_csv_path)
    schedule = build_ogimet_chunk_schedule()

    ckpt_root = (checkpoint_dir or default_checkpoint_root()) / out_path.stem
    ckpt_root.mkdir(parents=True, exist_ok=True)

    sess = make_http_session(pool_maxsize=1)
    last_req_mono = 0.0
    consecutive_failures = 0
    degraded = False
    degradation_reason: str | None = None

    chunks_succeeded = 0
    chunks_failed = 0
    chunks_cached = 0
    timed_out = False

    for spec in schedule:
        ckpt_pq = ckpt_root / f"{spec.chunk_id}.parquet"
        ckpt_meta = ckpt_root / f"{spec.chunk_id}.meta.json"
        if resume and ckpt_pq.is_file() and ckpt_meta.is_file():
            chunks_succeeded += 1
            chunks_cached += 1
            continue

        if degraded:
            break
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            timed_out = True
            break

        url = spec.build_url()
        success = False
        last_err = "unknown"

        # Retry policy: initial try, +30s retry, +60s retry on rate-limit/5xx
        for retry_idx, sleep_after in enumerate((30.0, 60.0, 0.0)):
            now_mono = time.monotonic()
            wait_s = spacing - (now_mono - last_req_mono)
            if last_req_mono > 0.0 and wait_s > 0.0:
                time.sleep(wait_s)
            last_req_mono = time.monotonic()

            try:
                resp = http_get_with_semaphore(sess, url, timeout=(20.0, 60.0))
                status = int(resp.status_code)
                if status == 200:
                    body = resp.text
                    soft_err = detect_ogimet_soft_error(body)
                    if soft_err is None:
                        rep_df = parse_ogimet_getsynop_text(
                            body, wmo_to_stn, source_url=url, fetch_utc=utc_now_ns()
                        )
                        write_checkpoint_parquet(rep_df, ckpt_pq)
                        write_checkpoint_json(
                            {
                                "chunk_id": spec.chunk_id,
                                "tier": spec.tier,
                                "block": spec.block,
                                "url": url,
                                "report_rows": int(len(rep_df)),
                                "status": "ok",
                            },
                            ckpt_meta,
                        )
                        success = True
                        break
                    last_err = soft_err
                else:
                    last_err = f"http_{status}"
            except Exception as exc:
                last_err = f"exc:{type(exc).__name__}:{exc}"

            if retry_idx < 2 and sleep_after > 0.0:
                time.sleep(sleep_after)

        if success:
            chunks_succeeded += 1
            consecutive_failures = 0
            if chunks_succeeded % 10 == 0 or chunks_succeeded == len(schedule):
                print(
                    f"  [ogimet] chunks={chunks_succeeded}/{len(schedule)} fail={chunks_failed} "
                    f"last={spec.chunk_id} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        else:
            chunks_failed += 1
            consecutive_failures += 1
            if consecutive_failures >= 3:
                degraded = True
                degradation_reason = f"3_consecutive_ogimet_failures_last={last_err}"
                break

    sess.close()

    # Load all completed report checkpoints and aggregate to UTC calendar days
    rep_parts: list[pd.DataFrame] = []
    for spec in schedule:
        ckpt_pq = ckpt_root / f"{spec.chunk_id}.parquet"
        if ckpt_pq.is_file():
            part = pd.read_parquet(ckpt_pq)
            if not part.empty:
                rep_parts.append(part)

    if rep_parts:
        all_reps = pd.concat(rep_parts, ignore_index=True)
        daily_df = aggregate_ogimet_reports_to_utc_daily(
            all_reps,
            date_min_utc=pd.Timestamp("2025-06-01T00:00:00Z"),
            date_max_utc=pd.Timestamp("2026-12-20T00:00:00Z"),
        )
        del all_reps
    else:
        daily_df = aggregate_ogimet_reports_to_utc_daily(pd.DataFrame())
    gc.collect()

    atomic_write_parquet(daily_df, out_path, compression="zstd")
    wall_sec = round(time.perf_counter() - t0, 2)

    chunks_total = len(schedule)
    success_rate = float(chunks_succeeded / chunks_total) if chunks_total > 0 else 1.0
    if chunks_succeeded < chunks_total and not degraded:
        degraded = True
        degradation_reason = f"partial_chunks:{chunks_succeeded}/{chunks_total}"

    n_primary_tmax = int(daily_df["tmax_c"].notna().sum()) if not daily_df.empty else 0
    n_primary_tmin = int(daily_df["tmin_c"].notna().sum()) if not daily_df.empty else 0
    n_fallback = int(daily_df["is_fallback_hour"].sum()) if not daily_df.empty else 0

    return {
        "file": out_path.name,
        "bytes": int(out_path.stat().st_size),
        "rows": int(len(daily_df)),
        "unique_stations": int(daily_df["station_id"].nunique()) if not daily_df.empty else 0,
        "unique_dates": int(daily_df["target_date_utc"].nunique()) if not daily_df.empty else 0,
        "primary_tmax_non_null": n_primary_tmax,
        "primary_tmin_non_null": n_primary_tmin,
        "fallback_hour_rows": n_fallback,
        "chunks_total": int(chunks_total),
        "chunks_succeeded": int(chunks_succeeded),
        "chunks_cached": int(chunks_cached),
        "chunks_failed": int(chunks_failed),
        "success_rate": round(success_rate, 6),
        "provenance_class": 5,
        "wmo_52866_mapped_to": wmo_to_stn.get("52866"),
        "wmo_55591_mapped_to": wmo_to_stn.get("55591"),
        "wmo_56778_mapped_to": wmo_to_stn.get("56778"),
        "date_min_utc": str(daily_df["target_date_utc"].min()) if not daily_df.empty else None,
        "date_max_utc": str(daily_df["target_date_utc"].max()) if not daily_df.empty else None,
        "degraded": bool(degraded),
        "completed": bool(not timed_out),
        "degradation_reason": degradation_reason,
        "wall_sec": wall_sec,
    }


__all__ = [
    "EXCLUDED_AIRPORT_AND_LEGACY_IDS",
    "OGIMET_MIN_SPACING_SEC",
    "OGIMET_TARGET_BLOCKS",
    "OgimetChunkSpec",
    "WMO5_ACTIVE_2025_2026_OVERRIDES",
    "aggregate_ogimet_reports_to_utc_daily",
    "build_ogimet_chunk_schedule",
    "build_ogimet_wmo_station_map",
    "decode_fm12_sec1_and_sec3",
    "detect_ogimet_soft_error",
    "map_station_id_to_wmo5",
    "parse_ogimet_getsynop_text",
    "run_ogimet_synop_333_backfill",
]
