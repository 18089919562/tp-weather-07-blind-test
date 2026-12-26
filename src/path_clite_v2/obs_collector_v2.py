"""Feature F13/F14: Path C-Lite v2 Observation Collector with SYNOP Section 3 (`333`) Tmax/Tmin & Strict PK Deduplication.

Key invariants:
- Strict PK `(station_id, valid_time_utc)` with ZERO lead/init columns (`LIVE_OBS_FORBIDDEN_LEAD_COLS`).
- Offline upgrade of read-only `/home/antigravity/tp_weather_07/artifacts/path_clite/live_obs.parquet`
  extracting `obs_tmax_24h_c` / `obs_tmin_24h_c` from all `4,406` SYNOP `raw_report` strings with 0 HTTP calls!
- Live polite Ogimet SYNOP collector (5 China blocks `51,52,55,56,57`, spacing `>= 4.5s`, graceful quota handling),
  AWC METAR collector (preserving strict airport separation `WMO_52866_AIRPORT` vs `WMO_52866`), and
  D+5 GHCNh/IGRA archival reconciliation.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import pandas as pd
import requests

from tp07_eval.official_pp.http_utils import build_http_session, request_with_retry

from path_clite_v2.extrema import decode_fm12_section3_extrema
from path_clite_v2.schemas import (
    LIVE_OBS_FORBIDDEN_LEAD_COLS,
    LIVE_OBS_V2_PK,
    LIVE_OBS_V2_SCHEMA,
    PathConfig,
    assert_safe_v2_output_path,
    atomic_write_parquet,
    empty_df_for_schema,
    format_utc_iso,
    resolve_paths,
    to_utc_ns,
    utc_now,
    validate_parquet_contract,
)

OGIMET_GETSYNOP_URL: Final[str] = "https://www.ogimet.com/cgi-bin/getsynop"
AWC_METAR_API_URL: Final[str] = "https://aviationweather.gov/api/data/metar"
OGIMET_TP_BLOCKS: Final[tuple[str, ...]] = ("51", "52", "55", "56", "57")
DEFAULT_OGIMET_SPACING_SEC: Final[float] = 4.6

T2M_MIN_C: Final[float] = -60.0
T2M_MAX_C: Final[float] = 50.0
PRES_MIN_HPA: Final[float] = 400.0
PRES_MAX_HPA: Final[float] = 1080.0
WIND_MAX_MS: Final[float] = 75.0

OBS_SOURCE_PRIORITY: Final[dict[str, int]] = {
    "OGIMET_SYNOP": 1,
    "AWC_METAR": 2,
    "NOAA_GHCNH": 3,
    "NOAA_IGRA": 4,
}

DEDICATED_AIRPORT_ICAO_MAP: Final[dict[str, str]] = {
    "ZLLL": "ICAO_ZLLL",
    "ZPPP": "WMO_56778_AIRPORT",
    "ZULS": "WMO_55591_AIRPORT",
    "ZLXN": "WMO_52866_AIRPORT",
    "ZLYS": "ICAO_ZLYS",
    "ZUBD": "ICAO_ZUBD",
    "ZUKD": "ICAO_ZUKD",
    "ZUXC": "ICAO_ZUXC",
}

_OGIMET_ERROR_PATTERNS: Final[tuple[str, ...]] = (
    "sorry",
    "quota",
    "too many",
    "rate limit",
    "error",
)
_METAR_TEMP_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|\s)(M?\d{2})/(M?\d{2}|//)(?:\s|$)")


def _clean_wmo5(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s if (s.isdigit() and len(s) == 5) else None


def _clean_icao(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip().upper()
    return s if (len(s) == 4 and s.isalnum()) else None


def _decode_signed_tenths(group: str, expected_prefix: str) -> float | None:
    if len(group) != 5 or group[0] != expected_prefix:
        return None
    sn = group[1]
    digits = group[2:5]
    if sn not in ("0", "1") or not digits.isdigit():
        return None
    val = int(digits) / 10.0
    return -val if sn == "1" else val


def decode_fm12_full_v2(synop_text: str) -> dict[str, Any]:
    """Decode FM-12 Section 1 (`t2m_c`, `dpt_c`, `station_pressure_hpa`, `wind_ms`) AND Section 3 `333` extrema."""
    out: dict[str, Any] = {
        "t2m_c": None,
        "dpt_c": None,
        "station_pressure_hpa": None,
        "wind_ms": None,
        "status": "no_aaxx",
        "wmo_id": None,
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

    rem = tokens[aaxx_idx + 1 :]
    if len(rem) < 2:
        out["status"] = "truncated_header"
        return out

    yyggiw = rem[0]
    iw = yyggiw[4] if len(yyggiw) >= 5 else "/"
    idx = 1
    while idx < len(rem) and rem[idx].isalpha() and rem[idx].upper() in {"COR", "AMD", "RTD", "NIL"}:
        if rem[idx].upper() == "NIL":
            out["status"] = "nil_report"
            return out
        idx += 1

    if idx >= len(rem):
        out["status"] = "truncated_station"
        return out
    st_tok = rem[idx]
    if len(st_tok) == 5 and st_tok.isdigit():
        out["wmo_id"] = st_tok
        idx += 1
    else:
        out["status"] = "invalid_station_token"
        return out

    if idx < len(rem) and rem[idx].upper() == "NIL":
        out["status"] = "nil_report"
        return out
    if idx + 2 > len(rem):
        out["status"] = "truncated_fixed_groups"
        return out

    nddff = rem[idx + 1]
    idx += 2

    wind_ms: float | None = None
    if len(nddff) == 5:
        ff_str = nddff[3:5]
        if ff_str == "99" and idx < len(rem) and len(rem[idx]) == 5 and rem[idx].startswith("00"):
            fff_str = rem[idx][2:5]
            idx += 1
            if fff_str.isdigit():
                raw_w = float(int(fff_str))
                wind_ms = raw_w * 0.514444 if iw in ("3", "4") else raw_w
        elif ff_str.isdigit():
            raw_w = float(int(ff_str))
            wind_ms = raw_w * 0.514444 if iw in ("3", "4") else raw_w
    if wind_ms is not None and 0.0 <= wind_ms <= WIND_MAX_MS:
        out["wind_ms"] = round(wind_ms, 2)

    t2m_seen = False
    dpt_seen = False
    pres_seen = False
    last_lead_digit = 0
    while idx < len(rem):
        tok = rem[idx]
        idx += 1
        if tok in ("222", "333", "444", "555") or tok.startswith("222"):
            break
        if tok.upper() == "NIL":
            break
        if len(tok) != 5 or not tok[0].isdigit():
            continue
        lead_num = int(tok[0])
        if lead_num < last_lead_digit:
            break
        if tok[0] == "1" and not t2m_seen:
            t2m_seen = True
            last_lead_digit = 1
            val = _decode_signed_tenths(tok, "1")
            if val is not None:
                if T2M_MIN_C <= val <= T2M_MAX_C:
                    out["t2m_c"] = round(val, 1)
                    out["status"] = "ok"
                else:
                    out["status"] = "out_of_range"
            else:
                out["status"] = "temp_missing_slash"
        elif tok[0] == "2" and not dpt_seen:
            dpt_seen = True
            last_lead_digit = 2
            if tok[1] in ("0", "1"):
                dval = _decode_signed_tenths(tok, "2")
                if dval is not None and (T2M_MIN_C - 20.0) <= dval <= T2M_MAX_C:
                    out["dpt_c"] = round(dval, 1)
        elif tok[0] == "3" and not pres_seen:
            pres_seen = True
            last_lead_digit = 3
            p_digits = tok[1:5]
            if p_digits.isdigit():
                p_raw = int(p_digits) / 10.0
                p_hpa = p_raw + 1000.0 if p_raw < 100.0 else p_raw
                if PRES_MIN_HPA <= p_hpa <= PRES_MAX_HPA:
                    out["station_pressure_hpa"] = round(p_hpa, 1)
        else:
            last_lead_digit = lead_num

    if out["t2m_c"] is None and out["status"] == "no_aaxx":
        out["status"] = "missing_1snttt"

    # Strictly isolated Section 3 333 decoder
    sec3 = decode_fm12_section3_extrema(synop_text, obs_t2m_c=out["t2m_c"])
    out.update(sec3)
    return out


def is_ogimet_rate_limit_or_error(raw_text: str) -> str | None:
    for ln in raw_text.splitlines():
        s = ln.strip()
        if s.startswith("#"):
            low = s.lower()
            if any(pat in low for pat in _OGIMET_ERROR_PATTERNS):
                return s
    return None


WMO5_ACTIVE_2025_2026_OVERRIDES = {
    "52866": "WMO_52866_LOC2",
    "55591": "WMO_55591",
    "56778": "WMO_56778",
}


def remap_active_wmo_station_ids(obs_df: pd.DataFrame) -> pd.DataFrame:
    """Correct post-relocation SYNOP observations without relabeling airport data."""
    out = obs_df.copy()
    if not out.empty:
        active = (
            out["station_id"].eq("WMO_52866")
            & out["obs_source_primary"].eq("OGIMET_SYNOP")
            & (to_utc_ns(out["valid_time_utc"]) >= pd.Timestamp("2024-01-01", tz="UTC"))
        )
        out.loc[active, "station_id"] = WMO5_ACTIVE_2025_2026_OVERRIDES["52866"]
    return out


def load_wmo_and_icao_maps(master_stations_csv: Path) -> tuple[dict[str, str], dict[str, str], tuple[str, ...]]:
    """Build WMO->station_id and ICAO->station_id lookups from read-only `master_stations.csv`."""
    ms = pd.read_csv(master_stations_csv)
    wmo_map: dict[str, str] = {}
    icao_map: dict[str, str] = dict(DEDICATED_AIRPORT_ICAO_MAP)
    for _, row in ms.iterrows():
        sid = str(row["station_id"]).strip()
        wmo5 = _clean_wmo5(row.get("wmo_id"))
        icao = _clean_icao(row.get("icao_id"))
        if wmo5 is not None and wmo5 not in wmo_map:
            wmo_map[wmo5] = sid
        if icao is not None and icao not in icao_map:
            icao_map[icao] = sid
    known = set(ms["station_id"].astype(str).str.strip())
    for wmo, sid in WMO5_ACTIVE_2025_2026_OVERRIDES.items():
        if sid in known:
            wmo_map[wmo] = sid
    primary_icaos = tuple(
        sorted(
            set(DEDICATED_AIRPORT_ICAO_MAP.keys())
            | {ic for ic, st in icao_map.items() if st.startswith("ICAO_")}
            | {"ZLGM", "ZWSH", "ZLJQ", "ZWTN", "VNKT", "VQPR", "VISR"}
        )
    )
    return wmo_map, icao_map, primary_icaos


def normalize_live_obs_v2_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate zero forbidden lead columns and normalize to `LIVE_OBS_V2_SCHEMA`."""
    if df is None or len(df) == 0:
        return empty_df_for_schema(LIVE_OBS_V2_SCHEMA)
    bad = LIVE_OBS_FORBIDDEN_LEAD_COLS.intersection(df.columns)
    if bad:
        raise ValueError(f"live_obs_v2 strictly forbids lead/init columns; found {sorted(bad)}")
    out = df.copy()
    for f in LIVE_OBS_V2_SCHEMA:
        if f.name not in out.columns:
            out[f.name] = pd.NaT if f.name.endswith("_utc") else (np.nan if f.name.endswith(("_c", "_ms", "_hpa")) else None)
    for ts_col in ("valid_time_utc", "obs_first_seen_utc", "obs_reconciled_utc"):
        out[ts_col] = to_utc_ns(out[ts_col])
    if "obs_quality_flag" in out.columns:
        out["obs_quality_flag"] = out["obs_quality_flag"].fillna("pass").astype(str)
    return out[[f.name for f in LIVE_OBS_V2_SCHEMA]]


def decode_section3_on_obs_df(obs_df: pd.DataFrame) -> pd.DataFrame:
    """Populate `obs_tmax_24h_c`, `obs_tmin_24h_c`, `obs_extrema_window_hours`, `obs_extrema_qc_flag` offline."""
    out = normalize_live_obs_v2_df(obs_df).copy()
    if len(out) == 0:
        return out

    tx_list: list[float] = []
    tn_list: list[float] = []
    win_list: list[int | None] = []
    qc_list: list[str] = []

    for _, row in out.iterrows():
        src = str(row["obs_source_primary"])
        raw = row["raw_report"]
        t2 = float(row["obs_t2m_c"]) if pd.notna(row["obs_t2m_c"]) else None
        # Keep already decoded values if present and valid
        if pd.notna(row.get("obs_tmax_24h_c")) or pd.notna(row.get("obs_tmin_24h_c")):
            tx_list.append(float(row["obs_tmax_24h_c"]) if pd.notna(row["obs_tmax_24h_c"]) else np.nan)
            tn_list.append(float(row["obs_tmin_24h_c"]) if pd.notna(row["obs_tmin_24h_c"]) else np.nan)
            win_list.append(int(row["obs_extrema_window_hours"]) if pd.notna(row["obs_extrema_window_hours"]) else 24)
            qc_list.append(str(row["obs_extrema_qc_flag"]) if pd.notna(row["obs_extrema_qc_flag"]) else "pass")
            continue

        if src == "OGIMET_SYNOP" and isinstance(raw, str) and raw.strip():
            d = decode_fm12_section3_extrema(raw, obs_t2m_c=t2)
            tx_list.append(float(d["obs_tmax_24h_c"]) if d["obs_tmax_24h_c"] is not None else np.nan)
            tn_list.append(float(d["obs_tmin_24h_c"]) if d["obs_tmin_24h_c"] is not None else np.nan)
            win_list.append(d["obs_extrema_window_hours"])
            qc_list.append(str(d["obs_extrema_qc_flag"]))
        else:
            tx_list.append(np.nan)
            tn_list.append(np.nan)
            win_list.append(None)
            qc_list.append("no_section_3")

    out["obs_tmax_24h_c"] = tx_list
    out["obs_tmin_24h_c"] = tn_list
    out["obs_extrema_window_hours"] = win_list
    out["obs_extrema_qc_flag"] = qc_list
    return out


def upgrade_legacy_live_obs(
    legacy_obs_path: Path | str,
    output_parquet: Path | str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read-only upgrade of legacy `live_obs.parquet` decoding Section 3 `333` extrema offline (0 HTTP calls)."""
    src_p = Path(legacy_obs_path)
    raw_df = pd.read_parquet(src_p)
    upgraded = remap_active_wmo_station_ids(decode_section3_on_obs_df(raw_df))
    upgraded = merge_live_obs_v2(empty_df_for_schema(LIVE_OBS_V2_SCHEMA), upgraded)

    meta: dict[str, Any] = {
        "source_path": str(src_p),
        "total_rows": int(len(upgraded)),
        "unique_stations": int(upgraded["station_id"].nunique()) if len(upgraded) else 0,
        "synop_rows": int((upgraded["obs_source_primary"] == "OGIMET_SYNOP").sum()),
        "synop_tmax_decoded": int(upgraded["obs_tmax_24h_c"].notna().sum()),
        "synop_tmin_decoded": int(upgraded["obs_tmin_24h_c"].notna().sum()),
        "qc_flag_counts": {
            str(k): int(v) for k, v in upgraded["obs_extrema_qc_flag"].value_counts(dropna=False).items()
        },
        "valid_time_min_utc": format_utc_iso(upgraded["valid_time_utc"].min()) if len(upgraded) else None,
        "valid_time_max_utc": format_utc_iso(upgraded["valid_time_utc"].max()) if len(upgraded) else None,
    }
    if output_parquet is not None:
        w = atomic_write_parquet(upgraded, output_parquet, LIVE_OBS_V2_SCHEMA, sort_by=LIVE_OBS_V2_PK)
        validate_parquet_contract(
            output_parquet,
            LIVE_OBS_V2_SCHEMA,
            primary_key=LIVE_OBS_V2_PK,
            forbidden_cols=tuple(LIVE_OBS_FORBIDDEN_LEAD_COLS),
        )
        meta["output_write"] = w
    return upgraded, meta


def parse_ogimet_getsynop_csv_v2(
    raw_text: str,
    *,
    fetch_utc: pd.Timestamp,
    wmo_to_station_id: Mapping[str, str] | None = None,
    filter_unknown_wmo: bool = True,
) -> pd.DataFrame:
    """Parse Ogimet `getsynop` CSV output into `LIVE_OBS_V2_SCHEMA` including Section 3 `333` Tmax/Tmin."""
    fetch_ts = to_utc_ns(fetch_utc)
    rows: list[dict[str, Any]] = []
    for raw_ln in raw_text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split(",", 6)
        if len(parts) < 7:
            continue
        wmo_raw, yr_s, mo_s, dy_s, hr_s, mn_s, msg = (p.strip() for p in parts)
        if not (wmo_raw.isdigit() and len(wmo_raw) == 5):
            continue
        if wmo_to_station_id is not None:
            sid = wmo_to_station_id.get(wmo_raw)
            if sid is None:
                if filter_unknown_wmo:
                    continue
                sid = f"WMO_{wmo_raw}"
        else:
            sid = f"WMO_{wmo_raw}"
        try:
            valid_ts = pd.Timestamp(
                year=int(yr_s), month=int(mo_s), day=int(dy_s), hour=int(hr_s), minute=int(mn_s), tz="UTC"
            ).as_unit("ns")
        except ValueError:
            continue

        dec = decode_fm12_full_v2(msg)
        if dec["t2m_c"] is None:
            continue
        rows.append(
            {
                "station_id": sid,
                "valid_time_utc": valid_ts,
                "obs_t2m_c": float(dec["t2m_c"]),
                "obs_source_primary": "OGIMET_SYNOP",
                "obs_first_seen_utc": fetch_ts,
                "obs_reconciled_ghcnh_c": math.nan,
                "obs_reconciled_source": None,
                "obs_reconciled_utc": pd.NaT,
                "obs_dpt_c": float(dec["dpt_c"]) if dec["dpt_c"] is not None else math.nan,
                "obs_station_pressure_hpa": (
                    float(dec["station_pressure_hpa"]) if dec["station_pressure_hpa"] is not None else math.nan
                ),
                "obs_wind_ms": float(dec["wind_ms"]) if dec["wind_ms"] is not None else math.nan,
                "obs_quality_flag": "pass",
                "raw_report": msg,
                "obs_tmax_24h_c": float(dec["obs_tmax_24h_c"]) if dec["obs_tmax_24h_c"] is not None else math.nan,
                "obs_tmin_24h_c": float(dec["obs_tmin_24h_c"]) if dec["obs_tmin_24h_c"] is not None else math.nan,
                "obs_extrema_window_hours": dec["obs_extrema_window_hours"],
                "obs_extrema_qc_flag": str(dec["obs_extrema_qc_flag"]),
            }
        )

    if not rows:
        return empty_df_for_schema(LIVE_OBS_V2_SCHEMA)
    df = pd.DataFrame(rows).drop_duplicates(subset=list(LIVE_OBS_V2_PK), keep="last").reset_index(drop=True)
    return normalize_live_obs_v2_df(df)


def parse_awc_metar_json_v2(
    records: Sequence[Mapping[str, Any]],
    *,
    fetch_utc: pd.Timestamp,
    icao_to_station_id: Mapping[str, str],
    top_of_hour_only: bool = True,
) -> pd.DataFrame:
    """Parse AviationWeather.gov METAR JSON records into `LIVE_OBS_V2_SCHEMA`."""
    fetch_ts = to_utc_ns(fetch_utc)
    rows: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        icao = _clean_icao(rec.get("icaoId"))
        if icao is None or icao not in icao_to_station_id:
            continue
        sid = icao_to_station_id[icao]
        raw_rt = rec.get("reportTime")
        valid_ts: pd.Timestamp | None = None
        if raw_rt is not None and str(raw_rt).strip():
            ts_c = to_utc_ns(str(raw_rt))
            if pd.notna(ts_c):
                valid_ts = ts_c
        if valid_ts is None and rec.get("obsTime") is not None:
            try:
                valid_ts = pd.Timestamp(int(rec["obsTime"]), unit="s", tz="UTC").as_unit("ns")
            except (ValueError, TypeError):
                valid_ts = None
        if valid_ts is None:
            continue
        if top_of_hour_only and valid_ts.minute != 0:
            continue

        raw_ob = str(rec.get("rawOb", "") or "")
        t_val: float | None = None
        d_val: float | None = None
        if rec.get("temp") is not None:
            try:
                tv = float(rec["temp"])
                if T2M_MIN_C <= tv <= T2M_MAX_C:
                    t_val = tv
            except (ValueError, TypeError):
                pass
        if rec.get("dewp") is not None:
            try:
                dv = float(rec["dewp"])
                if (T2M_MIN_C - 20.0) <= dv <= T2M_MAX_C:
                    d_val = dv
            except (ValueError, TypeError):
                pass
        if t_val is None and raw_ob:
            m = _METAR_TEMP_RE.search(raw_ob)
            if m:
                t_tok = m.group(1)
                t_c = -float(int(t_tok[1:])) if t_tok.startswith("M") else float(int(t_tok))
                if T2M_MIN_C <= t_c <= T2M_MAX_C:
                    t_val = t_c
        if t_val is None:
            continue

        w_ms = math.nan
        if rec.get("wspd") is not None:
            try:
                w_cand = float(rec["wspd"]) * 0.514444
                if 0.0 <= w_cand <= WIND_MAX_MS:
                    w_ms = round(w_cand, 2)
            except (ValueError, TypeError):
                pass

        rows.append(
            {
                "station_id": sid,
                "valid_time_utc": valid_ts,
                "obs_t2m_c": float(t_val),
                "obs_source_primary": "AWC_METAR",
                "obs_first_seen_utc": fetch_ts,
                "obs_reconciled_ghcnh_c": math.nan,
                "obs_reconciled_source": None,
                "obs_reconciled_utc": pd.NaT,
                "obs_dpt_c": float(d_val) if d_val is not None else math.nan,
                "obs_station_pressure_hpa": math.nan,
                "obs_wind_ms": w_ms,
                "obs_quality_flag": "pass",
                "raw_report": raw_ob,
                "obs_tmax_24h_c": math.nan,
                "obs_tmin_24h_c": math.nan,
                "obs_extrema_window_hours": None,
                "obs_extrema_qc_flag": "no_section_3",
            }
        )
    if not rows:
        return empty_df_for_schema(LIVE_OBS_V2_SCHEMA)
    df = pd.DataFrame(rows).drop_duplicates(subset=list(LIVE_OBS_V2_PK), keep="last").reset_index(drop=True)
    return normalize_live_obs_v2_df(df)


def merge_live_obs_v2(existing_df: pd.DataFrame, incoming_df: pd.DataFrame) -> pd.DataFrame:
    """Preserve first receipt only for the same source, measurements and QC."""
    old = normalize_live_obs_v2_df(existing_df)
    inc = normalize_live_obs_v2_df(incoming_df)
    if len(old) == 0 and len(inc) == 0:
        return empty_df_for_schema(LIVE_OBS_V2_SCHEMA)
    if len(old) == 0:
        comb = inc.copy()
    elif len(inc) == 0:
        comb = old.copy()
    else:
        comb = pd.concat([old, inc], axis=0, ignore_index=True)

    pk = list(LIVE_OBS_V2_PK)
    comb["_prio"] = comb["obs_source_primary"].astype(str).map(OBS_SOURCE_PRIORITY).fillna(99).astype(np.int16)
    comb["_has_ext"] = comb["obs_tmax_24h_c"].notna().astype(np.int8)
    comb["_fs_ns"] = comb["obs_first_seen_utc"].astype("int64")

    # Archival reconciliation is independent of the primary observation.
    rec_rows = comb[comb["obs_reconciled_ghcnh_c"].notna()]
    rec_map = rec_rows.drop_duplicates(subset=pk, keep="last").set_index(pk)[
        ["obs_reconciled_ghcnh_c", "obs_reconciled_source", "obs_reconciled_utc"]
    ] if len(rec_rows) > 0 else None

    comb = comb.sort_values(
        by=[*pk, "_prio", "_has_ext", "_fs_ns"],
        ascending=[True, True, True, False, True],
        kind="mergesort",
    )
    # Within one source and completeness rank, a correction supersedes the
    # previous version. Retain all replays of the current values, in the
    # original priority / extrema / earliest receipt order.
    version_key = [*pk, "obs_source_primary", "_has_ext"]
    repeated = comb.duplicated(version_key, keep=False)
    if repeated.any():
        candidates = comb.loc[repeated]
        latest = candidates.drop_duplicates(version_key, keep="last").set_index(version_key)
        reference = latest.reindex(pd.MultiIndex.from_frame(candidates[version_key]))
        reference.index = candidates.index
        same = np.ones(len(candidates), dtype=bool)
        for col in ("obs_t2m_c", "obs_wind_ms", "obs_tmax_24h_c", "obs_tmin_24h_c",
                    "obs_dpt_c", "obs_station_pressure_hpa"):
            same &= np.isclose(
                candidates[col].to_numpy(dtype=float, na_value=np.nan),
                reference[col].to_numpy(dtype=float, na_value=np.nan),
                atol=1e-9, rtol=0, equal_nan=True,
            )
        for col in ("obs_quality_flag", "obs_extrema_qc_flag"):
            a, b = candidates[col], reference[col]
            same &= (a.eq(b) | (a.isna() & b.isna())).fillna(False).to_numpy(dtype=bool)
        keep = ~repeated
        keep.loc[repeated] = same
        comb = comb.loc[keep]

    # The first matching candidate has the minimum first-seen timestamp.
    dedup = comb.drop_duplicates(subset=pk, keep="first").copy()
    pk_idx = pd.MultiIndex.from_frame(dedup[pk])

    if rec_map is not None and len(rec_map) > 0:
        reidx_rec = rec_map.reindex(pk_idx)
        need_rec = dedup["obs_reconciled_ghcnh_c"].isna().to_numpy() & reidx_rec["obs_reconciled_ghcnh_c"].notna().to_numpy()
        if bool(np.any(need_rec)):
            for c in ("obs_reconciled_ghcnh_c", "obs_reconciled_source", "obs_reconciled_utc"):
                dedup.loc[need_rec, c] = reidx_rec[c].to_numpy()[need_rec]

    dedup = dedup.drop(columns=["_prio", "_has_ext", "_fs_ns"]).sort_values(pk, kind="mergesort").reset_index(drop=True)
    return normalize_live_obs_v2_df(dedup)


def fetch_ogimet_synop_delta(
    begin_utc: pd.Timestamp | str,
    end_utc: pd.Timestamp | str,
    *,
    wmo_to_station_id: Mapping[str, str],
    blocks: Sequence[str] = OGIMET_TP_BLOCKS,
    spacing_sec: float = DEFAULT_OGIMET_SPACING_SEC,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Polite 5-block Ogimet `getsynop` delta fetch (`>= 4.5s` spacing, graceful on quota limit)."""
    b_ts = to_utc_ns(begin_utc)
    e_ts = to_utc_ns(end_utc)
    b_str = b_ts.strftime("%Y%m%d%H%M")
    e_str = e_ts.strftime("%Y%m%d%H%M")

    own_sess = session is None
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=2)
    parts: list[pd.DataFrame] = []
    block_logs: list[dict[str, Any]] = []
    rate_limited = False

    try:
        for i, blk in enumerate(blocks):
            if i > 0 and spacing_sec > 0:
                time.sleep(float(spacing_sec))
            params = {"block": str(blk), "begin": b_str, "end": e_str, "header": "no"}
            rec = request_with_retry(
                sess,
                "GET",
                OGIMET_GETSYNOP_URL,
                params=params,
                timeout=(12.0, 30.0),
                max_attempts=2,
            )
            if rec.error_reason != "ok":
                block_logs.append({"block": str(blk), "status": rec.error_reason, "http": rec.status_code, "rows": 0})
                if rec.status_code == 429:
                    rate_limited = True
                    break
                continue
            text = rec.content.decode("utf-8", errors="replace")
            err_ln = is_ogimet_rate_limit_or_error(text)
            if err_ln is not None:
                rate_limited = True
                block_logs.append({"block": str(blk), "status": "ogimet_quota_or_error", "detail": err_ln, "rows": 0})
                break
            parsed = parse_ogimet_getsynop_csv_v2(
                text,
                fetch_utc=rec.wall_clock_seen_utc,
                wmo_to_station_id=wmo_to_station_id,
                filter_unknown_wmo=True,
            )
            parts.append(parsed)
            block_logs.append({"block": str(blk), "status": "ok", "http": rec.status_code, "rows": int(len(parsed))})
    finally:
        if own_sess:
            sess.close()

    df_out = pd.concat(parts, axis=0, ignore_index=True) if parts else empty_df_for_schema(LIVE_OBS_V2_SCHEMA)
    if len(df_out) > 0:
        df_out = merge_live_obs_v2(empty_df_for_schema(LIVE_OBS_V2_SCHEMA), df_out)
    return df_out, {
        "begin_utc": format_utc_iso(b_ts),
        "end_utc": format_utc_iso(e_ts),
        "blocks_queried": len(block_logs),
        "rate_limited": rate_limited,
        "rows_fetched": int(len(df_out)),
        "blocks": block_logs,
    }


def fetch_awc_metar_v2(
    *,
    icao_to_station_id: Mapping[str, str],
    icaos: Sequence[str],
    hours: int = 48,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch recent METARs from AviationWeather.gov API."""
    own_sess = session is None
    sess = session or build_http_session(ipv4_only=False, pool_maxsize=2)
    try:
        params = {"ids": ",".join(sorted(set(icaos))), "format": "json", "hours": str(int(hours))}
        rec = request_with_retry(sess, "GET", AWC_METAR_API_URL, params=params, timeout=(12.0, 30.0), max_attempts=2)
        if rec.error_reason != "ok" or not rec.content:
            return empty_df_for_schema(LIVE_OBS_V2_SCHEMA), {
                "status": rec.error_reason,
                "http": rec.status_code,
                "rows_fetched": 0,
            }
        payload = json.loads(rec.content.decode("utf-8", errors="replace"))
        recs = payload if isinstance(payload, list) else []
        df = parse_awc_metar_json_v2(recs, fetch_utc=rec.wall_clock_seen_utc, icao_to_station_id=icao_to_station_id)
        return df, {"status": "ok", "http": rec.status_code, "rows_fetched": int(len(df))}
    except Exception as exc:
        return empty_df_for_schema(LIVE_OBS_V2_SCHEMA), {"status": f"error:{exc}", "rows_fetched": 0}
    finally:
        if own_sess:
            sess.close()


def collect_live_obs_v2(
    *,
    paths: PathConfig | None = None,
    begin_utc: pd.Timestamp | str | None = None,
    end_utc: pd.Timestamp | str | None = None,
    fetch_ogimet: bool = True,
    fetch_metar: bool = True,
    ogimet_spacing_sec: float = DEFAULT_OGIMET_SPACING_SEC,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build or update `live_obs_v2.parquet` (upgrading legacy read-only seed if first run + polite live delta)."""
    cfg = paths or resolve_paths()
    out_path = assert_safe_v2_output_path(cfg.live_obs_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load existing live_obs_v2 OR seed from read-only legacy live_obs.parquet
    seed_meta: dict[str, Any] = {"seeded_from_legacy": False}
    if out_path.is_file():
        base_df = decode_section3_on_obs_df(pd.read_parquet(out_path))
    elif cfg.legacy_live_obs_parquet is not None and cfg.legacy_live_obs_parquet.is_file():
        base_df, seed_meta = upgrade_legacy_live_obs(cfg.legacy_live_obs_parquet)
        seed_meta["seeded_from_legacy"] = True
    else:
        base_df = empty_df_for_schema(LIVE_OBS_V2_SCHEMA)

    wmo_map, icao_map, primary_icaos = load_wmo_and_icao_maps(cfg.master_stations_csv)

    now = utc_now()
    e_ts = to_utc_ns(end_utc) if end_utc is not None else now
    if begin_utc is not None:
        b_ts = to_utc_ns(begin_utc)
    elif len(base_df) > 0:
        b_ts = pd.Timestamp(base_df["valid_time_utc"].max()).as_unit("ns")
    else:
        b_ts = pd.Timestamp(e_ts - pd.Timedelta(hours=72)).as_unit("ns")

    incoming_parts: list[pd.DataFrame] = []
    ogimet_meta: dict[str, Any] = {"skipped": not fetch_ogimet}
    metar_meta: dict[str, Any] = {"skipped": not fetch_metar}

    if fetch_ogimet and b_ts < e_ts:
        og_df, ogimet_meta = fetch_ogimet_synop_delta(
            b_ts,
            e_ts,
            wmo_to_station_id=wmo_map,
            blocks=OGIMET_TP_BLOCKS,
            spacing_sec=ogimet_spacing_sec,
        )
        if len(og_df) > 0:
            incoming_parts.append(og_df)

    if fetch_metar:
        hrs = max(12, min(192, int(math.ceil((e_ts - b_ts).total_seconds() / 3600.0)) + 6))
        mt_df, metar_meta = fetch_awc_metar_v2(
            icao_to_station_id=icao_map,
            icaos=primary_icaos,
            hours=hrs,
        )
        if len(mt_df) > 0:
            incoming_parts.append(mt_df)

    inc_all = pd.concat(incoming_parts, axis=0, ignore_index=True) if incoming_parts else empty_df_for_schema(LIVE_OBS_V2_SCHEMA)
    merged = merge_live_obs_v2(remap_active_wmo_station_ids(base_df), remap_active_wmo_station_ids(inc_all))

    write_info = atomic_write_parquet(merged, out_path, LIVE_OBS_V2_SCHEMA, sort_by=LIVE_OBS_V2_PK)
    contract = validate_parquet_contract(
        out_path,
        LIVE_OBS_V2_SCHEMA,
        primary_key=LIVE_OBS_V2_PK,
        forbidden_cols=tuple(LIVE_OBS_FORBIDDEN_LEAD_COLS),
    )

    report = {
        "output_path": str(out_path),
        "write_info": write_info,
        "contract": contract,
        "seed_meta": seed_meta,
        "ogimet_meta": ogimet_meta,
        "metar_meta": metar_meta,
        "total_rows": int(len(merged)),
        "unique_stations": int(merged["station_id"].nunique()) if len(merged) else 0,
        "synop_rows": int((merged["obs_source_primary"] == "OGIMET_SYNOP").sum()) if len(merged) else 0,
        "metar_rows": int((merged["obs_source_primary"] == "AWC_METAR").sum()) if len(merged) else 0,
        "tmax_decoded_rows": int(merged["obs_tmax_24h_c"].notna().sum()) if len(merged) else 0,
        "tmin_decoded_rows": int(merged["obs_tmin_24h_c"].notna().sum()) if len(merged) else 0,
        "valid_time_min_utc": format_utc_iso(merged["valid_time_utc"].min()) if len(merged) else None,
        "valid_time_max_utc": format_utc_iso(merged["valid_time_utc"].max()) if len(merged) else None,
    }
    return merged, report
