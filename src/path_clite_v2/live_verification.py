"""Feature F14: Rolling Live Verification Scorer (`live_verification.py`) for Path C-Lite v2.

Core invariants:
1. Calls `verify_ledger_chain(..., verify_parquet_contents=True, raise_on_error=True)` BEFORE scoring
   any snapshot — tampered ledgers or snapshots fail fast immediately!
2. Loads immutable snapshots exclusively from verified `ledger_chain.jsonl` entries.
3. Validates `live_obs_v2.parquet` (0 forbidden lead cols, 0 duplicate `(station_id, valid_time_utc)` PKs)
   and strictly gates `valid_time_utc <= obs_cutoff_utc`.
4. For `prospective_strict`: additionally enforces `forecast_valid_time_utc > cutoff_utc` AND
   `shadow_forecast_issued_utc < forecast_valid_time_utc`.
5. Strictly stratifies by `(cutoff_mode, cutoff_channel, target_var, init_hour, cohort, lead_bucket)`
   (NEVER pooling `prospective_strict` with `retroactive_catchup_audit`, NEVER pooling `fast` with `full`!)
   and separates `official_and_tp07` vs `class4_third_party_dem_ref_segregated`.
6. Delegates all metrics & bootstrap CIs to `tp07_eval.common.scoring_utils` (`assert_common_intersection`,
   `cell_weighted_metrics`, `paired_bootstrap_ci` with `bootstrap_ci_defined=False`, `ci_lo/ci_hi=None`
   when `n_iso_weeks < 2`).
7. Emits primary scores, separate TP-0.8 paired scores and `verification/live_verification_summary.json`
   including an honest `calendar_coverage_audit` (`target_8_week_end_utc = "2027-02-19T00:00:00Z"`).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.common.constants import (
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    HOLDOUT_9_IDS,
    TIBET_WINTER_4_IDS,
)
from tp07_eval.common.config import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, BOOTSTRAP_WEEK_FREQ
from tp07_eval.common.scoring_utils import (
    assert_common_intersection,
    cell_weighted_metrics,
    paired_bootstrap_ci,
)

from path_clite_v2.ledger import LEDGER_V1, LedgerVerificationResult, verify_ledger_chain
from path_clite_v2.schemas import (
    LIVE_OBS_FORBIDDEN_LEAD_COLS,
    LIVE_OBS_V2_PK,
    MOSMIX_24_EXACT_WMO_IDS,
    PathConfig,
    assert_safe_v2_output_path,
    atomic_write_csv,
    atomic_write_json,
    format_utc_iso,
    json_sanitize,
    load_v2_stations,
    resolve_paths,
    to_utc_ns,
    utc_now,
)

BENCHMARK_SECTION_OFFICIAL: Final[str] = "official_and_tp07"
BENCHMARK_SECTION_CLASS4: Final[str] = "class4_third_party_dem_ref_segregated"
BENCHMARK_SECTION_DISPLAY_NAMES: Final[dict[str, str]] = {
    BENCHMARK_SECTION_OFFICIAL: "Official + TP-0.7/0.8/0.8.5",
    BENCHMARK_SECTION_CLASS4: "Class-4 Third-Party DEM Ref (Segregated)",
}

TARGET_TO_OBS_COL: Final[dict[str, str]] = {
    "t2m_c": "obs_t2m_c",
    "wind10m_ms": "obs_wind_ms",
    "tmax_24h_c": "obs_tmax_24h_c",
    "tmin_24h_c": "obs_tmin_24h_c",
}

LEAD_BUCKETS_V2: Final[dict[str, tuple[int, ...]]] = {
    "all_leads": (6, 12, 18, 24, 36, 48, 60, 72, 84, 120, 168),
    "canonical_v21_all_leads": (6, 12, 24, 48, 72, 120, 168),
    "short_6_24h": (6, 12, 18, 24),
    "app_6_18h": (6, 18),
    "medium_48_72h": (48, 72),
    "medium_36_84h": (36, 48, 60, 72, 84),
    "extrema_00z_24_72h": (24, 48, 72),
    "extrema_12z_36_84h": (36, 60, 84),
    "extended_120_168h": (120, 168),
}

PAIRED_GENERATION_COMPARISONS: Final[tuple[tuple[str, str, str], ...]] = (
    ("tp08_t2m_core_00z_24_72", "tp07_round1", "t2m_c"),
    ("tp08_t2m_ext_12_168", "tp07_ext_t2m", "t2m_c"),
    ("tp08_t2m_app_6_18_g1", "tp07_ext_t2m", "t2m_c"),
    ("tp08_tmax_official", "raw_noaa_gfs", "tmax_24h_c"),
    ("tp08_tmax_official", "raw_ecmwf_ifs_hres", "tmax_24h_c"),
    ("tp08_tmin_official", "raw_noaa_gfs", "tmin_24h_c"),
    ("tp08_tmin_official", "raw_ecmwf_ifs_hres", "tmin_24h_c"),
    ("tp08_wind10m", "eqw_big3_wind", "wind10m_ms"),
    ("tp08_wind10m", "raw_ecmwf_aifs_single", "wind10m_ms"),
)

TARGET_8_WEEK_START_UTC: Final[str] = "2026-12-25T00:00:00Z"
TARGET_8_WEEK_END_UTC: Final[str] = "2027-02-19T00:00:00Z"


def _is_class4_tag(model_tag: str, provenance_class: str | None) -> bool:
    tag = str(model_tag)
    return tag.startswith("ref_class4_") or "class4" in str(provenance_class or "").lower()


def _validate_and_filter_obs(
    obs_df: pd.DataFrame, obs_cutoff_ts: pd.Timestamp, *, enforce_first_seen_asof: bool = True,
) -> pd.DataFrame:
    bad = LIVE_OBS_FORBIDDEN_LEAD_COLS.intersection(obs_df.columns)
    if bad:
        raise ValueError(f"live_obs_v2 contains forbidden lead columns: {sorted(bad)}")
    if len(obs_df) == 0:
        return obs_df.copy()
    out = obs_df.copy()
    out["station_id"] = out["station_id"].astype(str)
    out["valid_time_utc"] = to_utc_ns(out["valid_time_utc"])
    dup_n = int(out.duplicated(subset=list(LIVE_OBS_V2_PK)).sum())
    if dup_n > 0:
        raise ValueError(f"live_obs_v2 has {dup_n} duplicate (station_id, valid_time_utc) PK rows")
    cutoff = to_utc_ns(obs_cutoff_ts)
    eligible = out["valid_time_utc"].notna() & (out["valid_time_utc"] <= cutoff)
    if enforce_first_seen_asof:
        if "obs_first_seen_utc" not in out:
            return out.iloc[:0].copy()
        seen = to_utc_ns(out["obs_first_seen_utc"])
        out["obs_first_seen_utc"] = seen
        eligible &= seen.notna() & (seen <= cutoff)
    out = out.loc[eligible].copy().reset_index(drop=True)
    if any(col.startswith("obs_reconciled_") for col in out.columns):
        # A later archive match has its own arrival time, independent of the
        # original observation. An undated match cannot be used as of cutoff.
        rec_ts = to_utc_ns(out["obs_reconciled_utc"]) if "obs_reconciled_utc" in out else pd.Series(
            pd.NaT, index=out.index, dtype="datetime64[ns, UTC]",
        )
        hidden = rec_ts.isna() | (rec_ts > cutoff)
        out["obs_reconciled_utc"] = rec_ts.mask(hidden)
        values = out.get("obs_reconciled_ghcnh_c", pd.Series(np.nan, index=out.index))
        out["obs_reconciled_ghcnh_c"] = values.mask(hidden, np.nan)
        source = out.get("obs_reconciled_source", pd.Series(index=out.index, dtype=object))
        out["obs_reconciled_source"] = source.astype(object).mask(hidden, None)
    return out


def _select_baseline_tag(available_tags: Sequence[str], target_var: str | None = None) -> str:
    preferred = [
        "raw_ecmwf_aifs_single",
        "fair_cal_aifs",
        "raw_noaa_gfs",
        "raw_ecmwf_ifs_hres",
        "raw_dwd_icon_global",
        "dwd_mosmix",
    ]
    avail_set = set(available_tags)
    for p in preferred:
        if p in avail_set:
            return p

    def priority(tag: str) -> tuple[int, str]:
        if tag.startswith(("tp08_", "tp085_")):
            return (3, tag)
        if tag.startswith("tp07"):
            return (2, tag)
        if tag.startswith(("raw_", "ecmwf_", "naefs_", "fair_cal_")) or tag in {
            "adapt_lapse", "fixed_cal", "eqw_big3_wind",
        }:
            return (0, tag)
        return (1, tag)

    return min(avail_set, key=priority)


class _StratumArrayPack:
    """Compact pre-extracted NumPy column pack for a `(cutoff_mode, cutoff_channel, target_var)` panel."""

    __slots__ = (
        "n_rows",
        "obs",
        "pred",
        "slot_id",
        "slot3_id",
        "tag_code",
        "uniq_tags",
        "is_official",
        "prov_code",
        "uniq_prov",
        "em_code",
        "uniq_em",
        "dn_code",
        "uniq_dn",
        "init_hr",
        "lead",
        "is_class4",
        "n_slots",
        "slot_stns",
        "slot_stn_code",
        "slot_cell_rank",
        "slot_init_ns",
        "slot_lead",
        "slot_week_id",
        "slot_key_lines",
        "cohort_masks",
    )

    def __init__(
        self,
        df: pd.DataFrame,
        obs_col: str,
        cohort_sets: dict[str, set[str]] | None = None,
    ) -> None:
        obs_raw = pd.to_numeric(df[obs_col], errors="coerce").to_numpy(dtype=np.float64)
        pred_raw = pd.to_numeric(df["pred_value"], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(obs_raw) & np.isfinite(pred_raw)
        sub = df.loc[fin]
        self.n_rows = int(len(sub))
        self.obs = obs_raw[fin]
        self.pred = pred_raw[fin]

        if self.n_rows == 0:
            empty_i = np.empty(0, dtype=np.int64)
            empty_b = np.empty(0, dtype=bool)
            self.slot_id = empty_i
            self.slot3_id = empty_i
            self.tag_code = empty_i
            self.uniq_tags: list[str] = []
            self.is_official = empty_b
            self.prov_code = empty_i
            self.uniq_prov: list[str] = []
            self.em_code = empty_i
            self.uniq_em: list[str] = []
            self.dn_code = empty_i
            self.uniq_dn: list[str] = []
            self.init_hr = np.empty(0, dtype=np.int32)
            self.lead = empty_i
            self.is_class4 = empty_b
            self.n_slots = 0
            self.slot_stns: list[str] = []
            self.slot_stn_code = empty_i
            self.slot_cell_rank = empty_i
            self.slot_init_ns = empty_i
            self.slot_lead = empty_i
            self.slot_week_id = empty_i
            self.slot_key_lines: list[str] = []
            self.cohort_masks: dict[str, np.ndarray] = {}
            return

        init_ts = to_utc_ns(sub["forecast_init_time_utc"])
        valid_ts = to_utc_ns(sub["forecast_valid_time_utc"])
        init_ns = init_ts.astype("int64").to_numpy()
        valid_ns = valid_ts.astype("int64").to_numpy()
        lead_arr = pd.to_numeric(sub["forecast_lead_hours"]).to_numpy(dtype=np.int64)
        self.lead = lead_arr
        self.init_hr = init_ts.dt.hour.to_numpy(dtype=np.int32)

        stn_codes_raw, uniq_stn_idx = pd.factorize(sub["station_id"].astype(str), sort=True)
        uniq_stns = [str(s) for s in uniq_stn_idx.tolist()]
        stn_codes_raw = stn_codes_raw.astype(np.int64)

        wk_codes, _ = pd.factorize(init_ts.dt.tz_localize(None).dt.to_period(BOOTSTRAP_WEEK_FREQ), sort=False)
        wk_codes = wk_codes.astype(np.int64)

        # Canonical lexicographically sorted 4-tuple slot_id = (station_id, init_ns, lead, valid_ns)
        # and 3-tuple slot3_id = (station_id, init_ns, lead) computed ONCE for the entire panel!
        slot4_mi = pd.MultiIndex.from_arrays([stn_codes_raw, init_ns, lead_arr, valid_ns])
        s4_code, s4_uniq = pd.factorize(slot4_mi, sort=True)
        self.slot_id = s4_code.astype(np.int64)
        self.n_slots = int(len(s4_uniq))

        slot3_mi = pd.MultiIndex.from_arrays([stn_codes_raw, init_ns, lead_arr])
        s3_code, _ = pd.factorize(slot3_mi, sort=False)
        self.slot3_id = s3_code.astype(np.int64)

        u_stn_c = s4_uniq.get_level_values(0).to_numpy(dtype=np.int64)
        u_init_ns = s4_uniq.get_level_values(1).to_numpy(dtype=np.int64)
        u_lead = s4_uniq.get_level_values(2).to_numpy(dtype=np.int64)

        self.slot_stn_code = u_stn_c
        self.slot_stns = [uniq_stns[int(c)] for c in u_stn_c.tolist()]
        self.slot_init_ns = u_init_ns
        self.slot_lead = u_lead

        # Map each slot to its ISO week code via first row referencing that slot
        slot_wk = np.empty(self.n_slots, dtype=np.int64)
        slot_wk[self.slot_id] = wk_codes
        self.slot_week_id = slot_wk

        # Lexicographical (station_id, lead) cell rank matching tp07.eval.scoring._cells(..., sort=True)
        cell_mi = pd.MultiIndex.from_arrays([u_stn_c, u_lead])
        c_rank, _ = pd.factorize(cell_mi, sort=True)
        self.slot_cell_rank = c_rank.astype(np.int64)

        # Pre-format canonical slot_set_sha256 lines ONCE per unique slot (already sorted by (stn, init_ns, lead)!)
        self.slot_key_lines = [
            f"{s}|{ins}|{ld}"
            for s, ins, ld in zip(self.slot_stns, u_init_ns.tolist(), u_lead.tolist())
        ]

        t_codes, t_uniq = pd.factorize(sub["model_tag"].astype(str), sort=True)
        self.tag_code = t_codes.astype(np.int64)
        self.uniq_tags = [str(x) for x in t_uniq.tolist()]

        self.is_official = sub["is_official_agency"].fillna(False).to_numpy(dtype=bool)
        p_codes, p_uniq = pd.factorize(sub["provenance_class"].astype(str), sort=False)
        self.prov_code = p_codes.astype(np.int64)
        self.uniq_prov = [str(x) for x in p_uniq.tolist()]

        em_c, em_u = pd.factorize(sub["extrema_method"], sort=False, use_na_sentinel=True)
        self.em_code = em_c.astype(np.int64)
        self.uniq_em = [str(x) for x in em_u.tolist()]

        dn_c, dn_u = pd.factorize(sub["domain_note"], sort=False, use_na_sentinel=True)
        self.dn_code = dn_c.astype(np.int64)
        self.uniq_dn = [str(x) for x in dn_u.tolist()]

        self.is_class4 = np.fromiter(
            (_is_class4_tag(tag, prov) for tag, prov in zip(sub["model_tag"], sub["provenance_class"])),
            dtype=bool, count=self.n_rows,
        )

        self.cohort_masks = {}
        if cohort_sets is not None:
            for cname, cset in cohort_sets.items():
                if cname == "all_verified":
                    self.cohort_masks[cname] = np.ones(self.n_rows, dtype=bool)
                else:
                    allowed = np.asarray([s in cset for s in uniq_stns], dtype=bool)
                    self.cohort_masks[cname] = allowed[stn_codes_raw]


def _score_stratum_arrays(
    pack: _StratumArrayPack,
    row_idx: np.ndarray,
    *,
    obs_col: str,
    cutoff_mode: str,
    cutoff_channel: str,
    target_var: str,
    init_hour_label: str,
    cohort_name: str,
    lead_bucket: str,
    benchmark_section: str,
    baseline_tag: str,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    scored_slot_init_ns_out: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Pure-NumPy vectorized stratum scorer (0 DataFrame copies, cached slot SHA-256, batched bootstrap)."""
    if row_idx.size == 0:
        return []

    s_tag = pack.tag_code[row_idx]
    order_t = np.argsort(s_tag, kind="mergesort")
    sorted_idx = row_idx[order_t]
    sorted_tag = s_tag[order_t]
    uniq_t, split_starts = np.unique(sorted_tag, return_index=True)
    split_ends = np.r_[split_starts[1:], sorted_tag.size]

    tag_slices: dict[str, np.ndarray] = {
        pack.uniq_tags[int(tc)]: sorted_idx[int(st):int(en)]
        for tc, st, en in zip(uniq_t.tolist(), split_starts.tolist(), split_ends.tolist())
    }
    if baseline_tag not in tag_slices:
        return []

    def _dedup_sorted_slots(r_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sl = pack.slot_id[r_idx]
        ord_s = np.argsort(sl, kind="mergesort")
        r_s = r_idx[ord_s]
        sl_s = sl[ord_s]
        if sl_s.size > 1 and bool(np.any(sl_s[1:] == sl_s[:-1])):
            keep = np.r_[True, sl_s[1:] != sl_s[:-1]]
            r_s = r_s[keep]
            sl_s = sl_s[keep]
        return sl_s, r_s

    b_slots, b_rows = _dedup_sorted_slots(tag_slices[baseline_tag])
    n_base = int(b_slots.size)
    if n_base == 0:
        return []

    # Verify zero duplicate canonical 3-tuple (station, init, lead) keys in baseline
    b_s3 = pack.slot3_id[b_rows]
    if np.unique(b_s3).size != n_base:
        raise ValueError(f"Duplicate canonical slot keys in baseline {baseline_tag!r}")

    b_obs = pack.obs[b_rows]
    b_pred = pack.pred[b_rows]

    # Dense O(1) slot_id -> baseline-position lookup (pack.n_slots is small: ~2k-50k)
    slot_to_bpos = np.full(pack.n_slots, -1, dtype=np.int32)
    slot_to_bpos[b_slots] = np.arange(n_base, dtype=np.int32)

    slot_cache: dict[
        bytes,
        tuple[int, int, int, int, int, str, np.ndarray, np.ndarray, float],
    ] = {}

    def _get_slot_summary(
        m_slots: np.ndarray,
        b_pos: np.ndarray,
    ) -> tuple[int, int, int, int, int, str, np.ndarray, np.ndarray, float]:
        key = m_slots.tobytes()
        cached = slot_cache.get(key)
        if cached is not None:
            return cached
        n_rows = int(m_slots.size)
        n_stations = int(np.unique(pack.slot_stn_code[m_slots]).size)
        uniq_c, cell_code = np.unique(pack.slot_cell_rank[m_slots], return_inverse=True)
        n_cells = int(uniq_c.size)
        cell_n_f = np.bincount(cell_code, minlength=n_cells).astype(np.float64)
        cycles = np.unique(pack.slot_init_ns[m_slots])
        n_cycles = int(cycles.size)
        if scored_slot_init_ns_out is not None and cutoff_mode == "prospective_strict":
            scored_slot_init_ns_out.update(cycles.tolist())
        n_weeks = int(np.unique(pack.slot_week_id[m_slots]).size)
        payload = "\n".join(pack.slot_key_lines[i] for i in m_slots.tolist()).encode("utf-8")
        slot_sha = hashlib.sha256(payload).hexdigest()
        b_abs = np.abs(b_pred[b_pos] - b_obs[b_pos])
        base_cell_mae = float((np.bincount(cell_code, weights=b_abs, minlength=n_cells) / cell_n_f).mean())
        summary = (n_rows, n_stations, n_cells, n_cycles, n_weeks, slot_sha, cell_code, cell_n_f, base_cell_mae)
        slot_cache[key] = summary
        return summary

    results: list[dict[str, Any]] = []
    boot_batches: dict[bytes, tuple[np.ndarray, np.ndarray, list[tuple[int, np.ndarray]]]] = {}
    all_bpos = np.arange(n_base, dtype=np.int32)

    for tag, t_rows in tag_slices.items():
        # The official baseline supplies the intersection for Class-4 but
        # must not emit a second score or contribute its unmatched cycles.
        if benchmark_section == BENCHMARK_SECTION_CLASS4 and not pack.is_class4[t_rows[0]]:
            continue
        if tag == baseline_tag:
            m_slots = b_slots
            b_pos = all_bpos
            c_rows = b_rows
            cand_pred = b_pred
        else:
            c_slots, c_r = _dedup_sorted_slots(t_rows)
            if c_slots.size == 0:
                continue
            mapped = slot_to_bpos[c_slots]
            hit = mapped >= 0
            if not bool(np.any(hit)):
                continue
            # c_slots is already sorted ascending, so matched m_slots & b_pos are already sorted ascending!
            m_slots = c_slots[hit]
            b_pos = mapped[hit]
            c_rows = c_r[hit]
            c_obs = pack.obs[c_rows]
            if bool(np.any(np.abs(c_obs - b_obs[b_pos]) > 1e-12)):
                raise ValueError(f"Observation mismatch on matched intersection for {tag!r} vs {baseline_tag!r}")
            cand_pred = pack.pred[c_rows]

        n_rows, n_stations, n_cells, n_cycles, n_weeks, slot_sha, cell_code, cell_n_f, base_cell_mae = _get_slot_summary(
            m_slots, b_pos
        )
        inter_id = f"{cutoff_mode}|{cutoff_channel}|{target_var}|{init_hour_label}|{cohort_name}|{lead_bucket}|{benchmark_section}|{tag}_vs_{baseline_tag}"

        y_obs = b_obs[b_pos]
        err = cand_pred - y_obs
        abs_err = np.abs(err)
        sq_err = err * err
        cand_cell_mae = float((np.bincount(cell_code, weights=abs_err, minlength=n_cells) / cell_n_f).mean())
        cand_cell_bias = float((np.bincount(cell_code, weights=err, minlength=n_cells) / cell_n_f).mean())
        cand_cell_rmse = float(np.sqrt(np.bincount(cell_code, weights=sq_err, minlength=n_cells) / cell_n_f).mean())
        cand_row_mae = float(abs_err.mean())
        diff_vs_base = float(base_cell_mae - cand_cell_mae)

        ci_defined = False
        ci_lo: float | None = None
        ci_hi: float | None = None
        ci_reason: str | None = None
        sig_imp = False
        sig_deg = False

        if tag == baseline_tag:
            ci_reason = "self_baseline"
        elif n_weeks < 2:
            ci_reason = f"n_weeks < 2 (weeks={n_weeks})"
        else:
            bkey = m_slots.tobytes()
            if bkey not in boot_batches:
                boot_batches[bkey] = (m_slots, b_pos, [])
            boot_batches[bkey][2].append((len(results), cand_pred))

        pearson_r: float | None = None
        strong_n = 0
        strong_mae: float | None = None
        strong_bias: float | None = None
        if target_var == "wind10m_ms":
            if n_rows >= 2 and float(np.std(y_obs)) > 1e-12 and float(np.std(cand_pred)) > 1e-12:
                pearson_r = float(np.corrcoef(y_obs, cand_pred)[0, 1])
            sw = y_obs >= 6.0
            strong_n = int(np.sum(sw))
            if strong_n >= 1:
                err_sw = cand_pred[sw] - y_obs[sw]
                strong_mae = float(np.mean(np.abs(err_sw)))
                strong_bias = float(np.mean(err_sw))

        em_u = np.unique(pack.em_code[c_rows])
        ext_methods = sorted(pack.uniq_em[k] for k in em_u.tolist() if k >= 0)
        dn_u = np.unique(pack.dn_code[c_rows])
        dom_notes = sorted(pack.uniq_dn[k] for k in dn_u.tolist() if k >= 0)
        first_r = int(c_rows[0])
        is_off_val = bool(pack.is_official[first_r])
        prov_val = pack.uniq_prov[int(pack.prov_code[first_r])]

        results.append(
            {
                "cutoff_mode": cutoff_mode,
                "cutoff_channel": cutoff_channel,
                "benchmark_section": benchmark_section,
                "target_var": target_var,
                "init_hour": init_hour_label,
                "cohort": cohort_name,
                "lead_bucket": lead_bucket,
                "model_tag": tag,
                "baseline_tag": baseline_tag,
                "is_official_agency": is_off_val,
                "provenance_class": prov_val,
                "extrema_method": ",".join(ext_methods) if ext_methods else None,
                "domain_note": ",".join(dom_notes) if dom_notes else None,
                "n_rows": n_rows,
                "n_stations": n_stations,
                "n_cells": n_cells,
                "n_cycles": n_cycles,
                "n_weeks": n_weeks,
                "cell_mae": cand_cell_mae,
                "cell_rmse": cand_cell_rmse,
                "cell_bias": cand_cell_bias,
                "row_mae": cand_row_mae,
                "baseline_cell_mae": base_cell_mae,
                "mae_gain_vs_baseline": diff_vs_base,
                "bootstrap_ci_defined": bool(ci_defined),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "ci_undefined_reason": ci_reason,
                "significant_improvement": bool(sig_imp),
                "significant_degradation": bool(sig_deg),
                "wind_pearson_r": pearson_r,
                "wind_strong_ge6_n": strong_n if target_var == "wind10m_ms" else None,
                "wind_strong_ge6_mae": strong_mae,
                "wind_strong_ge6_bias": strong_bias,
                "intersection_id": inter_id,
                "slot_set_sha256": slot_sha,
            }
        )

    # Batched multi-week Dirichlet bootstrap delegation to paired_bootstrap_ci (100% RNG-identical!)
    for m_slots, b_pos, cand_items in boot_batches.values():
        boot_dict: dict[str, Any] = {
            "station_id": [pack.slot_stns[i] for i in m_slots.tolist()],
            "forecast_init_time_utc": pd.to_datetime(pack.slot_init_ns[m_slots], unit="ns", utc=True),
            "forecast_lead_hours": pack.slot_lead[m_slots],
            obs_col: b_obs[b_pos],
            "_base_pred": b_pred[b_pos],
        }
        cand_col_names: list[str] = []
        for res_i, cpred in cand_items:
            cname = f"_cand_{res_i}"
            boot_dict[cname] = cpred
            cand_col_names.append(cname)
        boot_df = pd.DataFrame(boot_dict)
        boot_out = paired_bootstrap_ci(
            boot_df,
            "_base_pred",
            cand_col_names,
            obs_col=obs_col,
            station_col="station_id",
            lead_col="forecast_lead_hours",
            init_col="forecast_init_time_utc",
            draws=int(draws),
            seed=int(seed),
            week_freq=BOOTSTRAP_WEEK_FREQ,
            weighting="cell",
        )
        for (res_i, _cpred), cname in zip(cand_items, cand_col_names):
            b_ent = boot_out[cname]
            c_def = bool(b_ent["ci_defined"])
            results[res_i]["bootstrap_ci_defined"] = c_def
            results[res_i]["ci_lo"] = float(b_ent["ci_lo"]) if (c_def and b_ent["ci_lo"] is not None) else None
            results[res_i]["ci_hi"] = float(b_ent["ci_hi"]) if (c_def and b_ent["ci_hi"] is not None) else None
            results[res_i]["ci_undefined_reason"] = b_ent["ci_undefined_reason"]
            results[res_i]["significant_improvement"] = bool(b_ent["significant_improvement"])
            results[res_i]["significant_degradation"] = bool(b_ent["significant_degradation"])

    return results


def _score_stratum_models(
    df_stratum: pd.DataFrame,
    *,
    obs_col: str,
    cutoff_mode: str,
    cutoff_channel: str,
    target_var: str,
    init_hour_label: str,
    cohort_name: str,
    lead_bucket: str,
    benchmark_section: str,
    baseline_tag: str,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Score every model in a stratum on an exact matched pairwise intersection against `baseline_tag`."""
    if len(df_stratum) == 0:
        return []
    pack = _StratumArrayPack(df_stratum, obs_col)
    return _score_stratum_arrays(
        pack,
        np.arange(pack.n_rows, dtype=np.int64),
        obs_col=obs_col,
        cutoff_mode=cutoff_mode,
        cutoff_channel=cutoff_channel,
        target_var=target_var,
        init_hour_label=init_hour_label,
        cohort_name=cohort_name,
        lead_bucket=lead_bucket,
        benchmark_section=benchmark_section,
        baseline_tag=baseline_tag,
        draws=draws,
        seed=seed,
    )


def verify_live_blind_test(
    *,
    paths: PathConfig | None = None,
    ledger_path: Path | str | None = None,
    obs_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    obs_cutoff_utc: pd.Timestamp | str | None = None,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    verify_registry: bool = False,
    expected_registered_bundles: Mapping[str, str] | None = None,
    expected_registry_sha256: str | None = None,
    trusted_checkpoint: Mapping[str, Any] | Path | str | None = None,
    require_git_ancestry: bool = False,
    trusted_anchor: tuple[int, str] | None = None,
    v2_start_seq: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run complete cryptographic ledger audit + rolling observation verification across all sealed snapshots."""
    cfg = paths or resolve_paths()
    lp = Path(ledger_path) if ledger_path is not None else cfg.ledger_path
    op = Path(obs_path) if obs_path is not None else cfg.live_obs_path
    odir = assert_safe_v2_output_path(output_dir if output_dir is not None else cfg.verification_dir)
    base_dir = lp.parent.resolve()

    reg_map = expected_registered_bundles
    reg_sha = expected_registry_sha256
    if verify_registry and reg_map is None:
        if (
            cfg.bundle_dir is None
            or cfg.registry_dir is None
            or not (cfg.registry_dir / "model_registry.json").is_file()
            or not (cfg.bundle_dir / "registry" / "artifact_lock.json").is_file()
        ):
            raise ValueError("verify_registry=True requires a locked bundle model_registry.json and artifact_lock.json")
        from path_clite_v2.artifact_store import FrozenArtifactStore
        from path_clite_v2.registry import ShadowModelRegistry

        store = FrozenArtifactStore.from_bundle_dir(cfg.bundle_dir)
        reg = ShadowModelRegistry.load(cfg.registry_dir / "model_registry.json", artifact_store=store)
        reg_map = reg.verify_all()
        reg_sha = reg.registry_sha256()

    # 1. HARD SECURITY GATE: Verify 100% of ledger_chain.jsonl + every referenced snapshot Parquet FIRST!
    ledger_ver: LedgerVerificationResult = verify_ledger_chain(
        lp,
        base_dir=base_dir,
        verify_parquet_contents=True,
        expected_registered_bundles=reg_map,
        expected_registry_sha256=reg_sha,
        trusted_checkpoint=trusted_checkpoint,
        require_git_ancestry=require_git_ancestry,
        trusted_anchor=trusted_anchor,
        v2_start_seq=v2_start_seq,
        raise_on_error=True,
    )

    obs_cut_ts = to_utc_ns(obs_cutoff_utc) if obs_cutoff_utc is not None else utc_now()
    if pd.isna(obs_cut_ts):
        raise ValueError(f"Invalid obs_cutoff_utc={obs_cutoff_utc!r}")
    win_start_ts = to_utc_ns(TARGET_8_WEEK_START_UTC)
    win_end_ts = to_utc_ns(TARGET_8_WEEK_END_UTC)
    obs_raw = pd.read_parquet(op) if op.is_file() else pd.DataFrame()
    obs_df = _validate_and_filter_obs(obs_raw, obs_cut_ts)

    stations_df = load_v2_stations(cfg)
    pc84_set = set(stations_df.loc[stations_df["is_pc_84"], "station_id"].astype(str))
    mosmix_set = set(stations_df.loc[stations_df["is_mosmix_exact"], "station_id"].astype(str))
    core27_set = set(CORE_27_YR_IDS)
    core26_set = set(CORE_26_SHORT_IDS)
    h9_set = set(HOLDOUT_9_IDS)
    tw4_set = set(TIBET_WINTER_4_IDS)

    # 2. Load immutable snapshots ONLY via verified ledger entries!
    snap_frames: list[pd.DataFrame] = []
    prospective_cycles: list[pd.Timestamp] = []
    prospective_nonempty_cycles: list[pd.Timestamp] = []
    prospective_nonempty_in_window: list[pd.Timestamp] = []
    retroactive_cycles: list[pd.Timestamp] = []
    for ent in ledger_ver.entries:
        c_ts = to_utc_ns(ent["cycle_utc"])
        if ent["cutoff_mode"] == "prospective_strict":
            prospective_cycles.append(c_ts)
            if int(ent["snapshot_rows"]) > 0:
                prospective_nonempty_cycles.append(c_ts)
                if win_start_ts <= c_ts <= obs_cut_ts and to_utc_ns(ent.get("issued_utc", c_ts)) <= obs_cut_ts:
                    prospective_nonempty_in_window.append(c_ts)
        else:
            retroactive_cycles.append(c_ts)
        if int(ent["snapshot_rows"]) == 0:
            continue
        sp = base_dir / ent["snapshot_relpath"]
        sdf = pd.read_parquet(sp)
        if ent.get("schema_version", LEDGER_V1) == LEDGER_V1:
            # Keep historical Round 1 scores on their original v2.1 lead grid.
            legacy_round1 = sdf["model_tag"].eq("tp07_round1")
            canonical = sdf["forecast_lead_hours"].isin(LEAD_BUCKETS_V2["canonical_v21_all_leads"])
            sdf = sdf.loc[~legacy_round1 | canonical]
        snap_frames.append(sdf)

    unverified_future_rows = 0
    post_valid_excluded_rows = 0
    all_rows_scored: list[dict[str, Any]] = []
    generation_scores: list[dict[str, Any]] = []
    scored_prosp_init_ns: set[int] = set()

    if snap_frames and len(obs_df) > 0:
        snaps = pd.concat(snap_frames, axis=0, ignore_index=True)
        snaps["forecast_init_time_utc"] = to_utc_ns(snaps["forecast_init_time_utc"])
        snaps["forecast_valid_time_utc"] = to_utc_ns(snaps["forecast_valid_time_utc"])
        snaps["cutoff_utc"] = to_utc_ns(snaps["cutoff_utc"])
        snaps["shadow_forecast_issued_utc"] = to_utc_ns(snaps["shadow_forecast_issued_utc"])
        snaps["forecast_lead_hours"] = pd.to_numeric(snaps["forecast_lead_hours"]).astype(np.int16)

        # Temporal obs cutoff gate
        future_mask = snaps["forecast_valid_time_utc"] > obs_cut_ts
        unverified_future_rows = int(future_mask.sum())
        snaps = snaps.loc[~future_mask & (snaps["shadow_forecast_issued_utc"] <= obs_cut_ts)].copy()

        # Prospective strict admissibility gate: valid_time > cutoff_utc AND issued_utc < valid_time_utc
        is_prosp = snaps["cutoff_mode"].astype(str) == "prospective_strict"
        bad_prosp = is_prosp & (
            (snaps["forecast_valid_time_utc"] <= snaps["cutoff_utc"])
            | (snaps["shadow_forecast_issued_utc"] >= snaps["forecast_valid_time_utc"])
        )
        post_valid_excluded_rows = int(bad_prosp.sum())
        snaps = snaps.loc[~bad_prosp].copy()

        # Merge deduplicated obs m:1 on (station_id, forecast_valid_time_utc)
        obs_join = obs_df[
            ["station_id", "valid_time_utc", "obs_t2m_c", "obs_wind_ms", "obs_tmax_24h_c", "obs_tmin_24h_c"]
        ].rename(columns={"valid_time_utc": "forecast_valid_time_utc"})
        paired = snaps.merge(obs_join, on=["station_id", "forecast_valid_time_utc"], how="inner", validate="m:1")

        cohort_sets: dict[str, set[str]] = {
            "all_verified": set(),
            "pc84_verified": pc84_set,
            "core_27_yr": core27_set,
            "core_26_short": core26_set,
            "holdout_9": h9_set,
            "tibet_winter_4": tw4_set,
            "mosmix_exact": mosmix_set,
        }
        cohort_names = list(cohort_sets.keys())

        # Stratify strictly by (cutoff_mode, cutoff_channel, target_var) — NEVER pooling modes or channels!
        for (cmode, cchan, tvar), g_base in paired.groupby(
            ["cutoff_mode", "cutoff_channel", "target_var"], sort=True
        ):
            obs_col = TARGET_TO_OBS_COL.get(str(tvar))
            if obs_col is None or obs_col not in g_base.columns:
                continue
            pack = _StratumArrayPack(g_base, obs_col, cohort_sets=cohort_sets)
            if pack.n_rows == 0:
                continue

            init_masks: list[tuple[str, np.ndarray]] = [
                ("all_00z_12z", np.ones(pack.n_rows, dtype=bool)),
                ("00Z", pack.init_hr == 0),
                ("12Z", pack.init_hr == 12),
            ]
            lb_masks: list[tuple[str, np.ndarray]] = [
                (lb_name, np.isin(pack.lead, np.asarray(lb_leads, dtype=np.int64)))
                for lb_name, lb_leads in LEAD_BUCKETS_V2.items()
            ]
            off_mask = ~pack.is_class4
            c4_mask = pack.is_class4
            tag_codes = {tag: code for code, tag in enumerate(pack.uniq_tags)}
            comparisons = [
                (candidate, ref) for candidate, ref, target in PAIRED_GENERATION_COMPARISONS
                if target == tvar and candidate in tag_codes and ref in tag_codes
            ]

            for ih_label, ih_m in init_masks:
                if not bool(np.any(ih_m)):
                    continue
                for coh_name in cohort_names:
                    coh_m = ih_m & pack.cohort_masks[coh_name]
                    if not bool(np.any(coh_m)):
                        continue
                    for lb_name, lb_m in lb_masks:
                        cell_m = coh_m & lb_m
                        if not bool(np.any(cell_m)):
                            continue

                        stratum = dict(
                            obs_col=obs_col,
                            cutoff_mode=str(cmode),
                            cutoff_channel=str(cchan),
                            target_var=str(tvar),
                            init_hour_label=ih_label,
                            cohort_name=coh_name,
                            lead_bucket=lb_name,
                            draws=bootstrap_draws,
                            seed=bootstrap_seed,
                        )
                        off_idx = np.flatnonzero(cell_m & off_mask)
                        b_tag_off: str | None = None
                        if off_idx.size > 0:
                            off_codes = pack.tag_code[off_idx]
                            avail_off = {pack.uniq_tags[c] for c in np.unique(off_codes)}
                            b_tag_off = _select_baseline_tag(list(avail_off))
                            all_rows_scored.extend(_score_stratum_arrays(
                                pack, off_idx, **stratum,
                                benchmark_section=BENCHMARK_SECTION_OFFICIAL,
                                baseline_tag=b_tag_off,
                                scored_slot_init_ns_out=scored_prosp_init_ns,
                            ))

                            # Each comparison has its own reference and matched slots. Only
                            # the candidate row carries metrics on that exact intersection.
                            for candidate, ref in comparisons:
                                if candidate not in avail_off or ref not in avail_off:
                                    continue
                                pair_idx = off_idx[(off_codes == tag_codes[candidate]) | (off_codes == tag_codes[ref])]
                                pair_rows = _score_stratum_arrays(
                                    pack, pair_idx, **stratum,
                                    benchmark_section=BENCHMARK_SECTION_OFFICIAL,
                                    baseline_tag=ref,
                                )
                                generation_scores.extend(row for row in pair_rows if row["model_tag"] == candidate)

                        # Only use a non-TP08/TP085 official/legacy baseline as reference for Class-4.
                        c4_idx = np.flatnonzero(cell_m & c4_mask)
                        if c4_idx.size > 0:
                            non_tp08_off = (
                                [t for t in avail_off if not t.startswith(("tp08_", "tp085_"))]
                                if off_idx.size > 0
                                else []
                            )
                            if non_tp08_off:
                                b_tag_c4 = _select_baseline_tag(non_tp08_off)
                                base_off_idx = off_idx[off_codes == tag_codes[b_tag_c4]]
                                c4_eval_idx = np.concatenate([c4_idx, base_off_idx])
                            else:
                                avail_c4 = [pack.uniq_tags[c] for c in np.unique(pack.tag_code[c4_idx])]
                                b_tag_c4 = _select_baseline_tag(avail_c4)
                                c4_eval_idx = c4_idx
                            all_rows_scored.extend(_score_stratum_arrays(
                                pack, c4_eval_idx, **stratum,
                                benchmark_section=BENCHMARK_SECTION_CLASS4,
                                baseline_tag=b_tag_c4,
                                scored_slot_init_ns_out=scored_prosp_init_ns,
                            ))

    scores_df = pd.DataFrame(all_rows_scored)
    if len(scores_df) > 0:
        scores_df = scores_df.sort_values(
            ["cutoff_mode", "cutoff_channel", "benchmark_section", "target_var", "init_hour", "cohort", "lead_bucket", "cell_mae", "model_tag"],
            kind="mergesort",
        ).reset_index(drop=True)

    # Calendar coverage audit (100% honest about physical 56-day winter requirement!)
    all_prosp_days = sorted({ts.date() for ts in prospective_cycles})
    prosp_days = sorted({ts.strftime("%Y-%m-%d") for ts in prospective_nonempty_in_window})
    prosp_weeks = {ts.tz_localize(None).to_period(BOOTSTRAP_WEEK_FREQ) for ts in prospective_nonempty_in_window}
    scored_in_window = sorted(ns for ns in scored_prosp_init_ns if win_start_ts.value <= ns <= obs_cut_ts.value)
    prosp_verified_days = sorted({
        ts.strftime("%Y-%m-%d") for ts in pd.to_datetime(scored_in_window, unit="ns", utc=True)
    })
    has_in_window_prosp_scores = bool(
        prosp_verified_days and not scores_df.empty and scores_df["cutoff_mode"].eq("prospective_strict").any()
    )
    retro_days = sorted({ts.strftime("%Y-%m-%d") for ts in retroactive_cycles})
    retro_weeks = sorted({str(ts.tz_localize(None).to_period(BOOTSTRAP_WEEK_FREQ)) for ts in retroactive_cycles})

    n_prosp_days = len(prosp_days)
    elapsed = bool(obs_cut_ts >= win_end_ts)
    covered = bool(ledger_ver.valid and n_prosp_days >= 56)
    complete = bool(covered and has_in_window_prosp_scores and len(prosp_verified_days) >= 56 and elapsed)
    calendar_audit = {
        "target_8_week_start_utc": TARGET_8_WEEK_START_UTC,
        "target_8_week_end_utc": TARGET_8_WEEK_END_UTC,
        "planned_target_window_end_utc": TARGET_8_WEEK_END_UTC,
        "required_calendar_days": 56,
        "n_prospective_strict_entries": len(prospective_cycles),
        "n_prospective_strict_nonempty_entries": len(prospective_nonempty_cycles),
        "n_prospective_all_entry_days": len(all_prosp_days),
        "n_prospective_out_of_window_entries": sum(
            1 for ts in prospective_cycles if not win_start_ts <= ts <= obs_cut_ts
        ),
        "n_prospective_verified_days": len(prosp_verified_days),
        "prospective_verified_dates": prosp_verified_days,
        "scientific_verification_complete": complete,
        "n_prospective_nonempty_days": n_prosp_days,
        "prospective_nonempty_dates": prosp_days,
        "calendar_window_elapsed": elapsed,
        "deployment_coverage_complete": covered,
        "n_prospective_days": n_prosp_days,
        "n_prospective_iso_weeks": len(prosp_weeks),
        "prospective_dates": prosp_days,
        "eight_week_window_complete": complete,
        "planned_schedule_status_note": (
            "Physically completing >=8 weeks (56 calendar days) of real-time winter prospective blind testing "
            "requires continuous calendar progression from 2026-12-25 through 2027-02-19+ via the deployed "
            "unattended GitHub Actions schedule."
        ),
        "n_retroactive_audit_entries": int(
            sum(1 for e in ledger_ver.entries if e["cutoff_mode"] == "retroactive_catchup_audit")
        ),
        "n_retroactive_days": len(retro_days),
        "n_retroactive_iso_weeks": len(retro_weeks),
        "retroactive_dates": retro_days,
    }

    # Build concise headline summary tables strictly stratified by mode & channel
    headline: dict[str, Any] = {}
    if len(scores_df) > 0:
        for (cmode, cchan, tvar), g in scores_df.loc[
            (scores_df["init_hour"] == "all_00z_12z")
            & (scores_df["cohort"] == "all_verified")
            & (scores_df["lead_bucket"] == "all_leads")
        ].groupby(["cutoff_mode", "cutoff_channel", "target_var"], sort=True):
            key = f"{cmode}__{cchan}__{tvar}"
            headline[key] = {
                BENCHMARK_SECTION_OFFICIAL: g.loc[g["benchmark_section"] == BENCHMARK_SECTION_OFFICIAL]
                .sort_values("cell_mae")
                .to_dict(orient="records"),
                BENCHMARK_SECTION_CLASS4: g.loc[g["benchmark_section"] == BENCHMARK_SECTION_CLASS4]
                .sort_values("cell_mae")
                .to_dict(orient="records"),
            }

    # Keep the paired CSV readable even when the ledger has no overlapping generations.
    paired_columns = [
        "cutoff_mode", "cutoff_channel", "benchmark_section", "target_var", "init_hour", "cohort",
        "lead_bucket", "model_tag", "baseline_tag", "n_rows", "n_stations", "n_cells", "n_cycles",
        "n_weeks", "cell_mae", "baseline_cell_mae", "mae_gain_vs_baseline", "bootstrap_ci_defined",
        "ci_lo", "ci_hi", "slot_set_sha256",
    ]
    generation_df = pd.DataFrame(generation_scores, columns=list(scores_df.columns) or paired_columns)
    paired_headline = generation_df.loc[
        (generation_df["init_hour"] == "all_00z_12z")
        & (generation_df["cohort"] == "all_verified")
        & (generation_df["lead_bucket"] == "all_leads"),
        paired_columns,
    ].to_dict(orient="records")
    summary = {
        "schema_version": "path_clite_v2_live_verification_v1",
        "generated_utc": format_utc_iso(utc_now()),
        "obs_cutoff_utc": obs_cut_ts.isoformat().replace("+00:00", "Z"),
        "benchmark_section_display_names": dict(BENCHMARK_SECTION_DISPLAY_NAMES),
        "paired_tp08_vs_tp07": paired_headline,
        "ledger_verification": ledger_ver.to_dict(include_entries=False),
        "obs_summary": {
            "rows_within_cutoff": int(len(obs_df)),
            "unique_stations": int(obs_df["station_id"].nunique()) if len(obs_df) else 0,
            "valid_time_min_utc": format_utc_iso(obs_df["valid_time_utc"].min()) if len(obs_df) else None,
            "valid_time_max_utc": format_utc_iso(obs_df["valid_time_utc"].max()) if len(obs_df) else None,
            "tmax_24h_rows": int(obs_df["obs_tmax_24h_c"].notna().sum()) if ("obs_tmax_24h_c" in obs_df.columns and len(obs_df)) else 0,
            "tmin_24h_rows": int(obs_df["obs_tmin_24h_c"].notna().sum()) if ("obs_tmin_24h_c" in obs_df.columns and len(obs_df)) else 0,
        },
        "temporal_guard_counts": {
            "unverified_future_rows_excluded": unverified_future_rows,
            "post_valid_prospective_rows_excluded": post_valid_excluded_rows,
        },
        "calendar_coverage_audit": calendar_audit,
        "total_scored_strata_rows": int(len(scores_df)),
        "headline_all_verified_all_leads": headline,
    }

    csv_path = atomic_write_csv(scores_df, odir / "live_verification_scores.csv")
    paired_path = atomic_write_csv(generation_df, odir / "live_verification_paired_tp08_vs_tp07.csv")
    json_path = atomic_write_json(summary, odir / "live_verification_summary.json")
    summary["output_files"] = {
        "scores_csv": str(csv_path),
        "paired_tp08_vs_tp07_csv": str(paired_path),
        "summary_json": str(json_path),
    }
    return scores_df, json_sanitize(summary)
