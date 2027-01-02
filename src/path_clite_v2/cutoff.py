"""Feature F12: Strict Arrival-Time Cutoff Enforcement, Cycle Resolution & Causal MOSMIX Pairing.

Core invariants:
- `fast` cutoff: `T_cut = init_utc + 5h45m` (`05:45:00Z` for `00Z`, `17:45:00Z` for `12Z`)
- `full` cutoff: `T_cut = init_utc + 10h00m` (`10:00:00Z` for `00Z`, `22:00:00Z` for `12Z`)
- `effective_avail_utc = max(upstream_last_modified_utc, wall_clock_first_seen_utc)` in UTC ns
- `prospective_strict`: closed upper bound `effective_avail_utc <= T_cut`, BOTH timestamps finite,
  `availability_tier == "live_wallclock_verified"` (strictly forbidding `"live_late_catchup"`),
  AND `forecast_valid_time_utc > T_cut` (preventing post-valid `lead = 6h` from leaking into `full`!).
- `retroactive_catchup_audit`: strictly segregated audit mode filtering official agency models on
  authentic `upstream_last_modified_utc <= T_cut` (and `forecast_valid_time_utc > T_cut`), emitting
  `"cutoff_exceeded"` for genuinely late upstream arrivals while truthfully keeping
  `availability_tier = "live_late_catchup"` (NEVER relabeled `live_wallclock_verified`!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd

from path_clite_v2.schemas import (
    CUTOFF_CHANNELS,
    CUTOFF_MODES,
    FORECAST_FIELD_GROUPS,
    canonicalize_live_models,
    format_utc_iso,
    quarantine_incomplete_ensembles,
    recompute_effective_avail_and_tier,
    to_utc_ns,
    utc_now,
)

FAST_CUTOFF_OFFSET: Final[pd.Timedelta] = pd.Timedelta(hours=5, minutes=45)
FULL_CUTOFF_OFFSET: Final[pd.Timedelta] = pd.Timedelta(hours=10, minutes=0)

CHANNEL_OFFSETS: Final[dict[str, pd.Timedelta]] = {
    "fast": FAST_CUTOFF_OFFSET,
    "full": FULL_CUTOFF_OFFSET,
}

# Diagnostic-only ensemble spread models never emit point predictions in ShadowEngineV2
# and must NEVER alter L7 point-snapshot eligibility (`models_included` / `models_excluded_cutoff`
# / `models_missing_other`).
SPREAD_DIAGNOSTIC_MODELS: Final[frozenset[str]] = frozenset({"noaa_gefs_spr", "naefs_bc_gespr"})


def exclude_diagnostic_spread_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Explicitly strip diagnostic-only spread rows (`noaa_gefs_spr`, `naefs_bc_gespr`, or `is_spread=True`)."""
    if df is None or df.empty:
        return df
    mask = pd.Series(False, index=df.index)
    if "model_name" in df.columns:
        mask |= df["model_name"].astype(str).isin(SPREAD_DIAGNOSTIC_MODELS)
    if "is_spread" in df.columns:
        mask |= df["is_spread"].fillna(False).astype(bool)
    return df.loc[~mask].copy() if bool(mask.any()) else df


def compute_cutoff_utc(init_utc: pd.Timestamp | str, channel: str) -> pd.Timestamp:
    """Compute exact arrival-time cutoff deadline `T_cut` in UTC-ns."""
    ch = str(channel).strip().lower()
    if ch not in CHANNEL_OFFSETS:
        raise ValueError(f"Unknown cutoff channel {channel!r}; expected one of {sorted(CUTOFF_CHANNELS)}")
    init_ts = to_utc_ns(init_utc)
    if pd.isna(init_ts):
        raise ValueError(f"Invalid init_utc: {init_utc!r}")
    return pd.Timestamp(init_ts + CHANNEL_OFFSETS[ch]).as_unit("ns")


def compute_effective_avail_utc(
    upstream_last_modified_utc: Any,
    wall_clock_first_seen_utc: Any,
) -> Any:
    """Compute `max(upstream_last_modified_utc, wall_clock_first_seen_utc)` strictly in UTC-ns (`NaT` if either `NaT`)."""
    if isinstance(upstream_last_modified_utc, pd.Series) or isinstance(wall_clock_first_seen_utc, pd.Series):
        lm = to_utc_ns(
            upstream_last_modified_utc
            if isinstance(upstream_last_modified_utc, pd.Series)
            else pd.Series([upstream_last_modified_utc] * len(wall_clock_first_seen_utc))
        )
        fs = to_utc_ns(
            wall_clock_first_seen_utc
            if isinstance(wall_clock_first_seen_utc, pd.Series)
            else pd.Series([wall_clock_first_seen_utc] * len(upstream_last_modified_utc))
        )
        both_ok = lm.notna().to_numpy(dtype=bool) & fs.notna().to_numpy(dtype=bool)
        lm_ns = lm.astype("int64").to_numpy()
        fs_ns = fs.astype("int64").to_numpy()
        eff_ns = np.where(both_ok, np.maximum(lm_ns, fs_ns), np.iinfo(np.int64).min)
        res = pd.Series(pd.to_datetime(eff_ns, unit="ns", utc=True), index=lm.index)
        return res.where(both_ok, pd.NaT).dt.as_unit("ns")

    lm_s = to_utc_ns(upstream_last_modified_utc)
    fs_s = to_utc_ns(wall_clock_first_seen_utc)
    if pd.isna(lm_s) or pd.isna(fs_s):
        return pd.NaT
    return lm_s if lm_s >= fs_s else fs_s


def pair_mosmix_cycle_for_init(init_utc: pd.Timestamp | str) -> pd.Timestamp:
    """Return strictly causal DWD MOSMIX_L cycle (`init - 3h`: `21Z(D-1)` for `00Z`, `09Z(D)` for `12Z`)."""
    init_ts = to_utc_ns(init_utc)
    if pd.isna(init_ts):
        raise ValueError(f"Invalid init_utc: {init_utc!r}")
    if init_ts.hour not in (0, 12):
        raise ValueError(f"Causal MOSMIX pairing expects 00Z or 12Z cycle; got {init_ts}")
    return pd.Timestamp(init_ts - pd.Timedelta(hours=3)).as_unit("ns")


# Each expression occurs once per UTC day. The cycle hour is relative to that
# scheduled day (24 means the next midnight for pre-init MOSMIX).
SCHEDULE_SLOTS: Final = {
    "35 22 * * *": ("harvest-mosmix", 24, "fast"),
    "35 10 * * *": ("harvest-mosmix", 12, "fast"),
    "20 3 * * *": ("harvest-wave1", 0, "fast"),
    "20 15 * * *": ("harvest-wave1", 12, "fast"),
    "10 4 * * *": ("harvest-pre-fast", 0, "fast"),
    "10 16 * * *": ("harvest-pre-fast", 12, "fast"),
    "45 6 * * *": ("harvest-wave3a", 0, "full"),
    "45 18 * * *": ("harvest-wave3a", 12, "full"),
    "40 7 * * *": ("harvest-wave3b", 0, "full"),
    "40 19 * * *": ("harvest-wave3b", 12, "full"),
    "25 8 * * *": ("harvest-wave4", 0, "full"),
    "25 20 * * *": ("harvest-wave4", 12, "full"),
    "45 5 * * *": ("seal-fast", 0, "fast"),
    "45 17 * * *": ("seal-fast", 12, "fast"),
    "0 10 * * *": ("seal-full", 0, "full"),
    "0 22 * * *": ("seal-full", 12, "full"),
    "15 1 * * *": ("collect-obs", 0, "daily"),
}


def resolve_schedule_slot(
    cron: str, created_at: pd.Timestamp | str, *, now_utc: pd.Timestamp | str | None = None,
) -> dict[str, Any]:
    """Pin the last occurrence at run creation, even on a later retry or rerun."""
    if cron not in SCHEDULE_SLOTS:
        raise ValueError(f"Unknown schedule: {cron!r}")
    action, cycle_hour, window = SCHEDULE_SLOTS[cron]
    created = to_utc_ns(created_at)
    now = utc_now() if now_utc is None else to_utc_ns(now_utc)
    if pd.isna(created) or pd.isna(now) or created > now:
        raise ValueError("Invalid schedule creation time")
    minute, hour = map(int, cron.split()[:2])
    scheduled = created.normalize() + pd.Timedelta(hours=hour, minutes=minute)
    if scheduled > created:
        scheduled -= pd.Timedelta(days=1)
    cycle = scheduled.normalize() + pd.Timedelta(hours=cycle_hour)
    cutoff = compute_cutoff_utc(cycle, window) if window != "daily" else None
    status = "late_schedule_slot" if now >= scheduled + pd.Timedelta(minutes=1) else "on_time"
    if action.startswith("harvest-") and now >= cutoff - pd.Timedelta(seconds=120):
        status = "missed_schedule_slot"
    return {
        "action": action, "cycle_utc": format_utc_iso(cycle), "window_type": window,
        "scheduled_utc": format_utc_iso(scheduled), "cutoff_utc": format_utc_iso(cutoff),
        "delay_seconds": (now - scheduled).total_seconds(), "status": status,
    }


def resolve_cycle_utc(
    cycle_arg: str,
    *,
    cutoff_channel: str = "full",
    now_utc: pd.Timestamp | str | None = None,
) -> pd.Timestamp:
    """Resolve explicit ISO cycle or `'auto'` across BOTH `00Z` and `12Z` cycles (fixes legacy `00Z`-only bug).

    For `'auto'`:
    - Selects the most recent `00Z` or `12Z` cycle whose active channel window corresponds to `now_utc`:
      - During `00:00Z .. 11:59Z`: active cycle is today `00Z` (unless `cutoff_channel == 'full'`
        and `now_utc < 00:30Z`? No: for `22:05Z` cron, `hour == 22 -> today 12Z`; for `05:50Z` and `10:05Z`,
        `hour in {5, 10} -> today 00Z`; for `17:50Z`, `hour == 17 -> today 12Z`; for `22:15Z` MOSMIX pre-init
        harvest, call with explicit `--cycle next` or `offset`!).
    - Also supports `'next'` (next upcoming `00Z` or `12Z` cycle, useful for `22:15Z`/`10:15Z` MOSMIX pre-init).
    """
    arg = str(cycle_arg).strip()
    now = to_utc_ns(now_utc) if now_utc is not None else utc_now()

    if arg.lower() == "auto":
        day_00 = now.floor("D")
        day_12 = day_00 + pd.Timedelta(hours=12)
        if now >= day_12:
            return pd.Timestamp(day_12).as_unit("ns")
        return pd.Timestamp(day_00).as_unit("ns")

    if arg.lower() == "next":
        day_00 = now.floor("D")
        day_12 = day_00 + pd.Timedelta(hours=12)
        if now < day_12:
            return pd.Timestamp(day_12).as_unit("ns")
        return pd.Timestamp(day_00 + pd.Timedelta(days=1)).as_unit("ns")

    # Accept YYYYMMDD_CCZ or ISO string
    s = arg.upper()
    if len(s) == 12 and s[8] == "_" and s.endswith("Z"):
        s = f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[9:11]}:00:00Z"
    ts = to_utc_ns(s)
    if pd.isna(ts):
        raise ValueError(f"Could not parse cycle_utc={cycle_arg!r}")
    if ts.minute != 0 or ts.second != 0 or ts.hour not in (0, 12):
        raise ValueError(f"Path C-Lite v2 supports 00Z and 12Z synoptic cycles; got {format_utc_iso(ts)}")
    return pd.Timestamp(ts).as_unit("ns")


@dataclass
class CutoffGateResult:
    """Structured result of `apply_cutoff_gate()` separating admitted vs rejected rows."""

    cycle_utc: pd.Timestamp
    cutoff_channel: str
    cutoff_mode: str
    cutoff_utc: pd.Timestamp
    admitted_df: pd.DataFrame
    audit_df: pd.DataFrame
    models_included: list[str]
    models_excluded_cutoff: list[str]
    models_missing_other: list[str]
    models_partially_excluded_cutoff: dict[str, list[int]] = field(default_factory=dict)
    per_model_audit: dict[str, dict[str, Any]] = field(default_factory=dict)
    spread_models_audit: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "cycle_utc": format_utc_iso(self.cycle_utc),
            "cutoff_channel": self.cutoff_channel,
            "cutoff_mode": self.cutoff_mode,
            "cutoff_utc": format_utc_iso(self.cutoff_utc),
            "admitted_rows": int(len(self.admitted_df)),
            "audit_rows": int(len(self.audit_df)),
            "models_included": list(self.models_included),
            "models_excluded_cutoff": list(self.models_excluded_cutoff),
            "models_partially_excluded_cutoff": {
                str(k): [int(h) for h in v]
                for k, v in sorted(self.models_partially_excluded_cutoff.items())
            },
            "models_missing_other": list(self.models_missing_other),
            "per_model_audit": dict(self.per_model_audit),
            "spread_models_audit": dict(self.spread_models_audit),
        }


def mask_forecast_groups(df: pd.DataFrame, cutoff_ts: pd.Timestamp, mode: str) -> pd.Series:
    """Redact ineligible groups in place and identify rows with usable measurements.

    Call after recomputing arrivals. Row-level gating handles the separate Class-4
    channel policy. A method label or window size alone is never a measurement.
    """
    if mode not in CUTOFF_MODES:
        raise ValueError(f"Unknown cutoff mode {mode!r}")
    surviving = pd.Series(False, index=df.index)
    for group, values in FORECAST_FIELD_GROUPS.items():
        cols = [col for col in values if col in df]
        if not cols:
            continue
        lm = df[f"{group}_upstream_lm_utc"]
        if mode == "prospective_strict":
            fs, eff = df[f"{group}_first_seen_utc"], df[f"{group}_effective_avail_utc"]
            passed = (
                lm.notna() & fs.notna() & eff.notna() & (eff <= cutoff_ts)
                & df[f"{group}_availability_tier"].eq("live_wallclock_verified")
            )
        else:
            passed = (~df["is_official_agency"].fillna(True).astype(bool)) | (lm.notna() & (lm <= cutoff_ts))
        if (~passed).any():
            df.loc[~passed, cols] = np.nan
        measures = [c for c in cols if c not in ("extrema_method", "fc_extrema_window_hours")]
        surviving |= df[measures].notna().any(axis=1)
    return surviving


def apply_cutoff_gate(
    live_df: pd.DataFrame,
    init_utc: pd.Timestamp | str,
    cutoff_channel: str,
    cutoff_mode: str,
    *,
    allow_mosmix_causal_pairing: bool = True,
    enforce_post_valid_guard: bool = True,
    require_full_ensemble_inventory: bool = False,
) -> CutoffGateResult:
    """Apply strict arrival-time cutoff gate to `live_forecasts_v2` BEFORE any shadow modeling.

    Production callers must set require_full_ensemble_inventory. The low-level
    default retains the v2.1 interface for explicitly sampled subsets.

    Rules:
    1. Selects rows belonging to `init_utc` PLUS (if `allow_mosmix_causal_pairing=True`)
       causal `dwd_mosmix_l` rows initialized at `init_utc - 3h` (`21Z` for `00Z`, `09Z` for `12Z`),
       remapping MOSMIX's target `forecast_init_time_utc` and `forecast_lead_hours` cleanly inside the
       channel view without altering its authentic `upstream_last_modified_utc` or `wall_clock_first_seen_utc`.
    2. Recomputes `effective_avail_utc` and `availability_tier` defensively so stale/mutated labels
       cannot bypass the gate.
    3. **`prospective_strict`**:
       - Admits ONLY rows where:
         (a) `missing_reason == "ok"`
         (b) `upstream_last_modified_utc` and `wall_clock_first_seen_utc` are BOTH non-NaT
         (c) `availability_tier == "live_wallclock_verified"` (`!= "live_late_catchup"`)
         (d) `effective_avail_utc <= T_cut` (closed upper bound: `T_cut` passes, `T_cut + 1ns` fails!)
         (e) `forecast_valid_time_utc > T_cut` (if `enforce_post_valid_guard=True`: prevents post-valid
             `lead = 6h` from entering `full` `T_cut = init + 10h`!).
       - Any `"ok"` row failing (b), (c), or (d) is explicitly rewritten in `audit_df` to
         `missing_reason = "cutoff_exceeded"` (with forecast values nulled) and excluded from `admitted_df`.
       - Any `"ok"` row passing (b)–(d) but failing (e) (`valid <= T_cut`) is rewritten to
         `missing_reason = "lead_unsupported"` and excluded from `admitted_df`.
    4. **`retroactive_catchup_audit`**:
       - Official agency rows (`is_official_agency == True`): filtered strictly by authentic
         `upstream_last_modified_utc <= T_cut` (closed upper bound) AND `forecast_valid_time_utc > T_cut`
         (if `enforce_post_valid_guard=True`). Any official `"ok"` row with `upstream_last_modified_utc > T_cut`
         (or `NaT`) is rewritten to `missing_reason = "cutoff_exceeded"` and excluded!
         Crucially, `availability_tier` is NEVER relabeled — late-fetched rows remain `"live_late_catchup"`.
       - Segregated Class-4 Open-Meteo (`is_official_agency == False`): admitted ONLY on `cutoff_channel == "full"`
         when `missing_reason == "ok"` and `forecast_valid_time_utc > T_cut`; excluded on `fast` (`cutoff_exceeded`)
         and NEVER mixed into `prospective_strict` or official tables!
    """
    ch = str(cutoff_channel).strip().lower()
    mode = str(cutoff_mode).strip().lower()
    if ch not in CUTOFF_CHANNELS:
        raise ValueError(f"Invalid cutoff_channel={cutoff_channel!r}")
    if mode not in CUTOFF_MODES:
        raise ValueError(f"Invalid cutoff_mode={cutoff_mode!r}")

    init_ts = to_utc_ns(init_utc)
    t_cut = compute_cutoff_utc(init_ts, ch)

    if live_df is None or len(live_df) == 0:
        empty = pd.DataFrame()
        return CutoffGateResult(
            cycle_utc=init_ts,
            cutoff_channel=ch,
            cutoff_mode=mode,
            cutoff_utc=t_cut,
            admitted_df=empty,
            audit_df=empty,
            models_included=[],
            models_excluded_cutoff=[],
            models_missing_other=[],
            models_partially_excluded_cutoff={},
            per_model_audit={},
        )

    work = canonicalize_live_models(live_df)
    work["forecast_init_time_utc"] = to_utc_ns(work["forecast_init_time_utc"])
    work["forecast_valid_time_utc"] = to_utc_ns(work["forecast_valid_time_utc"])
    if require_full_ensemble_inventory:
        quarantine_incomplete_ensembles(work)
        # Recomputing a derived timestamp must not repair unknown persisted wind provenance.
        wind_clocks = ["wind_first_seen_utc", "wind_upstream_lm_utc", "wind_effective_avail_utc"]
        ensemble = work.model_name.isin(("ecmwf_aifs_ens_mean", "ecmwf_aifs_ens_cf", "ecmwf_ifs_0p1_ens_mean"))
        if ensemble.any():
            unknown = work.reindex(columns=wind_clocks).isna().any(axis=1)
            work.loc[ensemble & unknown, [c for c in FORECAST_FIELD_GROUPS["wind"] if c in work]] = np.nan
    work = recompute_effective_avail_and_tier(work)

    # Select exact cycle rows + causal MOSMIX rows (init - 3h)
    direct_mask = work["forecast_init_time_utc"] == init_ts
    parts: list[pd.DataFrame] = [work.loc[direct_mask].copy()]

    if allow_mosmix_causal_pairing and init_ts.hour in (0, 12):
        mos_init = pair_mosmix_cycle_for_init(init_ts)
        mos_mask = (work["model_name"].astype(str) == "dwd_mosmix_l") & (
            work["forecast_init_time_utc"] == mos_init
        )
        if bool(mos_mask.any()):
            mos_df = work.loc[mos_mask].copy()
            # Remap to cycle-relative lead hours so MOSMIX aligns cleanly to (init_ts, lead_h)
            rel_leads = (
                (mos_df["forecast_valid_time_utc"] - init_ts).dt.total_seconds() / 3600.0
            ).to_numpy(dtype=np.float64)
            mos_df["forecast_init_time_utc"] = init_ts
            mos_df["forecast_lead_hours"] = np.rint(rel_leads).astype(np.int16)
            # Keep strictly positive leads matching target grid (e.g. >= 6h)
            mos_df = mos_df.loc[rel_leads >= 6.0].copy()
            if len(mos_df) > 0:
                parts.append(mos_df)

    sub = pd.concat(parts, axis=0, ignore_index=True) if parts else work.iloc[0:0].copy()
    if len(sub) == 0:
        return CutoffGateResult(
            cycle_utc=init_ts,
            cutoff_channel=ch,
            cutoff_mode=mode,
            cutoff_utc=t_cut,
            admitted_df=sub.copy(),
            audit_df=sub.copy(),
            models_included=[],
            models_excluded_cutoff=[],
            models_missing_other=[],
            models_partially_excluded_cutoff={},
            per_model_audit={},
        )

    t_cut_ns = int(t_cut.value)
    valid_ns = sub["forecast_valid_time_utc"].astype("int64").to_numpy()
    lm_valid = sub["upstream_last_modified_utc"].notna().to_numpy(dtype=bool)
    lm_ns = sub["upstream_last_modified_utc"].astype("int64").to_numpy()
    fs_valid = sub["wall_clock_first_seen_utc"].notna().to_numpy(dtype=bool)
    eff_valid = sub["effective_avail_utc"].notna().to_numpy(dtype=bool)
    eff_ns = sub["effective_avail_utc"].astype("int64").to_numpy()
    tier = sub["availability_tier"].astype(str).to_numpy()
    mr = sub["missing_reason"].astype(str).to_numpy()
    is_off = sub["is_official_agency"].fillna(True).astype(bool).to_numpy()

    is_ok = mr == "ok"
    post_valid_ok = (valid_ns > t_cut_ns) if enforce_post_valid_guard else np.ones(len(sub), dtype=bool)

    if mode == "prospective_strict":
        # Strict 5-predicate gate: ok & finite lm & finite fs & live_wallclock_verified & effective_avail <= T_cut
        avail_pass = is_ok & lm_valid & fs_valid & eff_valid & (tier == "live_wallclock_verified") & (eff_ns <= t_cut_ns)
        admitted_mask = avail_pass & post_valid_ok
        cutoff_exceeded_mask = is_ok & (~avail_pass)
        post_valid_rej_mask = avail_pass & (~post_valid_ok)
    else:
        # retroactive_catchup_audit:
        # Official models strictly filtered on authentic upstream_last_modified_utc <= T_cut!
        # Segregated Class-4 (is_official_agency == False) allowed only on `full`.
        off_avail_pass = is_ok & is_off & lm_valid & (lm_ns <= t_cut_ns)
        c4_avail_pass = is_ok & (~is_off) & (ch == "full")
        avail_pass = off_avail_pass | c4_avail_pass
        admitted_mask = avail_pass & post_valid_ok
        cutoff_exceeded_mask = is_ok & (~avail_pass)
        post_valid_rej_mask = avail_pass & (~post_valid_ok)

    audit_df = sub.copy()
    surviving = mask_forecast_groups(audit_df, t_cut, mode).to_numpy()
    cutoff_exceeded_mask |= admitted_mask & ~surviving
    admitted_mask &= surviving
    if (~admitted_mask).any():
        cols = [col for values in FORECAST_FIELD_GROUPS.values() for col in values if col in audit_df]
        audit_df.loc[~admitted_mask, cols] = np.nan
    audit_df.loc[cutoff_exceeded_mask, "missing_reason"] = "cutoff_exceeded"
    audit_df.loc[post_valid_rej_mask, "missing_reason"] = "lead_unsupported"
    admitted_df = audit_df.loc[admitted_mask].copy().reset_index(drop=True)

    # Summarize per-model status for cryptographic ledger metadata
    models_included: set[str] = set()
    models_excluded_cutoff: set[str] = set()
    models_missing_other: set[str] = set()
    models_partially_excluded_cutoff: dict[str, list[int]] = {}
    per_model_audit: dict[str, dict[str, Any]] = {}
    spread_models_audit: dict[str, dict[str, Any]] = {}

    for mname, grp in audit_df.groupby("model_name", sort=True):
        m_str = str(mname)
        n_tot = int(len(grp))
        n_adm = int((grp["missing_reason"] == "ok").sum())
        n_cut = int((grp["missing_reason"] == "cutoff_exceeded").sum())
        n_oth = n_tot - n_adm - n_cut
        orig_grp = sub.loc[grp.index]
        is_spread_only = m_str in SPREAD_DIAGNOSTIC_MODELS or (
            "is_spread" in orig_grp.columns
            and len(orig_grp) > 0
            and bool(orig_grp["is_spread"].fillna(False).astype(bool).all())
        )
        lm_max = orig_grp["upstream_last_modified_utc"].max()
        fs_max = orig_grp["wall_clock_first_seen_utc"].max()
        eff_max = orig_grp["effective_avail_utc"].max()
        tiers_seen = sorted(set(orig_grp["availability_tier"].astype(str)))
        reasons_seen = sorted(set(grp["missing_reason"].astype(str)))
        leads_adm = sorted(int(x) for x in grp.loc[grp["missing_reason"] == "ok", "forecast_lead_hours"].unique())
        leads_cut = sorted(
            int(x) for x in grp.loc[grp["missing_reason"] == "cutoff_exceeded", "forecast_lead_hours"].unique()
        )

        model_audit_rec = {
            "n_rows_total": n_tot,
            "n_rows_admitted": n_adm,
            "n_rows_cutoff_exceeded": n_cut,
            "n_rows_other_missing": n_oth,
            "leads_admitted": leads_adm,
            "leads_cutoff_exceeded": leads_cut,
            "max_upstream_last_modified_utc": format_utc_iso(lm_max),
            "max_wall_clock_first_seen_utc": format_utc_iso(fs_max),
            "max_effective_avail_utc": format_utc_iso(eff_max),
            "availability_tiers": tiers_seen,
            "missing_reasons_after_gate": reasons_seen,
            "is_spread_diagnostic": bool(is_spread_only),
        }
        per_model_audit[m_str] = model_audit_rec

        if is_spread_only:
            # Diagnostic-only spread models are tracked separately and MUST NOT participate in
            # point-snapshot L7 eligibility (`models_included` / `models_excluded_cutoff` / `models_missing_other`).
            spread_models_audit[m_str] = dict(model_audit_rec)
            continue

        # Strictly disjoint partition: models_included ∩ models_excluded_cutoff == ∅.
        # Models with >= 1 admitted lead and >= 1 cutoff-exceeded lead are included and tracked
        # truthfully in models_partially_excluded_cutoff.
        if n_adm > 0:
            models_included.add(m_str)
            if n_cut > 0:
                models_partially_excluded_cutoff[m_str] = list(leads_cut)
        elif n_cut > 0:
            models_excluded_cutoff.add(m_str)
        # A failed lead is independent of the fate of the model's other leads.
        if n_oth > 0:
            models_missing_other.add(m_str)

    return CutoffGateResult(
        cycle_utc=init_ts,
        cutoff_channel=ch,
        cutoff_mode=mode,
        cutoff_utc=t_cut,
        admitted_df=admitted_df,
        audit_df=audit_df.reset_index(drop=True),
        models_included=sorted(models_included),
        models_excluded_cutoff=sorted(models_excluded_cutoff),
        models_missing_other=sorted(models_missing_other),
        models_partially_excluded_cutoff={
            k: models_partially_excluded_cutoff[k] for k in sorted(models_partially_excluded_cutoff)
        },
        per_model_audit=per_model_audit,
        spread_models_audit=spread_models_audit,
    )
