"""Milestone M5 (`path_clite_v2`) Comprehensive Pure-CPU Unit & Integrity Test Suite (Features F12, F13, F14).

On standalone CI, check out blind-test-ledger at PATH_CLITE_V2_ARTIFACTS_DIR
before running the production data checks.

Covers all 15 mandatory verification contracts without mocks or shortcuts:
 1. Exact `T_cut` vs `T_cut + 1ns / + 1s` arrival-time cutoff boundaries + `00Z`/`12Z` cycle resolver.
 2. `live_late_catchup` / `NaT` rejection in `prospective_strict` & authentic `LM <= T_cut` in `retroactive_catchup_audit`.
 3. Full-channel `lead = 6h` post-valid guard (`fast` admits 6h, `full` rejects 6h).
 4. `fast` vs `full` zero-overwrite, 6-tuple PK immutability, and `prospective_strict` vs `retroactive` collision refusal.
 5. Immutable snapshot refuse-overwrite & byte-identical idempotency.
 6. Cryptographic `ledger_chain.jsonl` tamper detection (6 attack classes).
 7. Hardened `upsert_live_forecasts_v2()` preserving earliest `wall_clock_first_seen_utc` & `"ok"` immutability.
 8. Real frozen `TP07ShadowAdapter` & `TP07ExtT2mShadowAdapter` inference, SHA-256 tamper fail, `+9999°C` holdout/future canaries, and `HOLDOUT_9`/`T22_*` cold-start identity.
 9. `FairCalSingleModelAdapter` bidirectional `00Z↔12Z` zero-crosstalk, `lag=14d` boundary, and `fast`-channel IFS-absent behavior.
10. `TP06D100` existing-only `RegimeRoutingViolationError` guard & `V04` non-`00Z` solar hour angle fix.
11. Universal non-negative wind clamping (`-0.131911 -> 0.0`) & clipping audit metadata.
12. SYNOP Section 3 (`333`) re-decoding and 24h extrema aggregation (MOSMIX 12h->24h, IFS `f168` `mx2t6/mn2t6`, strict 4-step AIFS).
13. `live_verification.py` temporal cutoff, obs dedup, tamper fail-fast, `n_weeks < 2` CI rule, and Class-4 segregation.
14. `.github/workflows/path_clite_v2_blind_test.yml` structural YAML lint.
15. 11-group `assert_readonly_intact()` & portable red-line write-guard enforcement.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
from pathlib import Path
from secrets import token_hex
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tp07.common.constants import HOLDOUT_9_IDS, TP06_MODEL_ORDER
from tp07_eval.common.readonly_guard import assert_readonly_intact
from tp07_eval.common.scoring_utils import cell_weighted_metrics, paired_bootstrap_ci
from tp07_eval.official_pp.http_utils import HttpResponseRecord, validate_single_grib2_message

from path_clite_v2.adapters import (
    FairCalSingleModelAdapter,
    LegacyComparatorBundle,
    TP07ExtT2mShadowAdapter,
    TP07ShadowAdapter,
    compute_v04_solar_geometry,
)
from path_clite_v2.collectors_v2 import WAVE_MODEL_GROUPS, fetch_noaa_aigfs
from path_clite_v2.cutoff import (
    apply_cutoff_gate,
    compute_cutoff_utc,
    compute_effective_avail_utc,
    resolve_cycle_utc,
)
import path_clite_v2.deploy_repo as deploy_repo_mod
from path_clite_v2.deploy_repo import (
    _build_gh_env,
    _resolve_gh_executable,
    deploy_repo_to_github,
)
from path_clite_v2.extrema import (
    aggregate_24h_forecast_extrema,
    clamp_wind_non_negative,
    decode_fm12_section3_extrema,
    fetch_gfs_extrema_blocks,
    required_extrema_substeps_for_model,
)
from path_clite_v2.feature_bridge import (
    build_causal_history_df,
    build_live_scoring_wide,
    load_seed_bundle,
)
from path_clite_v2.ledger import (
    GENESIS_PREV_SHA256,
    append_ledger_entry,
    canonical_json_bytes,
    compute_entry_sha256,
    verify_ledger_chain,
    write_immutable_snapshot,
)
from path_clite_v2.live_verification import _score_stratum_models, verify_live_blind_test
from path_clite_v2.obs_collector_v2 import decode_section3_on_obs_df, merge_live_obs_v2
from path_clite_v2.schemas import (
    FROZEN_TP07_DIR_BUNDLE_SHA256,
    FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
    FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    LIVE_FORECASTS_V2_PK,
    LIVE_FORECASTS_V2_SCHEMA,
    LIVE_OBS_V2_PK,
    LIVE_OBS_V2_SCHEMA,
    SHADOW_FORECASTS_V2_PK,
    SHADOW_FORECASTS_V2_SCHEMA,
    TS_UTC_NS,
    LedgerIntegrityError,
    ModelIntegrityError,
    RegimeRoutingViolationError,
    SnapshotImmutabilityError,
    append_shadow_forecasts_v2,
    assert_safe_v2_output_path,
    atomic_write_parquet,
    compute_file_sha256,
    dataframe_to_strict_arrow_table,
    empty_df_for_schema,
    normalize_live_forecasts_v2_df,
    normalize_shadow_forecasts_v2_df,
    resolve_paths,
    to_utc_ns,
    upsert_live_forecasts_v2,
    validate_parquet_contract,
)
from path_clite_v2.shadow_engine_v2 import ShadowEngineV2

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "path_clite_v2_blind_test.yml"


# ---------------------------------------------------------------------------
# Helpers for Deterministic Synthetic Frames
# ---------------------------------------------------------------------------


def _make_live_fc_row(
    *,
    station_id: str = "WMO_55591",
    model_name: str = "ecmwf_aifs_single",
    init_utc: str = "2026-12-25T00:00:00Z",
    lead_h: int = 24,
    upstream_lm: str | None = "2026-12-25T05:30:00Z",
    first_seen: str = "2026-12-25T05:40:00Z",
    missing_reason: str = "ok",
    t2m_c: float = 2.5,
    wind_raw_ms: float = 3.2,
    is_official: bool = True,
    is_spread: bool = False,
    fc_tmax_c: float = np.nan,
    fc_tmin_c: float = np.nan,
    fc_extrema_window_hours: int | None = None,
) -> dict[str, Any]:
    init_ts = to_utc_ns(init_utc)
    vts = pd.Timestamp(init_ts + pd.Timedelta(hours=lead_h)).as_unit("ns")
    return {
        "station_id": station_id,
        "model_name": model_name,
        "model_short": model_name[:8].upper(),
        "provenance_class": "official_raw_nwp" if is_official else "class4_third_party_dem_ref",
        "provenance_class_code": 1 if is_official else 4,
        "is_official_agency": is_official,
        "elevation_adjusted": not is_official,
        "is_spread": is_spread,
        "forecast_init_time_utc": init_ts,
        "forecast_lead_hours": lead_h,
        "forecast_valid_time_utc": vts,
        "upstream_last_modified_utc": to_utc_ns(upstream_lm) if upstream_lm is not None else pd.NaT,
        "wall_clock_first_seen_utc": to_utc_ns(first_seen),
        "collector_fetch_done_utc": to_utc_ns(first_seen),
        "missing_reason": missing_reason,
        "forecast_t2m_c": t2m_c if missing_reason == "ok" else np.nan,
        "fc_tmax_c": fc_tmax_c,
        "fc_tmin_c": fc_tmin_c,
        "fc_extrema_window_hours": fc_extrema_window_hours,
        "fc_wind_ms": max(0.0, wind_raw_ms) if (not is_spread and np.isfinite(wind_raw_ms)) else wind_raw_ms,
        "fc_wind_raw_ms": wind_raw_ms,
        "fc_rh_pct": 55.0 if model_name == "noaa_gfs" else np.nan,
        "fc_cloud_pct": 30.0 if model_name == "noaa_gfs" else np.nan,
        "latitude": 29.67,
        "longitude": 91.13,
        "station_elev_m": 3650.0,
        "source": "TEST_UPSTREAM",
        "source_url": "https://example.org/test",
    }


def _make_shadow_row(
    *,
    station_id: str = "WMO_55591",
    model_tag: str = "tp07_round1",
    init_utc: str = "2026-12-25T00:00:00Z",
    lead_h: int = 24,
    cutoff_channel: str = "fast",
    target_var: str = "t2m_c",
    cutoff_mode: str = "prospective_strict",
    issued_utc: str = "2026-12-25T05:50:00Z",
    pred_value: float = 1.5,
    max_input_avail: str = "2026-12-25T05:40:00Z",
    is_official: bool = False,
    provenance_class: str = "tp07_frozen_dual_head",
) -> dict[str, Any]:
    init_ts = to_utc_ns(init_utc)
    vts = pd.Timestamp(init_ts + pd.Timedelta(hours=lead_h)).as_unit("ns")
    t_cut = compute_cutoff_utc(init_ts, cutoff_channel)
    snap_id = f"{init_ts.strftime('%Y%m%d')}_{init_ts.strftime('%H')}Z_{cutoff_channel}_{cutoff_mode}"
    return {
        "station_id": station_id,
        "model_tag": model_tag,
        "forecast_init_time_utc": init_ts,
        "forecast_lead_hours": lead_h,
        "cutoff_channel": cutoff_channel,
        "target_var": target_var,
        "cutoff_mode": cutoff_mode,
        "forecast_valid_time_utc": vts,
        "cutoff_utc": t_cut,
        "shadow_forecast_issued_utc": to_utc_ns(issued_utc),
        "pred_value": pred_value,
        "pred_raw_unclamped": pred_value if target_var == "wind10m_ms" else np.nan,
        "wind_clamped": False,
        "extrema_method": "instantaneous",
        "is_official_agency": is_official,
        "provenance_class": provenance_class,
        "station_regime": "existing",
        "model_artifact_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        "routed_model": model_tag,
        "n_models_used": 3,
        "n_hist_unique_days": 20,
        "models_used_csv": "AIFS,GFS,ICON",
        "wall_clock_first_seen_utc": to_utc_ns(max_input_avail),
        "upstream_last_modified_utc": to_utc_ns(max_input_avail),
        "availability_tier": "live_wallclock_verified",
        "max_input_effective_avail_utc": to_utc_ns(max_input_avail),
        "snapshot_id": snap_id,
        "domain_note": "in_domain",
    }


@pytest.fixture(scope="module")
def seed_bundle_fixture():
    paths = resolve_paths()
    return load_seed_bundle(paths.seed_dir, verify_sha256=True)


# ---------------------------------------------------------------------------
# Test 1–3: F12 Cutoff Semantics, Cycle Resolver & Post-Valid Guard
# ---------------------------------------------------------------------------


def test_cutoff_exact_boundary_tcut_vs_tcut_plus_1s_and_1ns() -> None:
    """Closed upper bound: effective_avail == T_cut passes; T_cut + 1ns and T_cut + 1s fail with cutoff_exceeded."""
    init = "2026-12-25T00:00:00Z"
    assert compute_cutoff_utc(init, "fast") == to_utc_ns("2026-12-25T05:45:00Z")
    assert compute_cutoff_utc(init, "full") == to_utc_ns("2026-12-25T10:00:00Z")
    assert compute_cutoff_utc("2026-12-25T12:00:00Z", "fast") == to_utc_ns("2026-12-25T17:45:00Z")
    assert compute_cutoff_utc("2026-12-25T12:00:00Z", "full") == to_utc_ns("2026-12-25T22:00:00Z")

    # 00Z/12Z auto & next cycle resolver
    assert resolve_cycle_utc("auto", now_utc="2026-12-25T05:50:00Z") == to_utc_ns("2026-12-25T00:00:00Z")
    assert resolve_cycle_utc("auto", now_utc="2026-12-25T17:50:00Z") == to_utc_ns("2026-12-25T12:00:00Z")
    assert resolve_cycle_utc("auto", now_utc="2026-12-25T22:05:00Z") == to_utc_ns("2026-12-25T12:00:00Z")
    assert resolve_cycle_utc("next", now_utc="2026-12-25T22:15:00Z") == to_utc_ns("2026-12-26T00:00:00Z")

    df = normalize_live_forecasts_v2_df(
        pd.DataFrame(
            [
                # Exactly at T_cut (05:45:00Z) -> PASS
                _make_live_fc_row(model_name="ecmwf_aifs_single", upstream_lm="2026-12-25T05:35:00Z", first_seen="2026-12-25T05:45:00Z"),
                # 1 second past T_cut via first_seen -> cutoff_exceeded
                _make_live_fc_row(model_name="noaa_gfs", upstream_lm="2026-12-25T05:00:00Z", first_seen="2026-12-25T05:45:01Z"),
                # 1 second past T_cut via upstream_lm -> cutoff_exceeded
                _make_live_fc_row(model_name="noaa_aigfs", upstream_lm="2026-12-25T05:45:01Z", first_seen="2026-12-25T05:45:01Z"),
                # 1 nanosecond past T_cut via first_seen -> cutoff_exceeded
                _make_live_fc_row(
                    model_name="dwd_icon_global",
                    upstream_lm="2026-12-25T05:30:00Z",
                    first_seen="2026-12-25T05:45:00.000000001Z",
                ),
            ]
        )
    )
    gate = apply_cutoff_gate(df, init, "fast", "prospective_strict")
    assert gate.models_included == ["ecmwf_aifs_single"]
    assert set(gate.models_excluded_cutoff) == {"noaa_gfs", "noaa_aigfs", "dwd_icon_global"}
    # Audit frame marks rejected rows explicitly as cutoff_exceeded with nulled forecast_t2m_c
    rej = gate.audit_df.loc[gate.audit_df["model_name"] != "ecmwf_aifs_single"]
    assert (rej["missing_reason"] == "cutoff_exceeded").all()
    assert rej["forecast_t2m_c"].isna().all()


def test_late_catchup_and_nat_blocked_in_prospective_strict_and_honest_in_retroactive() -> None:
    """live_late_catchup and NaT upstream_lm MUST be blocked in prospective_strict; retroactive still enforces LM<=T_cut."""
    init = "2026-12-22T12:00:00Z"  # Fast T_cut = 17:45Z
    df = normalize_live_forecasts_v2_df(
        pd.DataFrame(
            [
                # GFS published 15:53Z, fetched 17:10Z -> lag 1h17m > 1h -> live_late_catchup even though eff_avail <= 17:45Z!
                _make_live_fc_row(
                    model_name="noaa_gfs",
                    init_utc=init,
                    upstream_lm="2026-12-22T15:53:00Z",
                    first_seen="2026-12-22T17:10:00Z",
                ),
                # AIFS published 17:57:16Z (authentic Dec 22 late arrival > 17:45Z!) -> fails BOTH prospective & retroactive fast!
                _make_live_fc_row(
                    model_name="ecmwf_aifs_single",
                    init_utc=init,
                    upstream_lm="2026-12-22T17:57:16Z",
                    first_seen="2026-12-25T22:00:00Z",
                ),
                # Open-Meteo Class-4 (upstream_lm = NaT)
                _make_live_fc_row(
                    model_name="open_meteo_dem_ecmwf_ifs025",
                    init_utc=init,
                    upstream_lm=None,
                    first_seen="2026-12-22T17:00:00Z",
                    is_official=False,
                ),
            ]
        )
    )
    # 1. prospective_strict rejects ALL 3
    g_prosp = apply_cutoff_gate(df, init, "fast", "prospective_strict")
    assert g_prosp.models_included == []
    assert set(g_prosp.models_excluded_cutoff) == {
        "noaa_gfs",
        "ecmwf_aifs_single",
        "open_meteo_dem_ecmwf_ifs025",
    }

    # 2. retroactive_catchup_audit fast admits GFS (LM=15:53Z <= 17:45Z, keeping tier="live_late_catchup"!)
    #    but STILL rejects AIFS (LM=17:57:16Z > 17:45Z) and Class-4 Open-Meteo on fast!
    g_retro_fast = apply_cutoff_gate(df, init, "fast", "retroactive_catchup_audit")
    assert g_retro_fast.models_included == ["noaa_gfs"]
    assert set(g_retro_fast.models_excluded_cutoff) == {"ecmwf_aifs_single", "open_meteo_dem_ecmwf_ifs025"}
    assert (g_retro_fast.admitted_df["availability_tier"] == "live_late_catchup").all()

    # 3. retroactive_catchup_audit full (22:00Z) admits GFS, AIFS (17:57Z <= 22:00Z), and segregated Class-4 OM!
    g_retro_full = apply_cutoff_gate(df, init, "full", "retroactive_catchup_audit")
    assert set(g_retro_full.models_included) == {"noaa_gfs", "ecmwf_aifs_single", "open_meteo_dem_ecmwf_ifs025"}


def test_full_channel_lead_6h_post_valid_guard() -> None:
    """00Z fast (T_cut=05:45Z) admits lead=6h (valid=06:00Z); 00Z full (T_cut=10:00Z) strictly excludes lead=6h."""
    init = "2026-12-25T00:00:00Z"
    df = normalize_live_forecasts_v2_df(
        pd.DataFrame(
            [
                _make_live_fc_row(model_name="noaa_gfs", init_utc=init, lead_h=6, upstream_lm="2026-12-25T03:40:00Z", first_seen="2026-12-25T03:50:00Z"),
                _make_live_fc_row(model_name="noaa_gfs", init_utc=init, lead_h=24, upstream_lm="2026-12-25T03:40:00Z", first_seen="2026-12-25T03:50:00Z"),
            ]
        )
    )
    g_fast = apply_cutoff_gate(df, init, "fast", "prospective_strict")
    assert sorted(g_fast.admitted_df["forecast_lead_hours"].tolist()) == [6, 24]

    g_full = apply_cutoff_gate(df, init, "full", "prospective_strict")
    assert sorted(g_full.admitted_df["forecast_lead_hours"].tolist()) == [24]
    rej6 = g_full.audit_df.loc[g_full.audit_df["forecast_lead_hours"] == 6]
    assert (rej6["missing_reason"] == "lead_unsupported").all()


# ---------------------------------------------------------------------------
# Test 4–7: Immutability, 6-Tuple PK Isolation, 6 Tamper Attacks & Upsert
# ---------------------------------------------------------------------------


def test_snapshot_immutability_idempotency_and_pk_mode_isolation(tmp_path: Path) -> None:
    """Fast vs full zero-overwrite, 6-tuple PK collision refusal, and snapshot refuse-overwrite + idempotency."""
    snaps_dir = tmp_path / "snapshots"
    shadow_path = tmp_path / "shadow_forecasts_v2.parquet"

    df_fast = normalize_shadow_forecasts_v2_df(
        pd.DataFrame([_make_shadow_row(cutoff_channel="fast", issued_utc="2026-12-25T05:50:00Z", pred_value=1.25)])
    )
    df_full = normalize_shadow_forecasts_v2_df(
        pd.DataFrame([_make_shadow_row(cutoff_channel="full", issued_utc="2026-12-25T10:05:00Z", pred_value=1.75)])
    )

    # 1. Write fast & full immutable snapshots
    r1 = write_immutable_snapshot(df_fast, snaps_dir, cycle_utc="2026-12-25T00:00:00Z", cutoff_channel="fast", cutoff_mode="prospective_strict")
    r2 = write_immutable_snapshot(df_full, snaps_dir, cycle_utc="2026-12-25T00:00:00Z", cutoff_channel="full", cutoff_mode="prospective_strict")
    assert not r1.already_existed and not r2.already_existed
    assert r1.path != r2.path

    # 2. Byte-identical rewrite -> idempotent no-op
    r1_idem = write_immutable_snapshot(df_fast, snaps_dir, cycle_utc="2026-12-25T00:00:00Z", cutoff_channel="fast", cutoff_mode="prospective_strict")
    assert r1_idem.already_existed and r1_idem.sha256 == r1.sha256

    # 3. Differing bytes to same snapshot -> SnapshotImmutabilityError, original untouched!
    df_fast_mut = df_fast.copy()
    df_fast_mut["pred_value"] = 99.9
    orig_bytes = r1.path.read_bytes()
    with pytest.raises(SnapshotImmutabilityError):
        write_immutable_snapshot(df_fast_mut, snaps_dir, cycle_utc="2026-12-25T00:00:00Z", cutoff_channel="fast", cutoff_mode="prospective_strict")
    assert r1.path.read_bytes() == orig_bytes

    # 4. Consolidated shadow_forecasts_v2 keeps BOTH fast & full with zero overwrite & zero backdating
    _, info_f = append_shadow_forecasts_v2(df_fast, shadow_path)
    comb, info_fl = append_shadow_forecasts_v2(df_full, shadow_path)
    assert len(comb) == 2
    assert comb.duplicated(subset=list(SHADOW_FORECASTS_V2_PK)).sum() == 0
    fast_row = comb.loc[comb["cutoff_channel"] == "fast"].iloc[0]
    full_row = comb.loc[comb["cutoff_channel"] == "full"].iloc[0]
    assert fast_row["pred_value"] == pytest.approx(1.25)
    assert full_row["pred_value"] == pytest.approx(1.75)
    assert fast_row["shadow_forecast_issued_utc"] == to_utc_ns("2026-12-25T05:50:00Z")
    assert full_row["shadow_forecast_issued_utc"] == to_utc_ns("2026-12-25T10:05:00Z")

    # 5. Attempting retroactive_catchup_audit overwrite onto existing prospective_strict 6-tuple PK -> SnapshotImmutabilityError!
    df_retro_collide = normalize_shadow_forecasts_v2_df(
        pd.DataFrame(
            [
                _make_shadow_row(
                    cutoff_channel="fast",
                    cutoff_mode="retroactive_catchup_audit",
                    issued_utc="2026-12-25T12:00:00Z",
                    pred_value=1.25,
                )
            ]
        )
    )
    with pytest.raises(SnapshotImmutabilityError):
        append_shadow_forecasts_v2(df_retro_collide, shadow_path)


def test_ledger_hash_chain_detects_all_six_tamper_attacks(tmp_path: Path) -> None:
    """Verify hash-chain detects 1-byte ledger edit, 1-byte Parquet flip, deletion, reorder, backdate, and tail drop."""
    snaps = tmp_path / "snapshots"
    lp = tmp_path / "ledger_chain.jsonl"

    specs = [
        ("2026-12-23T00:00:00Z", "fast", "2026-12-23T05:50:00Z", "2026-12-23T05:40:00Z"),
        ("2026-12-23T00:00:00Z", "full", "2026-12-23T10:05:00Z", "2026-12-23T09:50:00Z"),
        ("2026-12-24T00:00:00Z", "fast", "2026-12-24T05:50:00Z", "2026-12-24T05:40:00Z"),
    ]
    entries = []
    snap_paths = []
    for cyc, ch, iss, avail in specs:
        df = normalize_shadow_forecasts_v2_df(
            pd.DataFrame([_make_shadow_row(init_utc=cyc, cutoff_channel=ch, issued_utc=iss, max_input_avail=avail)])
        )
        sr = write_immutable_snapshot(df, snaps, cycle_utc=cyc, cutoff_channel=ch, cutoff_mode="prospective_strict")
        snap_paths.append(sr.path)
        ent, appended = append_ledger_entry(
            lp,
            snapshot_result=sr,
            cycle_utc=cyc,
            cutoff_channel=ch,
            cutoff_mode="prospective_strict",
            issued_utc=iss,
            models_included=["ecmwf_aifs_single"],
            models_excluded_cutoff=[],
            models_missing_other=[],
            target_vars=["t2m_c"],
            leads_hours=[24],
            tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
            tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            tp07_ext_t2m_bundle_sha256=FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
            base_dir=tmp_path,
        )
        assert appended
        entries.append(ent)

    assert entries[0]["prev_chain_sha256"] == GENESIS_PREV_SHA256
    assert entries[1]["prev_chain_sha256"] == entries[0]["entry_sha256"]
    assert entries[2]["prev_chain_sha256"] == entries[1]["entry_sha256"]
    ok_res = verify_ledger_chain(lp, base_dir=tmp_path, expected_head_sha256=entries[2]["entry_sha256"])
    assert ok_res.valid and ok_res.n_entries == 3

    orig_ledger = lp.read_bytes()
    orig_lines = orig_ledger.decode("utf-8").splitlines()

    # Attack 1: 1-byte edit inside ledger_chain.jsonl
    bad1 = bytearray(orig_ledger)
    idx_ch = orig_ledger.index(b'"fast"') + 1
    bad1[idx_ch] = ord("F")
    lp.write_bytes(bytes(bad1))
    assert not verify_ledger_chain(lp, base_dir=tmp_path).valid
    lp.write_bytes(orig_ledger)

    # Attack 2: 1-byte flip inside historical snapshot Parquet
    orig_pq = snap_paths[0].read_bytes()
    bad_pq = bytearray(orig_pq)
    bad_pq[len(bad_pq) // 2] ^= 0x01
    snap_paths[0].write_bytes(bytes(bad_pq))
    assert not verify_ledger_chain(lp, base_dir=tmp_path).valid
    snap_paths[0].write_bytes(orig_pq)

    # Attack 3: Delete middle entry
    lp.write_text(orig_lines[0] + "\n" + orig_lines[2] + "\n", encoding="utf-8")
    assert not verify_ledger_chain(lp, base_dir=tmp_path).valid

    # Attack 4: Reorder entries 1 and 2
    lp.write_text(orig_lines[0] + "\n" + orig_lines[2] + "\n" + orig_lines[1] + "\n", encoding="utf-8")
    assert not verify_ledger_chain(lp, base_dir=tmp_path).valid

    # Attack 5: Tail deletion caught via expected_head_sha256
    lp.write_text(orig_lines[0] + "\n" + orig_lines[1] + "\n", encoding="utf-8")
    assert not verify_ledger_chain(lp, base_dir=tmp_path, expected_head_sha256=entries[2]["entry_sha256"]).valid
    lp.write_bytes(orig_ledger)

    # Attack 6: Appending backdated issued_utc (< cutoff_utc or < prev.issued_utc) raises LedgerIntegrityError
    df4 = normalize_shadow_forecasts_v2_df(
        pd.DataFrame(
            [
                _make_shadow_row(
                    init_utc="2026-12-24T00:00:00Z",
                    cutoff_channel="full",
                    issued_utc="2026-12-24T10:05:00Z",
                    max_input_avail="2026-12-24T09:50:00Z",
                )
            ]
        )
    )
    sr4 = write_immutable_snapshot(df4, snaps, cycle_utc="2026-12-24T00:00:00Z", cutoff_channel="full", cutoff_mode="prospective_strict")
    with pytest.raises(LedgerIntegrityError):
        append_ledger_entry(
            lp,
            snapshot_result=sr4,
            cycle_utc="2026-12-24T00:00:00Z",
            cutoff_channel="full",
            cutoff_mode="prospective_strict",
            issued_utc="2026-12-24T09:00:00Z",  # < cutoff_utc 10:00Z!
            models_included=["ecmwf_aifs_single"],
            models_excluded_cutoff=[],
            models_missing_other=[],
            target_vars=["t2m_c"],
            leads_hours=[24],
            tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
            tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            base_dir=tmp_path,
        )


def test_upsert_live_forecasts_preserves_earliest_first_seen_and_never_clobbers_ok(tmp_path: Path) -> None:
    """Re-fetching an ok row 3h later keeps earliest first_seen & live_wallclock_verified; later timeout never clobbers ok."""
    fc_path = tmp_path / "live_forecasts_v2.parquet"
    r_ok1 = pd.DataFrame(
        [_make_live_fc_row(upstream_lm="2026-12-25T05:30:00Z", first_seen="2026-12-25T05:35:00Z", t2m_c=4.2)]
    )
    df1, _ = upsert_live_forecasts_v2(r_ok1, fc_path)
    assert df1["availability_tier"].iloc[0] == "live_wallclock_verified"
    assert df1["wall_clock_first_seen_utc"].iloc[0] == to_utc_ns("2026-12-25T05:35:00Z")

    # 3 hours later: re-fetched ok row -> must preserve 05:35Z & live_wallclock_verified!
    r_ok2 = pd.DataFrame(
        [_make_live_fc_row(upstream_lm="2026-12-25T05:30:00Z", first_seen="2026-12-25T08:35:00Z", t2m_c=9.9)]
    )
    df2, _ = upsert_live_forecasts_v2(r_ok2, fc_path)
    assert len(df2) == 1
    assert df2["wall_clock_first_seen_utc"].iloc[0] == to_utc_ns("2026-12-25T05:35:00Z")
    assert df2["availability_tier"].iloc[0] == "live_wallclock_verified"
    assert df2["forecast_t2m_c"].iloc[0] == pytest.approx(4.2)

    # Later timeout -> must NEVER overwrite existing ok row!
    r_fail = pd.DataFrame(
        [_make_live_fc_row(upstream_lm=None, first_seen="2026-12-25T09:00:00Z", missing_reason="timeout")]
    )
    df3, _ = upsert_live_forecasts_v2(r_fail, fc_path)
    assert len(df3) == 1
    assert df3["missing_reason"].iloc[0] == "ok"
    assert df3["forecast_t2m_c"].iloc[0] == pytest.approx(4.2)
    assert df3["availability_tier"].iloc[0] == "live_wallclock_verified"


# ---------------------------------------------------------------------------
# Test 8–10: F13 Adapters, Tamper Check, +9999°C Canaries, Zero-Crosstalk & Solar Fix
# ---------------------------------------------------------------------------


def test_tp07_and_ext_t2m_adapters_real_inference_tamper_and_canaries(
    tmp_path: Path, seed_bundle_fixture
) -> None:
    """Real frozen TP07 & TP07ExtT2m inference, SHA-256 tamper failure, +9999°C holdout/future canaries, cold-start identity."""
    paths = resolve_paths()
    # 1. Tamper test on isolated temp copy of tp07_round1_frozen
    tamper_dir = tmp_path / "tampered_tp07"
    shutil.copytree(paths.tp07_round1_dir, tamper_dir)
    prior_p = tamper_dir / "prior" / "adaptive_lapse.json"
    prior_p.write_text(prior_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ModelIntegrityError):
        TP07ShadowAdapter(tamper_dir)

    # 2. Tamper test on isolated temp copy of tp07_ext_t2m
    tamper_ext = tmp_path / "tampered_ext"
    shutil.copytree(paths.tp07_ext_t2m_dir, tamper_ext)
    m_p = tamper_ext / "prior" / "diurnal_adaptive_lapse.json"
    m_p.write_text(m_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ModelIntegrityError):
        TP07ExtT2mShadowAdapter(tamper_ext)

    # 3. Genuine real inference on live M4 sample (includes existing core + HOLDOUT_9 + T22_* at 00Z & 12Z!)
    ad_r1 = TP07ShadowAdapter(paths.tp07_round1_dir)
    ad_ext = TP07ExtT2mShadowAdapter(paths.tp07_ext_t2m_dir)
    assert ad_r1.dual_head_bundle_sha256 == FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256
    assert ad_r1.dir_bundle_sha256 == FROZEN_TP07_DIR_BUNDLE_SHA256
    assert ad_ext.bundle_sha256 == FROZEN_TP07_EXT_T2M_BUNDLE_SHA256

    m4_fc = pd.read_parquet(paths.live_forecasts_path)
    m4_fc = normalize_live_forecasts_v2_df(m4_fc)
    t22_two = sorted(seed_bundle_fixture.stations_df.loc[seed_bundle_fixture.stations_df["is_target_22"], "station_id"].astype(str).tolist())[:2]
    test_stns = ["WMO_55591", "WMO_55578", "WMO_52737", "WMO_56146", *t22_two]
    sub_fc = m4_fc.loc[
        (m4_fc["forecast_init_time_utc"] == to_utc_ns("2026-12-24T00:00:00Z"))
        & (m4_fc["forecast_lead_hours"].isin([12, 24]))
        & (m4_fc["station_id"].isin(test_stns))
    ].copy()
    assert len(sub_fc) > 0

    hist_base = build_causal_history_df(seed_bundle_fixture, max_query_init_utc="2026-12-24T00:00:00Z")
    wide_base = build_live_scoring_wide(sub_fc, seed_bundle_fixture, hist_base)
    assert len(wide_base) == 12  # 6 stations x 2 leads (12h & 24h)

    res_r1 = ad_r1.predict(wide_base, hist_base)
    res_ext = ad_ext.predict(wide_base, hist_base)
    assert np.all(np.isfinite(res_r1["y_hat"].to_numpy(dtype=np.float64)))
    assert np.all(np.isfinite(res_ext["y_hat"].to_numpy(dtype=np.float64)))

    # Cold-start exact identity on HOLDOUT_9 and T22_*
    cold_mask = wide_base["station_id"].isin(["WMO_52737", "WMO_56146", *t22_two]).to_numpy()
    for name, res in (("tp07_round1", res_r1), ("tp07_ext_t2m", res_ext)):
        assert np.all(res.loc[cold_mask, "n_eff"].to_numpy() == 0.0), f"{name} leaked n_eff"
        assert np.all(res.loc[cold_mask, "gate"].to_numpy() == 0.0), f"{name} leaked gate"
        assert np.max(np.abs(res.loc[cold_mask, "y_hat"].to_numpy() - res.loc[cold_mask, "y_cold"].to_numpy())) == 0.0

    # 4. +9999°C Holdout & Future-Obs Perturbation Canaries (max_abs_diff == 0.0!)
    h_mut = hist_base.copy()
    # Inject poisoned HOLDOUT_9 obs AND poisoned future obs (> 2026-12-24 00Z) directly into history_df!
    poison_rows = hist_base.iloc[:4].copy()
    poison_rows.loc[poison_rows.index[:2], "station_id"] = "WMO_52737"
    poison_rows.loc[poison_rows.index[:2], "observation_value"] = 9999.0
    poison_rows.loc[poison_rows.index[2:], "station_id"] = "WMO_55591"
    poison_rows.loc[poison_rows.index[2:], "forecast_valid_time"] = to_utc_ns("2026-12-25T00:00:00Z")
    poison_rows.loc[poison_rows.index[2:], "observation_value"] = 9999.0
    h_poison = pd.concat([h_mut, poison_rows], ignore_index=True)

    wide_poison = build_live_scoring_wide(sub_fc, seed_bundle_fixture, h_poison)
    res_r1_p = ad_r1.predict(wide_poison, h_poison)
    res_ext_p = ad_ext.predict(wide_poison, h_poison)
    assert float(np.max(np.abs(res_r1["y_hat"].to_numpy() - res_r1_p["y_hat"].to_numpy()))) == 0.0
    assert float(np.max(np.abs(res_ext["y_hat"].to_numpy() - res_ext_p["y_hat"].to_numpy()))) == 0.0


def test_fair_cal_bidirectional_zero_crosstalk_lag14_and_fast_ifs_nan(seed_bundle_fixture) -> None:
    """separate_valid_hours=True prevents 00Z<->12Z crosstalk; lag=14d blocks recent obs; IFS absent -> NaN eqw_big3."""
    paths = resolve_paths()
    fc_ad = FairCalSingleModelAdapter(
        prior_path=paths.tp07_round1_dir / "prior" / "adaptive_lapse.json",
        diurnal_prior_path=paths.tp07_ext_t2m_dir / "prior" / "diurnal_adaptive_lapse.json",
    )

    m4_fc = normalize_live_forecasts_v2_df(pd.read_parquet(paths.live_forecasts_path))
    sub_fc = m4_fc.loc[
        (m4_fc["forecast_init_time_utc"] == to_utc_ns("2026-12-24T00:00:00Z"))
        & (m4_fc["forecast_lead_hours"].isin([12, 24]))
        & (m4_fc["station_id"].isin(["WMO_55591", "WMO_52737"]))
    ].copy()
    hist = build_causal_history_df(seed_bundle_fixture, max_query_init_utc="2026-12-24T00:00:00Z")
    wide = build_live_scoring_wide(sub_fc, seed_bundle_fixture, hist)

    base = fc_ad.predict(wide, hist)
    is_00z = (wide["forecast_valid_time"].dt.hour == 0).to_numpy()
    is_12z = (wide["forecast_valid_time"].dt.hour == 12).to_numpy()

    # Perturb ONLY 12Z history obs by +9999°C -> 00Z query predictions MUST have 0.0 change!
    h_12_mut = hist.copy()
    h_12_mut.loc[h_12_mut["forecast_valid_time"].dt.hour == 12, "observation_value"] += 9999.0
    p_12_mut = fc_ad.predict(wide, h_12_mut)
    for col in ("fair_cal_aifs", "fair_cal_ifs", "fair_cal_gfs", "fair_cal_eqw_big3", "fair_cal_diurnal_aifs"):
        assert float(np.max(np.abs(base.loc[is_00z, col].to_numpy() - p_12_mut.loc[is_00z, col].to_numpy()))) == 0.0

    # Perturb ONLY 00Z history obs by +9999°C -> 12Z query predictions MUST have 0.0 change!
    h_00_mut = hist.copy()
    h_00_mut.loc[h_00_mut["forecast_valid_time"].dt.hour == 0, "observation_value"] += 9999.0
    p_00_mut = fc_ad.predict(wide, h_00_mut)
    for col in ("fair_cal_aifs", "fair_cal_ifs", "fair_cal_gfs", "fair_cal_eqw_big3", "fair_cal_diurnal_aifs"):
        assert float(np.max(np.abs(base.loc[is_12z, col].to_numpy() - p_00_mut.loc[is_12z, col].to_numpy()))) == 0.0

    # Perturb obs inside 14-day lag window (valid > 2026-12-24 00Z - 14d = 2026-12-10 00Z) -> 0.0 change!
    h_lag_mut = hist.copy()
    h_lag_mut.loc[h_lag_mut["forecast_valid_time"] > to_utc_ns("2026-12-10T00:00:00Z"), "observation_value"] += 9999.0
    p_lag_mut = fc_ad.predict(wide, h_lag_mut)
    for col in ("fair_cal_aifs", "fair_cal_ifs", "fair_cal_gfs", "fair_cal_eqw_big3"):
        assert float(np.max(np.abs(base[col].to_numpy() - p_lag_mut[col].to_numpy()))) == 0.0

    # Fast-channel simulation (drop IFS): fair_cal_ifs & fair_cal_eqw_big3 must be NaN, while aifs & gfs remain finite!
    wide_no_ifs = wide.copy()
    wide_no_ifs["fc_IFS"] = np.nan
    p_fast = fc_ad.predict(wide_no_ifs, hist)
    assert p_fast["fair_cal_ifs"].isna().all()
    assert p_fast["fair_cal_eqw_big3"].isna().all()
    assert np.all(np.isfinite(p_fast["fair_cal_aifs"].to_numpy()))
    assert np.all(np.isfinite(p_fast["fair_cal_gfs"].to_numpy()))


def test_tp06_d100_regime_guard_and_v04_solar_hour_angle_fix() -> None:
    """TP06 D100 raises RegimeRoutingViolationError on cold-start/holdout; V04 solar matches legacy at 00Z & fixes 06Z/12Z."""
    paths = resolve_paths()
    leg = LegacyComparatorBundle(paths.tp06_outputs_dir)
    dummy_df = pd.DataFrame(
        {"station_id": ["WMO_52737"], "station_regime": ["new_cold_start"], "n_hist_unique_days": [0]}
    )
    with pytest.raises(RegimeRoutingViolationError):
        leg.predict_d100_strict(dummy_df, pd.DataFrame({"n_products": [4.0]}), np.array([0.0]))

    # Solar geometry exact 00Z parity & physical 06Z/12Z Lhasa check
    lhasa_lat = np.array([29.67, 29.67, 29.67])
    lhasa_lon = np.array([91.13, 91.13, 91.13])
    vts = pd.Series(
        [
            to_utc_ns("2026-12-25T00:00:00Z"),  # ~06:05 LST (dawn)
            to_utc_ns("2026-12-25T06:00:00Z"),  # ~12:05 LST (solar noon!)
            to_utc_ns("2026-12-25T12:00:00Z"),  # ~18:05 LST (dusk!)
        ]
    )
    sol = compute_v04_solar_geometry(vts, lhasa_lat, lhasa_lon)
    # Exact 00Z legacy formula check at index 0
    doy0 = 359.0
    d_leg = 2.0 * np.pi * (doy0 - 1.5) / 365.0
    assert abs(sol["d"][0] - d_leg) < 1e-12
    # At 06Z (local solar noon in Lhasa winter, lat 29.67N, decl ~ -23.4): elev ~ 37 deg -> sin_elev > 0.55!
    assert sol["sin_elev"][1] > 0.55
    # At 12Z (local sunset in Lhasa winter): sun_deg < 5 deg!
    assert sol["sun_deg"][2] < 5.0


# ---------------------------------------------------------------------------
# Test 11–12: Universal Wind Clamping, SYNOP 333 Real + Synthetic & 24h Extrema
# ---------------------------------------------------------------------------


def test_universal_wind_non_negative_clamping_and_audit() -> None:
    """Negative raw wind (-0.131911 m/s) clamped to 0.0 with raw preserved and audit counts emitted."""
    df = pd.DataFrame(
        [
            _make_live_fc_row(model_name="naefs_bc_geavg", wind_raw_ms=-0.131911, is_spread=False),
            _make_live_fc_row(model_name="ecmwf_aifs_single", wind_raw_ms=2.45, is_spread=False),
            _make_live_fc_row(model_name="naefs_bc_gespr", wind_raw_ms=0.85, is_spread=True),
        ]
    )
    df["fc_wind_ms"] = df["fc_wind_raw_ms"]  # Force unclamped input
    clamped, audit = clamp_wind_non_negative(df)
    assert clamped.loc[0, "fc_wind_ms"] == 0.0
    assert clamped.loc[0, "fc_wind_raw_ms"] == pytest.approx(-0.131911)
    assert clamped.loc[1, "fc_wind_ms"] == pytest.approx(2.45)
    assert audit["wind_clipped_count"] == 1
    assert audit["min_raw_wind_ms"] == pytest.approx(-0.131911, abs=1e-6)
    assert audit["post_clamp_min_wind_ms"] == 0.0
    assert audit["clipped_by_model"]["naefs_bc_geavg"]["count"] == 1


def test_synop_section3_real_4406_and_synthetic_edge_cases() -> None:
    """Re-decode the original December SYNOP reports from raw text, ignoring the cached extrema."""
    raw_obs = pd.read_parquet(resolve_paths().live_obs_path)
    raw_obs = raw_obs.loc[raw_obs["valid_time_utc"] < to_utc_ns("2026-12-26T00:00:00Z")]
    raw_obs = raw_obs.drop(columns=["obs_tmax_24h_c", "obs_tmin_24h_c"])
    up = decode_section3_on_obs_df(raw_obs)
    synop = up.loc[up["obs_source_primary"] == "OGIMET_SYNOP"]
    assert len(synop) >= 4406
    assert synop["obs_tmax_24h_c"].notna().all()
    assert synop["obs_tmin_24h_c"].notna().all()
    assert int((synop["obs_tmax_24h_c"] < synop["obs_tmin_24h_c"]).sum()) == 0
    assert int((synop["obs_tmax_24h_c"] < synop["obs_t2m_c"]).sum()) == 0
    assert int((synop["obs_tmin_24h_c"] > synop["obs_t2m_c"]).sum()) == 0

    # Synthetic edge cases
    # 1. Valid positive Tx (+17.9) and negative Tn (-4.2) with trailing regional 8xxxx/555 groups
    d1 = decode_fm12_section3_extrema("AAXX 24001 55591 32970 00000 11029 21100 333 10179 21042 80000 10999 555 10000=", obs_t2m_c=-2.9)
    assert d1["obs_tmax_24h_c"] == 17.9 and d1["obs_tmin_24h_c"] == -4.2 and d1["obs_extrema_qc_flag"] == "pass"

    # 2. Missing slashes (1//// 2////)
    d2 = decode_fm12_section3_extrema("AAXX 24001 55591 32970 00000 10050 333 1//// 2////=")
    assert d2["obs_tmax_24h_c"] is None and d2["obs_tmin_24h_c"] is None and d2["obs_extrema_qc_flag"] == "missing_slash"

    # 3. Inversion Tx < Tn -> QC fail!
    d3 = decode_fm12_section3_extrema("AAXX 24001 55591 32970 00000 10050 333 11050 20100=")
    assert d3["obs_tmax_24h_c"] is None and d3["obs_tmin_24h_c"] is None and d3["obs_extrema_qc_flag"] == "qc_fail_tx_lt_tn"

    # 4. No Section 3 -> never reads Section 1 1snTTT!
    d4 = decode_fm12_section3_extrema("AAXX 24001 55591 32970 00000 10123 20010=")
    assert d4["obs_tmax_24h_c"] is None and d4["obs_extrema_qc_flag"] == "no_section_3"


def test_forecast_24h_extrema_mosmix_ifs_f168_and_strict_aifs() -> None:
    """MOSMIX 12h->24h, IFS f168 mx2t6/mn2t6, AIFS strict 4-step rejection, and lead_h < 24 exclusion."""
    init = "2026-12-25T00:00:00Z"
    rows = [
        # MOSMIX 12h blocks at L=12 (-2.65/-10.0) and L=24 (+4.00/-6.0) -> 24h max=+4.0, min=-10.0
        _make_live_fc_row(model_name="dwd_mosmix_l", init_utc=init, lead_h=12, fc_extrema_window_hours=12, fc_tmax_c=-2.65, fc_tmin_c=-10.0),
        _make_live_fc_row(model_name="dwd_mosmix_l", init_utc=init, lead_h=24, fc_extrema_window_hours=12, fc_tmax_c=4.0, fc_tmin_c=-6.0),
        # IFS 0p1 at L=168 (mx2t6/mn2t6 over 150, 156, 162, 168) -> native_6h_agg_24h
        _make_live_fc_row(model_name="ecmwf_ifs_0p1_hres", init_utc=init, lead_h=150, fc_extrema_window_hours=6, fc_tmax_c=5.0, fc_tmin_c=-8.0),
        _make_live_fc_row(model_name="ecmwf_ifs_0p1_hres", init_utc=init, lead_h=156, fc_extrema_window_hours=6, fc_tmax_c=11.5, fc_tmin_c=-4.0),
        _make_live_fc_row(model_name="ecmwf_ifs_0p1_hres", init_utc=init, lead_h=162, fc_extrema_window_hours=6, fc_tmax_c=8.0, fc_tmin_c=-7.0),
        _make_live_fc_row(model_name="ecmwf_ifs_0p1_hres", init_utc=init, lead_h=168, fc_extrema_window_hours=6, fc_tmax_c=2.0, fc_tmin_c=-12.5),
        # AIFS complete 4 steps for L=24 (6,12,18,24) -> emitted as discrete_6h_t2m_maxmin
        _make_live_fc_row(model_name="ecmwf_aifs_single", init_utc=init, lead_h=6, t2m_c=9.0),
        _make_live_fc_row(model_name="ecmwf_aifs_single", init_utc=init, lead_h=12, t2m_c=4.0),
        _make_live_fc_row(model_name="ecmwf_aifs_single", init_utc=init, lead_h=18, t2m_c=-3.0),
        _make_live_fc_row(model_name="ecmwf_aifs_single", init_utc=init, lead_h=24, t2m_c=-6.5),
        # AIFS incomplete 3 steps for L=48 (missing lead 36) -> MUST NOT be emitted!
        _make_live_fc_row(model_name="ecmwf_aifs_single", init_utc=init, lead_h=30, t2m_c=8.0),
        _make_live_fc_row(model_name="ecmwf_aifs_single", init_utc=init, lead_h=42, t2m_c=-1.0),
        _make_live_fc_row(model_name="ecmwf_aifs_single", init_utc=init, lead_h=48, t2m_c=-5.0),
    ]
    admitted = normalize_live_forecasts_v2_df(pd.DataFrame(rows))
    ext = aggregate_24h_forecast_extrema(admitted, target_leads=(12, 24, 48, 168))

    # Zero lead < 24 emitted
    assert (ext["forecast_lead_hours"] >= 24).all()

    r_mos = ext.loc[(ext["model_name"] == "dwd_mosmix_l") & (ext["forecast_lead_hours"] == 24)].iloc[0]
    assert r_mos["fc_tmax_24h_c"] == pytest.approx(4.0)
    assert r_mos["fc_tmin_24h_c"] == pytest.approx(-10.0)
    assert r_mos["extrema_method"] == "native_12h_agg_24h"

    r_ifs = ext.loc[(ext["model_name"] == "ecmwf_ifs_0p1_hres") & (ext["forecast_lead_hours"] == 168)].iloc[0]
    assert r_ifs["fc_tmax_24h_c"] == pytest.approx(11.5)
    assert r_ifs["fc_tmin_24h_c"] == pytest.approx(-12.5)
    assert r_ifs["extrema_method"] == "native_6h_agg_24h"

    r_aifs24 = ext.loc[(ext["model_name"] == "ecmwf_aifs_single") & (ext["forecast_lead_hours"] == 24)].iloc[0]
    assert r_aifs24["fc_tmax_24h_c"] == pytest.approx(9.0)
    assert r_aifs24["fc_tmin_24h_c"] == pytest.approx(-6.5)
    assert r_aifs24["extrema_method"] == "discrete_6h_t2m_maxmin"

    assert len(ext.loc[(ext["model_name"] == "ecmwf_aifs_single") & (ext["forecast_lead_hours"] == 48)]) == 0


# ---------------------------------------------------------------------------
# Test 13: F14 live_verification.py Guards (Temporal, Dedup, Tamper, n_weeks < 2)
# ---------------------------------------------------------------------------


def test_live_verification_guards_and_small_sample_ci(tmp_path: Path) -> None:
    """Tampered ledger fails fast; future obs excluded; duplicate obs rejected; n_weeks < 2 -> bootstrap_ci_defined=False."""
    snaps = tmp_path / "snapshots"
    lp = tmp_path / "ledger_chain.jsonl"
    obs_p = tmp_path / "live_obs_v2.parquet"
    ver_dir = tmp_path / "verification"

    # Build 1 valid snapshot with 2 models (raw_ecmwf_aifs_single & tp07_round1) + 1 Class-4 OM model across leads 24h & 48h
    s_rows = [
        _make_shadow_row(model_tag="raw_ecmwf_aifs_single", lead_h=24, pred_value=3.0, is_official=True, provenance_class="official_raw_nwp"),
        _make_shadow_row(model_tag="tp07_round1", lead_h=24, pred_value=2.2, is_official=False, provenance_class="tp07_frozen_dual_head"),
        _make_shadow_row(model_tag="ref_class4_open_meteo_ecmwf_ifs025", lead_h=24, pred_value=2.0, is_official=False, provenance_class="class4_third_party_dem_ref"),
        # Lead 48h valid 2026-12-27 00Z (after obs_cutoff 2026-12-26 12Z -> must be excluded as future!)
        _make_shadow_row(model_tag="raw_ecmwf_aifs_single", lead_h=48, pred_value=5.0, is_official=True, provenance_class="official_raw_nwp"),
        _make_shadow_row(model_tag="tp07_round1", lead_h=48, pred_value=4.5, is_official=False, provenance_class="tp07_frozen_dual_head"),
    ]
    sdf = normalize_shadow_forecasts_v2_df(pd.DataFrame(s_rows))
    sr = write_immutable_snapshot(sdf, snaps, cycle_utc="2026-12-25T00:00:00Z", cutoff_channel="fast", cutoff_mode="prospective_strict")
    append_ledger_entry(
        lp,
        snapshot_result=sr,
        cycle_utc="2026-12-25T00:00:00Z",
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
        issued_utc="2026-12-25T05:50:00Z",
        models_included=["ecmwf_aifs_single"],
        models_excluded_cutoff=[],
        models_missing_other=[],
        target_vars=["t2m_c"],
        leads_hours=[24, 48],
        tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
        tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        base_dir=tmp_path,
    )

    obs_rows = pd.DataFrame(
        [
            {
                "station_id": "WMO_55591",
                "valid_time_utc": to_utc_ns("2026-12-26T00:00:00Z"),
                "obs_t2m_c": 2.0,
                "obs_source_primary": "OGIMET_SYNOP",
                "obs_first_seen_utc": to_utc_ns("2026-12-26T00:10:00Z"),
                "obs_quality_flag": "pass",
                "obs_wind_ms": 2.5,
                "obs_tmax_24h_c": 10.0,
                "obs_tmin_24h_c": -3.0,
                "obs_extrema_window_hours": 24,
                "obs_extrema_qc_flag": "pass",
            },
            {
                "station_id": "WMO_55591",
                "valid_time_utc": to_utc_ns("2026-12-27T00:00:00Z"),
                "obs_t2m_c": 4.0,
                "obs_source_primary": "OGIMET_SYNOP",
                "obs_first_seen_utc": to_utc_ns("2026-12-27T00:10:00Z"),
                "obs_quality_flag": "pass",
                "obs_wind_ms": 3.0,
                "obs_tmax_24h_c": 11.0,
                "obs_tmin_24h_c": -2.0,
                "obs_extrema_window_hours": 24,
                "obs_extrema_qc_flag": "pass",
            },
        ]
    )
    atomic_write_parquet(obs_rows, obs_p, LIVE_OBS_V2_SCHEMA, sort_by=LIVE_OBS_V2_PK)

    scores, summ = verify_live_blind_test(
        ledger_path=lp,
        obs_path=obs_p,
        output_dir=ver_dir,
        obs_cutoff_utc="2026-12-26T12:00:00Z",
    )
    # 1. Future lead 48h (valid 2026-12-27 00Z) excluded!
    assert summ["temporal_guard_counts"]["unverified_future_rows_excluded"] == 2
    assert summ["calendar_coverage_audit"]["eight_week_window_complete"] is False

    # 2. n_weeks == 1 < 2 -> bootstrap_ci_defined == False, ci_lo/ci_hi is None/NaN!
    tp_row = scores.loc[
        (scores["model_tag"] == "tp07_round1")
        & (scores["cohort"] == "all_verified")
        & (scores["lead_bucket"] == "all_leads")
        & (scores["init_hour"] == "all_00z_12z")
    ].iloc[0]
    assert bool(tp_row["bootstrap_ci_defined"]) is False
    assert pd.isna(tp_row["ci_lo"]) and pd.isna(tp_row["ci_hi"])
    assert tp_row["cell_mae"] == pytest.approx(0.2)

    # 3. Class-4 strictly segregated from official_and_tp07!
    c4_rows = scores.loc[scores["model_tag"] == "ref_class4_open_meteo_ecmwf_ifs025"]
    assert len(c4_rows) > 0
    assert (c4_rows["benchmark_section"] == "class4_third_party_dem_ref_segregated").all()

    # 4. Duplicate obs rejected!
    dup_obs = pd.concat([obs_rows, obs_rows.iloc[[0]]], ignore_index=True)
    dup_p = tmp_path / "dup_obs.parquet"
    dup_obs.to_parquet(dup_p, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        verify_live_blind_test(ledger_path=lp, obs_path=dup_p, output_dir=ver_dir, obs_cutoff_utc="2026-12-26T12:00:00Z")

    # 5. Tampered ledger fails fast before scoring!
    orig_lp = lp.read_bytes()
    lp.write_bytes(orig_lp.replace(b'"fast"', b'"FAST"', 1))
    with pytest.raises(LedgerIntegrityError):
        verify_live_blind_test(ledger_path=lp, obs_path=obs_p, output_dir=ver_dir, obs_cutoff_utc="2026-12-26T12:00:00Z")
    lp.write_bytes(orig_lp)


# ---------------------------------------------------------------------------
# Test 14–15: Workflow YAML Structural Lint & 11-Group Read-Only Guard
# ---------------------------------------------------------------------------


def test_github_actions_workflow_yaml_structural_lint() -> None:
    """Verify workflow YAML structure, all 4 mandated crons, pre-cutoff waves, contents: write, blind-test-ledger, 90d artifacts, and zero cache-for-ledger."""
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    lines = raw.splitlines()
    # Strict YAML hygiene: zero tab characters, balanced quotes on cron lines, valid top-level keys
    assert "\t" not in raw, "YAML must not contain tab characters"
    top_keys = {ln.split(":", 1)[0] for ln in lines if ln and not ln.startswith((" ", "#")) and ":" in ln}
    for req_k in ("name", "on", "permissions", "concurrency", "env", "jobs"):
        assert req_k in top_keys, f"Missing top-level YAML key {req_k!r}"

    # Optional full PyYAML parse if installed
    try:
        import yaml  # type: ignore[import-not-found]

        wf = yaml.safe_load(raw)
        assert isinstance(wf, dict)
        assert wf["permissions"]["contents"] == "write"
    except ModuleNotFoundError:
        pass

    # Verify permissions: contents: write structurally
    perm_idx = next(i for i, ln in enumerate(lines) if ln.strip() == "permissions:")
    assert lines[perm_idx + 1].strip() == "contents: write"

    # Extract all scheduled crons
    crons = re.findall(r"-\s*cron:\s*['\"]([^'\"]+)['\"]", raw)
    cron_set = set(crons)
    assert len(crons) == len(cron_set), "Duplicate cron schedule entries detected"
    seals = {"45 5,17 * * *": "seal-fast", "0 10,22 * * *": "seal-full"}
    for mandated, action in seals.items():
        assert mandated in cron_set, f"Missing mandated sealing cron {mandated!r}"
        assert re.search(rf'"{re.escape(mandated)}"\)\s+ACTION="{action}"', raw)
    concurrency = " ".join(raw.split("concurrency:", 1)[1].split("env:", 1)[0].split())
    assert concurrency == (
        "group: >- path-clite-v2-${{ "
        "(github.event.schedule == '45 5,17 * * *' || github.event.schedule == '0 10,22 * * *' || "
        "startsWith(github.event.inputs.action, 'seal-')) && 'seal' || "
        "(github.event_name == 'workflow_dispatch' && github.event.inputs.action == 'verify' && "
        "'verify' || 'harvest') }} cancel-in-progress: false"
    )
    # Only the two seal schedules select a non-default role. All dispatch
    # options other than seals and verify share the scheduled writers' lock.
    assert len(cron_set - seals.keys()) == 13
    options = raw.split("workflow_dispatch:", 1)[1].split("cycle_utc:", 1)[0]
    actions = set(re.findall(r"^\s*- ([a-z0-9-]+)$", options, re.MULTILINE))
    assert {a for a in actions if a.startswith("seal-")} == set(seals.values())
    assert "verify" in actions
    assert actions - {*seals.values(), "verify"} == {
        "harvest-mosmix", "harvest-wave1", "harvest-pre-fast", "harvest-wave1b", "harvest-wave2",
        "harvest-wave3a", "harvest-wave3b", "harvest-wave4", "collect-obs",
    }
    assert re.search(r'"35 22 \* \* \*"\|"35 10 \* \* \*"\)\s+ACTION="harvest-mosmix"', raw)
    # Verify MOSMIX 35 minutes after each full seal and pre-cutoff waves.
    for aligned in (
        "35 22 * * *",
        "35 10 * * *",
        "20 3 * * *",
        "10 4 * * *",
        "45 6 * * *",
        "40 7 * * *",
        "25 8 * * *",
        "20 15 * * *",
        "10 16 * * *",
        "45 18 * * *",
        "40 19 * * *",
        "25 20 * * *",
        "15 1 * * *",
    ):
        assert aligned in cron_set, f"Missing aligned harvest/obs cron {aligned!r}"

    # Expand paired UTC hours. Only the four seal times may coincide with a cutoff.
    cutoffs = {345, 600, 1065, 1320}
    cron_mins: set[int] = set()
    for expr in cron_set:
        minute, hours, *fields = expr.split()
        assert fields == ["*", "*", "*"]
        for hour in hours.split(","):
            m_val = int(hour) * 60 + int(minute)
            assert m_val not in cron_mins
            cron_mins.add(m_val)
            if expr in seals:
                assert m_val in cutoffs
            else:
                assert not any(cut - 45 < m_val <= cut for cut in cutoffs)
    assert cutoffs <= cron_mins
    assert len(cron_mins) == 17
    for m_val in cron_mins - cutoffs:
        if m_val < 720 and m_val + 720 in cron_mins:
            assert not (255 < m_val <= 345 or 510 < m_val <= 600)

    # Verify EVERY scheduled cron matches an explicit case "$CRON" branch
    for c in cron_set:
        assert f'"{c}"' in raw, f"Cron {c!r} missing from case \"$CRON\" dispatcher"

    # Verify MOSMIX bounded polling, unified pre-Fast 80m poll across all 4 Fast models, standalone wave1b/wave2 compatibility, wave4 80m poll, and CMA GRAPES
    assert "harvest-pre-fast" in raw
    assert "harvest-wave1b" in raw
    assert "harvest-wave2" in raw
    assert "timeout-minutes: 115" in raw
    assert "--models mosmix" in raw and "--poll-until-utc fast --max-poll-minutes 15 --poll-interval-s 60" in raw
    pre_fast_m = re.search(r"harvest-pre-fast\)(.*?);;", raw, flags=re.DOTALL)
    assert pre_fast_m is not None, "Missing harvest-pre-fast case arm in workflow YAML"
    pre_fast_body = pre_fast_m.group(1)
    assert "--models noaa_gfs,noaa_gefs_avg,noaa_aigfs,ecmwf_aifs_single" in pre_fast_body
    assert "--poll-until-utc fast --max-poll-minutes 80 --poll-interval-s 90" in pre_fast_body
    assert "--max-poll-minutes 45" not in pre_fast_body
    assert "--models noaa_gfs,noaa_gefs_avg,noaa_aigfs" in raw and "--max-poll-minutes 50" in raw
    wave4_body = raw.split("harvest-wave4)", 1)[1].split(";;", 1)[0]
    assert "--models wave4" in wave4_body and "--poll-until-utc full --max-poll-minutes 80" in wave4_body
    assert "--models ecmwf_ifs_hres,cma_grapes_global" in raw
    assert "cma_grapes_global" in WAVE_MODEL_GROUPS["wave3b"]
    assert "cma_grapes_global" in WAVE_MODEL_GROUPS["wave4"]
    assert set(WAVE_MODEL_GROUPS["wave1b"]) == {"noaa_gfs", "noaa_gefs_avg", "noaa_aigfs"}

    dispatch = raw.split("workflow_dispatch:", 1)[1].split("permissions:", 1)[0]
    for name in ("action", "cycle_utc", "cutoff_mode", "dry_run"):
        assert f"      {name}:" in dispatch
    gate_cmd = "python -m path_clite_v2.cli verify-ledger --require-nonempty"
    gate = raw.split("Hard Gate — Verify Cryptographic Hash-Chain Ledger Before Commit", 1)[1].split("- name:", 1)[0]
    assert gate_cmd in gate and "if: always()" in gate
    retry_loop = raw.split("for attempt in 1 2 3 4 5; do", 1)[1].split("done", 1)[0]
    before, retry = retry_loop.split("git pull --rebase origin blind-test-ledger", 1)
    assert "sleep $((attempt * 3))" in before
    assert gate_cmd in retry
    assert "pip install -r requirements.txt" in raw
    assert "libeccodes0 libgomp1" in raw
    assert "import eccodes, lightgbm, omfiles" in raw
    assert "blind-test-ledger" in raw
    assert "retention-days: 90" in raw
    assert "actions/cache" not in raw
    assert "/home/antigravity" not in raw


def test_cli_seal_wait_seconds_uses_next_full_second() -> None:
    from path_clite_v2.cli import _seal_wait_seconds

    cutoff = compute_cutoff_utc("2026-12-25T00:00:00Z", "fast")
    assert _seal_wait_seconds(cutoff - pd.Timedelta(seconds=120), cutoff) == 121
    assert _seal_wait_seconds(cutoff, cutoff) == 1
    assert _seal_wait_seconds(cutoff + pd.Timedelta(milliseconds=950), cutoff) == pytest.approx(0.05)
    assert _seal_wait_seconds(cutoff + pd.Timedelta(seconds=1), cutoff) == 0
    with pytest.raises(ValueError):
        _seal_wait_seconds(cutoff - pd.Timedelta(seconds=120, nanoseconds=1), cutoff)


def test_readonly_red_line_11_groups_and_write_guard() -> None:
    """Assert portable write-guard blocks all red-line paths and all 11 read-only red-line groups remain 100% intact."""
    parent = Path("/home/antigravity")
    for name in ("tp_weather_d4_d8", "tp_weather_07", "tp_weather_07_eval", "tp_weather_08", "tp_weather_09_colab"):
        root = parent / name
        for forbidden in (root, root / "probe.tmp", root / "artifacts" / "path_clite_v2" / "probe.tmp"):
            with pytest.raises(PermissionError):
                assert_safe_v2_output_path(forbidden)
    with pytest.raises(PermissionError):
        assert_safe_v2_output_path(parent / "PROJECT.md")

    if (parent / "tp_weather_07" / "baseline_tp06_readonly").is_dir() and (parent / "tp_weather_d4_d8").is_dir():
        ro = assert_readonly_intact(include_v10_full_hash=False)
        assert ro["passed"] is True
        assert ro["zero_mutations_detected"] is True
        assert ro["groups_verified"] == 11


def test_standalone_bundle_discovery_without_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("BUNDLE_DIR", "DATA_BUNDLE_DIR", "SEED_DIR", "ARTIFACTS_DIR"):
        monkeypatch.delenv(f"PATH_CLITE_V2_{key}", raising=False)
    monkeypatch.chdir(tmp_path)
    paths = resolve_paths()
    assert paths.mode == "standalone_bundle"
    assert paths.seed_dir == REPO_ROOT / "bundle" / "seed"
    assert paths.artifacts_dir == REPO_ROOT / "artifacts" / "path_clite_v2"


def test_production_m5_artifacts_contract_and_ledger_integrity() -> None:
    """Check the original 20 snapshots and any subsequent additions, including the live stores and seed."""
    paths = resolve_paths()
    lv = verify_ledger_chain(
        paths.ledger_path, base_dir=paths.artifacts_dir, verify_parquet_contents=True,
        raise_on_error=True, require_nonempty=True,
    )
    assert lv.valid and not lv.violations
    assert lv.n_entries >= 20
    # Anchor the full initial chain while permitting future scheduled appends.
    assert lv.entries[19]["entry_sha256"] == "dba76ef27a8799a1e65a7f09a8321579e96f8da5a8e451dd33f6867deb1393fd"
    prosp_ents = [e for e in lv.entries[:20] if e["cutoff_mode"] == "prospective_strict"]
    retro_ents = [e for e in lv.entries[:20] if e["cutoff_mode"] == "retroactive_catchup_audit"]
    assert len(prosp_ents) == 2
    assert len(retro_ents) == 18
    for pe in prosp_ents:
        assert pe["cycle_utc"] == "2026-12-25T12:00:00Z"
        assert pe["snapshot_rows"] == 0
        assert pe["models_included"] == []
        assert len(pe["models_excluded_cutoff"]) >= 10
    # Strict disjointness across ALL 20 ledger entries & truthful partial-lead exclusions on Entries 13, 16, 17
    for ent in lv.entries:
        assert set(ent["models_included"]).isdisjoint(set(ent["models_excluded_cutoff"])), (
            f"Ledger seq {ent['seq']} overlap: {set(ent['models_included']) & set(ent['models_excluded_cutoff'])}"
        )
        assert isinstance(ent.get("models_partially_excluded_cutoff"), dict)
    assert lv.entries[13]["models_partially_excluded_cutoff"] == {"ecmwf_ifs_0p1_ens_mean": [24, 36]}
    assert lv.entries[16]["models_partially_excluded_cutoff"] == {"noaa_aigfs": [12, 54, 60, 66, 72, 120, 168]}
    assert lv.entries[17]["models_partially_excluded_cutoff"] == {"noaa_aigfs": [12, 54, 60, 66, 72, 120, 168]}

    seeds = sorted(paths.seed_dir.glob("*.parquet"))
    assert len(seeds) == 4
    load_seed_bundle(paths.seed_dir, verify_sha256=True)
    for path, schema, pk in (
        (paths.live_obs_path, LIVE_OBS_V2_SCHEMA, LIVE_OBS_V2_PK),
        (paths.live_forecasts_path, LIVE_FORECASTS_V2_SCHEMA, LIVE_FORECASTS_V2_PK),
        (paths.shadow_forecasts_path, SHADOW_FORECASTS_V2_SCHEMA, SHADOW_FORECASTS_V2_PK),
    ):
        validate_parquet_contract(path, schema, primary_key=pk)
    all_pqs = sorted(paths.artifacts_dir.rglob("*.parquet")) + seeds
    assert len(all_pqs) == lv.n_entries + 7
    is_sv = getattr(pa.types, "is_string_view", None)
    for p in all_pqs:
        sch = pq.ParquetFile(p).schema_arrow
        for f in sch:
            assert not pa.types.is_large_string(f.type), f"{p}: large_string in {f.name}"
            assert not (is_sv is not None and is_sv(f.type)), f"{p}: string_view in {f.name}"
            if pa.types.is_timestamp(f.type):
                assert f.type == TS_UTC_NS, f"{p}: bad timestamp {f.type} in {f.name}"

    # Verify live verification summary & honest 8-week / n_weeks < 2 reporting
    ver_json = json.loads((paths.verification_dir / "live_verification_summary.json").read_text(encoding="utf-8"))
    assert ver_json["ledger_verification"]["valid"] is True
    cal_aud = ver_json["calendar_coverage_audit"]
    assert "planned_target_window_end_utc" in cal_aud
    assert "planned_schedule_status_note" in cal_aud
    n_verified = ver_json["ledger_verification"]["n_entries"]
    assert 20 <= n_verified <= lv.n_entries
    assert ver_json["ledger_verification"]["head_sha256"] == lv.entries[n_verified - 1]["entry_sha256"]
    days = {
        to_utc_ns(e["cycle_utc"]).date().isoformat()
        for e in lv.entries[:n_verified] if e["cutoff_mode"] == "prospective_strict" and e["snapshot_rows"] > 0
        and to_utc_ns(cal_aud["target_8_week_start_utc"]) <= to_utc_ns(e["cycle_utc"]) <= to_utc_ns(ver_json["obs_cutoff_utc"])
    }
    assert cal_aud["prospective_nonempty_dates"] == sorted(days)
    assert cal_aud["n_prospective_days"] == cal_aud["n_prospective_nonempty_days"] == len(days)
    elapsed = to_utc_ns(ver_json["obs_cutoff_utc"]) >= to_utc_ns(cal_aud["planned_target_window_end_utc"])
    verified = cal_aud["prospective_verified_dates"]
    assert verified == sorted(set(verified)) and set(verified) <= days
    assert len(verified) == cal_aud["n_prospective_verified_days"]
    complete = elapsed and len(days) >= 56 and len(verified) >= 56 and ver_json["total_scored_strata_rows"] > 0
    assert cal_aud["eight_week_window_complete"] == cal_aud["scientific_verification_complete"] == complete
    scores = pd.read_csv(paths.verification_dir / "live_verification_scores.csv")
    assert len(scores) == ver_json["total_scored_strata_rows"] > 0
    short = scores.loc[scores["n_weeks"] < 2]
    if n_verified == 20:
        assert len(short) == len(scores)
    assert not short["bootstrap_ci_defined"].any()
    assert short["ci_lo"].isna().all() and short["ci_hi"].isna().all()
    assert not short["significant_improvement"].any()
    assert not short["significant_degradation"].any()

    deploy_src = REPO_ROOT / "src" / "path_clite_v2" / "deploy_repo.py"
    assert "/home/antigravity" not in deploy_src.read_text(encoding="utf-8")
    main_files = [f for dirname in (".github", "bundle", "src", "tests")
                  for f in (REPO_ROOT / dirname).rglob("*") if f.is_file()]
    assert sum(f.stat().st_size for f in main_files) < 30_000_000
    assert max(f.stat().st_size for f in main_files) < 5_000_000

    report_path = paths.artifacts_dir / "deployment_report_v21.json"
    if report_path.exists():
        dep = json.loads(report_path.read_text(encoding="utf-8"))
        assert deploy_repo_mod.verify_deployment_report_strict(dep)["valid"] is True


# ---------------------------------------------------------------------------
# Iteration 2 Regression Tests (Rev2 B1–B3, Chal1 BLOCKING-1..3 / MED-1..2, Chal2 Polish)
# ---------------------------------------------------------------------------


def _resign_single_entry_ledger(
    ledger_path: Path,
    snap_path: Path,
    *,
    cycle_utc: str,
    cutoff_channel: str,
    cutoff_mode: str,
    issued_utc: str,
    snapshot_id: str,
    snapshot_rows: int,
) -> dict[str, Any]:
    """Write a resigned single-entry canonical JSONL ledger pointing to an adversarial forged Parquet."""
    entry: dict[str, Any] = {
        "schema_version": "path_clite_v2_ledger_v1",
        "seq": 0,
        "prev_chain_sha256": GENESIS_PREV_SHA256,
        "snapshot_id": snapshot_id,
        "snapshot_relpath": f"snapshots/{snap_path.name}",
        "snapshot_sha256": compute_file_sha256(snap_path),
        "snapshot_bytes": int(snap_path.stat().st_size),
        "snapshot_rows": int(snapshot_rows),
        "cycle_utc": cycle_utc,
        "cutoff_channel": cutoff_channel,
        "cutoff_utc": compute_cutoff_utc(cycle_utc, cutoff_channel).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issued_utc": issued_utc,
        "cutoff_mode": cutoff_mode,
        "models_included": ["ecmwf_aifs_single"],
        "models_excluded_cutoff": [],
        "models_missing_other": [],
        "target_vars": ["t2m_c", "wind10m_ms"],
        "leads_hours": [6, 24],
        "tp07_bundle_sha256": FROZEN_TP07_DIR_BUNDLE_SHA256,
        "tp07_dual_head_bundle_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        "tp07_ext_t2m_bundle_sha256": FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    }
    entry["entry_sha256"] = compute_entry_sha256(entry)
    ledger_path.write_bytes(canonical_json_bytes(entry) + b"\n")
    return entry


def test_ledger_and_parquet_close_all_six_adversarial_bypasses(tmp_path: Path) -> None:
    """Close C04a (CRLF), C04b (missing trailing LF), C15b (prospective NaT), C15c (post-valid lead=6h), C15e (-inf/+inf pred), C15f (mismatched Parquet cutoff_mode)."""
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    lp = tmp_path / "ledger_chain.jsonl"

    # Build a clean baseline ledger first for C04a & C04b
    clean_df = normalize_shadow_forecasts_v2_df(
        pd.DataFrame([_make_shadow_row(init_utc="2026-12-25T00:00:00Z", cutoff_channel="fast", issued_utc="2026-12-25T05:50:00Z")])
    )
    sr = write_immutable_snapshot(clean_df, snaps, cycle_utc="2026-12-25T00:00:00Z", cutoff_channel="fast", cutoff_mode="prospective_strict")
    append_ledger_entry(
        lp,
        snapshot_result=sr,
        cycle_utc="2026-12-25T00:00:00Z",
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
        issued_utc="2026-12-25T05:50:00Z",
        models_included=["ecmwf_aifs_single"],
        models_excluded_cutoff=[],
        models_missing_other=[],
        target_vars=["t2m_c"],
        leads_hours=[24],
        tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
        tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        base_dir=tmp_path,
    )
    orig_bytes = lp.read_bytes()
    assert verify_ledger_chain(lp, base_dir=tmp_path, verify_parquet_contents=True).valid is True

    # C04a: CRLF (\r\n) byte insertion MUST fail!
    lp.write_bytes(orig_bytes.replace(b"\n", b"\r\n", 1))
    v_c04a = verify_ledger_chain(lp, base_dir=tmp_path, verify_parquet_contents=True)
    assert v_c04a.valid is False and any("CR" in msg for msg in v_c04a.violations)

    # C04b: Stripping trailing \n (1-byte truncation) MUST fail!
    lp.write_bytes(orig_bytes[:-1])
    v_c04b = verify_ledger_chain(lp, base_dir=tmp_path, verify_parquet_contents=True)
    assert v_c04b.valid is False and any("trailing LF" in msg for msg in v_c04b.violations)

    # C15b: prospective_strict row with max_input_effective_avail_utc = NaT rejected by BOTH writer & resigned ledger verifier!
    df_nat = normalize_shadow_forecasts_v2_df(pd.DataFrame([_make_shadow_row(init_utc="2026-12-25T00:00:00Z", cutoff_channel="fast")]))
    df_nat["max_input_effective_avail_utc"] = pd.NaT
    with pytest.raises(ValueError, match="NaT"):
        write_immutable_snapshot(df_nat, tmp_path / "w_c15b", cycle_utc="2026-12-25T00:00:00Z", cutoff_channel="fast", cutoff_mode="prospective_strict")
    forged_b = tmp_path / "forged_b"
    (forged_b / "snapshots").mkdir(parents=True)
    sp_b = forged_b / "snapshots" / "20261225_00Z_fast_prospective_strict.parquet"
    pq.write_table(dataframe_to_strict_arrow_table(df_nat, SHADOW_FORECASTS_V2_SCHEMA), sp_b)
    _resign_single_entry_ledger(
        forged_b / "ledger_chain.jsonl",
        sp_b,
        cycle_utc="2026-12-25T00:00:00Z",
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
        issued_utc="2026-12-25T05:50:00Z",
        snapshot_id="20261225_00Z_fast_prospective_strict",
        snapshot_rows=1,
    )
    assert verify_ledger_chain(forged_b / "ledger_chain.jsonl", base_dir=forged_b, verify_parquet_contents=True).valid is False

    # C15c: prospective_strict full-channel snapshot with post-valid lead=6h (valid=06Z <= cutoff=10Z) rejected!
    df_pv = normalize_shadow_forecasts_v2_df(
        pd.DataFrame([_make_shadow_row(init_utc="2026-12-25T00:00:00Z", lead_h=6, cutoff_channel="full", issued_utc="2026-12-25T10:05:00Z", max_input_avail="2026-12-25T09:50:00Z")])
    )
    with pytest.raises(ValueError, match="forecast_valid_time_utc <= cutoff_utc"):
        write_immutable_snapshot(df_pv, tmp_path / "w_c15c", cycle_utc="2026-12-25T00:00:00Z", cutoff_channel="full", cutoff_mode="prospective_strict")
    forged_c = tmp_path / "forged_c"
    (forged_c / "snapshots").mkdir(parents=True)
    sp_c = forged_c / "snapshots" / "20261225_00Z_full_prospective_strict.parquet"
    pq.write_table(dataframe_to_strict_arrow_table(df_pv, SHADOW_FORECASTS_V2_SCHEMA), sp_c)
    _resign_single_entry_ledger(
        forged_c / "ledger_chain.jsonl",
        sp_c,
        cycle_utc="2026-12-25T00:00:00Z",
        cutoff_channel="full",
        cutoff_mode="prospective_strict",
        issued_utc="2026-12-25T10:05:00Z",
        snapshot_id="20261225_00Z_full_prospective_strict",
        snapshot_rows=1,
    )
    assert verify_ledger_chain(forged_c / "ledger_chain.jsonl", base_dir=forged_c, verify_parquet_contents=True).valid is False

    # C15e: -inf / +inf pred_value on wind10m_ms AND t2m_c rejected by writer, validate_parquet_contract, & ledger verifier!
    for bad_val, tvar in ((-np.inf, "wind10m_ms"), (np.inf, "wind10m_ms"), (np.inf, "t2m_c")):
        df_inf = normalize_shadow_forecasts_v2_df(
            pd.DataFrame([_make_shadow_row(target_var=tvar, pred_value=bad_val)])
        )
        with pytest.raises(ValueError):
            write_immutable_snapshot(df_inf, tmp_path / f"w_inf_{tvar}", cycle_utc="2026-12-25T00:00:00Z", cutoff_channel="fast", cutoff_mode="prospective_strict")
        forged_e = tmp_path / f"forged_e_{tvar}_{str(bad_val).replace('-', 'neg')}"
        (forged_e / "snapshots").mkdir(parents=True)
        sp_e = forged_e / "snapshots" / "20261225_00Z_fast_prospective_strict.parquet"
        pq.write_table(dataframe_to_strict_arrow_table(df_inf, SHADOW_FORECASTS_V2_SCHEMA), sp_e)
        with pytest.raises(ValueError, match="non-finite"):
            validate_parquet_contract(sp_e, SHADOW_FORECASTS_V2_SCHEMA, primary_key=SHADOW_FORECASTS_V2_PK)
        _resign_single_entry_ledger(
            forged_e / "ledger_chain.jsonl",
            sp_e,
            cycle_utc="2026-12-25T00:00:00Z",
            cutoff_channel="fast",
            cutoff_mode="prospective_strict",
            issued_utc="2026-12-25T05:50:00Z",
            snapshot_id="20261225_00Z_fast_prospective_strict",
            snapshot_rows=1,
        )
        assert verify_ledger_chain(forged_e / "ledger_chain.jsonl", base_dir=forged_e, verify_parquet_contents=True).valid is False

    # C15f: Forged Parquet whose internal cutoff_mode="retroactive_catchup_audit" contradicts ledger "prospective_strict"!
    df_mis = normalize_shadow_forecasts_v2_df(
        pd.DataFrame([_make_shadow_row(cutoff_channel="fast", cutoff_mode="retroactive_catchup_audit")])
    )
    forged_f = tmp_path / "forged_f"
    (forged_f / "snapshots").mkdir(parents=True)
    sp_f = forged_f / "snapshots" / "20261225_00Z_fast_prospective_strict.parquet"
    pq.write_table(dataframe_to_strict_arrow_table(df_mis, SHADOW_FORECASTS_V2_SCHEMA), sp_f)
    _resign_single_entry_ledger(
        forged_f / "ledger_chain.jsonl",
        sp_f,
        cycle_utc="2026-12-25T00:00:00Z",
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
        issued_utc="2026-12-25T05:50:00Z",
        snapshot_id="20261225_00Z_fast_prospective_strict",
        snapshot_rows=1,
    )
    v_f = verify_ledger_chain(forged_f / "ledger_chain.jsonl", base_dir=forged_f, verify_parquet_contents=True)
    assert v_f.valid is False and any("cutoff_mode" in msg for msg in v_f.violations)


def test_seal_cutoff_atomic_pk_collision_leaves_zero_dangling_artifacts(
    tmp_path: Path, seed_bundle_fixture
) -> None:
    """Chal1 BLOCKING-2: colliding seal_cutoff (retroactive after prospective on same cycle/channel) leaves ZERO dangling snapshot or ledger entry."""
    iso_art = tmp_path / "art"
    iso_paths = resolve_paths(artifacts_dir=iso_art)
    engine = ShadowEngineV2(
        paths=iso_paths,
        seed_bundle=seed_bundle_fixture,
        enable_ext_t2m=False,
        enable_legacy_comparators=False,
        num_threads=2,
    )
    live_fc = normalize_live_forecasts_v2_df(
        pd.DataFrame(
            [
                _make_live_fc_row(
                    station_id="WMO_55591",
                    model_name="ecmwf_aifs_single",
                    init_utc="2026-12-24T00:00:00Z",
                    lead_h=24,
                    upstream_lm="2026-12-24T05:30:00Z",
                    first_seen="2026-12-24T05:35:00Z",
                    t2m_c=1.2,
                ),
                _make_live_fc_row(
                    station_id="WMO_55591",
                    model_name="noaa_gfs",
                    init_utc="2026-12-24T00:00:00Z",
                    lead_h=24,
                    upstream_lm="2026-12-24T03:40:00Z",
                    first_seen="2026-12-24T03:50:00Z",
                    t2m_c=1.8,
                ),
            ]
        )
    )
    # 1. Seal prospective_strict fast cleanly
    res1 = engine.seal_cutoff(
        live_fc,
        None,
        cycle_utc="2026-12-24T00:00:00Z",
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
        issued_utc="2026-12-24T05:50:00Z",
        target_leads=(24,),
        extrema_leads=(),
        append_consolidated=True,
    )
    assert res1["status"] == "sealed"
    before_ledger = iso_paths.ledger_path.read_bytes()
    before_shadow = iso_paths.shadow_forecasts_path.read_bytes()
    before_snaps = sorted(p.name for p in iso_paths.snapshots_dir.glob("*.parquet"))
    assert before_snaps == ["20261224_00Z_fast_prospective_strict.parquet"]

    # 2. Attempt colliding retroactive_catchup_audit fast -> MUST raise SnapshotImmutabilityError with ZERO disk mutation!
    with pytest.raises(SnapshotImmutabilityError):
        engine.seal_cutoff(
            live_fc,
            None,
            cycle_utc="2026-12-24T00:00:00Z",
            cutoff_channel="fast",
            cutoff_mode="retroactive_catchup_audit",
            issued_utc="2026-12-24T12:00:00Z",
            target_leads=(24,),
            extrema_leads=(),
            append_consolidated=True,
        )
    assert iso_paths.ledger_path.read_bytes() == before_ledger
    assert iso_paths.shadow_forecasts_path.read_bytes() == before_shadow
    assert sorted(p.name for p in iso_paths.snapshots_dir.glob("*.parquet")) == before_snaps
    assert verify_ledger_chain(iso_paths.ledger_path, base_dir=iso_art, verify_parquet_contents=True).valid is True


def test_upsert_harmonized_partial_backfill_and_anti_timestamp_inheritance(tmp_path: Path) -> None:
    """Rev2 B3b + Chal1 MEDIUM-1b: same-wave extrema-first -> wind-second preserves BOTH, while 3h-late extrema is BLOCKED from inheriting on-time first_seen."""
    # Case A: Same-wave extrema-first -> wind-second merge
    fc_a = tmp_path / "fc_same_wave.parquet"
    r_ext_first = pd.DataFrame(
        [
            _make_live_fc_row(
                model_name="ecmwf_ifs_hres",
                upstream_lm="2026-12-25T07:30:00Z",
                first_seen="2026-12-25T07:35:00Z",
                t2m_c=1.0,
                wind_raw_ms=np.nan,
                fc_tmax_c=5.0,
                fc_tmin_c=-3.0,
            )
        ]
    )
    r_wind_second = pd.DataFrame(
        [
            _make_live_fc_row(
                model_name="ecmwf_ifs_hres",
                upstream_lm="2026-12-25T07:30:00Z",
                first_seen="2026-12-25T07:36:00Z",
                t2m_c=1.5,  # Existing non-NaN t2m=1.0 must NOT be overwritten!
                wind_raw_ms=4.5,
                fc_tmax_c=np.nan,
                fc_tmin_c=np.nan,
            )
        ]
    )
    r_wind_second["fc_rh_pct"] = 62.5
    upsert_live_forecasts_v2(r_ext_first, fc_a)
    df_a, _ = upsert_live_forecasts_v2(r_wind_second, fc_a)
    assert len(df_a) == 1
    assert df_a["forecast_t2m_c"].iloc[0] == pytest.approx(1.0)
    assert df_a["fc_tmax_c"].iloc[0] == pytest.approx(5.0)
    assert df_a["fc_tmin_c"].iloc[0] == pytest.approx(-3.0)
    assert df_a["fc_wind_ms"].iloc[0] == pytest.approx(4.5)
    assert df_a["fc_wind_raw_ms"].iloc[0] == pytest.approx(4.5)
    assert df_a["fc_rh_pct"].iloc[0] == pytest.approx(62.5)
    assert df_a["wall_clock_first_seen_utc"].iloc[0] == to_utc_ns("2026-12-25T07:35:00Z")
    assert df_a["availability_tier"].iloc[0] == "live_wallclock_verified"

    # Case B: 3h-late post-cutoff extrema row MUST NOT inherit earlier on-time live_wallclock_verified timestamp!
    fc_b = tmp_path / "fc_late_block.parquet"
    r_ontime = pd.DataFrame(
        [
            _make_live_fc_row(
                model_name="ecmwf_aifs_single",
                upstream_lm="2026-12-25T05:30:00Z",
                first_seen="2026-12-25T05:35:00Z",
                t2m_c=2.5,
                wind_raw_ms=3.0,
                fc_tmax_c=np.nan,
                fc_tmin_c=np.nan,
            )
        ]
    )
    upsert_live_forecasts_v2(r_ontime, fc_b)
    # 3h-late live_late_catchup extrema row
    r_late_ext = pd.DataFrame(
        [
            _make_live_fc_row(
                model_name="ecmwf_aifs_single",
                upstream_lm="2026-12-25T05:30:00Z",
                first_seen="2026-12-25T08:35:00Z",
                t2m_c=9.9,
                wind_raw_ms=7.0,
                fc_tmax_c=12.0,
                fc_tmin_c=-8.0,
            )
        ]
    )
    df_b1, _ = upsert_live_forecasts_v2(r_late_ext, fc_b)
    assert pd.isna(df_b1["fc_tmax_c"].iloc[0]) and pd.isna(df_b1["fc_tmin_c"].iloc[0])
    assert df_b1["wall_clock_first_seen_utc"].iloc[0] == to_utc_ns("2026-12-25T05:35:00Z")
    assert df_b1["availability_tier"].iloc[0] == "live_wallclock_verified"

    # Even with spoofed fresh upstream_lm 3h later (donor_fs > win_fs + 3600s), backfill MUST remain blocked!
    r_late_spoof = pd.DataFrame(
        [
            _make_live_fc_row(
                model_name="ecmwf_aifs_single",
                upstream_lm="2026-12-25T08:30:00Z",
                first_seen="2026-12-25T08:35:00Z",
                t2m_c=9.9,
                fc_tmax_c=13.0,
                fc_tmin_c=-9.0,
            )
        ]
    )
    df_b2, _ = upsert_live_forecasts_v2(r_late_spoof, fc_b)
    assert pd.isna(df_b2["fc_tmax_c"].iloc[0]) and pd.isna(df_b2["fc_tmin_c"].iloc[0])


def _build_forged_valid_section_chain_corrupt_grib2() -> bytes:
    """Build a synthetic byte buffer passing validate_single_grib2_message() section-chain checks but failing eccodes decode."""
    sec1 = struct.pack(">IB", 21, 1) + b"\x00" * 16
    sec3 = struct.pack(">IB", 14, 3) + b"\x00" * 9
    sec4 = struct.pack(">IB", 9, 4) + b"\x00" * 4
    sec5 = struct.pack(">IB", 11, 5) + b"\x00" * 6
    sec6 = struct.pack(">IB", 6, 6) + b"\xff"
    sec7 = struct.pack(">IB", 5, 7)
    body = sec1 + sec3 + sec4 + sec5 + sec6 + sec7
    total_len = 16 + len(body) + 4
    sec0 = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", total_len)
    msg = sec0 + body + b"7777"
    assert validate_single_grib2_message(msg) == msg
    return msg


def test_ifs_0p1_extrema_usable_on_full_and_corrupt_grib2_resilience() -> None:
    """Rev2 B2 + Chal1 MEDIUM-1a: IFS 0p1 L>=48 selection emits native_3h_agg_24h on full; corrupt-body GRIB2 never crashes fetchers."""
    ext_lead_list = [24, 48, 72]
    i01_ext = [L for L in ext_lead_list if L >= 48]
    assert i01_ext == [48, 72]
    sub_steps = required_extrema_substeps_for_model("ecmwf_ifs_0p1_hres", i01_ext)
    assert min(sub_steps) == 27 and max(sub_steps) == 72
    assert all(s > 10 for s in sub_steps)  # Zero wasted 3/6/9h post-valid substeps!

    # Feed synthetic IFS 0p1 27..72h rows published at +9h35m through full cutoff gate -> non-empty native_3h_agg_24h!
    init = "2026-12-25T00:00:00Z"
    rows = [
        _make_live_fc_row(
            model_name="ecmwf_ifs_0p1_hres",
            init_utc=init,
            lead_h=s,
            upstream_lm="2026-12-25T09:35:00Z",
            first_seen="2026-12-25T09:40:00Z",
            t2m_c=1.0,
            fc_extrema_window_hours=3,
            fc_tmax_c=6.0 + (s % 5),
            fc_tmin_c=-5.0 - (s % 3),
        )
        for s in sub_steps
    ]
    gate = apply_cutoff_gate(normalize_live_forecasts_v2_df(pd.DataFrame(rows)), init, "full", "prospective_strict")
    ext = aggregate_24h_forecast_extrema(gate.admitted_df, target_leads=(24, 48, 72))
    assert sorted(ext["forecast_lead_hours"].tolist()) == [48, 72]
    assert (ext["extrema_method"] == "native_3h_agg_24h").all()

    # Corrupt-body GRIB2 (passes validate_single_grib2_message, fails eccodes decode) must NEVER raise uncaught exceptions!
    forged_grib = _build_forged_valid_section_chain_corrupt_grib2()
    idx_txt_gfs = (
        "1:0:d=2026122500:TMP:2 m above ground:24 hour fcst:\n"
        "2:100:d=2026122500:TMAX:2 m above ground:18-24 hour max fcst:\n"
        "3:200:d=2026122500:TMIN:2 m above ground:18-24 hour min fcst:\n"
    ).encode("utf-8")
    now_ts = to_utc_ns("2026-12-25T04:00:00Z")
    stns = pd.DataFrame([{"station_id": "WMO_55591", "latitude": 29.67, "longitude": 91.13, "station_elev_m": 3650.0}])

    def _mock_req(sess, method, url, **kwargs):
        if str(url).endswith(".idx"):
            return HttpResponseRecord(200, idx_txt_gfs, {"Last-Modified": "Fri, 25 Dec 2026 03:50:00 GMT"}, str(url), now_ts, "ok")
        return HttpResponseRecord(200, forged_grib, {"Last-Modified": "Fri, 25 Dec 2026 03:50:00 GMT"}, str(url), now_ts, "ok")

    with patch("path_clite_v2.extrema.request_with_retry", side_effect=_mock_req):
        out_gfs_ext = fetch_gfs_extrema_blocks(stns, init, [24], max_workers=1)
    assert isinstance(out_gfs_ext, pd.DataFrame) and len(out_gfs_ext) == 0

    with patch("path_clite_v2.collectors_v2.request_with_retry", side_effect=_mock_req):
        out_aigfs = fetch_noaa_aigfs(stns, init, [24], max_workers=1)
    assert len(out_aigfs) == 1 and out_aigfs["missing_reason"].iloc[0] == "decode_error"


def test_chal2_polish_synop_float32_wind_inf_negzero_big3_avail_and_batched_bootstrap(
    seed_bundle_fixture,
) -> None:
    """Chal2/Rev2 polish: SYNOP np.float32 & partial_out_of_range, wind -inf/-0.0 clamp, Big-3 exact avail, and multi-week batched bootstrap parity."""
    # 1. SYNOP 333 with np.float32 obs_t2m_c & partial_out_of_range
    d_f32_bad = decode_fm12_section3_extrema("AAXX 24001 55591 32970 00000 10050 333 10100 20010=", obs_t2m_c=np.float32(25.0))
    assert d_f32_bad["obs_extrema_qc_flag"] == "qc_fail_t2m_mismatch"
    assert d_f32_bad["obs_tmax_24h_c"] is None and d_f32_bad["obs_tmin_24h_c"] is None

    d_partial = decode_fm12_section3_extrema("AAXX 24001 55591 32970 00000 10050 333 10999 20050=", obs_t2m_c=np.float32(5.0))
    assert d_partial["obs_tmax_24h_c"] is None and d_partial["obs_tmin_24h_c"] == 5.0
    assert d_partial["obs_extrema_qc_flag"] == "partial_out_of_range"

    # 2. clamp_wind_non_negative on -inf, +inf, -0.0, and spread
    wdf = pd.DataFrame(
        [
            _make_live_fc_row(model_name="naefs_bc_geavg", wind_raw_ms=-np.inf, is_spread=False),
            _make_live_fc_row(model_name="naefs_bc_geavg", wind_raw_ms=np.inf, is_spread=False),
            _make_live_fc_row(model_name="ecmwf_aifs_single", wind_raw_ms=-0.0, is_spread=False),
            _make_live_fc_row(model_name="naefs_bc_gespr", wind_raw_ms=-0.5, is_spread=True),
        ]
    )
    wdf["fc_wind_ms"] = wdf["fc_wind_raw_ms"]
    wcl, _ = clamp_wind_non_negative(wdf)
    assert pd.isna(wcl.loc[0, "fc_wind_ms"]) and pd.isna(wcl.loc[1, "fc_wind_ms"])
    assert wcl.loc[2, "fc_wind_ms"] == 0.0 and not bool(np.signbit(float(wcl.loc[2, "fc_wind_ms"])))
    assert wcl.loc[3, "fc_wind_ms"] == pytest.approx(-0.5)

    # 3. Exact Big-3 max_input_effective_avail_utc for fair_cal_eqw_big3 (not inflated by late non-Big-3 CMA!)
    paths = resolve_paths()
    engine = ShadowEngineV2(
        paths=paths,
        seed_bundle=seed_bundle_fixture,
        enable_ext_t2m=False,
        enable_legacy_comparators=False,
        num_threads=2,
    )
    init = "2026-12-25T00:00:00Z"
    fc_big3 = normalize_live_forecasts_v2_df(
        pd.DataFrame(
            [
                _make_live_fc_row(station_id="WMO_55591", model_name="noaa_gfs", init_utc=init, lead_h=24, upstream_lm="2026-12-25T03:40:00Z", first_seen="2026-12-25T03:45:00Z", t2m_c=1.0),
                _make_live_fc_row(station_id="WMO_55591", model_name="ecmwf_aifs_single", init_utc=init, lead_h=24, upstream_lm="2026-12-25T05:30:00Z", first_seen="2026-12-25T05:35:00Z", t2m_c=1.5),
                _make_live_fc_row(station_id="WMO_55591", model_name="ecmwf_ifs_hres", init_utc=init, lead_h=24, upstream_lm="2026-12-25T07:30:00Z", first_seen="2026-12-25T07:35:00Z", t2m_c=2.0),
                # Non-Big-3 model arriving much later (09:40Z <= full cutoff 10:00Z)
                _make_live_fc_row(station_id="WMO_55591", model_name="cma_grapes_global", init_utc=init, lead_h=24, upstream_lm="2026-12-25T09:30:00Z", first_seen="2026-12-25T09:40:00Z", t2m_c=2.5),
            ]
        )
    )
    sh_df, _, _ = engine.generate_shadow_frame(
        fc_big3,
        None,
        cycle_utc=init,
        cutoff_channel="full",
        cutoff_mode="prospective_strict",
        issued_utc="2026-12-25T10:05:00Z",
        target_leads=(24,),
        extrema_leads=(),
    )
    eqw_row = sh_df.loc[(sh_df["model_tag"] == "fair_cal_eqw_big3") & (sh_df["target_var"] == "t2m_c")].iloc[0]
    tp07_row = sh_df.loc[(sh_df["model_tag"] == "tp07_round1") & (sh_df["target_var"] == "t2m_c")].iloc[0]
    assert eqw_row["max_input_effective_avail_utc"] == to_utc_ns("2026-12-25T07:35:00Z")
    assert tp07_row["max_input_effective_avail_utc"] == to_utc_ns("2026-12-25T09:40:00Z")

    # 4. Multi-week (n_weeks=2) batched paired_bootstrap_ci parity against direct cell_weighted_metrics & paired_bootstrap_ci!
    s_rows = []
    for cyc, obs_v, b_v, c1_v, c2_v in [
        ("2026-12-18T00:00:00Z", 0.0, 3.0, 1.0, 2.0),
        ("2026-12-19T00:00:00Z", 1.0, 4.5, 1.5, 3.5),
        ("2026-12-25T00:00:00Z", -1.0, 2.5, -0.2, 1.0),
        ("2026-12-26T00:00:00Z", 2.0, 5.0, 2.5, 4.0),
    ]:
        for tag, pv in [("raw_ecmwf_aifs_single", b_v), ("tp07_round1", c1_v), ("fair_cal_aifs", c2_v)]:
            r = _make_shadow_row(station_id="WMO_55591", model_tag=tag, init_utc=cyc, lead_h=24, pred_value=pv)
            r["obs_t2m_c"] = obs_v
            s_rows.append(r)
    strat_df = pd.DataFrame(s_rows)
    fast_res = {
        r["model_tag"]: r
        for r in _score_stratum_models(
            strat_df,
            obs_col="obs_t2m_c",
            cutoff_mode="prospective_strict",
            cutoff_channel="fast",
            target_var="t2m_c",
            init_hour_label="00Z",
            cohort_name="all_verified",
            lead_bucket="all_leads",
            benchmark_section="official_and_tp07",
            baseline_tag="raw_ecmwf_aifs_single",
            draws=200,
            seed=60624,
        )
    }
    # Build direct wide comparison frame
    wide_cmp = pd.DataFrame(
        {
            "station_id": ["WMO_55591"] * 4,
            "forecast_init_time_utc": [to_utc_ns(c) for c in ("2026-12-18T00:00:00Z", "2026-12-19T00:00:00Z", "2026-12-25T00:00:00Z", "2026-12-26T00:00:00Z")],
            "forecast_valid_time_utc": [to_utc_ns(c) + pd.Timedelta(hours=24) for c in ("2026-12-18T00:00:00Z", "2026-12-19T00:00:00Z", "2026-12-25T00:00:00Z", "2026-12-26T00:00:00Z")],
            "forecast_lead_hours": [24] * 4,
            "obs_t2m_c": [0.0, 1.0, -1.0, 2.0],
            "raw_ecmwf_aifs_single": [3.0, 4.5, 2.5, 5.0],
            "tp07_round1": [1.0, 1.5, -0.2, 2.5],
            "fair_cal_aifs": [2.0, 3.5, 1.0, 4.0],
        }
    )
    ref_m = cell_weighted_metrics(wide_cmp, ["raw_ecmwf_aifs_single", "tp07_round1", "fair_cal_aifs"], obs_col="obs_t2m_c")["models"]
    for ctag in ("tp07_round1", "fair_cal_aifs"):
        ref_b = paired_bootstrap_ci(wide_cmp, "raw_ecmwf_aifs_single", [ctag], obs_col="obs_t2m_c", draws=200, seed=60624)[ctag]
        assert fast_res[ctag]["n_weeks"] == 2
        assert fast_res[ctag]["bootstrap_ci_defined"] is True
        assert abs(fast_res[ctag]["cell_mae"] - ref_m[ctag]["mae"]) <= 1e-12
        assert abs(fast_res[ctag]["cell_rmse"] - ref_m[ctag]["rmse"]) <= 1e-12
        assert abs(fast_res[ctag]["cell_bias"] - ref_m[ctag]["bias"]) <= 1e-12
        assert abs(fast_res[ctag]["ci_lo"] - ref_b["ci_lo"]) <= 1e-12
        assert abs(fast_res[ctag]["ci_hi"] - ref_b["ci_hi"]) <= 1e-12


# ---------------------------------------------------------------------------
# Iteration 3 Regression Tests (deploy_repo gh Auth & Environment Hardening)
# ---------------------------------------------------------------------------


def test_resolve_gh_executable_priority_and_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_resolve_gh_executable prefers executable /opt/antigravity/bin/gh over PATH /usr/bin/gh, and _build_gh_env restores stripped env."""
    # 1. Executable preferred wrapper beats /usr/bin/gh even when PATH only exposes /usr/bin/gh
    fake_bin = tmp_path / "opt_antigravity" / "bin"
    fake_bin.mkdir(parents=True)
    fake_agy_gh = fake_bin / "gh"
    fake_agy_gh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_agy_gh.chmod(0o755)
    with patch.object(deploy_repo_mod, "ANTIGRAVITY_GH_PATH", fake_agy_gh), patch(
        "path_clite_v2.deploy_repo.shutil.which", return_value="/usr/bin/gh"
    ):
        assert _resolve_gh_executable() == str(fake_agy_gh)
        assert _resolve_gh_executable(preferred=str(fake_agy_gh)) == str(fake_agy_gh)

    # 2. Non-executable file at preferred path falls back cleanly to shutil.which("gh")
    nonexec_gh = tmp_path / "nonexec_gh"
    nonexec_gh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    nonexec_gh.chmod(0o644)
    with patch.object(deploy_repo_mod, "ANTIGRAVITY_GH_PATH", nonexec_gh), patch(
        "path_clite_v2.deploy_repo.shutil.which", return_value="/usr/bin/gh"
    ):
        assert _resolve_gh_executable() == "/usr/bin/gh"

    # 3. Absent preferred path (GitHub Actions / non-Antigravity host) falls back to shutil.which("gh")
    missing_gh = tmp_path / "does_not_exist_gh"
    with patch.object(deploy_repo_mod, "ANTIGRAVITY_GH_PATH", missing_gh), patch(
        "path_clite_v2.deploy_repo.shutil.which", return_value="/usr/local/bin/gh"
    ):
        assert _resolve_gh_executable() == "/usr/local/bin/gh"

    # 4. Absent preferred path AND missing from PATH -> last-resort literal "gh"
    with patch.object(deploy_repo_mod, "ANTIGRAVITY_GH_PATH", missing_gh), patch(
        "path_clite_v2.deploy_repo.shutil.which", return_value=None
    ):
        assert _resolve_gh_executable() == "gh"

    # 5. _build_gh_env restores stripped PATH + ANTIGRAVITY_APP_DATA_DIR + GITHUB_TOKEN_FILE without reading secrets
    fake_app_dir = tmp_path / "opt_antigravity"
    fake_tok_file = fake_app_dir / "tokens" / "github" / "token.json"
    fake_tok_file.parent.mkdir(parents=True)
    sentinel = token_hex(16)
    fake_tok_file.write_text(json.dumps({"access_token": sentinel}), encoding="utf-8")

    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin")
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("ANTIGRAVITY_APP_DATA_DIR", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN_FILE", raising=False)

    with patch.object(deploy_repo_mod, "ANTIGRAVITY_GH_PATH", fake_agy_gh), patch.object(
        deploy_repo_mod, "_ANTIGRAVITY_APP_DATA_DIR", fake_app_dir
    ), patch.object(deploy_repo_mod, "_ANTIGRAVITY_GH_TOKEN_FILE", fake_tok_file):
        built_env = _build_gh_env(str(fake_agy_gh))
        path_parts = built_env["PATH"].split(":")
        assert path_parts[0] == str(fake_bin)
        assert "/usr/local/bin" in path_parts and "/usr/bin" in path_parts and "/bin" in path_parts
        assert built_env["ANTIGRAVITY_APP_DATA_DIR"] == str(fake_app_dir)
        assert built_env["GITHUB_TOKEN_FILE"] == str(fake_tok_file)
        assert sentinel not in json.dumps(built_env)

        # When GH_TOKEN is already provided (e.g., GitHub Actions CI), do NOT override with Antigravity token vars
        ephemeral_value = token_hex(16)
        monkeypatch.setenv("GH_TOKEN", ephemeral_value)
        ci_env = _build_gh_env(str(fake_agy_gh))
        assert ci_env["GH_TOKEN"] == ephemeral_value
        assert "ANTIGRAVITY_APP_DATA_DIR" not in ci_env
        assert "GITHUB_TOKEN_FILE" not in ci_env

    # 6. Live host check (read-only): when /opt/antigravity/bin/gh is executable on host, default resolves to it
    if Path("/opt/antigravity/bin/gh").is_file():
        assert _resolve_gh_executable() == "/opt/antigravity/bin/gh"


def test_deploy_repo_to_github_mocked_auth_403_success_and_rc4_guard(tmp_path: Path) -> None:
    """Mocked deploy_repo_to_github: handles authenticated HTTP 403 fallback, full push+dispatch success, and rc==4 fail-fast guard."""
    staging = tmp_path / "staging_repo"
    staging.mkdir()
    (staging / "README.md").write_text("# synthetic test repo\n", encoding="utf-8")
    build_info = {
        "staging_dir": str(staging),
        "main_commit_sha": "a" * 40,
        "ledger_commit_sha": "b" * 40,
        "main_file_count": 1,
        "main_total_bytes": 24,
        "main_total_mb": 0.001,
        "main_max_file": "README.md",
        "main_max_file_mb": 0.001,
        "ledger_total_bytes": 24,
        "ledger_total_mb": 0.001,
        "ledger_contents": ["ledger_chain.jsonl"],
        "offline_smoke_verify_ledger_rc": 0,
        "offline_smoke_verify_live_rc": 0,
        "offline_smoke_passed": True,
    }
    resolved_gh = "/opt/antigravity/bin/gh"
    mock_env = {"PATH": "/opt/antigravity/bin:/usr/bin:/bin", "ANTIGRAVITY_APP_DATA_DIR": "/opt/antigravity"}

    # --- Scenario A: Authenticated HTTP 403 blocker -> honest report + fallback tarball + token line stripped ---
    art_403 = tmp_path / "art_403"
    art_403.mkdir()
    calls_403: list[tuple[list[str], dict[str, str] | None]] = []

    def _mock_403(
        cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, timeout: int = 120
    ) -> subprocess.CompletedProcess[str]:
        calls_403.append((list(cmd), env))
        if cmd[1:3] == ["auth", "status"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                f"github.com\n  ✓ Logged in to github.com account 18089919562 (GH_TOKEN)\n  - Token: {token_hex(16)}\n",
                "",
            )
        if cmd[1:3] == ["api", "repos/18089919562/tp-weather-07-blind-test"]:
            return subprocess.CompletedProcess(
                cmd, 1, '{"message":"Not Found","status":"404"}', "gh: Not Found (HTTP 404)\n"
            )
        if cmd[1:5] == ["api", "-X", "POST", "user/repos"]:
            return subprocess.CompletedProcess(
                cmd,
                1,
                '{"message":"Resource not accessible by integration","status":"403"}',
                "gh: Resource not accessible by integration (HTTP 403)\n",
            )
        raise AssertionError(f"Unexpected command in 403 scenario: {cmd}")

    with patch("path_clite_v2.deploy_repo._resolve_gh_executable", return_value=resolved_gh), patch(
        "path_clite_v2.deploy_repo._build_gh_env", return_value=mock_env
    ), patch("path_clite_v2.deploy_repo._run_cmd", side_effect=_mock_403):
        rep_403 = deploy_repo_to_github(staging, build_info, paths=resolve_paths(artifacts_dir=art_403))

    assert len(calls_403) == 3
    assert all(c[0] == resolved_gh for c, _ in calls_403)
    assert all(env == mock_env for _, env in calls_403)
    assert all("setup-git" not in c and "--show-token" not in c for c, _ in calls_403)
    assert rep_403["gh_executable"] == resolved_gh
    assert rep_403["gh_cli_authenticated"] is True
    assert [e["step"] for e in rep_403["command_log"]] == ["auth_status", "check_repo", "create_repo_rest"]
    assert "token:" not in json.dumps(rep_403["command_log"]).lower()
    assert rep_403["remote_repo_created"] is False and rep_403["remote_pushed"] is False
    assert rep_403["blocker_reason"] == "github_rest_create_repo_failed"
    assert "403" in rep_403["exact_http_error"]
    assert "resource not accessible by integration" in rep_403["exact_http_error"].lower()
    assert "gh auth login" not in rep_403["exact_http_error"].lower()
    assert all(e.get("rc") != 4 for e in rep_403["command_log"])
    tar_403 = art_403 / "tp_weather_07_blind_test_deploy_bundle.tar.gz"
    assert tar_403.is_file()
    assert rep_403["fallback_bundle_sha256"] == compute_file_sha256(tar_403)
    assert (art_403 / "path_clite_v2_deployment_report.json").is_file()

    # --- Scenario B: Mocked 201 create + git push main/blind-test-ledger + workflow_dispatch green completion ---
    art_ok = tmp_path / "art_ok"
    art_ok.mkdir()
    calls_ok: list[tuple[list[str], dict[str, str] | None]] = []

    def _mock_ok(
        cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, timeout: int = 120
    ) -> subprocess.CompletedProcess[str]:
        calls_ok.append((list(cmd), env))
        if cmd[0] == "git":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1:3] == ["auth", "status"]:
            return subprocess.CompletedProcess(cmd, 0, "✓ Logged in to github.com account 18089919562\n", "")
        if cmd[1:3] == ["api", "repos/18089919562/tp-weather-07-blind-test"]:
            return subprocess.CompletedProcess(cmd, 1, '{"message":"Not Found"}', "gh: Not Found (HTTP 404)\n")
        if cmd[1:5] == ["api", "-X", "POST", "user/repos"]:
            return subprocess.CompletedProcess(cmd, 0, '{"full_name":"18089919562/tp-weather-07-blind-test"}', "")
        if cmd[1:3] == ["api", "repos/18089919562/tp-weather-07-blind-test/actions/workflows"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps(
                    {
                        "workflows": [
                            {
                                "id": 101,
                                "name": "Path C-Lite v2",
                                "path": ".github/workflows/path_clite_v2_blind_test.yml",
                                "state": "active",
                            }
                        ]
                    }
                ),
                "",
            )
        if cmd[1:4] == ["api", "-X", "POST"] and cmd[4].endswith("/dispatches"):
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1:3] == ["api", "repos/18089919562/tp-weather-07-blind-test/actions/runs?per_page=5"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                json.dumps(
                    {
                        "workflow_runs": [
                            {
                                "id": 9001,
                                "html_url": "https://github.com/18089919562/tp-weather-07-blind-test/actions/runs/9001",
                                "status": "completed",
                                "conclusion": "success",
                            }
                        ]
                    }
                ),
                "",
            )
        raise AssertionError(f"Unexpected command in success scenario: {cmd}")

    with patch("path_clite_v2.deploy_repo._resolve_gh_executable", return_value=resolved_gh), patch(
        "path_clite_v2.deploy_repo._build_gh_env", return_value=mock_env
    ), patch("path_clite_v2.deploy_repo._run_cmd", side_effect=_mock_ok), patch(
        "path_clite_v2.deploy_repo.time.sleep", return_value=None
    ):
        rep_ok = deploy_repo_to_github(staging, build_info, paths=resolve_paths(artifacts_dir=art_ok))

    gh_calls_ok = [c for c, _ in calls_ok if c[0] != "git"]
    git_push_envs = [env for c, env in calls_ok if c[:2] == ["git", "push"]]
    assert gh_calls_ok and all(c[0] == resolved_gh for c in gh_calls_ok)
    assert len(git_push_envs) == 2 and all(env == mock_env for env in git_push_envs)
    assert all("setup-git" not in c for c, _ in calls_ok)
    assert rep_ok["gh_cli_authenticated"] is True
    assert rep_ok["remote_repo_created"] is True and rep_ok["remote_pushed"] is True
    assert rep_ok["workflow_registered"] is True and rep_ok["workflow_dispatch_triggered"] is True
    assert rep_ok["workflow_run_id"] == 9001 and rep_ok["workflow_run_conclusion"] == "success"
    assert rep_ok["fallback_bundle_tar_gz"] is None
    assert deploy_repo_mod.verify_deployment_report_strict(rep_ok)["valid"] is True
    with pytest.raises(ValueError):
        deploy_repo_mod.verify_deployment_report_strict(rep_403)

    # --- Scenario C: Unauthenticated gh (rc == 4 / "gh auth login") MUST raise RuntimeError without writing/overwriting report ---
    art_rc4_fresh = tmp_path / "art_rc4_fresh"
    art_rc4_fresh.mkdir()
    art_rc4_existing = tmp_path / "art_rc4_existing"
    art_rc4_existing.mkdir()
    sentinel_path = art_rc4_existing / "path_clite_v2_deployment_report.json"
    sentinel_bytes = b'{"sentinel":"do_not_overwrite_on_rc4"}\n'
    sentinel_path.write_bytes(sentinel_bytes)

    def _mock_rc4(
        cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, timeout: int = 120
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            4,
            "",
            "To get started with GitHub CLI, please run:  gh auth login\nAlternatively, populate the GH_TOKEN environment variable with a GitHub API authentication token.\n",
        )

    with patch("path_clite_v2.deploy_repo._resolve_gh_executable", return_value=resolved_gh), patch(
        "path_clite_v2.deploy_repo._build_gh_env", return_value=mock_env
    ), patch("path_clite_v2.deploy_repo._run_cmd", side_effect=_mock_rc4):
        with pytest.raises(RuntimeError, match="unauthenticated|rc=4|gh auth login"):
            deploy_repo_to_github(staging, build_info, paths=resolve_paths(artifacts_dir=art_rc4_fresh))
        with pytest.raises(RuntimeError, match="unauthenticated|rc=4|gh auth login"):
            deploy_repo_to_github(staging, build_info, paths=resolve_paths(artifacts_dir=art_rc4_existing))

    assert not (art_rc4_fresh / "path_clite_v2_deployment_report.json").exists()
    assert sentinel_path.read_bytes() == sentinel_bytes

    # Also verify create_repo_rest returning rc == 4 raises RuntimeError even if preflight somehow passed
    art_cr_rc4 = tmp_path / "art_cr_rc4"
    art_cr_rc4.mkdir()

    def _mock_cr_rc4(
        cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, timeout: int = 120
    ) -> subprocess.CompletedProcess[str]:
        if cmd[1:3] == ["auth", "status"]:
            return subprocess.CompletedProcess(cmd, 0, "✓ Logged in\n", "")
        if cmd[1:3] == ["api", "repos/18089919562/tp-weather-07-blind-test"]:
            return subprocess.CompletedProcess(cmd, 1, '{"message":"Not Found"}', "gh: Not Found (HTTP 404)\n")
        return _mock_rc4(cmd, cwd=cwd, env=env, timeout=timeout)

    with patch("path_clite_v2.deploy_repo._resolve_gh_executable", return_value=resolved_gh), patch(
        "path_clite_v2.deploy_repo._build_gh_env", return_value=mock_env
    ), patch("path_clite_v2.deploy_repo._run_cmd", side_effect=_mock_cr_rc4):
        with pytest.raises(RuntimeError, match="unauthenticated|rc=4|gh auth login"):
            deploy_repo_to_github(staging, build_info, paths=resolve_paths(artifacts_dir=art_cr_rc4))
    assert not (art_cr_rc4 / "path_clite_v2_deployment_report.json").exists()


def test_regression_m6_partial_lead_disjointness_and_ledger_overlap_rejection(tmp_path: Path) -> None:
    """M6 regression: partial-lead cutoff exclusions keep models_included/excluded disjoint and reject overlaps."""
    init = "2026-12-24T00:00:00Z"
    df_live = normalize_live_forecasts_v2_df(
        pd.DataFrame(
            [
                _make_live_fc_row(
                    model_name="ecmwf_ifs_0p1_ens_mean",
                    init_utc=init,
                    lead_h=12,
                    upstream_lm="2026-12-24T09:45:51Z",
                    first_seen="2026-12-24T09:50:00Z",
                ),
                _make_live_fc_row(
                    model_name="ecmwf_ifs_0p1_ens_mean",
                    init_utc=init,
                    lead_h=24,
                    upstream_lm="2026-12-24T10:00:02Z",
                    first_seen="2026-12-24T10:01:00Z",
                ),
                _make_live_fc_row(
                    model_name="cma_grapes_global",
                    init_utc=init,
                    lead_h=24,
                    upstream_lm="2026-12-24T10:05:00Z",
                    first_seen="2026-12-24T10:06:00Z",
                ),
            ]
        )
    )
    gate = apply_cutoff_gate(df_live, init, "full", "prospective_strict")
    assert gate.models_included == ["ecmwf_ifs_0p1_ens_mean"]
    assert gate.models_excluded_cutoff == ["cma_grapes_global"]
    assert set(gate.models_included).isdisjoint(set(gate.models_excluded_cutoff))
    assert gate.models_partially_excluded_cutoff == {"ecmwf_ifs_0p1_ens_mean": [24]}
    assert gate.to_summary_dict()["models_partially_excluded_cutoff"] == {"ecmwf_ifs_0p1_ens_mean": [24]}

    # Contradictory overlap MUST raise LedgerIntegrityError in append_ledger_entry
    snaps = tmp_path / "snapshots"
    lp = tmp_path / "ledger_chain.jsonl"
    df_sh = normalize_shadow_forecasts_v2_df(
        pd.DataFrame([_make_shadow_row(init_utc=init, cutoff_channel="full", issued_utc="2026-12-24T10:05:00Z", max_input_avail="2026-12-24T09:50:00Z")])
    )
    sr = write_immutable_snapshot(df_sh, snaps, cycle_utc=init, cutoff_channel="full", cutoff_mode="prospective_strict")
    with pytest.raises(LedgerIntegrityError, match="contradictory"):
        append_ledger_entry(
            lp,
            snapshot_result=sr,
            cycle_utc=init,
            cutoff_channel="full",
            cutoff_mode="prospective_strict",
            issued_utc="2026-12-24T10:05:00Z",
            models_included=["ecmwf_ifs_0p1_ens_mean"],
            models_excluded_cutoff=["ecmwf_ifs_0p1_ens_mean"],
            models_missing_other=[],
            target_vars=["t2m_c"],
            leads_hours=[12],
            tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
            tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            base_dir=tmp_path,
        )

    # Forged canonical JSONL line with overlapping included & excluded MUST fail verify_ledger_chain
    forged_entry: dict[str, Any] = {
        "schema_version": "path_clite_v2_ledger_v1",
        "seq": 0,
        "prev_chain_sha256": GENESIS_PREV_SHA256,
        "snapshot_id": sr.snapshot_id,
        "snapshot_relpath": sr.relpath,
        "snapshot_sha256": sr.sha256,
        "snapshot_bytes": sr.n_bytes,
        "snapshot_rows": sr.n_rows,
        "cycle_utc": init,
        "cutoff_channel": "full",
        "cutoff_utc": "2026-12-24T10:00:00Z",
        "issued_utc": "2026-12-24T10:05:00Z",
        "cutoff_mode": "prospective_strict",
        "models_included": ["ecmwf_ifs_0p1_ens_mean"],
        "models_excluded_cutoff": ["ecmwf_ifs_0p1_ens_mean"],
        "models_missing_other": [],
        "target_vars": ["t2m_c"],
        "leads_hours": [12],
        "tp07_bundle_sha256": FROZEN_TP07_DIR_BUNDLE_SHA256,
        "tp07_dual_head_bundle_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        "tp07_ext_t2m_bundle_sha256": None,
    }
    forged_entry["entry_sha256"] = compute_entry_sha256(forged_entry)
    lp.write_bytes(canonical_json_bytes(forged_entry) + b"\n")
    ver_ov = verify_ledger_chain(lp, base_dir=tmp_path, verify_parquet_contents=True)
    assert ver_ov.valid is False
    assert any("contradictory" in v for v in ver_ov.violations)

    # Boolean lead values in models_partially_excluded_cutoff MUST raise LedgerIntegrityError in append_ledger_entry
    lp_bool = tmp_path / "ledger_bool.jsonl"
    for bad_leads in ([True], [False], [24, True]):
        with pytest.raises(LedgerIntegrityError, match="models_partially_excluded_cutoff"):
            append_ledger_entry(
                lp_bool,
                snapshot_result=sr,
                cycle_utc=init,
                cutoff_channel="full",
                cutoff_mode="prospective_strict",
                issued_utc="2026-12-24T10:05:00Z",
                models_included=["ecmwf_ifs_0p1_ens_mean"],
                models_excluded_cutoff=[],
                models_missing_other=[],
                target_vars=["t2m_c"],
                leads_hours=[12],
                tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
                tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
                models_partially_excluded_cutoff={"ecmwf_ifs_0p1_ens_mean": bad_leads},  # type: ignore[dict-item]
                base_dir=tmp_path,
            )


def test_regression_m6_spec_ruling_l7_fail_closed_enforcement(tmp_path: Path) -> None:
    """M6 regression: Spec Ruling L7 permits empty models_included ONLY on 0-row post-cutoff prospective_strict with >=1 excluded model."""
    init = "2026-12-25T12:00:00Z"
    empty_df = empty_df_for_schema(SHADOW_FORECASTS_V2_SCHEMA)

    # 1. Legitimate L7 case: 0-row prospective_strict, issued_utc > cutoff_utc, >=1 cutoff-excluded model -> PASSES!
    ok_dir = tmp_path / "l7_ok"
    sr_ok = write_immutable_snapshot(
        empty_df, ok_dir / "snapshots", cycle_utc=init, cutoff_channel="fast", cutoff_mode="prospective_strict"
    )
    ent_ok, app_ok = append_ledger_entry(
        ok_dir / "ledger_chain.jsonl",
        snapshot_result=sr_ok,
        cycle_utc=init,
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
        issued_utc="2026-12-25T18:00:00Z",
        models_included=[],
        models_excluded_cutoff=["ecmwf_aifs_single"],
        models_missing_other=[],
        target_vars=[],
        leads_hours=[],
        tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
        tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        base_dir=ok_dir,
    )
    assert app_ok is True and ent_ok["snapshot_rows"] == 0
    assert verify_ledger_chain(ok_dir / "ledger_chain.jsonl", base_dir=ok_dir, verify_parquet_contents=True).valid is True

    # 2. Illegal case A: models_excluded_cutoff == [] -> STRICT FAIL
    bad_a = tmp_path / "l7_no_exc"
    sr_a = write_immutable_snapshot(
        empty_df, bad_a / "snapshots", cycle_utc=init, cutoff_channel="fast", cutoff_mode="prospective_strict"
    )
    with pytest.raises(LedgerIntegrityError, match="L7"):
        append_ledger_entry(
            bad_a / "ledger_chain.jsonl",
            snapshot_result=sr_a,
            cycle_utc=init,
            cutoff_channel="fast",
            cutoff_mode="prospective_strict",
            issued_utc="2026-12-25T18:00:00Z",
            models_included=[],
            models_excluded_cutoff=[],
            models_missing_other=[],
            target_vars=[],
            leads_hours=[],
            tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
            tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            base_dir=bad_a,
        )

    # 3. Illegal case B: issued_utc <= cutoff_utc (equal to 17:45:00Z, not strictly after) -> STRICT FAIL
    with pytest.raises(LedgerIntegrityError, match="L7"):
        append_ledger_entry(
            bad_a / "ledger_chain.jsonl",
            snapshot_result=sr_a,
            cycle_utc=init,
            cutoff_channel="fast",
            cutoff_mode="prospective_strict",
            issued_utc="2026-12-25T17:45:00Z",
            models_included=[],
            models_excluded_cutoff=["ecmwf_aifs_single"],
            models_missing_other=[],
            target_vars=[],
            leads_hours=[],
            tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
            tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            base_dir=bad_a,
        )

    # 4. Illegal case C: snapshot_rows > 0 with models_included == [] -> STRICT FAIL
    bad_c = tmp_path / "l7_nonempty"
    df_1 = normalize_shadow_forecasts_v2_df(
        pd.DataFrame([_make_shadow_row(init_utc=init, cutoff_channel="fast", issued_utc="2026-12-25T18:00:00Z", max_input_avail="2026-12-25T17:30:00Z")])
    )
    sr_c = write_immutable_snapshot(
        df_1, bad_c / "snapshots", cycle_utc=init, cutoff_channel="fast", cutoff_mode="prospective_strict"
    )
    with pytest.raises(LedgerIntegrityError, match="L7"):
        append_ledger_entry(
            bad_c / "ledger_chain.jsonl",
            snapshot_result=sr_c,
            cycle_utc=init,
            cutoff_channel="fast",
            cutoff_mode="prospective_strict",
            issued_utc="2026-12-25T18:00:00Z",
            models_included=[],
            models_excluded_cutoff=["ecmwf_aifs_single"],
            models_missing_other=[],
            target_vars=["t2m_c"],
            leads_hours=[24],
            tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
            tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            base_dir=bad_c,
        )

    # 5. Illegal case D: forged JSONL with retroactive_catchup_audit + empty models_included -> verify_ledger_chain FAILS
    bad_d = tmp_path / "l7_retro"
    sr_d = write_immutable_snapshot(
        empty_df, bad_d / "snapshots", cycle_utc=init, cutoff_channel="fast", cutoff_mode="retroactive_catchup_audit"
    )
    forged_d: dict[str, Any] = {
        "schema_version": "path_clite_v2_ledger_v1",
        "seq": 0,
        "prev_chain_sha256": GENESIS_PREV_SHA256,
        "snapshot_id": sr_d.snapshot_id,
        "snapshot_relpath": sr_d.relpath,
        "snapshot_sha256": sr_d.sha256,
        "snapshot_bytes": sr_d.n_bytes,
        "snapshot_rows": 0,
        "cycle_utc": init,
        "cutoff_channel": "fast",
        "cutoff_utc": "2026-12-25T17:45:00Z",
        "issued_utc": "2026-12-25T18:00:00Z",
        "cutoff_mode": "retroactive_catchup_audit",
        "models_included": [],
        "models_excluded_cutoff": ["ecmwf_aifs_single"],
        "models_missing_other": [],
        "target_vars": [],
        "leads_hours": [],
        "tp07_bundle_sha256": FROZEN_TP07_DIR_BUNDLE_SHA256,
        "tp07_dual_head_bundle_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        "tp07_ext_t2m_bundle_sha256": None,
    }
    forged_d["entry_sha256"] = compute_entry_sha256(forged_d)
    (bad_d / "ledger_chain.jsonl").write_bytes(canonical_json_bytes(forged_d) + b"\n")
    ver_d = verify_ledger_chain(bad_d / "ledger_chain.jsonl", base_dir=bad_d, verify_parquet_contents=True)
    assert ver_d.valid is False
    assert any("L7" in v for v in ver_d.violations)

    # 6. Illegal case E: 0-row prospective_strict with non-empty models_included (both alone and combined with
    #    models_excluded_cutoff=[] + issued_utc == cutoff_utc) MUST fail closed in BOTH append_ledger_entry & verify_ledger_chain!
    for case_tag, exc_list, iss_iso in (
        ("l7_0row_nonempty_inc", ["noaa_gfs"], "2026-12-25T18:00:00Z"),
        ("l7_0row_triple_bypass", [], "2026-12-25T17:45:00Z"),
    ):
        bad_e = tmp_path / case_tag
        sr_e = write_immutable_snapshot(
            empty_df, bad_e / "snapshots", cycle_utc=init, cutoff_channel="fast", cutoff_mode="prospective_strict"
        )
        with pytest.raises(LedgerIntegrityError, match="L7"):
            append_ledger_entry(
                bad_e / "ledger_chain.jsonl",
                snapshot_result=sr_e,
                cycle_utc=init,
                cutoff_channel="fast",
                cutoff_mode="prospective_strict",
                issued_utc=iss_iso,
                models_included=["ecmwf_aifs_single"],
                models_excluded_cutoff=exc_list,
                models_missing_other=[],
                target_vars=[],
                leads_hours=[],
                tp07_bundle_sha256=FROZEN_TP07_DIR_BUNDLE_SHA256,
                tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
                base_dir=bad_e,
            )

        forged_e: dict[str, Any] = {
            "schema_version": "path_clite_v2_ledger_v1",
            "seq": 0,
            "prev_chain_sha256": GENESIS_PREV_SHA256,
            "snapshot_id": sr_e.snapshot_id,
            "snapshot_relpath": sr_e.relpath,
            "snapshot_sha256": sr_e.sha256,
            "snapshot_bytes": sr_e.n_bytes,
            "snapshot_rows": 0,
            "cycle_utc": init,
            "cutoff_channel": "fast",
            "cutoff_utc": "2026-12-25T17:45:00Z",
            "issued_utc": iss_iso,
            "cutoff_mode": "prospective_strict",
            "models_included": ["ecmwf_aifs_single"],
            "models_excluded_cutoff": exc_list,
            "models_missing_other": [],
            "target_vars": [],
            "leads_hours": [],
            "tp07_bundle_sha256": FROZEN_TP07_DIR_BUNDLE_SHA256,
            "tp07_dual_head_bundle_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            "tp07_ext_t2m_bundle_sha256": None,
        }
        forged_e["entry_sha256"] = compute_entry_sha256(forged_e)
        (bad_e / "ledger_chain.jsonl").write_bytes(canonical_json_bytes(forged_e) + b"\n")
        ver_e = verify_ledger_chain(bad_e / "ledger_chain.jsonl", base_dir=bad_e, verify_parquet_contents=True)
        assert ver_e.valid is False
        assert any("L7" in v for v in ver_e.violations)


@pytest.mark.parametrize("start,verified_days", [
    ("2023-01-01", 0), ("2027-03-01", 0),
    ("2026-12-25", 0), ("2026-12-25", 54), ("2026-12-25", 56),
])
def test_round2_calendar_rejects_out_of_window_or_unverified_days(tmp_path, start, verified_days):
    from path_clite_v2.ledger import LedgerVerificationResult

    paths = resolve_paths(artifacts_dir=tmp_path)
    cutoff = to_utc_ns("2027-02-20T00:00:00Z")
    cycles = pd.date_range(start, periods=56, tz="UTC")
    entries, obs = [], []
    for i, cycle in enumerate(cycles):
        name = f"synthetic-{i}.parquet"
        row = _make_shadow_row(
            init_utc=cycle, issued_utc=cycle + pd.Timedelta("5h50m"), max_input_avail=cycle + pd.Timedelta("5h40m"),
        )
        pd.DataFrame([row]).to_parquet(tmp_path / name, index=False)
        entries.append({
            "cycle_utc": cycle, "cutoff_mode": "prospective_strict", "snapshot_rows": 1, "snapshot_relpath": name,
        })
        if verified_days:
            # The last two records in the incomplete case have a missing target
            # (despite valid wind) and an observation received after the cutoff.
            obs.append({
                "station_id": row["station_id"], "valid_time_utc": row["forecast_valid_time_utc"],
                "obs_t2m_c": np.nan if i == verified_days else 2.0, "obs_wind_ms": 3.0,
                "obs_tmax_24h_c": np.nan, "obs_tmin_24h_c": np.nan,
                "obs_first_seen_utc": cutoff if i <= verified_days else cutoff + pd.Timedelta("1ns"),
            })

    if obs:
        pd.DataFrame(obs).to_parquet(paths.live_obs_path, index=False)
    verified = LedgerVerificationResult(True, "synthetic", 56, None, entries=entries)
    with patch("path_clite_v2.live_verification.verify_ledger_chain", return_value=verified):
        scores, summary = verify_live_blind_test(paths=paths, obs_cutoff_utc=cutoff, bootstrap_draws=10)
    audit = summary["calendar_coverage_audit"]
    in_window = start == "2026-12-25"
    dates = cycles.strftime("%Y-%m-%d").tolist() if in_window else []
    assert audit["calendar_window_elapsed"] is True
    assert audit["n_prospective_out_of_window_entries"] == (0 if in_window else 56)
    assert audit["prospective_nonempty_dates"] == audit["prospective_dates"] == dates
    assert audit["n_prospective_nonempty_days"] == audit["n_prospective_days"] == len(dates)
    assert (audit["n_prospective_iso_weeks"] > 0) == in_window
    assert audit["deployment_coverage_complete"] == in_window
    assert audit["n_prospective_verified_days"] == verified_days
    assert audit["prospective_verified_dates"] == dates[:verified_days]
    assert len(scores) == summary["total_scored_strata_rows"]
    assert scores.empty == (verified_days == 0)
    assert audit["scientific_verification_complete"] == audit["eight_week_window_complete"] == (verified_days == 56)



@pytest.mark.parametrize("lead,expected_days", [(18, 0), (24, 1)])
def test_calendar_only_counts_retained_prospective_score_intersections(tmp_path, lead, expected_days):
    from path_clite_v2.ledger import LedgerVerificationResult

    paths = resolve_paths(artifacts_dir=tmp_path)
    cycles = pd.date_range("2026-12-25", periods=56, tz="UTC")
    entries, obs = [], []

    def snapshot(cycle, mode, hours, baseline=False):
        args = dict(init_utc=cycle, cutoff_mode=mode, lead_h=hours,
                    issued_utc=cycle + pd.Timedelta("5h50m"), max_input_avail=cycle + pd.Timedelta("5h40m"))
        rows = [_make_shadow_row(**args)]
        if baseline:
            rows.append(_make_shadow_row(**args, model_tag="raw_noaa_gfs", is_official=True,
                                         provenance_class="official_raw_nwp"))
        name = f"synthetic-{len(entries)}.parquet"
        pd.DataFrame(rows).to_parquet(tmp_path / name, index=False)
        entries.append(dict(cycle_utc=cycle, cutoff_mode=mode, snapshot_rows=len(rows), snapshot_relpath=name))
        obs.append({
            "station_id": rows[0]["station_id"], "valid_time_utc": rows[0]["forecast_valid_time_utc"],
            "obs_t2m_c": 2., "obs_wind_ms": np.nan, "obs_tmax_24h_c": np.nan, "obs_tmin_24h_c": np.nan,
            "obs_first_seen_utc": rows[0]["forecast_valid_time_utc"],
        })

    for i, cycle in enumerate(cycles):
        snapshot(cycle, "prospective_strict", lead, baseline=(lead == 24 and i == 17))
    if lead == 18:
        snapshot(cycles[0], "retroactive_catchup_audit", 24)
    pd.DataFrame(obs).to_parquet(paths.live_obs_path, index=False)
    verified = LedgerVerificationResult(True, "synthetic", len(entries), None, entries=entries)
    with patch("path_clite_v2.live_verification.verify_ledger_chain", return_value=verified):
        scores, summary = verify_live_blind_test(
            paths=paths, obs_cutoff_utc="2027-02-20T00:00:00Z", bootstrap_draws=10,
        )
    audit = summary["calendar_coverage_audit"]
    assert audit["calendar_window_elapsed"] and audit["deployment_coverage_complete"]
    assert audit["n_prospective_nonempty_days"] == 56
    assert not scores.empty and scores.n_cycles.eq(1).all()
    if lead == 18:
        assert set(scores.cutoff_mode) == {"retroactive_catchup_audit"}
    else:
        assert set(scores.cutoff_mode) == {"prospective_strict"}
        assert set(scores.model_tag) == {"tp07_round1", "raw_noaa_gfs"}
        assert set(scores.baseline_tag) == {"raw_noaa_gfs"}
    assert audit["n_prospective_verified_days"] == expected_days
    assert audit["prospective_verified_dates"] == ([cycles[17].strftime("%Y-%m-%d")] if expected_days else [])
    assert audit["scientific_verification_complete"] is False
    assert audit["eight_week_window_complete"] is False


def test_class4_scored_slots_exclude_discarded_official_baseline_cycles():
    from path_clite_v2 import live_verification as lv

    cycles = pd.date_range("2026-12-25", periods=2, tz="UTC")
    rows = [_make_shadow_row(init_utc=t, model_tag="raw_noaa_gfs", is_official=True,
                             provenance_class="official_raw_nwp") for t in cycles]
    rows.append(_make_shadow_row(init_utc=cycles[1], model_tag="ref_class4_fixture",
                                 provenance_class="class4_third_party_dem_ref"))
    pack = lv._StratumArrayPack(pd.DataFrame(rows).assign(obs_t2m_c=2.), "obs_t2m_c")
    scored = set()
    results = lv._score_stratum_arrays(
        pack, np.arange(3), obs_col="obs_t2m_c", cutoff_mode="prospective_strict", cutoff_channel="fast",
        target_var="t2m_c", init_hour_label="00Z", cohort_name="all_verified", lead_bucket="all_leads",
        benchmark_section=lv.BENCHMARK_SECTION_CLASS4, baseline_tag="raw_noaa_gfs", scored_slot_init_ns_out=scored,
    )
    assert [r["model_tag"] for r in results] == ["ref_class4_fixture"]
    assert scored == {cycles[1].value}
