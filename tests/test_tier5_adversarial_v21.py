"""Offline v2.1 regressions for Tier 5 forecast, verification and integrity boundaries."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import shutil
import struct
import zipfile
from pathlib import Path
from unittest.mock import patch

import eccodes
import numpy as np
import pandas as pd
import pytest

from tp07.common.constants import HOLDOUT_9_IDS, TIBET_14_IDS, TP06_MODEL_ORDER
from tp07.data.history import compute_ewma_history, compute_tp06_equal_weight_history
from tp07_eval.common.canaries import _compare_outputs, perturb_future_obs, perturb_holdout_and_aws, perturb_tibet_obs
from tp07_eval.common.scoring_utils import assert_common_intersection, paired_bootstrap_ci
from tp07_eval.ext_t2m.data_loader import fast_pivot_long_to_wide
from tp07_eval.ext_vars.run_tmax_tmin import _compute_crossing_diagnostics, compute_extrema_fair_comparators
from tp07_eval.ext_vars.tmax_tmin_model import load_variable_dual_rubric_bundle
from tp07_eval.ext_vars.wind_model import TP07WindDualHeadModel
from tp07_eval.official_pp import http_utils
from tp07_eval.official_pp.http_utils import normalize_cloud_pct
from tp07_eval.fair_baseline.run_fair_baseline import run_fb_al03_three_lead_dedup_canary
from tp07_eval.official_pp.availability_audit import (
    compute_circular_lon_gap,
    filter_opencharts_ecpoint,
)
from tp07_eval.official_pp.collectors import (
    match_stations_to_mosmix,
    parse_mosmix_kmz_bytes,
)
from tp07_eval.official_pp.http_utils import (
    bilinear_sample_regular_ll,
    validate_single_grib2_message,
)


from path_clite_v2 import collectors_v2, deploy_repo, ledger, live_verification as lv, schemas as sc
from path_clite_v2.adapters import (
    FairCalSingleModelAdapter,
    LegacyComparatorBundle,
    TP07ExtT2mShadowAdapter,
    TP07ShadowAdapter,
    compute_v04_solar_geometry,
)
from path_clite_v2.cutoff import (
    apply_cutoff_gate,
    compute_cutoff_utc,
    pair_mosmix_cycle_for_init,
    resolve_cycle_utc,
)
from path_clite_v2.extrema import (
    aggregate_24h_forecast_extrema,
    clamp_wind_non_negative,
    decode_fm12_section3_extrema,
)
from path_clite_v2.feature_bridge import attach_static_d6_in_ram, build_causal_history_df, load_seed_bundle
from path_clite_v2.ledger import (
    LedgerIntegrityError,
    append_ledger_entry,
    canonical_json_bytes,
    compute_entry_sha256,
    verify_ledger_chain,
    write_immutable_snapshot,
)
from path_clite_v2.live_verification import verify_live_blind_test
from path_clite_v2.obs_collector_v2 import load_wmo_and_icao_maps
from path_clite_v2.schemas import (
    FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
    ModelIntegrityError,
    RegimeRoutingViolationError,
    SnapshotImmutabilityError,
    normalize_live_forecasts_v2_df,
    normalize_shadow_forecasts_v2_df,
    resolve_paths,
)


def _make_cutoff_probe_df(init_ts: pd.Timestamp, t_cut: pd.Timestamp) -> pd.DataFrame:
    """Build synthetic multi-case forecast frame exercising every cutoff boundary."""
    rows = [
        # 1. Exactly at T_cut (<= T_cut -> MUST BE ADMITTED in prospective_strict)
        {
            "station_id": "WMO_55591",
            "model_name": "ecmwf_aifs_single",
            "model_short": "AIFS",
            "provenance_class": "official_raw_nwp",
            "provenance_class_code": 1,
            "is_official_agency": True,
            "elevation_adjusted": False,
            "is_spread": False,
            "forecast_init_time_utc": init_ts,
            "forecast_lead_hours": 24,
            "forecast_valid_time_utc": init_ts + pd.Timedelta(hours=24),
            "upstream_last_modified_utc": t_cut - pd.Timedelta(minutes=5),
            "wall_clock_first_seen_utc": t_cut,
            "collector_fetch_done_utc": t_cut,
            "availability_tier": "live_wallclock_verified",
            "missing_reason": "ok",
            "forecast_t2m_c": -3.5,
        },
        # 2. Exactly T_cut + 1s (> T_cut -> MUST BE REJECTED as cutoff_exceeded)
        {
            "station_id": "WMO_55591",
            "model_name": "noaa_gfs",
            "model_short": "GFS",
            "provenance_class": "official_raw_nwp",
            "provenance_class_code": 1,
            "is_official_agency": True,
            "elevation_adjusted": False,
            "is_spread": False,
            "forecast_init_time_utc": init_ts,
            "forecast_lead_hours": 24,
            "forecast_valid_time_utc": init_ts + pd.Timedelta(hours=24),
            "upstream_last_modified_utc": t_cut + pd.Timedelta(seconds=1),
            "wall_clock_first_seen_utc": t_cut + pd.Timedelta(seconds=1),
            "collector_fetch_done_utc": t_cut + pd.Timedelta(seconds=2),
            "availability_tier": "live_wallclock_verified",
            "missing_reason": "ok",
            "forecast_t2m_c": -2.0,
        },
        # 3. Lookahead trap: upstream_lm <= T_cut BUT wall_clock_first_seen > T_cut
        {
            "station_id": "WMO_55591",
            "model_name": "ecmwf_ifs_hres",
            "model_short": "IFS",
            "provenance_class": "official_raw_nwp",
            "provenance_class_code": 1,
            "is_official_agency": True,
            "elevation_adjusted": False,
            "is_spread": False,
            "forecast_init_time_utc": init_ts,
            "forecast_lead_hours": 24,
            "forecast_valid_time_utc": init_ts + pd.Timedelta(hours=24),
            "upstream_last_modified_utc": t_cut - pd.Timedelta(minutes=20),
            "wall_clock_first_seen_utc": t_cut + pd.Timedelta(minutes=1),
            "collector_fetch_done_utc": t_cut + pd.Timedelta(minutes=1),
            "availability_tier": "live_wallclock_verified",
            "missing_reason": "ok",
            "forecast_t2m_c": -4.0,
        },
        # 4. Late catchup trap: both timestamps <= T_cut, but lag > 3600s -> live_late_catchup
        {
            "station_id": "WMO_55591",
            "model_name": "dwd_icon_global",
            "model_short": "ICON",
            "provenance_class": "official_raw_nwp",
            "provenance_class_code": 1,
            "is_official_agency": True,
            "elevation_adjusted": False,
            "is_spread": False,
            "forecast_init_time_utc": init_ts,
            "forecast_lead_hours": 24,
            "forecast_valid_time_utc": init_ts + pd.Timedelta(hours=24),
            "upstream_last_modified_utc": t_cut - pd.Timedelta(hours=2),
            "wall_clock_first_seen_utc": t_cut - pd.Timedelta(minutes=1),
            "collector_fetch_done_utc": t_cut - pd.Timedelta(minutes=1),
            "availability_tier": "live_late_catchup",
            "missing_reason": "ok",
            "forecast_t2m_c": -5.0,
        },
        # 5. Post-valid guard trap (Full channel T_cut=+10h, lead=6h -> valid_time <= T_cut!)
        {
            "station_id": "WMO_55591",
            "model_name": "ecmwf_aifs_single",
            "model_short": "AIFS",
            "provenance_class": "official_raw_nwp",
            "provenance_class_code": 1,
            "is_official_agency": True,
            "elevation_adjusted": False,
            "is_spread": False,
            "forecast_init_time_utc": init_ts,
            "forecast_lead_hours": 6,
            "forecast_valid_time_utc": init_ts + pd.Timedelta(hours=6),
            "upstream_last_modified_utc": init_ts + pd.Timedelta(hours=5),
            "wall_clock_first_seen_utc": init_ts + pd.Timedelta(hours=5, minutes=10),
            "collector_fetch_done_utc": init_ts + pd.Timedelta(hours=5, minutes=10),
            "availability_tier": "live_wallclock_verified",
            "missing_reason": "ok",
            "forecast_t2m_c": -1.0,
        },
        # 6. NaT wall_clock_first_seen trap in prospective_strict
        {
            "station_id": "WMO_55591",
            "model_name": "cma_grapes_global",
            "model_short": "CMA",
            "provenance_class": "official_raw_nwp",
            "provenance_class_code": 1,
            "is_official_agency": True,
            "elevation_adjusted": False,
            "is_spread": False,
            "forecast_init_time_utc": init_ts,
            "forecast_lead_hours": 24,
            "forecast_valid_time_utc": init_ts + pd.Timedelta(hours=24),
            "upstream_last_modified_utc": t_cut - pd.Timedelta(minutes=10),
            "wall_clock_first_seen_utc": pd.NaT,
            "collector_fetch_done_utc": t_cut,
            "availability_tier": "live_unavailable",
            "missing_reason": "ok",
            "forecast_t2m_c": -6.0,
        },
    ]
    return normalize_live_forecasts_v2_df(pd.DataFrame(rows))


def test_t5_01_direct_apply_cutoff_gate_prospective_strict_boundaries() -> None:
    """Directly exercise `apply_cutoff_gate` (closed blind spot from test_f12_boundaries)."""
    init_ts = pd.Timestamp("2026-12-25T00:00:00Z")
    t_cut_fast = compute_cutoff_utc(init_ts, "fast")
    assert t_cut_fast == pd.Timestamp("2026-12-25T05:45:00Z")

    df = _make_cutoff_probe_df(init_ts, t_cut_fast)
    res_fast = apply_cutoff_gate(
        df,
        init_utc=init_ts,
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
        enforce_post_valid_guard=True,
    )
    admitted = res_fast.admitted_df
    # Strictly AIFS lead=24 (<= T_cut, verified) and AIFS lead=6 (valid=06Z > T_cut=05:45Z) pass in fast!
    admitted_pairs = set(zip(admitted["model_name"].tolist(), admitted["forecast_lead_hours"].astype(int).tolist()))
    assert admitted_pairs == {("ecmwf_aifs_single", 24), ("ecmwf_aifs_single", 6)}
    assert "noaa_gfs" in res_fast.models_excluded_cutoff
    assert "ecmwf_ifs_hres" in res_fast.models_excluded_cutoff
    assert "dwd_icon_global" in res_fast.models_excluded_cutoff
    assert "cma_grapes_global" in res_fast.models_excluded_cutoff

    # Verify excluded rows have NaN forecast_t2m_c and missing_reason == 'cutoff_exceeded'
    excl_gfs = res_fast.audit_df[res_fast.audit_df["model_name"] == "noaa_gfs"]
    assert len(excl_gfs) == 1
    assert pd.isna(excl_gfs["forecast_t2m_c"].iloc[0])
    assert excl_gfs["missing_reason"].iloc[0] == "cutoff_exceeded"

    # Full channel (T_cut = 10:00Z): AIFS lead=6h (valid=06:00Z <= 10:00Z) MUST be rejected by post_valid_guard!
    t_cut_full = compute_cutoff_utc(init_ts, "full")
    assert t_cut_full == pd.Timestamp("2026-12-25T10:00:00Z")
    res_full = apply_cutoff_gate(
        df,
        init_utc=init_ts,
        cutoff_channel="full",
        cutoff_mode="prospective_strict",
        enforce_post_valid_guard=True,
    )
    full_pairs = set(
        zip(res_full.admitted_df["model_name"].tolist(), res_full.admitted_df["forecast_lead_hours"].astype(int).tolist())
    )
    assert ("ecmwf_aifs_single", 6) not in full_pairs
    assert ("ecmwf_aifs_single", 24) in full_pairs


def test_t5_02_mosmix_strict_causal_cycle_pairing_and_cutoff_mode_separation() -> None:
    """Verify MOSMIX strictly pairs with prior cycle (21Z for 00Z, 09Z for 12Z) and never bleeds future cycles."""
    init_00 = pd.Timestamp("2026-12-25T00:00:00Z")
    init_12 = pd.Timestamp("2026-12-25T12:00:00Z")
    assert pair_mosmix_cycle_for_init(init_00) == pd.Timestamp("2026-12-24T21:00:00Z")
    assert pair_mosmix_cycle_for_init(init_12) == pd.Timestamp("2026-12-25T09:00:00Z")

    # Retroactive mode allows live_late_catchup when upstream_lm <= T_cut, but still rejects upstream_lm > T_cut!
    t_cut_fast = compute_cutoff_utc(init_00, "fast")
    df = _make_cutoff_probe_df(init_00, t_cut_fast)
    res_retro = apply_cutoff_gate(
        df,
        init_utc=init_00,
        cutoff_channel="fast",
        cutoff_mode="retroactive_catchup_audit",
        enforce_post_valid_guard=True,
    )
    retro_models = set(res_retro.admitted_df["model_name"].tolist())
    assert "dwd_icon_global" in retro_models  # upstream_lm <= T_cut admitted in retroactive audit
    assert "ecmwf_ifs_hres" in retro_models   # upstream_lm <= T_cut admitted in retroactive audit
    assert "noaa_gfs" not in retro_models     # upstream_lm = T_cut + 1s STILL rejected even in retroactive!

    # Unknown cutoff_mode / channel must raise ValueError immediately
    with pytest.raises(ValueError):
        apply_cutoff_gate(df, init_utc=init_00, cutoff_channel="fast", cutoff_mode="blended")
    with pytest.raises(ValueError):
        compute_cutoff_utc(init_00, "medium")

    # resolve_cycle_utc auto/next determinism
    now_08 = pd.Timestamp("2026-12-25T08:30:00Z")
    assert resolve_cycle_utc("auto", now_utc=now_08) == pd.Timestamp("2026-12-25T00:00:00Z")
    assert resolve_cycle_utc("next", now_utc=now_08) == pd.Timestamp("2026-12-25T12:00:00Z")


def test_t5_03_ledger_rejects_duplicate_key_reordering_deletion_and_backdating(tmp_path: Path) -> None:
    """Adversarial hash-chain tests: duplicate snapshot key, deleted entry, reordered seq, and backdated issued_utc."""
    base = tmp_path / "v2_adv"
    snaps = base / "snapshots"
    ledger = base / "ledger_chain.jsonl"
    cyc0 = pd.Timestamp("2026-12-25T00:00:00Z")
    tcut0 = compute_cutoff_utc(cyc0, "fast")
    iss0 = tcut0 + pd.Timedelta(minutes=5)

    snap_df = normalize_shadow_forecasts_v2_df(
        pd.DataFrame(
            [
                {
                    "station_id": "WMO_55591",
                    "forecast_init_time_utc": cyc0,
                    "forecast_lead_hours": 24,
                    "forecast_valid_time_utc": cyc0 + pd.Timedelta(hours=24),
                    "target_var": "t2m_c",
                    "cutoff_channel": "fast",
                    "cutoff_mode": "prospective_strict",
                    "model_tag": "tp07_round1",
                    "pred_value": -4.2,
                    "pred_raw_unclamped": -4.2,
                    "wind_clamped": False,
                    "extrema_method": None,
                    "is_official_agency": True,
                    "provenance_class": "tp07_shadow",
                    "station_regime": "existing",
                    "model_artifact_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
                    "routed_model": "tp07_round1",
                    "n_models_used": 1,
                    "n_hist_unique_days": 10,
                    "models_used_csv": "AIFS",
                    "cutoff_utc": tcut0,
                    "effective_avail_utc": tcut0 - pd.Timedelta(minutes=2),
                    "max_input_effective_avail_utc": tcut0 - pd.Timedelta(minutes=2),
                    "upstream_last_modified_utc": tcut0 - pd.Timedelta(minutes=5),
                    "wall_clock_first_seen_utc": tcut0 - pd.Timedelta(minutes=2),
                    "availability_tier": "live_wallclock_verified",
                    "shadow_forecast_issued_utc": iss0,
                    "snapshot_id": "20261225_00Z_fast_prospective_strict",
                    "domain_note": None,
                }
            ]
        )
    )

    # 1. Legitimate snapshot write -> verify backdated append_ledger_entry (issued_utc < cutoff_utc) is rejected!
    w0 = write_immutable_snapshot(
        snap_df,
        snaps,
        cycle_utc=cyc0,
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
    )
    with pytest.raises(LedgerIntegrityError, match="backdated"):
        append_ledger_entry(
            ledger,
            snapshot_result=w0,
            cycle_utc=cyc0,
            cutoff_channel="fast",
            cutoff_mode="prospective_strict",
            issued_utc=tcut0 - pd.Timedelta(seconds=1),
            models_included=["ecmwf_aifs_single"],
            models_excluded_cutoff=["ecmwf_ifs_hres"],
            models_missing_other=[],
            target_vars=["t2m_c"],
            leads_hours=[24],
            tp07_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            tp07_ext_t2m_bundle_sha256=None,
            models_partially_excluded_cutoff={},
        )

    # 2. Legitimate append entry #0
    e0, app0 = append_ledger_entry(
        ledger,
        snapshot_result=w0,
        cycle_utc=cyc0,
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
        issued_utc=iss0,
        models_included=["ecmwf_aifs_single"],
        models_excluded_cutoff=["ecmwf_ifs_hres"],
        models_missing_other=[],
        target_vars=["t2m_c"],
        leads_hours=[24],
        tp07_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        tp07_ext_t2m_bundle_sha256=None,
        models_partially_excluded_cutoff={},
    )
    assert e0["seq"] == 0 and app0 is True

    # 3. Conflicting snapshot write on same (cycle, channel, mode) MUST raise SnapshotImmutabilityError
    with pytest.raises(SnapshotImmutabilityError):
        write_immutable_snapshot(
            snap_df.assign(pred_value=-9.9, pred_raw_unclamped=-9.9),
            snaps,
            cycle_utc=cyc0,
            cutoff_channel="fast",
            cutoff_mode="prospective_strict",
        )

    # 4. Contradictory model in BOTH models_included and models_excluded_cutoff MUST raise LedgerIntegrityError
    tcut1 = compute_cutoff_utc(cyc0, "full")
    iss1 = tcut1 + pd.Timedelta(minutes=5)
    snap1 = snap_df.assign(
        cutoff_channel="full",
        cutoff_utc=tcut1,
        shadow_forecast_issued_utc=iss1,
        snapshot_id="20261225_00Z_full_prospective_strict",
    )
    w1 = write_immutable_snapshot(
        snap1,
        snaps,
        cycle_utc=cyc0,
        cutoff_channel="full",
        cutoff_mode="prospective_strict",
    )
    with pytest.raises(LedgerIntegrityError, match="BOTH models_included and"):
        append_ledger_entry(
            ledger,
            snapshot_result=w1,
            cycle_utc=cyc0,
            cutoff_channel="full",
            cutoff_mode="prospective_strict",
            issued_utc=iss1,
            models_included=["ecmwf_aifs_single"],
            models_excluded_cutoff=["ecmwf_aifs_single"],
            models_missing_other=[],
            target_vars=["t2m_c"],
            leads_hours=[24],
            tp07_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
            tp07_ext_t2m_bundle_sha256=None,
            models_partially_excluded_cutoff={},
        )

    # 5. Append entry #1 (full channel) and verify valid 2-entry chain
    e1, app1 = append_ledger_entry(
        ledger,
        snapshot_result=w1,
        cycle_utc=cyc0,
        cutoff_channel="full",
        cutoff_mode="prospective_strict",
        issued_utc=iss1,
        models_included=["ecmwf_aifs_single"],
        models_excluded_cutoff=[],
        models_missing_other=[],
        target_vars=["t2m_c"],
        leads_hours=[24],
        tp07_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        tp07_ext_t2m_bundle_sha256=None,
        models_partially_excluded_cutoff={},
    )
    assert e1["seq"] == 1 and app1 is True
    ver_ok = verify_ledger_chain(ledger, base_dir=base, verify_parquet_contents=True, raise_on_error=True)
    assert ver_ok.valid and ver_ok.n_entries == 2

    # 6. Deleting entry #0 breaks seq==0 and genesis prev_chain_sha256
    lines = ledger.read_text(encoding="utf-8").splitlines()
    del_ledger = base / "ledger_del.jsonl"
    del_ledger.write_text(lines[1] + "\n", encoding="utf-8")
    ver_del = verify_ledger_chain(del_ledger, base_dir=base, verify_parquet_contents=True, raise_on_error=False)
    assert not ver_del.valid
    assert any("seq" in v or "prev_chain_sha256" in v for v in ver_del.violations)

    # 7. Swapping order of entries #0 and #1 breaks chain linkage
    swap_ledger = base / "ledger_swap.jsonl"
    swap_ledger.write_text(lines[1] + "\n" + lines[0] + "\n", encoding="utf-8")
    ver_swap = verify_ledger_chain(swap_ledger, base_dir=base, verify_parquet_contents=True, raise_on_error=False)
    assert not ver_swap.valid


def test_t5_04_live_verifier_rejects_tampered_ledger_forbidden_obs_cols_and_future_obs(
    tmp_path: Path
) -> None:
    """`verify_live_blind_test` fails closed on tampered snapshot, forbidden obs lead col, and duplicate obs PK."""
    v2 = resolve_paths().artifacts_dir
    tmp_v2 = tmp_path / "v2_verif_adv"
    shutil.copytree(v2 / "snapshots", tmp_v2 / "snapshots")
    shutil.copy2(v2 / "ledger_chain.jsonl", tmp_v2 / "ledger_chain.jsonl")
    shutil.copy2(v2 / "live_obs_v2.parquet", tmp_v2 / "live_obs_v2.parquet")

    # 1. Forbidden lead column injected into live_obs_v2 MUST raise ValueError
    obs_bad_col = pd.read_parquet(tmp_v2 / "live_obs_v2.parquet").head(20).copy()
    obs_bad_col["forecast_lead_hours"] = 24
    bad_obs_p = tmp_v2 / "bad_obs_lead.parquet"
    obs_bad_col.to_parquet(bad_obs_p, index=False)
    with pytest.raises(ValueError, match="forbidden lead columns"):
        verify_live_blind_test(
            ledger_path=tmp_v2 / "ledger_chain.jsonl",
            obs_path=bad_obs_p,
            output_dir=tmp_v2 / "ver_out1",
            bootstrap_draws=20,
        )

    # 2. Duplicate (station_id, valid_time_utc) PK in live_obs_v2 MUST raise ValueError
    obs_dup = pd.read_parquet(tmp_v2 / "live_obs_v2.parquet").head(5).copy()
    obs_dup = pd.concat([obs_dup, obs_dup.iloc[[0]]], ignore_index=True)
    dup_obs_p = tmp_v2 / "bad_obs_dup.parquet"
    obs_dup.to_parquet(dup_obs_p, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        verify_live_blind_test(
            ledger_path=tmp_v2 / "ledger_chain.jsonl",
            obs_path=dup_obs_p,
            output_dir=tmp_v2 / "ver_out2",
            bootstrap_draws=20,
        )

    # 3. Tampered snapshot MUST fail verify_live_blind_test BEFORE scoring
    entries = [json.loads(ln) for ln in (tmp_v2 / "ledger_chain.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    sp0 = tmp_v2 / entries[0]["snapshot_relpath"]
    raw = bytearray(sp0.read_bytes())
    raw[-10] ^= 0x55
    sp0.write_bytes(bytes(raw))
    with pytest.raises(LedgerIntegrityError):
        verify_live_blind_test(
            ledger_path=tmp_v2 / "ledger_chain.jsonl",
            obs_path=tmp_v2 / "live_obs_v2.parquet",
            output_dir=tmp_v2 / "ver_out3",
            bootstrap_draws=20,
        )


def _build_minimal_wide_and_history(seed_bundle) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct compact wide query & causal history panels with existing + HOLDOUT_9 + RES_ + T22_ stations."""
    stns_df = seed_bundle.stations_df
    d6_df = seed_bundle.d6_static_df

    h9_id = HOLDOUT_9_IDS[0]
    exist_id = "WMO_55591"
    # Pick 4 stations: existing (Lhasa), HOLDOUT_9, synthetic RES_, synthetic T22_
    row_ex = stns_df[stns_df["station_id"] == exist_id].iloc[0]
    row_h9 = stns_df[stns_df["station_id"] == h9_id].iloc[0]

    q_init = pd.Timestamp("2026-12-25T00:00:00Z")
    q_rows = []
    for sid, r_meta in (
        (exist_id, row_ex),
        (h9_id, row_h9),
        ("RES_ADV_TEST", row_h9),
        ("T22_ADV_TEST", row_ex),
    ):
        for lead_h in (24, 36):  # valid 00Z (lead=24) and valid 12Z (lead=36)
            rec = {
                "station_id": sid,
                "forecast_init_time": q_init,
                "forecast_lead_hours": np.int16(lead_h),
                "forecast_valid_time": q_init + pd.Timedelta(hours=lead_h),
                "latitude": float(r_meta["latitude"]),
                "longitude": float(r_meta["longitude"]),
                "station_elev_m": float(r_meta["station_elev_m"]),
                "observation_value": np.nan,
                "split": "holdout_test" if sid == h9_id else ("research_aws" if sid.startswith("RES_") else "live_eval"),
                "mean_dz_wmean": 300.0,
                "d6_grid_offset_km": 8.0,
                "d6_dem30_minus_model_elev_m": -280.0,
                "fc_rh_pct": 45.0,
                "fc_cloud_pct": 25.0,
                "fc_wind_ms": 3.0,
                "d8_detrended_elev_band_id": 2.0,
                "d8_detrended_bias_elev_band": -0.5,
                "d8_detrended_neighbor_err_7d": -0.4,
                "d8_detrended_neighbor_err_30d": -0.6,
            }
            for code in TP06_MODEL_ORDER:
                if code in ("AIFS", "IFS", "GFS"):
                    rec[f"fc_{code}"] = -4.0 if lead_h == 24 else 4.0
                    rec[f"dz_{code}"] = 300.0
                    rec[f"model_elev_{code}"] = float(r_meta["station_elev_m"]) + 300.0
                else:
                    rec[f"fc_{code}"] = np.nan
                    rec[f"dz_{code}"] = np.nan
                    rec[f"model_elev_{code}"] = np.nan
            q_rows.append(rec)

    q_df = attach_static_d6_in_ram(pd.DataFrame(q_rows), d6_df, include_v04_extras=True)

    # Pull 40 days of real history for Lhasa + inject POISONED (+9999 C) history rows for HOLDOUT_9, RES_, T22_!
    h_real = seed_bundle.history_seed_df[seed_bundle.history_seed_df["station_id"] == exist_id].tail(120).copy()
    h_real = attach_static_d6_in_ram(h_real, d6_df, include_v04_extras=True)

    poison_parts = [h_real]
    for poison_sid in (h9_id, "RES_ADV_TEST", "T22_ADV_TEST"):
        p_clone = h_real.head(15).copy()
        p_clone["station_id"] = poison_sid
        p_clone["observation_value"] = 9999.0
        poison_parts.append(p_clone)
    h_poison = pd.concat(poison_parts, axis=0, ignore_index=True)
    return q_df, h_poison


def test_t5_05_adapters_cold_start_poison_isolation_and_valid_hour_separation() -> None:
    """Poisoned +9999 C history on HOLDOUT_9/RES_/T22_ and 12Z valid_hour causes 0.0 drift on cold-start & 00Z queries."""
    paths = resolve_paths()
    sb = load_seed_bundle(paths.seed_dir, verify_sha256=True)
    q_df, h_poison = _build_minimal_wide_and_history(sb)

    # 1. TP07ShadowAdapter: verify cold-start identity on poisoned holdout/RES_/T22_ AND 00Z vs 12Z isolation!
    tp07_adapter = TP07ShadowAdapter(paths.tp07_round1_dir, num_threads=2)
    out_base = tp07_adapter.predict(q_df, h_poison)
    cold_mask = q_df["station_id"].isin({HOLDOUT_9_IDS[0], "RES_ADV_TEST", "T22_ADV_TEST"}).to_numpy()
    assert np.all(out_base.loc[cold_mask, "n_eff"].to_numpy() == 0.0)
    assert np.all(out_base.loc[cold_mask, "gate"].to_numpy() == 0.0)
    assert np.array_equal(
        out_base.loc[cold_mask, "y_hat"].to_numpy(),
        out_base.loc[cold_mask, "y_cold"].to_numpy(),
    )

    # Perturb ONLY valid_hour == 12Z history for existing station WMO_55591 by +9999 C -> 00Z query MUST be 0.0 identical!
    h_12z_mut = h_poison.copy()
    is_12z_lhasa = (h_12z_mut["station_id"] == "WMO_55591") & (
        pd.to_datetime(h_12z_mut["forecast_valid_time"], utc=True).dt.hour == 12
    )
    assert int(is_12z_lhasa.sum()) >= 5
    h_12z_mut.loc[is_12z_lhasa, "observation_value"] = (
        h_12z_mut.loc[is_12z_lhasa, "observation_value"].astype(float) + 9999.0
    )
    out_mut = tp07_adapter.predict(q_df, h_12z_mut)
    is_q_00z = pd.to_datetime(q_df["forecast_valid_time"], utc=True).dt.hour.to_numpy() == 0
    assert float(np.max(np.abs(out_base.loc[is_q_00z, "y_hat"] - out_mut.loc[is_q_00z, "y_hat"]))) == 0.0

    # 2. TP07ExtT2mShadowAdapter: identical cold-start + 00Z/12Z valid-hour isolation check!
    ext_adapter = TP07ExtT2mShadowAdapter(paths.tp07_ext_t2m_dir, num_threads=2)
    ext_base = ext_adapter.predict(q_df, h_poison)
    ext_mut = ext_adapter.predict(q_df, h_12z_mut)
    assert np.all(ext_base.loc[cold_mask, "n_eff"].to_numpy() == 0.0)
    assert np.array_equal(
        ext_base.loc[cold_mask, "y_hat"].to_numpy(),
        ext_base.loc[cold_mask, "y_cold"].to_numpy(),
    )
    assert float(np.max(np.abs(ext_base.loc[is_q_00z, "y_hat"] - ext_mut.loc[is_q_00z, "y_hat"]))) == 0.0

    # 3. FairCalSingleModelAdapter: verify cold-start n_eff == 0 and 00Z invariance under 12Z +9999 C perturbation!
    fc_adapter = FairCalSingleModelAdapter(
        prior_path=paths.tp07_round1_dir / "prior" / "adaptive_lapse.json",
        diurnal_prior_path=paths.tp07_ext_t2m_dir / "prior" / "diurnal_adaptive_lapse.json",
    )
    fc_base = fc_adapter.predict(q_df, h_poison)
    fc_mut = fc_adapter.predict(q_df, h_12z_mut)
    for m in ("aifs", "ifs", "gfs"):
        assert np.all(fc_base.loc[cold_mask, f"fair_cal_{m}_neff"].to_numpy() == 0.0)
        assert float(np.max(np.abs(fc_base.loc[is_q_00z, f"fair_cal_{m}"] - fc_mut.loc[is_q_00z, f"fair_cal_{m}"]))) == 0.0


def test_t5_06_ext_t2m_and_fair_cal_adapters_fail_closed_on_sha256_tamper(tmp_path: Path) -> None:
    """Both TP07ExtT2mShadowAdapter and FairCalSingleModelAdapter fail closed on 1-byte prior/booster tamper."""
    paths = resolve_paths()

    # Tamper TP07ExtT2m prior JSON by 1 byte
    ext_tamper = tmp_path / "ext_t2m_tamper"
    shutil.copytree(paths.tp07_ext_t2m_dir, ext_tamper)
    p_file = ext_tamper / "prior" / "diurnal_adaptive_lapse.json"
    p_file.write_bytes(p_file.read_bytes() + b" ")
    with pytest.raises(ModelIntegrityError):
        TP07ExtT2mShadowAdapter(ext_tamper, num_threads=2)

    # Tamper FairCalSingleModelAdapter prior JSON by 1 byte
    fc_prior = tmp_path / "adaptive_lapse_tampered.json"
    fc_prior.write_bytes((paths.tp07_round1_dir / "prior" / "adaptive_lapse.json").read_bytes() + b" ")
    with pytest.raises(ModelIntegrityError):
        FairCalSingleModelAdapter(prior_path=fc_prior)


def test_t5_07_d100_regime_routing_guard_and_v04_solar_geometry_physics() -> None:
    """`tp06_d100` strictly refuses holdout/RES_/T22_/non-existing/0-hist rows; V04 solar geometry is physically exact."""
    paths = resolve_paths()
    bundle = LegacyComparatorBundle(paths.tp06_outputs_dir, num_threads=2)
    dummy_feats = pd.DataFrame({"n_products": [5.0]})
    dummy_dyn = np.array([0.0])

    # 1. Hard RegimeRoutingViolationError on HOLDOUT_9, RES_*, T22_*, station_regime!='existing', n_hist==0
    for bad_df in (
        pd.DataFrame({"station_id": [HOLDOUT_9_IDS[0]], "station_regime": ["existing"], "n_hist_unique_days": [30]}),
        pd.DataFrame({"station_id": ["RES_EVEREST"], "station_regime": ["existing"], "n_hist_unique_days": [30]}),
        pd.DataFrame({"station_id": ["T22_01"], "station_regime": ["existing"], "n_hist_unique_days": [30]}),
        pd.DataFrame({"station_id": ["WMO_55591"], "station_regime": ["cold_start"], "n_hist_unique_days": [30]}),
        pd.DataFrame({"station_id": ["WMO_55591"], "station_regime": ["existing"], "n_hist_unique_days": [0]}),
    ):
        with pytest.raises(RegimeRoutingViolationError):
            bundle.predict_d100_strict(bad_df, dummy_feats, dummy_dyn)

    # 2. V04 solar geometry at Lhasa (29.67N, 91.13E) on June solstice across 00Z / 06Z / 12Z / 18Z
    times = pd.Series(
        [
            pd.Timestamp("2026-06-21T00:00:00Z"),  # ~06:05 LST (sunrise)
            pd.Timestamp("2026-06-21T06:00:00Z"),  # ~12:05 LST (solar noon -> high sun > 80 deg!)
            pd.Timestamp("2026-06-21T12:00:00Z"),  # ~18:05 LST (late afternoon / pre-sunset)
            pd.Timestamp("2026-06-21T18:00:00Z"),  # ~00:05 LST (midnight -> sun well below horizon!)
        ]
    )
    lat = np.full(4, 29.6667)
    lon = np.full(4, 91.1333)
    geom = compute_v04_solar_geometry(times, lat, lon)
    sun_deg = geom["sun_deg"]
    assert sun_deg[1] > 75.0, f"Lhasa Jun solstice 06Z solar noon should be >75 deg, got {sun_deg[1]}"
    assert sun_deg[3] < -25.0, f"Lhasa Jun solstice 18Z midnight should be <-25 deg, got {sun_deg[3]}"
    assert sun_deg[1] > sun_deg[0] and sun_deg[1] > sun_deg[2]


def test_t5_08_extrema_completeness_partial_window_rejection_and_wind_clamp_invariants() -> None:
    """`aggregate_24h_forecast_extrema` rejects lead<24 & partial windows; `clamp_wind_non_negative` preserves spread."""
    init_ts = pd.Timestamp("2026-12-25T00:00:00Z")
    # Build complete 4-step 6h window for L=24h on WMO_55591, but drop step=12h on WMO_55299
    rows = []
    for stn, steps in (("WMO_55591", (6, 12, 18, 24)), ("WMO_55299", (6, 18, 24))):
        for idx, lh in enumerate(steps):
            rows.append(
                {
                    "station_id": stn,
                    "model_name": "ecmwf_aifs_single",
                    "forecast_init_time_utc": init_ts,
                    "forecast_lead_hours": lh,
                    "forecast_valid_time_utc": init_ts + pd.Timedelta(hours=lh),
                    "forecast_t2m_c": float(-10.0 + 4.0 * idx),
                    "missing_reason": "ok",
                    "is_spread": False,
                    "is_official_agency": True,
                    "provenance_class": "official_raw_nwp",
                    "effective_avail_utc": init_ts + pd.Timedelta(hours=4, minutes=lh),
                }
            )
    admitted = pd.DataFrame(rows)
    ext = aggregate_24h_forecast_extrema(admitted, target_leads=(6, 12, 24))
    # Lead < 24 MUST NOT be emitted, and partial WMO_55299 (3/4 steps) MUST NOT be emitted!
    assert len(ext) == 1
    assert ext["station_id"].iloc[0] == "WMO_55591"
    assert int(ext["forecast_lead_hours"].iloc[0]) == 24
    assert ext["fc_tmax_24h_c"].iloc[0] == pytest.approx(2.0)
    assert ext["fc_tmin_24h_c"].iloc[0] == pytest.approx(-10.0)
    assert ext["extrema_method"].iloc[0] == "discrete_6h_t2m_maxmin"
    assert ext["max_input_effective_avail_utc"].iloc[0] == init_ts + pd.Timedelta(hours=4, minutes=24)

    # clamp_wind_non_negative: -0.5 -> +0.0 (not -0.0!), +inf -> NaN, is_spread=True untouched!
    wdf = pd.DataFrame(
        {
            "model_name": ["naefs_bc_geavg", "naefs_bc_geavg", "naefs_bc_geavg", "naefs_bc_gespr"],
            "is_spread": [False, False, False, True],
            "fc_wind_raw_ms": [-0.75, -0.0, np.inf, -0.2],
            "fc_wind_ms": [-0.75, -0.0, np.inf, 1.5],
        }
    )
    clamped, audit = clamp_wind_non_negative(wdf)
    assert clamped.loc[0, "fc_wind_ms"] == 0.0 and not np.signbit(clamped.loc[0, "fc_wind_ms"])
    assert clamped.loc[1, "fc_wind_ms"] == 0.0 and not np.signbit(clamped.loc[1, "fc_wind_ms"])
    assert pd.isna(clamped.loc[2, "fc_wind_ms"])
    assert clamped.loc[3, "fc_wind_ms"] == pytest.approx(1.5)  # spread row untouched!
    assert audit["wind_clipped_count"] == 1
    assert audit["clipped_by_model"]["naefs_bc_geavg"]["min_raw_ms"] == pytest.approx(-0.75)

    # Valid SYNOP 333 corner cases (missing 333, slash-masked, inverted Tx < Tn, severe t2m contradiction)
    r_miss = decode_fm12_section3_extrema("AAXX 25001 55591 32970 00000 10050 21020=")
    assert r_miss["obs_tmax_24h_c"] is None and r_miss["obs_tmin_24h_c"] is None
    r_inv = decode_fm12_section3_extrema("AAXX 25001 55591 32970 00000 333 11050 20100=")
    assert r_inv["obs_tmax_24h_c"] is None and r_inv["obs_extrema_qc_flag"] == "qc_fail_tx_lt_tn"
    r_t2bad = decode_fm12_section3_extrema("AAXX 25001 55591 32970 00000 333 10010 21050=", obs_t2m_c=10.0)
    assert r_t2bad["obs_tmax_24h_c"] is None and r_t2bad["obs_extrema_qc_flag"] == "qc_fail_t2m_mismatch"


def _make_minimal_valid_grib2_bytes() -> bytes:
    """Build structurally valid synthetic GRIB2 section chain (Sec 0 + Sec 1,3,4,5,6,7 + 7777)."""
    sec1 = struct.pack(">IB", 21, 1) + b"\x00" * 16
    sec3 = struct.pack(">IB", 14, 3) + b"\x00" * 9
    sec4 = struct.pack(">IB", 9, 4) + b"\x00" * 4
    sec5 = struct.pack(">IB", 11, 5) + b"\x00" * 6
    sec6 = struct.pack(">IB", 6, 6) + b"\xff"
    sec7 = struct.pack(">IB", 5, 7)
    body = sec1 + sec3 + sec4 + sec5 + sec6 + sec7
    total_len = 16 + len(body) + 4
    sec0 = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", total_len)
    return sec0 + body + b"7777"


def test_t5_09_grib2_frame_validator_blocks_malformed_payloads_before_eccodes() -> None:
    """`validate_single_grib2_message` rejects truncated, corrupt-section, edition-1, and bad-trailer buffers."""
    valid = _make_minimal_valid_grib2_bytes()
    assert validate_single_grib2_message(valid) == valid

    # 1. Missing 7777 trailer
    with pytest.raises(ValueError, match="Truncated or corrupt"):
        validate_single_grib2_message(valid[:-4] + b"7770")

    # 2. Truncated mid-buffer
    with pytest.raises(ValueError, match="Truncated or corrupt"):
        validate_single_grib2_message(valid[:-5])

    # 3. Edition 1 rejected
    ed1 = bytearray(valid)
    ed1[7] = 1
    with pytest.raises(ValueError, match="Invalid GRIB2 Section 0"):
        validate_single_grib2_message(bytes(ed1))

    # 4. Corrupt oversized section length inside valid-length envelope
    corrupt_sec = bytearray(valid)
    corrupt_sec[16:20] = struct.pack(">I", 99999)
    with pytest.raises(ValueError, match="Corrupt GRIB2 section"):
        validate_single_grib2_message(bytes(corrupt_sec))

    # 5. Missing mandatory section 7 (only Sec 1,3,4,5,6)
    sec1 = struct.pack(">IB", 21, 1) + b"\x00" * 16
    sec3 = struct.pack(">IB", 14, 3) + b"\x00" * 9
    sec4 = struct.pack(">IB", 9, 4) + b"\x00" * 4
    sec5 = struct.pack(">IB", 11, 5) + b"\x00" * 6
    sec6 = struct.pack(">IB", 6, 6) + b"\xff"
    body_no7 = sec1 + sec3 + sec4 + sec5 + sec6
    no7 = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", 16 + len(body_no7) + 4) + body_no7 + b"7777"
    with pytest.raises(ValueError, match="Incomplete GRIB2 section"):
        validate_single_grib2_message(no7)


def test_t5_10_bilinear_sampler_noaa_lon0_and_ecmwf_lon180_exact_parity() -> None:
    """`bilinear_sample_regular_ll` recovers exact linear fields on both lon1=0 (NOAA) and lon1=180 (ECMWF)."""
    # Grid spacing 1.0 deg: ni=360, nj=181
    ni, nj = 360, 181
    lats_n2s = 90.0 - np.arange(nj, dtype=np.float64)
    # 1. NOAA grid: lon1 = 0.0 .. 359.0
    lons_noaa = np.arange(ni, dtype=np.float64)
    lat_g, lon_g = np.meshgrid(lats_n2s, lons_noaa, indexing="ij")
    field_noaa = 2.0 * lat_g + 0.5 * lon_g

    # 2. ECMWF grid: lon1 = 180.0 (i.e. -180 .. +179), same physical linear function on [0, 360) for TP (73..105E)
    lons_ec = (180.0 + np.arange(ni, dtype=np.float64)) % 360.0
    lat_ge, lon_ge = np.meshgrid(lats_n2s, lons_ec, indexing="ij")
    field_ec = 2.0 * lat_ge + 0.5 * lon_ge

    q_lats = np.array([29.6667, 36.65, 31.4833])
    q_lons = np.array([91.1333, 101.7167, 92.0667])
    expected = 2.0 * q_lats + 0.5 * q_lons

    out_noaa = bilinear_sample_regular_ll(
        field_noaa.ravel(),
        ni=ni,
        nj=nj,
        lat1=90.0,
        lon1=0.0,
        di=1.0,
        dj=1.0,
        j_scans_pos=0,
        lats=q_lats,
        lons=q_lons,
    )
    out_ec = bilinear_sample_regular_ll(
        field_ec.ravel(),
        ni=ni,
        nj=nj,
        lat1=90.0,
        lon1=180.0,
        di=1.0,
        dj=1.0,
        j_scans_pos=0,
        lats=q_lats,
        lons=q_lons,
    )
    assert np.allclose(out_noaa, expected, atol=1e-10)
    assert np.allclose(out_ec, expected, atol=1e-10)


def test_t5_11_mosmix_kmz_units_e_ttt_not_kelvin_shifted_and_no_airport_conflation() -> None:
    """Verify MOSMIX KML parser keeps `E_TTT` as Δ°C (never -273.15), maps `'-'`->NaN, and blocks airport conflation."""
    kml = """<?xml version="1.0" encoding="UTF-8"?>
<kml:kml xmlns:kml="http://www.opengis.net/kml/2.2"
         xmlns:dwd="https://opendata.dwd.de/weather/lib/pointforecast_dwd_extension_V1_0.xsd">
  <kml:Document>
    <kml:ExtendedData>
      <dwd:ProductDefinition>
        <dwd:IssueTime>2026-12-24T21:00:00.000Z</dwd:IssueTime>
        <dwd:ForecastTimeSteps>
          <dwd:TimeStep>2026-12-25T00:00:00.000Z</dwd:TimeStep>
          <dwd:TimeStep>2026-12-25T12:00:00.000Z</dwd:TimeStep>
        </dwd:ForecastTimeSteps>
      </dwd:ProductDefinition>
    </kml:ExtendedData>
    <kml:Placemark>
      <kml:name>55591</kml:name>
      <kml:description>LHASA</kml:description>
      <kml:ExtendedData>
        <dwd:Forecast dwd:elementName="TTT"><dwd:value>268.15 -</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="E_TTT"><dwd:value>1.80 -</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="PPPP"><dwd:value>65200.0 -</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="FF"><dwd:value>4.0 -</dwd:value></dwd:Forecast>
        <dwd:Forecast dwd:elementName="DD"><dwd:value>270.0 -</dwd:value></dwd:Forecast>
      </kml:ExtendedData>
      <kml:Point><kml:coordinates>91.13,29.67,3650.0</kml:coordinates></kml:Point>
    </kml:Placemark>
  </kml:Document>
</kml:kml>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("MOSMIX_L_55591.kml", kml.encode("utf-8"))

    parsed = parse_mosmix_kmz_bytes(buf.getvalue())
    assert parsed["forecast_t2m_c"][0] == pytest.approx(-5.0)
    assert np.isnan(parsed["forecast_t2m_c"][1])
    # CRITICAL: E_TTT is ΔK == Δ°C -> MUST be +1.80, NEVER -271.35!
    assert parsed["fc_t2m_spread_c"][0] == pytest.approx(1.80)
    assert parsed["fc_sp_hpa"][0] == pytest.approx(652.0)
    assert parsed["fc_u10_ms"][0] == pytest.approx(4.0, abs=1e-6)   # West wind (270 deg) -> +u
    assert parsed["fc_v10_ms"][0] == pytest.approx(0.0, abs=1e-6)

    # Airport split protection
    stns = pd.DataFrame(
        {
            "station_id": ["WMO_56778", "WMO_56778_AIRPORT", "WMO_55591", "WMO_55591_AIRPORT"],
            "wmo_id": ["56778", np.nan, "55591", np.nan],
            "latitude": [25.02, 25.11, 29.67, 29.30],
            "longitude": [102.68, 102.94, 91.13, 90.91],
            "station_elev_m": [1892.0, 2103.0, 3650.0, 3570.0],
        }
    )
    matched = match_stations_to_mosmix(stns, available_wmos={"56778", "55591"}, include_prefix_matches=False)
    assert set(matched["station_id"].tolist()) == {"WMO_56778", "WMO_55591"}
    assert (matched["mosmix_match_type"] == "exact_wmo").all()


def test_t5_12_nbm_antimeridian_gap_and_opencharts_dewpoint_exclusion() -> None:
    """Circular longitude gap catches NBM `oc` antimeridian wraparound; OpenCharts filter rejects dewpoint traps."""
    # NBM Oceanic covers [129.91E -> 360 -> 0 -> 10.69E], leaving empty gap [10.69E, 129.91E] containing TP [73E, 105E]
    oc_lons = np.concatenate([np.linspace(129.91, 359.9, 400), np.linspace(0.0, 10.69, 40)])
    gap = compute_circular_lon_gap(oc_lons)
    assert gap["tp_lon_strictly_inside_empty_gap"] is True
    assert gap["max_empty_gap_deg"] == pytest.approx(119.22, abs=0.05)
    assert gap["gap_wraps_prime_meridian"] is False

    # OpenCharts filter must distinguish ecPoint rainfall from non-ecPoint dewpoint temperature
    products = [
        {"name": "medium-2t-dp", "title": "2m dew point temperature", "description": "Standard ENS dewpoint"},
        {"name": "medium-point-rain-prob", "title": "Point rainfall probability (EXPERIMENTAL)", "description": "ecPoint rainfall"},
        {"name": "medium-ecpoint-2t", "title": "ecPoint 2m temperature", "description": "Synthetic positive control"},
    ]
    res = filter_opencharts_ecpoint(products)
    assert len(res["ecpoint_rainfall_products"]) == 1
    assert res["ecpoint_temperature_products_count"] == 1
    assert res["ecpoint_temperature_products"][0]["name"] == "medium-ecpoint-2t"
    assert res["ecpoint_wind_products_count"] == 0
    assert any("medium-2t-dp" in x for x in res["non_ecpoint_point_titles_excluded"])


def test_t5_13_m1_anti_leakage_canaries_live_fail_closed_verification() -> None:
    """Directly verify `FB-AL-03` passes AND verify `perturb_{holdout_and_aws,future_obs,tibet_obs}` catch injected leaks."""
    # 1. Live execution of M1 FB-AL-03 (both EWMA and Boxcar 3-lead daily dedup)
    res_al03 = run_fb_al03_three_lead_dedup_canary(raise_on_fail=True)
    assert res_al03.passed and res_al03.max_abs_diff <= 1e-12

    # 2. Positive-control fail-closed checks: leaking functions MUST fail perturb_holdout/future/tibet!
    df_syn = pd.DataFrame(
        {
            "station_id": ["WMO_55591", "WMO_55591", HOLDOUT_9_IDS[0], TIBET_14_IDS[0]],
            "forecast_init_time": pd.to_datetime(
                ["2025-11-01T00:00:00Z", "2025-12-01T00:00:00Z", "2025-11-01T00:00:00Z", "2025-11-01T00:00:00Z"],
                utc=True,
            ),
            "forecast_valid_time": pd.to_datetime(
                ["2025-11-02T00:00:00Z", "2025-12-02T00:00:00Z", "2025-11-02T00:00:00Z", "2025-11-02T00:00:00Z"],
                utc=True,
            ),
            "split": ["test", "test", "holdout_test", "test"],
            "observation_value": [-5.0, -8.0, -3.0, -6.0],
        }
    )

    # Leaky fn uses global mean of observation_value -> MUST FAIL all 3 perturbation canaries!
    def _leaky_fn(d: pd.DataFrame) -> dict[str, np.ndarray]:
        mu = float(d["observation_value"].mean())
        return {"pred": np.full(len(d), mu, dtype=np.float64)}

    assert perturb_holdout_and_aws(df_syn, _leaky_fn, raise_on_fail=False).passed is False
    assert perturb_future_obs(df_syn, _leaky_fn, t_cut="2025-11-15T00:00:00Z", raise_on_fail=False).passed is False
    assert perturb_tibet_obs(df_syn, _leaky_fn, raise_on_fail=False).passed is False


def test_t5_17_synop_333_decoder_stops_at_preceding_444_and_555_remarks() -> None:
    """SYNOP `333` appearing AFTER Section 4 (`444`) or Section 5 (`555`) MUST NOT be parsed as extrema."""
    for bul in (
        "AAXX 25001 55591 555 333 10123 21045=",
        "AAXX 25001 55591 32970 00000 10050 444 333 10123 21045=",
        "AAXX 25001 55591 NIL 333 10123 21045=",
        "AAXX 25001 COR 55591 nil 333 10123 21045=",
    ):
        res = decode_fm12_section3_extrema(bul)
        assert res["obs_extrema_qc_flag"] == "no_section_3"
        assert res["obs_tmax_24h_c"] is None and res["obs_tmin_24h_c"] is None, (
            f"Fabricated Section 3 extrema after 444/555 marker: {res}"
        )


def test_t5_18_obs_collector_maps_active_wmo_52866_to_wmo_52866_loc2() -> None:
    """Live 2025-2026 WMO 52866 (Xining) SYNOP must map to active `WMO_52866_LOC2`, not retired `WMO_52866`."""
    wmo_map, _, _ = load_wmo_and_icao_maps(resolve_paths().master_stations_csv)
    assert wmo_map["52866"] == "WMO_52866_LOC2", (
        f"WMO 52866 mapped to retired {wmo_map['52866']!r} instead of active 'WMO_52866_LOC2'"
    )
    assert wmo_map["55591"] == "WMO_55591"
    assert wmo_map["56778"] == "WMO_56778"


def test_t5_18_xining_remap_preserves_old_other_and_airport_records() -> None:
    from path_clite_v2.obs_collector_v2 import remap_active_wmo_station_ids

    active = pd.Timestamp("2024-01-01T00:00:00Z")
    obs = pd.DataFrame({
        "station_id": ["WMO_52866", "WMO_52866", "WMO_52866", "WMO_52866_AIRPORT"],
        "valid_time_utc": [active - pd.Timedelta("1ns"), active, active, active],
        "obs_source_primary": ["OGIMET_SYNOP", "OGIMET_SYNOP", "AWC_METAR", "OGIMET_SYNOP"],
    })
    actual = remap_active_wmo_station_ids(obs)
    assert actual["station_id"].tolist() == ["WMO_52866", "WMO_52866_LOC2", "WMO_52866", "WMO_52866_AIRPORT"]
    pd.testing.assert_frame_equal(actual, remap_active_wmo_station_ids(actual))


@pytest.mark.parametrize(
    "change",
    [
        {"wall_clock_first_seen_utc": pd.NaT, "availability_tier": "live_unavailable"},
        {"wall_clock_first_seen_utc": pd.NaT},
        {"upstream_last_modified_utc": pd.NaT},
        {"wall_clock_first_seen_utc": pd.Timestamp("2026-12-25T05:44Z")},
        {"upstream_last_modified_utc": pd.Timestamp("2026-12-25T05:46Z")},
        {"effective_avail_utc": pd.Timestamp("2026-12-25T05:44Z"),
         "max_input_effective_avail_utc": pd.Timestamp("2026-12-25T05:44Z")},
        *({"availability_tier": tier} for tier in (None, "", "live_late_catchup", "live_unavailable", "unknown")),
        {"shadow_forecast_issued_utc": pd.NaT},
        {"shadow_forecast_issued_utc": pd.Timestamp("2026-12-25T05:44:59Z")},
        {"shadow_forecast_issued_utc": pd.Timestamp("2026-12-25T05:50:01Z")},
    ],
)
def test_t5_19_ledger_rejects_nat_arrival_and_unverified_tier_in_prospective_strict(
    tmp_path: Path, change: dict,
) -> None:
    """Check writer and verifier independently, including a consistent hash chain around a bad row."""
    base = tmp_path / "v2_spoof"
    snaps = base / "snapshots"
    ledger = base / "ledger_chain.jsonl"
    cyc = pd.Timestamp("2026-12-25T00:00:00Z")
    tcut = compute_cutoff_utc(cyc, "fast")
    iss = tcut + pd.Timedelta(minutes=5)

    spoof_df = normalize_shadow_forecasts_v2_df(
        pd.DataFrame(
            [
                {
                    "station_id": "WMO_55591",
                    "forecast_init_time_utc": cyc,
                    "forecast_lead_hours": 24,
                    "forecast_valid_time_utc": cyc + pd.Timedelta(hours=24),
                    "target_var": "t2m_c",
                    "cutoff_channel": "fast",
                    "cutoff_mode": "prospective_strict",
                    "model_tag": "tp07_round1",
                    "pred_value": -4.0,
                    "pred_raw_unclamped": -4.0,
                    "wind_clamped": False,
                    "extrema_method": None,
                    "is_official_agency": True,
                    "provenance_class": "tp07_shadow",
                    "station_regime": "existing",
                    "model_artifact_sha256": FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
                    "routed_model": "tp07_round1",
                    "n_models_used": 1,
                    "n_hist_unique_days": 10,
                    "models_used_csv": "AIFS",
                    "cutoff_utc": tcut,
                    "effective_avail_utc": tcut - pd.Timedelta(minutes=2),
                    "max_input_effective_avail_utc": tcut - pd.Timedelta(minutes=2),
                    "upstream_last_modified_utc": tcut - pd.Timedelta(minutes=2),
                    "wall_clock_first_seen_utc": tcut - pd.Timedelta(minutes=2),
                    "availability_tier": "live_wallclock_verified",
                    "shadow_forecast_issued_utc": iss,
                    "snapshot_id": "20261225_00Z_fast_prospective_strict",
                    "domain_note": None,
                }
            ]
        )
    )
    w = write_immutable_snapshot(
        spoof_df,
        snaps,
        cycle_utc=cyc,
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
    )
    append_ledger_entry(
        ledger,
        snapshot_result=w,
        cycle_utc=cyc,
        cutoff_channel="fast",
        cutoff_mode="prospective_strict",
        issued_utc=iss,
        models_included=["ecmwf_aifs_single"],
        models_excluded_cutoff=[],
        models_missing_other=[],
        target_vars=["t2m_c"],
        leads_hours=[24],
        tp07_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        tp07_dual_head_bundle_sha256=FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
        tp07_ext_t2m_bundle_sha256=None,
        models_partially_excluded_cutoff={},
    )
    assert verify_ledger_chain(ledger, base_dir=base, verify_parquet_contents=True).valid
    tampered = spoof_df.assign(**change)
    if "shadow_forecast_issued_utc" not in change:
        with pytest.raises(ValueError, match="prospective_strict"):
            write_immutable_snapshot(
                tampered, tmp_path / "writer", cycle_utc=cyc, cutoff_channel="fast", cutoff_mode="prospective_strict",
            )

    schema = sc.SHADOW_FORECASTS_V2_SCHEMA
    if "shadow_forecast_issued_utc" in change:
        # A corrupt file may have a weaker schema than the production writer allows.
        index = schema.get_field_index("shadow_forecast_issued_utc")
        schema = schema.set(index, schema.field(index).with_nullable(True))
    sc.atomic_write_parquet(tampered, w.path, schema, sort_by=sc.SHADOW_FORECASTS_V2_PK)
    entry = json.loads(ledger.read_text(encoding="utf-8"))
    entry["snapshot_sha256"] = sc.compute_file_sha256(w.path)
    entry["snapshot_bytes"] = w.path.stat().st_size
    entry["entry_sha256"] = compute_entry_sha256(entry)
    ledger.write_bytes(canonical_json_bytes(entry) + b"\n")
    assert verify_ledger_chain(ledger, base_dir=base, verify_parquet_contents=False).valid
    ver = verify_ledger_chain(ledger, base_dir=base, verify_parquet_contents=True, raise_on_error=False)
    assert not ver.valid
    assert any("prospective_strict" in msg or "shadow_forecast_issued_utc" in msg for msg in ver.violations)


def test_t5_20_load_seed_bundle_fails_closed_when_sha256sums_deleted(tmp_path: Path) -> None:
    """`load_seed_bundle(..., verify_sha256=True)` MUST fail closed when `SEED_SHA256SUMS` is missing."""
    paths = resolve_paths()
    seed_copy = tmp_path / "seed_no_sums"
    shutil.copytree(paths.seed_dir, seed_copy)
    (seed_copy / "SEED_SHA256SUMS").unlink()

    with pytest.raises(FileNotFoundError):
        load_seed_bundle(seed_copy, verify_sha256=True)


@pytest.mark.parametrize("defect", ["empty", "malformed", "duplicate", "absolute", "traversal",
                                   "missing", "extra", "modified", "missing_mandatory"])
def test_t5_20_seed_manifest_bijection(tmp_path: Path, defect: str) -> None:
    root = shutil.copytree(resolve_paths().seed_dir, tmp_path / "seed")
    sums = root / "SEED_SHA256SUMS"
    lines = sums.read_text(encoding="utf-8").splitlines()
    digest, filename = lines[0].split()
    if defect == "empty":
        lines.clear()
    elif defect == "malformed":
        lines.append("bogus")
    elif defect == "duplicate":
        lines.append(lines[0])
    elif defect == "absolute":
        lines.append(f"{digest}  {root / filename}")
    elif defect == "traversal":
        lines.append(f"{digest}  ../seed/{filename}")
    elif defect == "missing":
        (root / filename).unlink()
    elif defect == "missing_mandatory":
        (root / filename).unlink()
        del lines[0]
    elif defect == "extra":
        (root / "nested").mkdir()
        (root / "nested" / "untracked.bin").write_bytes(b"extra")
    else:
        (root / filename).write_bytes(b"changed")
    sums.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError):
        load_seed_bundle(root, verify_sha256=True)


def test_t5_21_normalize_cloud_pct_does_not_turn_1pct_clear_sky_into_overcast() -> None:
    """Clear-sky GFS TCDC percentage values `[0.0, 1.0]` MUST NOT be amplified 100x to 100% overcast."""
    clear_sky_pct = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    out = normalize_cloud_pct(clear_sky_pct)
    np.testing.assert_array_equal(out, clear_sky_pct)
    for unit in ("fraction", "0-1", "(0 - 1)", "proportion", "1"):
        np.testing.assert_array_equal(normalize_cloud_pct(clear_sky_pct, input_unit=unit), [0, 50, 100])


@pytest.mark.parametrize("model", ["wind", "tmax"])
@pytest.mark.parametrize("defect", ["empty", "missing_manifest", "malformed", "duplicate", "missing", "extra", "modified"])
def test_t5_22_m3_model_loaders_fail_closed_on_empty_sha256sums(
    tmp_path: Path, model: str, defect: str,
) -> None:
    """The integrity gate must fail before loading a model or parsing its configuration."""
    root = tmp_path / model
    root.mkdir()
    manifest = root / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    booster = root / "official" / "cold_0.txt"
    booster.parent.mkdir()
    booster.write_bytes(b"test")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}" for p in (manifest, booster)]
    if defect == "empty":
        lines.clear()
    elif defect == "malformed":
        lines.append("bogus")
    elif defect == "duplicate":
        lines.append(lines[0])
    elif defect == "missing":
        booster.unlink()
    elif defect == "extra":
        lines.pop()
    elif defect == "modified":
        booster.write_bytes(b"changed")
    if defect != "missing_manifest":
        (root / "SHA256SUMS").write_text("\n".join(lines), encoding="utf-8")
    error = FileNotFoundError if defect == "missing_manifest" else ValueError
    with pytest.raises(error, match="SHA256SUMS|SHA-256"):
        if model == "wind":
            TP07WindDualHeadModel.load(root, verify_sha256=True)
        else:
            load_variable_dual_rubric_bundle(root, rubric="official", verify_sha256=True)


_T0 = pd.Timestamp("2026-12-21T00:00:00Z")
_D = pd.Timedelta
_STN = "WMO_36974"
_PROSP = "prospective_strict"


def _mk_panel(times: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": _STN,
            "forecast_init_time": times,
            "forecast_valid_time": times + _D("1D"),
            "forecast_lead_hours": np.int16(24),
            "observation_value": 0.0,
            "a": 1.0,
            "b": 0.0,
        }
    )


def _mk_wave(minutes: int, wind: float = np.nan) -> pd.DataFrame:
    t = _T0 + _D(minutes=minutes)
    return pd.DataFrame(
        [
            {
                "station_id": _STN,
                "model_name": "noaa_gfs",
                "model_short": "GFS",
                "forecast_init_time_utc": _T0,
                "forecast_lead_hours": 24,
                "forecast_valid_time_utc": _T0 + _D("1D"),
                "missing_reason": "ok",
                "is_official_agency": True,
                "forecast_t2m_c": 2.0,
                "fc_rh_pct": 50.0,
                "fc_cloud_pct": 20.0,
                "fc_wind_ms": wind,
                "fc_wind_raw_ms": wind,
                "wall_clock_first_seen_utc": t,
                "collector_fetch_done_utc": t,
                "upstream_last_modified_utc": t - _D("1min"),
            }
        ]
    )


def _mk_late_obs() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "station_id": _STN,
                "valid_time_utc": _T0 + _D("1D"),
                "obs_t2m_c": 42.25,
                "obs_first_seen_utc": _T0 + _D("6D"),
            }
        ]
    )


# ---------------------------------------------------------------------------
# Passing White-Box Invariant Tests (Closed-Form Math & Exact Time Boundaries)
# ---------------------------------------------------------------------------


def test_t5_23_unbalanced_cell_paired_bootstrap_exact_math() -> None:
    """Closed-form independent verification of cell-weighted weekly Dirichlet bootstrap on unbalanced cells."""
    d = _mk_panel(_T0 + pd.to_timedelta([0, 6, 7, 0], unit="D"))
    d["station_id"] = ["A", "A", "A", "B"]
    d["a"] = [0.0, 0.0, 9.0, 1.0]

    x, y = np.random.default_rng(60624).exponential(size=(2000, 2)).T
    expected_ci = np.quantile((9.0 * y / (2.0 * x + y) + 1.0) / 2.0, [0.025, 0.975])

    res = paired_bootstrap_ci(d, "a", ["b"], obs_col="observation_value")["b"]
    assert res["gain"] == pytest.approx(2.0, abs=1e-12)
    assert res["draws"] == 2000
    np.testing.assert_allclose([res["ci_lo"], res["ci_hi"]], expected_ci, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("lag_days", [0, 2, 14])
def test_t5_24_rolling_history_lag_0_2_14_causal_boundaries(lag_days: int) -> None:
    """Exact cutoff inclusion (`== c`), future exclusion (`c + 1s`), and Boxcar 21d left boundary (`c - 20D`)."""
    c = _T0 - _D(days=lag_days)
    v = pd.DatetimeIndex([c - _D("21D"), c - _D("20D"), c, c + _D("1s"), _T0 + _D("1D")])
    d = _mk_panel(v - _D("1D"))

    res_box = compute_tp06_equal_weight_history(d, ["a"], lag_days=lag_days, window_days=21)
    assert float(res_box["n_days"][-1, 0]) == 2.0

    res_ew = compute_ewma_history(d, ["a"], lag_days=lag_days)
    assert float(res_ew["n_eff"][-1, 0]) == pytest.approx(1.5 + 2.0 ** (-20.0 / 21.0), abs=1e-12)


@pytest.mark.parametrize("channel,cut_min", [("fast", 345), ("full", 600)])
def test_t5_25_cutoff_nanosecond_and_120s_clock_skew_boundaries(channel: str, cut_min: int) -> None:
    """Exact `<= T_cut` admission, `T_cut + 1ns` rejection, and `120s + 1ns` clock-skew rejection."""
    d_ok = _mk_wave(cut_min)
    assert len(apply_cutoff_gate(d_ok, _T0, channel, _PROSP).admitted_df) == 1

    d_1ns = d_ok.copy()
    d_1ns["wall_clock_first_seen_utc"] += _D("1ns")
    assert apply_cutoff_gate(d_1ns, _T0, channel, _PROSP).admitted_df.empty

    d_skew = _mk_wave(cut_min - 5)
    d_skew["upstream_last_modified_utc"] = _T0 + _D(minutes=cut_min - 3) + _D("1ns")
    assert apply_cutoff_gate(d_skew, _T0, channel, _PROSP).admitted_df.empty


# ---------------------------------------------------------------------------
# Confirmed P0 / P1 / P2 Production Defect Reproducers
# ---------------------------------------------------------------------------


def test_t5_26_p0_01_m3_tmin_27z_fallback_3h_lookahead_at_lag0() -> None:
    """Next-day 03Z (hour=27) Tmin report MUST NOT affect 00Z init predictions even at lag=0."""

    class _IdentityPrior:
        def apply_prior(self, d: pd.DataFrame, fc_col: str, dz_col: str):
            return d[fc_col].to_numpy(dtype=np.float64), None

    d = _mk_panel(pd.DatetimeIndex([_T0 - _D("1D"), _T0])).assign(
        obs_valid_end_utc=[_T0, _T0 + _D("1D")],
        lead_h_end=24,
        tmin_source_hour_utc=[27, 24],
        obs_tmin_official=[1.0, 0.0],
        fc_tmin_AIFS=3.0,
        fc_tmin_GFS=3.0,
        fc_tmin_IFS=3.0,
    )

    def _run(frame: pd.DataFrame) -> float:
        return float(
            compute_extrema_fair_comparators(
                frame, _IdentityPrior(), variable="tmin", rubric="official", obs_col="obs_tmin_official"
            )["t3d_lag0_gfs"].iloc[1]
        )

    assert _run(d) == _run(d.assign(obs_tmin_official=[10.0, 0.0]))


@pytest.fixture
def deployment_report() -> dict:
    return {
        "gh_cli_authenticated": True,
        "remote_repo_created": True,
        "remote_pushed": True,
        "workflow_registered": True,
        "workflows_indexed": [{"path": ".github/workflows/path_clite_v2_blind_test.yml", "state": "active"}],
        "workflow_dispatch_triggered": True,
        "workflow_run_id": 9001,
        "workflow_run_url": "https://github.com/18089919562/tp-weather-07-blind-test/actions/runs/9001",
        "workflow_run_status": "completed",
        "workflow_run_conclusion": "success",
        "build_info": {"offline_smoke_passed": True, "main_total_mb": 23.2, "main_max_file_mb": 4.1},
        "generated_utc": "2026-12-26T00:00:00Z",
        "calendar_coverage_statement": {
            "target_8_week_end_utc": "2027-02-19T00:00:00Z",
            "eight_week_window_physically_completed": False,
            "n_prospective_nonempty_days": 0,
        },
        "command_log": [{"step": "auth_status", "rc": 0}],
    }


def test_t5_27_deployment_report_accepts_verified_success(deployment_report: dict) -> None:
    assert deploy_repo.verify_deployment_report_strict(deployment_report)["valid"] is True


@pytest.mark.parametrize("key,value", [
    ("gh_cli_authenticated", 1),
    ("remote_repo_created", False),
    ("remote_pushed", False),
    ("workflow_registered", False),
    ("workflows_indexed", [{"path": ".github/workflows/path_clite_v2_blind_test.yml", "state": "disabled_manually"}]),
    ("workflows_indexed", [{"path": ".github/workflows/other.yml", "state": "active"}]),
    ("workflow_dispatch_triggered", False),
    ("workflow_run_id", None),
    ("workflow_run_id", True),
    ("workflow_run_id", -1),
    ("workflow_run_id", "9001"),
    ("workflow_run_url", "https://github.com/owner/repo/actions/runs/9001"),
    ("workflow_run_url", "http://github.com/18089919562/tp-weather-07-blind-test/actions/runs/9001"),
    ("workflow_run_status", "in_progress"),
    ("workflow_run_conclusion", "failure"),
    ("exact_http_error", "HTTP 403"),
    ("command_log", [{"rc": 4}]),
    ("command_log", [{"rc": 1, "stderr": "HTTP 403"}]),
    ("command_log", [{"rc": 0, "stdout": "Token:"}]),
    ("command_log", [{"rc": 0, "stderr": "gh auth login"}]),
    ("build_info.offline_smoke_passed", False),
    ("build_info.main_total_mb", 30.0),
    ("build_info.main_max_file_mb", 5.0),
    ("build_info.main_max_file_mb", np.nan),
])
def test_t5_27_deployment_report_requires_affirmative_remote_push(
    deployment_report: dict, key: str, value: object,
) -> None:
    dst = deployment_report
    if "." in key:
        name, key = key.split(".")
        dst = dst[name]
    dst[key] = value
    with pytest.raises(ValueError):
        deploy_repo.verify_deployment_report_strict(deployment_report)


@pytest.mark.parametrize("generated,days", [("2026-12-26T00:00:00Z", 56), ("2027-02-19T00:00:00Z", 55)])
def test_t5_27_deployment_report_rejects_dishonest_calendar_claim(
    deployment_report: dict, generated: str, days: int,
) -> None:
    deployment_report["generated_utc"] = generated
    deployment_report["calendar_coverage_statement"].update(
        eight_week_window_physically_completed=True, n_prospective_nonempty_days=days,
    )
    with pytest.raises(ValueError):
        deploy_repo.verify_deployment_report_strict(deployment_report)


def test_t5_28_p0_03_m5_field_backfill_must_not_pierce_fast_cutoff(tmp_path: Path) -> None:
    """A 05:46Z wind field cannot inherit the earlier 05:44Z row timestamp at a 05:45Z cutoff."""
    p = tmp_path / "live_forecasts_v2.parquet"
    sc.upsert_live_forecasts_v2(_mk_wave(344), p)
    sc.upsert_live_forecasts_v2(_mk_wave(346, wind=9.75), p)
    merged = pd.read_parquet(p)
    assert merged["fc_wind_ms"].tolist() == [9.75]
    assert merged["wind_first_seen_utc"].iloc[0] == _T0 + _D(minutes=346)
    assert merged["t2m_first_seen_utc"].iloc[0] == _T0 + _D(minutes=344)
    gate = apply_cutoff_gate(merged, _T0, "fast", _PROSP)
    admitted = gate.admitted_df
    assert admitted["forecast_t2m_c"].tolist() == [2.0]
    assert gate.audit_df[["fc_wind_ms", "fc_wind_raw_ms"]].isna().all().all()
    assert apply_cutoff_gate(merged, _T0, "full", _PROSP).admitted_df["fc_wind_ms"].tolist() == [9.75]
    assert admitted["fc_wind_ms"].isna().all(), (
        f"Post-cutoff 05:46Z wind leaked through 05:45Z Fast gate: {admitted['fc_wind_ms'].tolist()}"
    )


def test_t5_29_p0_04_m5_late_arriving_obs_blocked_from_early_history_and_verif() -> None:
    """An observation received at D+6 cannot enter D+2 history or verification."""
    late = _mk_late_obs()
    cutoff = _T0 + _D("2D")
    assert lv._validate_and_filter_obs(late, cutoff).empty
    assert len(lv._validate_and_filter_obs(late, cutoff, enforce_first_seen_asof=False)) == 1
    assert lv._validate_and_filter_obs(late.assign(obs_first_seen_utc=pd.NaT), cutoff).empty
    assert lv._validate_and_filter_obs(late.assign(valid_time_utc=pd.NaT), _T0 + _D("7D")).empty
    seed = load_seed_bundle(resolve_paths().seed_dir)

    def history(obs: pd.DataFrame) -> pd.DataFrame:
        h = build_causal_history_df(
            seed, max_query_init_utc=cutoff,
            live_forecasts_df=sc.recompute_effective_avail_and_tier(_mk_wave(344)),
            live_obs_df=obs, cutoff_mode=_PROSP,
        )
        return h.loc[(h["station_id"] == _STN) & (h["forecast_init_time"] == _T0) & (h["observation_value"] == 42.25)]

    assert history(late).empty
    assert history(late.drop(columns=["obs_first_seen_utc"])).empty
    assert history(late.assign(obs_first_seen_utc=pd.NaT)).empty
    on_time = late.assign(obs_first_seen_utc=cutoff)
    assert len(lv._validate_and_filter_obs(on_time, cutoff)) == 1
    assert history(on_time)["obs_first_seen_utc"].tolist() == [cutoff]


def test_t5_30_p0_05_m5_56_empty_snapshots_must_not_complete_8week_window(tmp_path: Path) -> None:
    """56 zero-row prospective snapshots must leave deployment coverage incomplete."""
    entries = [
        {"cycle_utc": ts, "cutoff_mode": _PROSP, "snapshot_rows": 0}
        for ts in pd.date_range("2026-12-25", periods=56, tz="UTC")
    ]
    mock_ver = ledger.LedgerVerificationResult(True, "mock", 56, None, entries=entries)
    with patch.object(lv, "verify_ledger_chain", return_value=mock_ver):
        _, summary = lv.verify_live_blind_test(
            paths=resolve_paths(artifacts_dir=tmp_path), obs_cutoff_utc="2027-02-20T00:00:00Z",
        )

    audit = summary["calendar_coverage_audit"]
    assert audit["calendar_window_elapsed"] is True
    assert audit["n_prospective_strict_entries"] == audit["n_prospective_all_entry_days"] == 56
    assert audit["n_prospective_strict_nonempty_entries"] == 0
    assert audit["n_prospective_nonempty_days"] == audit["n_prospective_days"] == 0
    assert audit["prospective_nonempty_dates"] == []
    assert audit["deployment_coverage_complete"] is False
    assert audit["eight_week_window_complete"] is False


def test_t5_31_p1_01_valid_time_and_obs_conflicts_rejected() -> None:
    """Conflicting valid times or cross-model observation values on the same slot MUST raise ValueError."""
    a = _mk_panel(pd.DatetimeIndex([_T0]))
    b = a.assign(forecast_valid_time=_T0 + _D("2D"))
    with pytest.raises(ValueError):
        assert_common_intersection({"a": a, "b": b}, ["a"], intersection_id="t5_vt")

    d_obs = _mk_panel(pd.DatetimeIndex([_T0, _T0])).assign(
        model_name=["ecmwf_aifs_single", "noaa_gfs"],
        forecast_value=2.0,
        observation_value=[1.0, 9.0],
        dz_model_m=1.0,
    )
    with pytest.raises(ValueError):
        fast_pivot_long_to_wide(d_obs)


def test_t5_32_p1_02_float_day_ewma_rejects_1ns_future_obs() -> None:
    """An observation 1 nanosecond AFTER query init MUST NOT enter lag=0 causal EWMA."""
    d = _mk_panel(pd.DatetimeIndex([_T0 - _D("1D") + _D("1ns"), _T0]))
    assert float(compute_ewma_history(d, ["a"], lag_days=0)["n_eff"][-1, 0]) == 0.0
    assert float(compute_tp06_equal_weight_history(d, ["a"], lag_days=0)["n_days"][-1, 0]) == 0.0


@pytest.mark.parametrize("lag", [0, 14])
def test_t5_32_history_respects_observation_arrival_to_nanosecond(lag: int) -> None:
    cutoff = _T0 - _D(days=lag)
    d = _mk_panel(pd.DatetimeIndex([cutoff - _D("2D"), _T0]))
    for seen, expected in ((cutoff, 1), (cutoff + _D("1ns"), 0), (pd.NaT, 0)):
        d["obs_first_seen_utc"] = [seen, pd.NaT]
        assert compute_ewma_history(d, ["a"], lag_days=lag)["n_days"][-1, 0] == expected
        assert compute_tp06_equal_weight_history(d, ["a"], lag_days=lag)["n_days"][-1, 0] == expected


@pytest.mark.parametrize("station", ["WMO_52737_LOC2", "WMO_52737_AIRPORT", "RES_TEST", "T22_TEST", "TARGET_TEST"])
def test_t5_33_p1_03_holdout_loc2_alias_locked_by_ewma(station: str) -> None:
    """Lock relocated holdouts in both the standalone station guard and shared history code."""
    assert sc.is_hard_cold_start_station(station)
    d = _mk_panel(pd.date_range(_T0, periods=3, tz="UTC")).assign(station_id=station)
    assert float(compute_ewma_history(d, ["a"], lag_days=0)["n_eff"].max()) == 0.0
    assert compute_tp06_equal_weight_history(d, ["a"], lag_days=0)["n_days"].max() == 0


def test_t5_34_p1_05_all_nan_canary_must_not_vacuously_pass() -> None:
    """All-NaN output pairs have zero finite verification coverage and MUST NOT pass a canary."""
    all_nan = {"y": np.array([np.nan, np.nan])}
    assert _compare_outputs(all_nan, all_nan)[0] is False


def test_t5_35_p1_07_crossing_audit_not_masked_by_unrelated_comparator_nan() -> None:
    """A real `tp07_ext` inversion (`Tmax=1 < Tmin=2`) MUST be reported even if `other` is NaN on that row."""
    px = pd.DataFrame({"tp07_ext": [1.0, 1.0], "other": [1.0, np.nan]})
    pn = pd.DataFrame({"tp07_ext": [0.0, 2.0], "other": [0.0, 0.0]})
    masks = {
        k: np.ones(2, dtype=bool)
        for k in ("val_core", "test_core", "test_core_27yr", "winter_core", "holdout_core", "winter_holdout")
    }
    diag = _compute_crossing_diagnostics(
        pd.DataFrame({"hi": [1.0, 1.0], "lo": [0.0, 0.0]}),
        px,
        pn,
        obs_tmax_col="hi",
        obs_tmin_col="lo",
        cohort_masks=masks,
        method_ids=list(px.columns),
    )
    assert diag["test_core"]["methods"]["tp07_ext"]["n_crossings"] == 1


def test_t5_36_p1_08_split_grib2_rejects_truncated_second_message_tail() -> None:
    """`split_grib2_messages(valid_msg + truncated_msg)` MUST raise ValueError rather than silently dropping tail."""
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        msg = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)
    assert len(http_utils.split_grib2_messages(msg)) == 1
    assert len(http_utils.split_grib2_messages(msg * 2)) == 2
    for tail in (msg[:-1], msg[:8], b"bad", msg[:-4] + b"7770", msg[:16] + b"\xff" * 4 + msg[20:]):
        with pytest.raises(ValueError):
            http_utils.split_grib2_messages(msg + tail)
        with pytest.raises(ValueError):
            http_utils.split_grib2_messages(tail)


def test_t5_37_p1_09_bilinear_exact_grid_node_not_poisoned_by_zero_weight_nan() -> None:
    """Sampling directly on a finite grid node (`val=2.0`) MUST return `2.0` even if a 0-weight neighbor is NaN."""
    val = http_utils.bilinear_sample_regular_ll(
        np.array([2.0, np.nan, 1.0, 1.0]),
        ni=2,
        nj=2,
        lat1=90.0,
        lon1=0.0,
        di=180.0,
        dj=180.0,
        j_scans_pos=0,
        lats=np.array([90.0, 90.0]),
        lons=np.array([0.0, 90.0]),
    )
    assert val[0] == pytest.approx(2.0)
    assert np.isnan(val[1])


def test_t5_38_p1_14_explicit_late_catchup_tag_not_silently_upgraded() -> None:
    """Explicit `availability_tier='live_late_catchup'` provenance MUST NOT be silently upgraded into prospective_strict."""
    d = _mk_wave(344).assign(availability_tier="live_late_catchup")
    assert apply_cutoff_gate(d, _T0, "fast", _PROSP).admitted_df.empty


def test_t5_39_p1_15_four_3h_subwindows_not_labeled_as_24h_native_6h() -> None:
    """Four 3-hour extrema blocks (12h total coverage) MUST NOT be labeled `native_6h_agg_24h`."""
    d = pd.concat([_mk_wave(344)] * 4, ignore_index=True)
    d["forecast_lead_hours"] = [6, 12, 18, 24]
    d["forecast_valid_time_utc"] = _T0 + pd.to_timedelta(d["forecast_lead_hours"], unit="h")
    d = d.assign(fc_tmax_c=5.0, fc_tmin_c=-2.0, fc_extrema_window_hours=3)
    admitted = apply_cutoff_gate(d, _T0, "fast", _PROSP).admitted_df
    ext = aggregate_24h_forecast_extrema(admitted, target_leads=[24])
    assert not ext["extrema_method"].eq("native_6h_agg_24h").any()


def test_t5_40_p2_both_icon_grid_caches_include_all_station_coordinates() -> None:
    """Changing even one interior coordinate must change each ICON cache key."""
    for fn in (collectors_v2.fetch_dwd_icon_global, collectors_v2._fetch_openmeteo_s3_model):
        assert "_station_coords_sha256(slats, slons)" in inspect.getsource(fn)
    key = collectors_v2._station_coords_sha256
    lat, lon = np.arange(30.0, 34.0), np.arange(90.0, 94.0)
    baseline = key(lat, lon)
    assert baseline == key(lat.copy(), lon.copy())
    for arr in (lat, lon):
        for i in range(len(arr)):
            arr[i] += 0.25
            assert key(lat, lon) != baseline
            arr[i] -= 0.25


def test_round2_source_upgrade_cannot_backdate_synop_into_history_or_scoring():
    from path_clite_v2.obs_collector_v2 import merge_live_obs_v2

    early = _mk_late_obs().assign(
        obs_source_primary="AWC_METAR", obs_t2m_c=1.0,
        obs_first_seen_utc=_T0 + _D("1D10min"), obs_tmax_24h_c=np.nan,
    )
    late = _mk_late_obs().assign(obs_source_primary="OGIMET_SYNOP", obs_tmax_24h_c=50.)
    merged = merge_live_obs_v2(early, late)
    assert len(merged) == 1 and merged.obs_source_primary.iat[0] == "OGIMET_SYNOP"
    assert merged.obs_t2m_c.iat[0] == 42.25 and merged.obs_tmax_24h_c.iat[0] == 50.
    assert merged.obs_first_seen_utc.iat[0] == _T0 + _D("6D")
    assert lv._validate_and_filter_obs(merged, _T0 + _D("2D")).empty
    seed = load_seed_bundle(resolve_paths().seed_dir)
    for days in (2, 6):
        history = build_causal_history_df(
            seed, max_query_init_utc=_T0 + _D(days=days),
            live_forecasts_df=_mk_wave(344), live_obs_df=merged, cutoff_mode=_PROSP,
        )
        match = history.loc[(history.station_id == _STN) & (history.forecast_init_time == _T0)]
        assert match.observation_value.tolist() == ([] if days == 2 else [42.25])


@pytest.mark.parametrize("changes,early", [
    ({}, True), ({"obs_t2m_c": 42.25 + 5e-10}, True),
    ({"obs_t2m_c": 42.25 + 2e-9}, False), ({"obs_wind_ms": 3.2}, False),
    ({"obs_tmax_24h_c": 50.}, False), ({"obs_tmin_24h_c": 1.}, False),
    ({"obs_dpt_c": 0.1}, False), ({"obs_station_pressure_hpa": 800.0}, False),
    ({"obs_quality_flag": "changed"}, False), ({"obs_extrema_qc_flag": "pass"}, False),
    ({"obs_source_primary": "OGIMET_SYNOP"}, False),
])
def test_round2_earliest_observation_requires_same_source_values_and_qc(changes, early):
    from path_clite_v2.obs_collector_v2 import merge_live_obs_v2

    old_time = _T0 + _D("1D10min")
    old = _mk_late_obs().assign(obs_source_primary="AWC_METAR", obs_first_seen_utc=old_time)
    new = old.assign(obs_first_seen_utc=_T0 + _D("6D"), **changes)
    for a, b in ((old, new), (new, old)):
        merged = merge_live_obs_v2(a, b)
        assert merged.obs_first_seen_utc.tolist() == [old_time if early else _T0 + _D("6D")]
        if not early:
            for column, value in changes.items():
                assert merged[column].iat[0] == value


@pytest.mark.parametrize("remaining,expected_attempts", [(119, 0), (120, 0), (125, 1)])
def test_round2_no_poll_inside_two_minute_buffer(monkeypatch, tmp_path, remaining, expected_attempts):
    deadline = _T0 + _D("5h45m")
    now = deadline - _D(seconds=remaining)
    sleeps = []
    calls = []

    def sleep(seconds):
        nonlocal now
        sleeps.append(seconds)
        now += _D(seconds=seconds + 1)

    def missing(*args, **kwargs):
        calls.append(now)
        return normalize_live_forecasts_v2_df(_mk_wave(344).assign(
            model_name="noaa_aigfs", missing_reason="http_404_not_published",
        ))

    monkeypatch.setattr(collectors_v2, "utc_now", lambda: now)
    monkeypatch.setattr(collectors_v2.time, "sleep", sleep)
    monkeypatch.setattr(collectors_v2, "fetch_noaa_aigfs", missing)
    _, report = collectors_v2.collect_cycle_forecasts_v2(
        _T0, paths=resolve_paths(artifacts_dir=tmp_path), stations_df=pd.DataFrame(),
        leads=[24], extrema_leads=[], models=["noaa_aigfs"], poll_until_utc=deadline,
    )
    assert report["poll_attempts"] == len(calls) == expected_attempts
    assert sleeps == ([5.] if expected_attempts else [])



@pytest.mark.parametrize("when", ["6D", "2D1ns", "NaT", "absent", "2D"])
def test_observation_reconciliation_has_its_own_asof_gate(when):
    cutoff = _T0 + _D("2D")
    obs = pd.DataFrame([{
        "station_id": _STN, "valid_time_utc": _T0 + _D("1D"), "obs_first_seen_utc": _T0 + _D("1D"),
        "obs_t2m_c": 2., "obs_reconciled_ghcnh_c": 9.9, "obs_reconciled_source": "GHCNh",
    }])
    if when != "absent":
        obs["obs_reconciled_utc"] = pd.NaT if when == "NaT" else _T0 + _D(when)
    result = lv._validate_and_filter_obs(obs, cutoff)
    assert len(result) == 1 and result.obs_t2m_c.iat[0] == 2.
    if when == "2D":
        assert result.obs_reconciled_ghcnh_c.iat[0] == 9.9
        assert result.obs_reconciled_source.iat[0] == "GHCNh"
        assert result.obs_reconciled_utc.iat[0] == cutoff
    else:
        assert pd.isna(result.obs_reconciled_ghcnh_c.iat[0])
        assert result.obs_reconciled_source.iat[0] is None
        assert pd.isna(result.obs_reconciled_utc.iat[0])


@pytest.mark.parametrize("models,first_fetch,next_fetch", [
    (["noaa_aigfs", "dwd_icon_global"], "fetch_noaa_aigfs", "fetch_dwd_icon_global"),
    (["noaa_gfs"], "fetch_raw_nwp_comparators", "fetch_gfs_extrema_blocks"),
    (["ecmwf_ifs_hres"], "fetch_raw_nwp_comparators", "fetch_ifs_extrema_steps"),
    (["ecmwf_ifs_0p1"], "fetch_ecmwf_ifs_0p1", "fetch_ifs_extrema_steps"),
])
def test_mid_batch_deadline_flushes_first_fetch_and_stops_before_next(
    monkeypatch, tmp_path, models, first_fetch, next_fetch,
):
    deadline = _T0 + _D("5h45m")
    now = deadline - _D(seconds=125)
    paths = resolve_paths(artifacts_dir=tmp_path)
    calls = []

    def first(*args, **kwargs):
        nonlocal now
        calls.append(now)
        now += _D(seconds=10)
        return normalize_live_forecasts_v2_df(_mk_wave(342).assign(model_name=models[0]))

    def forbidden(*args, **kwargs):
        pytest.fail(f"{next_fetch} launched with only {(deadline - now).total_seconds()}s left")

    monkeypatch.setattr(collectors_v2, "utc_now", lambda: now)
    monkeypatch.setattr(collectors_v2, first_fetch, first)
    monkeypatch.setattr(collectors_v2, next_fetch, forbidden)
    merged, report = collectors_v2.collect_cycle_forecasts_v2(
        _T0, paths=paths, stations_df=pd.DataFrame(), leads=[24], extrema_leads=[48],
        models=models, poll_until_utc=deadline,
    )
    assert calls == [deadline - _D(seconds=125)] and report["poll_attempts"] == 1
    assert set(report["model_logs"]) == {models[0]}
    assert merged.model_name.tolist() == pd.read_parquet(paths.live_forecasts_path).model_name.tolist() == [models[0]]
