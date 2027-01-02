"""Milestone M5 (`path_clite_v2`): Hardened Arrival-Time Cutoff Blind Test & >=8-Week Winter Deployment.

Features:
- F12: Strict arrival-time cutoff enforcement (`cutoff.py`), immutable per-cutoff Parquet snapshots,
  and cryptographic SHA-256 hash-chain ledger (`ledger.py`, `schemas.py`).
- F13: `TP07ShadowAdapter`, `TP07ExtT2mShadowAdapter`, live `FairCalSingleModelAdapter`, M4 official PP
  integration (`dwd_mosmix`, `naefs_bc_*`, `ecmwf_ifs_0p1`, `ecmwf_aifs_ens_mean`), standalone
  `noaa_aigfs`/`dwd_icon_global`/`cma_grapes_global`, GEFS `gespr` spread (`noaa_gefs_spr`), SYNOP
  Section 3 `333` `Tmax/Tmin` decoder, universal non-negative wind clamping, and multi-variable
  `ShadowEngineV2`.
- F14: Rolling `live_verification.py` scorer, Tier 1 stdlib stateless slot coordinator & atomic CAS
  lease manager (`coordinator.py`), unattended GitHub Actions workflows, and standalone `<30 MB`
  deployment packager (`deploy_repo.py`).

Uses PEP 562 lazy attribute loading so stdlib-only entrypoints (`path_clite_v2.coordinator` and
stdlib `path_clite_v2.cli` lease subcommands) execute under bare Python 3.12 with zero third-party
packages installed.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # adapters
    "FairCalSingleModelAdapter": ("path_clite_v2.adapters", "FairCalSingleModelAdapter"),
    "LegacyComparatorBundle": ("path_clite_v2.adapters", "LegacyComparatorBundle"),
    "TP07ExtT2mShadowAdapter": ("path_clite_v2.adapters", "TP07ExtT2mShadowAdapter"),
    "TP07ShadowAdapter": ("path_clite_v2.adapters", "TP07ShadowAdapter"),
    "compute_v04_solar_geometry": ("path_clite_v2.adapters", "compute_v04_solar_geometry"),
    # cutoff
    "FAST_CUTOFF_OFFSET": ("path_clite_v2.cutoff", "FAST_CUTOFF_OFFSET"),
    "FULL_CUTOFF_OFFSET": ("path_clite_v2.cutoff", "FULL_CUTOFF_OFFSET"),
    "CutoffGateResult": ("path_clite_v2.cutoff", "CutoffGateResult"),
    "apply_cutoff_gate": ("path_clite_v2.cutoff", "apply_cutoff_gate"),
    "compute_cutoff_utc": ("path_clite_v2.cutoff", "compute_cutoff_utc"),
    "compute_effective_avail_utc": ("path_clite_v2.cutoff", "compute_effective_avail_utc"),
    "pair_mosmix_cycle_for_init": ("path_clite_v2.cutoff", "pair_mosmix_cycle_for_init"),
    "resolve_cycle_utc": ("path_clite_v2.cutoff", "resolve_cycle_utc"),
    # extrema
    "aggregate_24h_forecast_extrema": ("path_clite_v2.extrema", "aggregate_24h_forecast_extrema"),
    "clamp_wind_non_negative": ("path_clite_v2.extrema", "clamp_wind_non_negative"),
    "decode_fm12_section3_extrema": ("path_clite_v2.extrema", "decode_fm12_section3_extrema"),
    # feature_bridge
    "SeedBundle": ("path_clite_v2.feature_bridge", "SeedBundle"),
    "build_causal_history_df": ("path_clite_v2.feature_bridge", "build_causal_history_df"),
    "build_live_scoring_wide": ("path_clite_v2.feature_bridge", "build_live_scoring_wide"),
    "export_standalone_seed_bundle": ("path_clite_v2.feature_bridge", "export_standalone_seed_bundle"),
    "load_seed_bundle": ("path_clite_v2.feature_bridge", "load_seed_bundle"),
    # ledger
    "GENESIS_PREV_SHA256": ("path_clite_v2.ledger", "GENESIS_PREV_SHA256"),
    "LEDGER_SCHEMA_VERSION": ("path_clite_v2.ledger", "LEDGER_SCHEMA_VERSION"),
    "REQUIRED_LEDGER_FIELDS": ("path_clite_v2.ledger", "REQUIRED_LEDGER_FIELDS"),
    "LedgerVerificationResult": ("path_clite_v2.ledger", "LedgerVerificationResult"),
    "SnapshotWriteResult": ("path_clite_v2.ledger", "SnapshotWriteResult"),
    "append_ledger_entry": ("path_clite_v2.ledger", "append_ledger_entry"),
    "build_snapshot_id": ("path_clite_v2.ledger", "build_snapshot_id"),
    "canonical_json_bytes": ("path_clite_v2.ledger", "canonical_json_bytes"),
    "is_cutoff_already_sealed": ("path_clite_v2.ledger", "is_cutoff_already_sealed"),
    "verify_ledger_chain": ("path_clite_v2.ledger", "verify_ledger_chain"),
    "write_immutable_snapshot": ("path_clite_v2.ledger", "write_immutable_snapshot"),
    # live_verification
    "verify_live_blind_test": ("path_clite_v2.live_verification", "verify_live_blind_test"),
    # obs_collector_v2
    "collect_live_obs_v2": ("path_clite_v2.obs_collector_v2", "collect_live_obs_v2"),
    "upgrade_legacy_live_obs": ("path_clite_v2.obs_collector_v2", "upgrade_legacy_live_obs"),
    # schemas
    "AVAILABILITY_TIERS": ("path_clite_v2.schemas", "AVAILABILITY_TIERS"),
    "CUTOFF_CHANNELS": ("path_clite_v2.schemas", "CUTOFF_CHANNELS"),
    "CUTOFF_MODES": ("path_clite_v2.schemas", "CUTOFF_MODES"),
    "DEFAULT_EXTREMA_LEADS_V2": ("path_clite_v2.schemas", "DEFAULT_EXTREMA_LEADS_V2"),
    "DEFAULT_LEADS_V2": ("path_clite_v2.schemas", "DEFAULT_LEADS_V2"),
    "FROZEN_TP07_DIR_BUNDLE_SHA256": ("path_clite_v2.schemas", "FROZEN_TP07_DIR_BUNDLE_SHA256"),
    "FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256": ("path_clite_v2.schemas", "FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256"),
    "FROZEN_TP07_EXT_T2M_BUNDLE_SHA256": ("path_clite_v2.schemas", "FROZEN_TP07_EXT_T2M_BUNDLE_SHA256"),
    "LIVE_FORECASTS_V2_PK": ("path_clite_v2.schemas", "LIVE_FORECASTS_V2_PK"),
    "LIVE_FORECASTS_V2_SCHEMA": ("path_clite_v2.schemas", "LIVE_FORECASTS_V2_SCHEMA"),
    "LIVE_OBS_FORBIDDEN_LEAD_COLS": ("path_clite_v2.schemas", "LIVE_OBS_FORBIDDEN_LEAD_COLS"),
    "LIVE_OBS_V2_PK": ("path_clite_v2.schemas", "LIVE_OBS_V2_PK"),
    "LIVE_OBS_V2_SCHEMA": ("path_clite_v2.schemas", "LIVE_OBS_V2_SCHEMA"),
    "MISSING_REASONS_V2": ("path_clite_v2.schemas", "MISSING_REASONS_V2"),
    "SHADOW_FORECASTS_V2_PK": ("path_clite_v2.schemas", "SHADOW_FORECASTS_V2_PK"),
    "SHADOW_FORECASTS_V2_SCHEMA": ("path_clite_v2.schemas", "SHADOW_FORECASTS_V2_SCHEMA"),
    "TARGET_VARS": ("path_clite_v2.schemas", "TARGET_VARS"),
    "LedgerIntegrityError": ("path_clite_v2.schemas", "LedgerIntegrityError"),
    "ModelIntegrityError": ("path_clite_v2.schemas", "ModelIntegrityError"),
    "PathConfig": ("path_clite_v2.schemas", "PathConfig"),
    "RegimeRoutingViolationError": ("path_clite_v2.schemas", "RegimeRoutingViolationError"),
    "SnapshotImmutabilityError": ("path_clite_v2.schemas", "SnapshotImmutabilityError"),
    "append_shadow_forecasts_v2": ("path_clite_v2.schemas", "append_shadow_forecasts_v2"),
    "assert_safe_v2_output_path": ("path_clite_v2.schemas", "assert_safe_v2_output_path"),
    "load_v2_stations": ("path_clite_v2.schemas", "load_v2_stations"),
    "resolve_paths": ("path_clite_v2.schemas", "resolve_paths"),
    "upsert_live_forecasts_v2": ("path_clite_v2.schemas", "upsert_live_forecasts_v2"),
    "validate_parquet_contract": ("path_clite_v2.schemas", "validate_parquet_contract"),
    # shadow_engine_v2
    "ShadowEngineV2": ("path_clite_v2.shadow_engine_v2", "ShadowEngineV2"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
