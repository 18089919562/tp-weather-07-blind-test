"""Milestone M5 (`path_clite_v2`): Hardened Arrival-Time Cutoff Blind Test & >=8-Week Winter Deployment.

Features:
- F12: Strict arrival-time cutoff enforcement (`cutoff.py`), immutable per-cutoff Parquet snapshots,
  and cryptographic SHA-256 hash-chain ledger (`ledger.py`, `schemas.py`).
- F13: `TP07ShadowAdapter`, `TP07ExtT2mShadowAdapter`, live `FairCalSingleModelAdapter`, M4 official PP
  integration (`dwd_mosmix`, `naefs_bc_*`, `ecmwf_ifs_0p1`, `ecmwf_aifs_ens_mean`), standalone
  `noaa_aigfs`/`dwd_icon_global`/`cma_grapes_global`, SYNOP Section 3 `333` `Tmax/Tmin` decoder,
  universal non-negative wind clamping, and multi-variable `ShadowEngineV2`.
- F14: Rolling `live_verification.py` scorer, unattended GitHub Actions workflow, and standalone
  `<30 MB` deployment packager (`deploy_repo.py`).
"""

from __future__ import annotations

from path_clite_v2.adapters import (
    FairCalSingleModelAdapter,
    LegacyComparatorBundle,
    TP07ExtT2mShadowAdapter,
    TP07ShadowAdapter,
    compute_v04_solar_geometry,
)
from path_clite_v2.cutoff import (
    FAST_CUTOFF_OFFSET,
    FULL_CUTOFF_OFFSET,
    CutoffGateResult,
    apply_cutoff_gate,
    compute_cutoff_utc,
    compute_effective_avail_utc,
    pair_mosmix_cycle_for_init,
    resolve_cycle_utc,
)
from path_clite_v2.extrema import (
    aggregate_24h_forecast_extrema,
    clamp_wind_non_negative,
    decode_fm12_section3_extrema,
)
from path_clite_v2.feature_bridge import (
    SeedBundle,
    build_causal_history_df,
    build_live_scoring_wide,
    export_standalone_seed_bundle,
    load_seed_bundle,
)
from path_clite_v2.ledger import (
    GENESIS_PREV_SHA256,
    LEDGER_SCHEMA_VERSION,
    REQUIRED_LEDGER_FIELDS,
    LedgerVerificationResult,
    SnapshotWriteResult,
    append_ledger_entry,
    build_snapshot_id,
    canonical_json_bytes,
    is_cutoff_already_sealed,
    verify_ledger_chain,
    write_immutable_snapshot,
)
from path_clite_v2.live_verification import verify_live_blind_test
from path_clite_v2.obs_collector_v2 import collect_live_obs_v2, upgrade_legacy_live_obs
from path_clite_v2.schemas import (
    AVAILABILITY_TIERS,
    CUTOFF_CHANNELS,
    CUTOFF_MODES,
    DEFAULT_EXTREMA_LEADS_V2,
    DEFAULT_LEADS_V2,
    FROZEN_TP07_DIR_BUNDLE_SHA256,
    FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
    FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    LIVE_FORECASTS_V2_PK,
    LIVE_FORECASTS_V2_SCHEMA,
    LIVE_OBS_FORBIDDEN_LEAD_COLS,
    LIVE_OBS_V2_PK,
    LIVE_OBS_V2_SCHEMA,
    MISSING_REASONS_V2,
    SHADOW_FORECASTS_V2_PK,
    SHADOW_FORECASTS_V2_SCHEMA,
    TARGET_VARS,
    LedgerIntegrityError,
    ModelIntegrityError,
    PathConfig,
    RegimeRoutingViolationError,
    SnapshotImmutabilityError,
    append_shadow_forecasts_v2,
    assert_safe_v2_output_path,
    load_v2_stations,
    resolve_paths,
    upsert_live_forecasts_v2,
    validate_parquet_contract,
)
from path_clite_v2.shadow_engine_v2 import ShadowEngineV2

__all__ = [
    "AVAILABILITY_TIERS",
    "CUTOFF_CHANNELS",
    "CUTOFF_MODES",
    "CutoffGateResult",
    "DEFAULT_EXTREMA_LEADS_V2",
    "DEFAULT_LEADS_V2",
    "FAST_CUTOFF_OFFSET",
    "FROZEN_TP07_DIR_BUNDLE_SHA256",
    "FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256",
    "FROZEN_TP07_EXT_T2M_BUNDLE_SHA256",
    "FULL_CUTOFF_OFFSET",
    "FairCalSingleModelAdapter",
    "GENESIS_PREV_SHA256",
    "LEDGER_SCHEMA_VERSION",
    "LIVE_FORECASTS_V2_PK",
    "LIVE_FORECASTS_V2_SCHEMA",
    "LIVE_OBS_FORBIDDEN_LEAD_COLS",
    "LIVE_OBS_V2_PK",
    "LIVE_OBS_V2_SCHEMA",
    "LedgerIntegrityError",
    "LedgerVerificationResult",
    "LegacyComparatorBundle",
    "MISSING_REASONS_V2",
    "ModelIntegrityError",
    "PathConfig",
    "REQUIRED_LEDGER_FIELDS",
    "RegimeRoutingViolationError",
    "SHADOW_FORECASTS_V2_PK",
    "SHADOW_FORECASTS_V2_SCHEMA",
    "SeedBundle",
    "ShadowEngineV2",
    "SnapshotImmutabilityError",
    "SnapshotWriteResult",
    "TARGET_VARS",
    "TP07ExtT2mShadowAdapter",
    "TP07ShadowAdapter",
    "aggregate_24h_forecast_extrema",
    "append_ledger_entry",
    "append_shadow_forecasts_v2",
    "apply_cutoff_gate",
    "assert_safe_v2_output_path",
    "build_causal_history_df",
    "build_live_scoring_wide",
    "build_snapshot_id",
    "canonical_json_bytes",
    "clamp_wind_non_negative",
    "collect_live_obs_v2",
    "compute_cutoff_utc",
    "compute_effective_avail_utc",
    "compute_v04_solar_geometry",
    "decode_fm12_section3_extrema",
    "export_standalone_seed_bundle",
    "is_cutoff_already_sealed",
    "load_seed_bundle",
    "load_v2_stations",
    "pair_mosmix_cycle_for_init",
    "resolve_cycle_utc",
    "resolve_paths",
    "upgrade_legacy_live_obs",
    "upsert_live_forecasts_v2",
    "validate_parquet_contract",
    "verify_ledger_chain",
    "verify_live_blind_test",
    "write_immutable_snapshot",
]
