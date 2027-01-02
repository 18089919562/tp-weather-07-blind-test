"""Feature F12/F13: Path C-Lite v2 Multi-Variable Shadow Forecast Engine & Cutoff Sealer.

Orchestrates the complete sealing workflow for a `(cycle_utc, cutoff_channel, cutoff_mode)` tuple:
1. Enforces `apply_cutoff_gate()` strictly BEFORE any pivoting or model inference.
2. Builds causal `history_df` + `live_wide` via `feature_bridge.py` (zero `HOLDOUT_9`/`RES_*`/`T22_*` leakage).
3. Runs all SHA-256-verified ML & Fair-Cal adapters (`tp07_round1`, `tp07_ext_t2m`, `fair_cal_*`,
   `fair_cal_diurnal_*`, `tp06_d100`, `adapt_lapse`, `fixed_cal`, `v04_legacy`) + official PP passthrough
   (`dwd_mosmix`, `naefs_bc_mean`, `naefs_bc_p50`, `ecmwf_ifs_0p1`, `ecmwf_aifs_ens_mean`, `raw_*`) +
   strictly segregated Class-4 `ref_class4_open_meteo_*` (`is_official_agency=False`).
4. Emits ALL 4 target variables:
   - `t2m_c` across `{6, 12, 24, 48, 72, 120, 168}h` (subject to channel post-valid guard!)
   - `wind10m_ms` universally clamped `>= 0.0 m/s` (never emitting `naefs_bc_gespr` as point forecast!)
     plus zero-ML `eqw_big3` wind consensus
   - `tmax_24h_c` & `tmin_24h_c` strictly for `lead_h >= 24`, tagged with `extrema_method`
5. Persists immutable per-cutoff snapshot via `write_immutable_snapshot()`, appends cryptographic entry to
   `ledger_chain.jsonl` via `append_ledger_entry()`, and appends non-conflicting rows to consolidated
   `shadow_forecasts_v2.parquet` via `append_shadow_forecasts_v2()`.
"""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.common.constants import TP06_MODEL_ORDER

from path_clite_v2.adapters import (
    FairCalSingleModelAdapter,
    LegacyComparatorBundle,
    TP07ExtT2mShadowAdapter,
    TP07ShadowAdapter,
    canonical_spec_sha256,
)
from path_clite_v2.artifact_store import FrozenArtifactStore, ModelIntegrityError
from path_clite_v2.cutoff import CutoffGateResult, apply_cutoff_gate, exclude_diagnostic_spread_rows
from path_clite_v2.extrema import aggregate_24h_forecast_extrema, clamp_wind_non_negative
from path_clite_v2.feature_bridge import (
    LIVE_RAW_TO_TP06_CODE,
    SeedBundle,
    build_causal_history_df,
    build_live_scoring_wide,
    load_seed_bundle,
)
from path_clite_v2.ledger import (
    SnapshotWriteResult,
    append_ledger_entry,
    build_snapshot_id,
    ledger_write_lock,
    load_trusted_checkpoint,
    read_committed_forecasts,
    verify_ledger_git_ancestry,
    verify_ledger_chain,
    write_immutable_snapshot,
)
from path_clite_v2.registry import REQUIRED_V21_MODELS, ShadowModelRegistry
from path_clite_v2.schemas import (
    Arrival,
    DEFAULT_LEADS_V2,
    LedgerIntegrityError,
    SHADOW_FORECASTS_V2_PK,
    SHADOW_FORECASTS_V2_SCHEMA,
    PathConfig,
    SnapshotImmutabilityError,
    append_shadow_forecasts_v2,
    assert_safe_v2_output_path,
    canonicalize_live_models,
    combine_arrivals,
    complete_ensemble_inventory,
    empty_df_for_schema,
    forecast_group_arrival,
    format_utc_iso,
    is_hard_cold_start_station,
    json_sanitize,
    normalize_shadow_forecasts_v2_df,
    resolve_paths,
    to_utc_ns,
    utc_now,
    validate_shadow_append_no_conflict,
)

# Canonical mapping from admitted live `model_name` -> `shadow_forecasts_v2` `model_tag`
LIVE_MODEL_TO_SHADOW_TAG: Final[dict[str, tuple[str, bool, str]]] = {
    # Raw NWP comparators (is_official_agency=True)
    "ecmwf_aifs_single": ("raw_ecmwf_aifs_single", True, "official_raw_nwp"),
    "ecmwf_ifs_hres": ("raw_ecmwf_ifs_hres", True, "official_raw_nwp"),
    "noaa_gfs": ("raw_noaa_gfs", True, "official_raw_nwp"),
    "noaa_aigfs": ("raw_noaa_aigfs", True, "official_raw_nwp"),
    "noaa_gefs_avg": ("raw_noaa_gefs_avg", True, "official_raw_nwp"),
    "dwd_icon_global": ("raw_dwd_icon_global", True, "official_raw_nwp"),
    "cma_grapes_global": ("raw_cma_grapes_global", True, "official_raw_nwp"),
    # Official PP & High-Res comparators (is_official_agency=True)
    "dwd_mosmix_l": ("dwd_mosmix", True, "official_station_mos"),
    "naefs_bc_geavg": ("naefs_bc_mean", True, "official_gridded_bc_ensemble"),
    "naefs_bc_ge50pt": ("naefs_bc_p50", True, "official_gridded_bc_ensemble"),
    "ecmwf_ifs_0p1_hres": ("ecmwf_ifs_0p1", True, "official_highres_nwp"),
    "ecmwf_ifs_0p1_ens_mean": ("ecmwf_ifs_0p1_ens_mean", True, "official_highres_nwp"),
    "ecmwf_aifs_ens_mean": ("ecmwf_aifs_ens_mean", True, "official_ai_ensemble"),
    # Strictly segregated Class-4 Third-Party DEM-Adjusted References (is_official_agency=False!)
    "open_meteo_dem_ecmwf_ifs025": ("ref_class4_open_meteo_ecmwf_ifs025", False, "class4_third_party_dem_ref"),
    "open_meteo_dem_ecmwf_aifs025_single": (
        "ref_class4_open_meteo_ecmwf_aifs025_single",
        False,
        "class4_third_party_dem_ref",
    ),
    "open_meteo_dem_gfs_global": ("ref_class4_open_meteo_gfs_global", False, "class4_third_party_dem_ref"),
    "open_meteo_dem_ecmwf_ifs": ("ref_class4_open_meteo_ecmwf_ifs", False, "class4_third_party_dem_ref"),
}


def _write_audit_sidecar(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish a complete JSON document without replacing a concurrent writer's file."""
    assert_safe_v2_output_path(path)
    if path.parent.is_symlink() or path.is_symlink():
        raise SnapshotImmutabilityError(f"Refusing symlink in audit path for {path.name}")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            json.dump(json_sanitize(payload), fh, ensure_ascii=False, allow_nan=False, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp_path, path)
        except FileExistsError as exc:
            raise SnapshotImmutabilityError(f"Refusing to overwrite audit sidecar {path}") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


class ShadowEngineV2:
    """Hardened Path C-Lite v2 Shadow Engine sealing immutable snapshots into cryptographic hash-chain ledger."""

    def __init__(
        self,
        *,
        paths: PathConfig | None = None,
        seed_bundle: SeedBundle | None = None,
        enable_ext_t2m: bool = True,
        enable_legacy_comparators: bool = True,
        enable_tp08: bool = True,
        allow_tp08_app_18h: bool = False,
        artifact_store: FrozenArtifactStore | None = None,
        registry: ShadowModelRegistry | None = None,
        num_threads: int = 2,
    ) -> None:
        self.paths = paths or resolve_paths()
        self.num_threads = max(1, min(int(num_threads), 2))
        self.seed_bundle = seed_bundle or load_seed_bundle(self.paths.seed_dir, verify_sha256=True)

        self.artifact_store: FrozenArtifactStore | None = artifact_store
        self.registry: ShadowModelRegistry | None = registry
        if self.artifact_store is None and self.paths.bundle_dir is not None:
            lock_p = self.paths.bundle_dir / "registry" / "artifact_lock.json"
            if lock_p.is_file() or lock_p.is_symlink():
                self.artifact_store = FrozenArtifactStore.from_bundle_dir(self.paths.bundle_dir)
            elif enable_tp08:
                raise ModelIntegrityError(
                    f"TP-0.8 enabled but required artifact_lock.json is missing at {lock_p}"
                )

        if self.registry is None and self.paths.registry_dir is not None:
            reg_p = self.paths.registry_dir / "model_registry.json"
            if reg_p.is_file() or reg_p.is_symlink():
                self.registry = ShadowModelRegistry.load(
                    reg_p,
                    artifact_store=self.artifact_store,
                    require_v21_baseline=True,
                )
            elif enable_tp08:
                raise ModelIntegrityError(
                    f"TP-0.8 enabled but required model_registry.json is missing at {reg_p}"
                )

        if enable_tp08 and (self.artifact_store is None or self.registry is None):
            raise ModelIntegrityError(
                "TP-0.8 enabled requires both a verified FrozenArtifactStore and ShadowModelRegistry "
                "(pass enable_tp08=False for explicit legacy-only operation)"
            )
        if self.registry is not None and self.artifact_store is not None:
            self.registry.verify_all()

        # Use locked store for bundle-rooted legacy adapters, or standalone directory store for custom test paths
        locked_models_root = (
            self.artifact_store.models_root.resolve()
            if (self.artifact_store is not None and self.artifact_store.lock_path is not None)
            else None
        )

        def _store_for(dir_path: Path, expected_prefix: str) -> tuple[FrozenArtifactStore | None, str]:
            if locked_models_root is not None and dir_path.resolve() == (locked_models_root / expected_prefix).resolve():
                return self.artifact_store, expected_prefix
            return None, ""

        st_r1, pref_r1 = _store_for(self.paths.tp07_round1_dir, "tp07_round1_frozen")
        self.tp07_adapter = TP07ShadowAdapter(
            self.paths.tp07_round1_dir,
            model_tag="tp07_round1",
            num_threads=self.num_threads,
            artifact_store=st_r1,
            artifact_prefix=pref_r1,
        )

        st_ext, pref_ext = _store_for(self.paths.tp07_ext_t2m_dir, "tp07_ext_t2m")
        ext_exists = (
            st_ext.exists(f"{pref_ext}/manifest.json")
            if st_ext is not None
            else (self.paths.tp07_ext_t2m_dir / "manifest.json").is_file()
        )
        self.tp07_ext_adapter: TP07ExtT2mShadowAdapter | None = None
        if enable_ext_t2m and ext_exists:
            self.tp07_ext_adapter = TP07ExtT2mShadowAdapter(
                self.paths.tp07_ext_t2m_dir,
                model_tag="tp07_ext_t2m",
                num_threads=self.num_threads,
                artifact_store=st_ext,
                artifact_prefix=pref_ext,
            )

        diurnal_prior_p = self.paths.tp07_ext_t2m_dir / "prior" / "diurnal_adaptive_lapse.json"
        if st_r1 is not None and st_ext is not None:
            self.fair_cal_adapter = FairCalSingleModelAdapter(
                artifact_store=self.artifact_store,
                prior_logical_path="tp07_round1_frozen/prior/adaptive_lapse.json",
                diurnal_prior_logical_path=(
                    "tp07_ext_t2m/prior/diurnal_adaptive_lapse.json"
                    if st_ext.exists("tp07_ext_t2m/prior/diurnal_adaptive_lapse.json")
                    else None
                ),
            )
        else:
            self.fair_cal_adapter = FairCalSingleModelAdapter(
                prior_path=self.paths.tp07_round1_dir / "prior" / "adaptive_lapse.json",
                diurnal_prior_path=diurnal_prior_p if diurnal_prior_p.is_file() else None,
            )

        st_tp06, pref_tp06 = _store_for(self.paths.tp06_outputs_dir, "tp06_frozen")
        self.legacy_bundle: LegacyComparatorBundle | None = None
        if enable_legacy_comparators:
            self.legacy_bundle = LegacyComparatorBundle(
                self.paths.tp06_outputs_dir,
                num_threads=self.num_threads,
                artifact_store=st_tp06,
                artifact_prefix=pref_tp06,
            )

        from path_clite_v2.tp08_adapters import TP08AdapterSuite, load_tp08_adapters

        self.tp08_adapters: TP08AdapterSuite | None = None
        if enable_tp08:
            if self.registry is None or self.artifact_store is None:
                raise ModelIntegrityError("TP-0.8 enabled requires verified registry and artifact_store")
            self.tp08_adapters = load_tp08_adapters(
                self.registry,
                self.artifact_store,
                allow_app_18h=allow_tp08_app_18h,
                num_threads=self.num_threads,
            )
            # Compare independently of the loader's selection of TP-0.8 specs.
            # The pinned v2.1 baseline is handled by the legacy engines above.
            expected = {s.model_tag: s.bundle_sha256 for s in self.registry.enabled_specs()
                        if s.model_tag not in REQUIRED_V21_MODELS}
            loaded = self.tp08_adapters.verify_all()
            if loaded != expected:
                raise ModelIntegrityError(
                    f"TP-0.8 instantiated adapters differ from enabled registry: "
                    f"expected {sorted(expected)}, got {sorted(loaded)}"
                )

        self._passthrough_sha_cache: dict[str, str] = {}

    def _passthrough_sha(self, model_tag: str, target_var: str) -> str:
        key = f"{model_tag}:{target_var}"
        if key not in self._passthrough_sha_cache:
            self._passthrough_sha_cache[key] = canonical_spec_sha256(
                {"adapter": "passthrough_v2", "model_tag": model_tag, "target_var": target_var}
            )
        return self._passthrough_sha_cache[key]

    def _generate_tp08_rows(
        self,
        gate: CutoffGateResult,
        admitted: pd.DataFrame,
        admitted_main: pd.DataFrame,
        live_wide: pd.DataFrame,
        live_forecasts_df: pd.DataFrame,
        live_obs_df: pd.DataFrame | None,
        target_lead_set: set[int],
        tp08_extrema_leads: Sequence[int] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        from path_clite_v2.tp08_feature_bridge import (
            EXTREMA_LEADS,
            build_tp08_causal_t2m_history,
            build_tp08_extrema_panel,
            build_tp08_t2m_query_frame,
            build_tp08_wind_panel,
        )

        suite = self.tp08_adapters
        if suite is None or not suite:
            return [], {}

        init_ts, t_cut = gate.cycle_utc, gate.cutoff_utc
        snap_id = build_snapshot_id(init_ts, gate.cutoff_channel, gate.cutoff_mode)
        # Placeholder issuance timestamp — stamped uniformly after all suites finish!
        placeholder_iss = t_cut
        out_rows: list[dict[str, Any]] = []
        audit: dict[str, Any] = {"suites": {}, "extrema_physics": {}}

        # 1. TP-0.8 T2m suites (`core_00z_24_72`, `ext_12_168`, `app_6_18_g1`)
        if suite.t2m_adapters and not live_wide.empty:
            t2m_hist = build_tp08_causal_t2m_history(
                self.seed_bundle,
                init_utc=init_ts,
                cutoff_utc=t_cut,
                live_forecasts_df=live_forecasts_df,
                live_obs_df=live_obs_df,
                cutoff_mode=gate.cutoff_mode,
                lag_days=0,
            )
            t2m_query, t2m_deg = build_tp08_t2m_query_frame(
                admitted_main,
                live_wide,
                self.seed_bundle,
                cutoff_utc=t_cut,
                init_utc=init_ts,
                cutoff_channel=gate.cutoff_channel,
                cutoff_mode=gate.cutoff_mode,
                history_df=t2m_hist,
            )
            for ad in suite.t2m_adapters:
                batch = ad.predict_from_frames(
                    t2m_query,
                    t2m_hist,
                    cycle_utc=init_ts,
                    cutoff_utc=t_cut,
                    cutoff_channel=gate.cutoff_channel,
                    cutoff_mode=gate.cutoff_mode,
                    snapshot_id=snap_id,
                    issued_utc=placeholder_iss,
                    degradation_report=t2m_deg,
                )
                if not batch.rows_df.empty:
                    out_rows.extend(batch.rows_df.to_dict("records"))
                audit["suites"][ad.model_tag] = {
                    **batch.diagnostics,
                    "skipped_reasons": dict(batch.skipped_reasons),
                    "quantiles_count": len(batch.quantiles_audit),
                }

        # 2. TP-0.8 Official Extrema Pair (`tp08_tmax_official`, `tp08_tmin_official`)
        if suite.extrema_pair is not None:
            domain_leads = EXTREMA_LEADS.get(int(init_ts.hour), ())
            req_ext_leads = (
                tuple(int(x) for x in tp08_extrema_leads) if tp08_extrema_leads is not None else domain_leads
            )
            ext_panel, ext_deg = build_tp08_extrema_panel(
                admitted,
                self.seed_bundle,
                cutoff_utc=t_cut,
                init_utc=init_ts,
                cutoff_channel=gate.cutoff_channel,
                cutoff_mode=gate.cutoff_mode,
                target_leads=req_ext_leads,
                live_forecasts_df=live_forecasts_df,
                live_obs_df=live_obs_df,
                lag_days=0,
            )
            tx_batch, tn_batch, phys_audit = suite.extrema_pair.predict_pair(
                ext_panel,
                cycle_utc=init_ts,
                cutoff_utc=t_cut,
                cutoff_channel=gate.cutoff_channel,
                cutoff_mode=gate.cutoff_mode,
                snapshot_id=snap_id,
                issued_utc=placeholder_iss,
                degradation_report=ext_deg,
            )
            for b in (tx_batch, tn_batch):
                if not b.rows_df.empty:
                    out_rows.extend(b.rows_df.to_dict("records"))
                audit["suites"][b.model_tag] = {
                    **b.diagnostics,
                    "skipped_reasons": dict(b.skipped_reasons),
                    "quantiles_count": len(b.quantiles_audit),
                }
            audit["extrema_physics"] = phys_audit

        # 3. TP-0.8 Wind10m (`tp08_wind10m`)
        if suite.wind_adapter is not None:
            w_leads = tuple(L for L in suite.wind_adapter.leads_hours if L in target_lead_set)
            if w_leads:
                w_panel, w_deg = build_tp08_wind_panel(
                    admitted_main,
                    self.seed_bundle,
                    cutoff_utc=t_cut,
                    init_utc=init_ts,
                    cutoff_channel=gate.cutoff_channel,
                    cutoff_mode=gate.cutoff_mode,
                    target_leads=w_leads,
                    live_forecasts_df=live_forecasts_df,
                    live_obs_df=live_obs_df,
                    lag_days=0,
                )
                w_batch = suite.wind_adapter.predict_from_panel(
                    w_panel,
                    cycle_utc=init_ts,
                    cutoff_utc=t_cut,
                    cutoff_channel=gate.cutoff_channel,
                    cutoff_mode=gate.cutoff_mode,
                    snapshot_id=snap_id,
                    issued_utc=placeholder_iss,
                    degradation_report=w_deg,
                )
                if not w_batch.rows_df.empty:
                    out_rows.extend(w_batch.rows_df.to_dict("records"))
                audit["suites"][w_batch.model_tag] = {
                    **w_batch.diagnostics,
                    "skipped_reasons": dict(w_batch.skipped_reasons),
                    "quantiles_count": len(w_batch.quantiles_audit),
                }

        return out_rows, audit

    def generate_shadow_frame(
        self,
        live_forecasts_df: pd.DataFrame,
        live_obs_df: pd.DataFrame | None,
        *,
        cycle_utc: pd.Timestamp | str,
        cutoff_channel: str,
        cutoff_mode: str,
        issued_utc: pd.Timestamp | str | None = None,
        target_leads: Sequence[int] = DEFAULT_LEADS_V2,
        extrema_leads: Sequence[int] = (24, 48, 72, 120, 168),
        tp08_extrema_leads: Sequence[int] | None = None,
    ) -> tuple[pd.DataFrame, CutoffGateResult, dict[str, Any]]:
        """Execute strict cutoff gate + multi-variable shadow inference in memory (before disk sealing)."""
        init_ts = to_utc_ns(cycle_utc)
        live_forecasts_df = canonicalize_live_models(live_forecasts_df)
        gate = apply_cutoff_gate(
            live_forecasts_df,
            init_utc=init_ts,
            cutoff_channel=cutoff_channel,
            cutoff_mode=cutoff_mode,
            require_full_ensemble_inventory=True,
        )
        t_cut = gate.cutoff_utc
        snap_id = build_snapshot_id(init_ts, gate.cutoff_channel, gate.cutoff_mode)
        admitted, wind_audit = clamp_wind_non_negative(gate.admitted_df)
        # B-SHADOW-R5-1: Exclude diagnostic-only spread rows explicitly BEFORE invoking any shadow-model builder.
        admitted_for_shadow = exclude_diagnostic_spread_rows(admitted)
        target_lead_set = {int(x) for x in target_leads}
        rows: list[dict[str, Any]] = []
        tp08_audit: dict[str, Any] = {}
        if not admitted_for_shadow.empty:
            # History builders see previous cycles outside the current cutoff gate, never diagnostic spread rows.
            live_for_shadow = exclude_diagnostic_spread_rows(
                live_forecasts_df.loc[complete_ensemble_inventory(live_forecasts_df)]
            )
            # Keep all admitted substeps for extrema, even outside the point forecast grid.
            admitted_main = admitted_for_shadow.loc[
                pd.to_numeric(admitted_for_shadow["forecast_lead_hours"]).astype(int).isin(target_lead_set)
            ].copy()
            rows, live_wide = self._generate_v21_rows(
                gate, snap_id, admitted_for_shadow, admitted_main, live_for_shadow, live_obs_df, target_lead_set, extrema_leads,
            )
            if self.tp08_adapters:
                tp08_rows, tp08_audit = self._generate_tp08_rows(
                    gate, admitted_for_shadow, admitted_main, live_wide, live_for_shadow, live_obs_df,
                    target_lead_set, tp08_extrema_leads,
                )
                rows.extend(tp08_rows)

        # Issue all suites together after prediction and joint physical constraints.
        shadow_df = pd.DataFrame.from_records(rows)
        iss_ts = to_utc_ns(issued_utc) if issued_utc is not None else utc_now().floor("s")
        if pd.isna(iss_ts) or iss_ts < t_cut:
            raise ValueError(
                f"issued_utc ({format_utc_iso(iss_ts)}) MUST be >= cutoff_utc ({format_utc_iso(t_cut)})"
            )
        prospective = gate.cutoff_mode == "prospective_strict"
        if prospective and issued_utc is None and iss_ts <= t_cut:
            raise ValueError("prospective_strict requires issued_utc > cutoff_utc")
        shadow_df["shadow_forecast_issued_utc"] = iss_ts
        shadow_df = normalize_shadow_forecasts_v2_df(shadow_df)
        expired_rows = 0
        expired_leads: list[int] = []
        if prospective and not shadow_df.empty:
            expired_mask = shadow_df["forecast_valid_time_utc"] <= iss_ts
            expired_rows = int(expired_mask.sum())
            expired_leads = sorted(int(x) for x in shadow_df.loc[expired_mask, "forecast_lead_hours"].unique())
            shadow_df = shadow_df.loc[~expired_mask].reset_index(drop=True)
        if not shadow_df.empty:
            shadow_df = shadow_df.sort_values(list(SHADOW_FORECASTS_V2_PK), kind="mergesort").reset_index(drop=True)

        diag = {
            "snapshot_id": snap_id,
            "issued_utc": iss_ts.isoformat().replace("+00:00", "Z"),
            "n_rows": len(shadow_df),
            "target_vars": sorted(set(shadow_df["target_var"].astype(str))),
            "model_tags": sorted(set(shadow_df["model_tag"].astype(str))),
            "leads_hours": sorted(int(x) for x in shadow_df["forecast_lead_hours"].unique()),
            "post_issued_expired_rows_dropped": expired_rows,
            "post_issued_expired_leads": expired_leads,
            "wind_audit": wind_audit,
            "tp08_audit": tp08_audit,
        }
        if admitted.empty:
            diag["note"] = "zero_admitted_models_at_cutoff"
        return shadow_df, gate, diag

    def _generate_v21_rows(
        self,
        gate: CutoffGateResult,
        snap_id: str,
        admitted: pd.DataFrame,
        admitted_main: pd.DataFrame,
        live_forecasts_df: pd.DataFrame,
        live_obs_df: pd.DataFrame | None,
        target_lead_set: set[int],
        extrema_leads: Sequence[int],
    ) -> tuple[list[dict[str, Any]], pd.DataFrame]:
        init_ts, t_cut = gate.cycle_utc, gate.cutoff_utc

        rows: list[dict[str, Any]] = []
        regime_map: dict[tuple[str, int], tuple[str, int]] = {}

        # ------------------------------------------------------------------
        # A. Build causal history & live_wide for ML + Fair-Cal + Legacy T2m
        # ------------------------------------------------------------------
        # Independently guard both the model input pivot and direct t2m/wind passthrough.
        admitted_main = admitted_main.loc[complete_ensemble_inventory(admitted_main)]
        admitted = admitted.loc[complete_ensemble_inventory(admitted)]
        raw_tp06_main = admitted_main.loc[
            admitted_main["model_name"].astype(str).isin(LIVE_RAW_TO_TP06_CODE.keys())
        ].copy()

        if len(raw_tp06_main) > 0:
            history_df = build_causal_history_df(
                self.seed_bundle,
                max_query_init_utc=init_ts,
                live_forecasts_df=live_forecasts_df,
                live_obs_df=live_obs_df,
                cutoff_mode=gate.cutoff_mode,
                include_v04_extras=False,
            )
            live_wide = build_live_scoring_wide(
                raw_tp06_main,
                self.seed_bundle,
                history_df,
                include_v04_extras=True,
            )
        else:
            history_df = pd.DataFrame()
            live_wide = pd.DataFrame()

        if len(live_wide) > 0:
            # Single-model calibrations use only their own temperature and the
            # shared weather inputs to the lapse prior. Pure temperature
            # baselines use no GFS weather fields.
            t2m_meta: dict[tuple[str, int, str], Arrival] = {}
            temperatures: dict[tuple[str, int], list[Arrival]] = {}
            gfs_weather: dict[tuple[str, int], list[Arrival]] = {}
            for _, rm in raw_tp06_main.iterrows():
                slot = (str(rm["station_id"]), int(rm["forecast_lead_hours"]))
                model = str(rm["model_name"])
                if np.isfinite(rm["forecast_t2m_c"]):
                    arrival = forecast_group_arrival(rm, "t2m")
                    t2m_meta[(*slot, model)] = arrival
                    temperatures.setdefault(slot, []).append(arrival)
                if model == "noaa_gfs":
                    weather = gfs_weather.setdefault(slot, [])
                    if np.isfinite(rm["fc_rh_pct"]) or np.isfinite(rm["fc_cloud_pct"]):
                        weather.append(forecast_group_arrival(rm, "aux"))
                    if np.isfinite(rm["fc_wind_ms"]):
                        weather.append(forecast_group_arrival(rm, "wind"))

            # Per-slot models_used & n_models_used across TP06 models
            slot_models_csv: list[str] = []
            slot_n_models: list[int] = []
            for i in range(len(live_wide)):
                used = [c for c in TP06_MODEL_ORDER if np.isfinite(live_wide[f"fc_{c}"].iat[i])]
                slot_models_csv.append(",".join(sorted(used)))
                slot_n_models.append(len(used))

            # 1. Legacy comparators (also gives canonical n_hist_unique_days & station_regime!)
            if self.legacy_bundle is not None:
                leg_out = self.legacy_bundle.predict_all(live_wide, history_df)
                n_hist_arr = leg_out["n_hist_unique_days"]
                reg_arr = leg_out["station_regime"]
            else:
                n_hist_arr = np.zeros(len(live_wide), dtype=np.int32)
                reg_arr = np.where(
                    [is_hard_cold_start_station(s) for s in live_wide["station_id"].astype(str)],
                    "new_cold_start",
                    "existing",
                )

            for i in range(len(live_wide)):
                regime_map[(str(live_wide["station_id"].iat[i]), int(live_wide["forecast_lead_hours"].iat[i]))] = (
                    str(reg_arr[i]),
                    int(n_hist_arr[i]),
                )

            def _emit_wide_series(
                model_tag: str,
                preds: np.ndarray,
                *,
                sha256: str,
                provenance_class: str,
                is_official: bool = False,
                domain_notes: Sequence[str] | str | None = None,
                override_models_csv: str | None = None,
                override_n_models: int | None = None,
                override_eff_col_model: str | Sequence[str] | None = None,
            ) -> None:
                override_models_tuple: tuple[str, ...] | None = None
                if isinstance(override_eff_col_model, str):
                    override_models_tuple = (override_eff_col_model,)
                elif override_eff_col_model is not None:
                    override_models_tuple = tuple(str(x) for x in override_eff_col_model)

                for i in range(len(live_wide)):
                    val = float(preds[i])
                    if not math.isfinite(val):
                        continue
                    sid = str(live_wide["station_id"].iat[i])
                    lh = int(live_wide["forecast_lead_hours"].iat[i])
                    vts = to_utc_ns(live_wide["forecast_valid_time"].iat[i])
                    dn = domain_notes[i] if isinstance(domain_notes, (list, tuple, np.ndarray, pd.Series)) else domain_notes
                    slot = (sid, lh)
                    if override_models_tuple is not None:
                        inputs = [t2m_meta[(*slot, m)] for m in override_models_tuple if (*slot, m) in t2m_meta]
                    else:
                        inputs = list(temperatures.get(slot, []))
                    if not inputs:
                        continue
                    if model_tag not in {"adapt_lapse", "fixed_cal"}:
                        inputs.extend(gfs_weather.get(slot, []))
                    eff_ts, up_ts, wc_ts, atier = combine_arrivals(inputs)
                    rows.append(
                        {
                            "station_id": sid,
                            "model_tag": model_tag,
                            "forecast_init_time_utc": init_ts,
                            "forecast_lead_hours": lh,
                            "cutoff_channel": gate.cutoff_channel,
                            "target_var": "t2m_c",
                            "cutoff_mode": gate.cutoff_mode,
                            "forecast_valid_time_utc": vts,
                            "cutoff_utc": t_cut,
                            "pred_value": val,
                            "pred_raw_unclamped": np.nan,
                            "wind_clamped": False,
                            "extrema_method": "instantaneous",
                            "is_official_agency": bool(is_official),
                            "provenance_class": provenance_class,
                            "station_regime": str(reg_arr[i]),
                            "model_artifact_sha256": sha256,
                            "routed_model": model_tag,
                            "n_models_used": int(override_n_models if override_n_models is not None else slot_n_models[i]),
                            "n_hist_unique_days": int(n_hist_arr[i]),
                            "models_used_csv": override_models_csv if override_models_csv is not None else slot_models_csv[i],
                            "max_input_effective_avail_utc": eff_ts,
                            "effective_avail_utc": eff_ts,
                            "upstream_last_modified_utc": up_ts,
                            "wall_clock_first_seen_utc": wc_ts,
                            "availability_tier": atier,
                            "snapshot_id": snap_id,
                            "domain_note": str(dn) if dn is not None else "in_domain",
                        }
                    )

            # 2. TP-0.7 Round 1 (`tp07_round1`)
            r1_out = self.tp07_adapter.predict(live_wide, history_df)
            _emit_wide_series(
                "tp07_round1",
                r1_out["y_hat"].to_numpy(dtype=np.float64),
                sha256=self.tp07_adapter.dual_head_bundle_sha256,
                provenance_class="tp07_frozen_dual_head",
                domain_notes=r1_out["domain_note"].tolist(),
            )

            # 3. TP-0.7 Extended Diurnal (`tp07_ext_t2m`)
            if self.tp07_ext_adapter is not None:
                ext_out = self.tp07_ext_adapter.predict(live_wide, history_df)
                _emit_wide_series(
                    "tp07_ext_t2m",
                    ext_out["y_hat"].to_numpy(dtype=np.float64),
                    sha256=self.tp07_ext_adapter.bundle_sha256,
                    provenance_class="tp07_ext_t2m_diurnal_dual_head",
                    domain_notes=ext_out["domain_note"].tolist(),
                )

            # 4. Fair Calibrated Single-Model Baselines (`fair_cal_*` + `fair_cal_diurnal_*`)
            fc_out = self.fair_cal_adapter.predict(live_wide, history_df)
            big3_raw_models: tuple[str, ...] = ("ecmwf_aifs_single", "ecmwf_ifs_hres", "noaa_gfs")
            fc_spec_map: list[tuple[str, str | tuple[str, ...], str, int]] = [
                ("fair_cal_aifs", "ecmwf_aifs_single", "AIFS", 1),
                ("fair_cal_ifs", "ecmwf_ifs_hres", "IFS", 1),
                ("fair_cal_gfs", "noaa_gfs", "GFS", 1),
                ("fair_cal_eqw_big3", big3_raw_models, "AIFS,GFS,IFS", 3),
            ]
            for tag, raw_m, m_csv, n_m in fc_spec_map:
                if tag in fc_out.columns:
                    _emit_wide_series(
                        tag,
                        fc_out[tag].to_numpy(dtype=np.float64),
                        sha256=self.fair_cal_adapter.prior_sha256,
                        provenance_class="fair_cal_single_model_t3a" if n_m == 1 else "fair_cal_zero_ml_bridge_t4a",
                        domain_notes="separate_valid_hours_ewma21d_lag14d",
                        override_models_csv=m_csv,
                        override_n_models=n_m,
                        override_eff_col_model=raw_m,
                    )

            if self.fair_cal_adapter.diurnal_prior_sha256 is not None:
                diurnal_spec_map: list[tuple[str, str | tuple[str, ...], str, int]] = [
                    ("fair_cal_diurnal_aifs", "ecmwf_aifs_single", "AIFS", 1),
                    ("fair_cal_diurnal_ifs", "ecmwf_ifs_hres", "IFS", 1),
                    ("fair_cal_diurnal_gfs", "noaa_gfs", "GFS", 1),
                    ("fair_cal_diurnal_eqw_big3", big3_raw_models, "AIFS,GFS,IFS", 3),
                ]
                for base_tag, raw_m, m_csv, n_m in diurnal_spec_map:
                    if base_tag in fc_out.columns:
                        _emit_wide_series(
                            base_tag,
                            fc_out[base_tag].to_numpy(dtype=np.float64),
                            sha256=self.fair_cal_adapter.diurnal_prior_sha256,
                            provenance_class="fair_cal_diurnal_single_model_t3a" if n_m == 1 else "fair_cal_diurnal_zero_ml_bridge_t4a",
                            domain_notes="diurnal_prior_separate_vh_ewma21d_lag14d",
                            override_models_csv=m_csv,
                            override_n_models=n_m,
                            override_eff_col_model=raw_m,
                        )

            # 5. Legacy comparators (`adapt_lapse`, `fixed_cal`, `tp06_d100`, `v04_legacy`)
            if self.legacy_bundle is not None:
                vhs = live_wide["forecast_valid_time"].dt.hour.to_numpy(dtype=np.int32)
                d_notes_00z = np.where(vhs == 0, "in_domain_00z", "outside_00z_training_domain").tolist()
                _emit_wide_series(
                    "adapt_lapse",
                    leg_out["adapt_lapse"],
                    sha256=self.legacy_bundle.adapt_lapse_sha256,
                    provenance_class="physics_adaptive_lapse_prior",
                    domain_notes="zero_history_physics_prior",
                )
                _emit_wide_series(
                    "fixed_cal",
                    leg_out["fixed_cal"],
                    sha256=self.legacy_bundle.fixed_cal_sha256,
                    provenance_class="legacy_fixed_cal_120d",
                    domain_notes="separate_valid_hours_120d_lag14d",
                )
                if self.legacy_bundle.d100_sha256 is not None:
                    _emit_wide_series(
                        "tp06_d100",
                        leg_out["tp06_d100"],
                        sha256=self.legacy_bundle.d100_sha256,
                        provenance_class="tp06_frozen_lgbm_existing_only",
                        domain_notes=d_notes_00z,
                    )
                if self.legacy_bundle.v04_sha256 is not None:
                    _emit_wide_series(
                        "v04_legacy",
                        leg_out["v04_legacy"],
                        sha256=self.legacy_bundle.v04_sha256,
                        provenance_class="tp04_frozen_neural_solar_fixed",
                        domain_notes="fixed_non_00z_solar_hour_angle",
                    )

        # ------------------------------------------------------------------
        # B. Direct Passthrough (`t2m_c` & Clamped `wind10m_ms`) for Official PP, Raw NWP & Segregated Class-4
        # ------------------------------------------------------------------
        for _, r in admitted_main.iterrows():
            mname = str(r["model_name"])
            if bool(r.get("is_spread", False)):
                # NEVER emit NAEFS spread (`naefs_bc_gespr`) as a point forecast!
                continue
            spec = LIVE_MODEL_TO_SHADOW_TAG.get(mname)
            if spec is None:
                continue
            mtag, is_off, prov = spec
            sid = str(r["station_id"])
            lh = int(r["forecast_lead_hours"])
            vts = to_utc_ns(r["forecast_valid_time_utc"])
            reg_str, nh_days = regime_map.get(
                (sid, lh),
                ("new_cold_start" if is_hard_cold_start_station(sid) else "existing", 0),
            )
            d_note = "segregated_class4_third_party_dem" if not is_off else "official_direct"

            # t2m_c
            eff_ts, up_ts, wc_ts, atier = forecast_group_arrival(r, "t2m")
            t2v = pd.to_numeric(r.get("forecast_t2m_c"), errors="coerce")
            if pd.notna(t2v) and math.isfinite(float(t2v)):
                rows.append(
                    {
                        "station_id": sid,
                        "model_tag": mtag,
                        "forecast_init_time_utc": init_ts,
                        "forecast_lead_hours": lh,
                        "cutoff_channel": gate.cutoff_channel,
                        "target_var": "t2m_c",
                        "cutoff_mode": gate.cutoff_mode,
                        "forecast_valid_time_utc": vts,
                        "cutoff_utc": t_cut,
                        "pred_value": float(t2v),
                        "pred_raw_unclamped": np.nan,
                        "wind_clamped": False,
                        "extrema_method": "instantaneous",
                        "is_official_agency": bool(is_off),
                        "provenance_class": prov,
                        "station_regime": reg_str,
                        "model_artifact_sha256": self._passthrough_sha(mtag, "t2m_c"),
                        "routed_model": mtag,
                        "n_models_used": 1,
                        "n_hist_unique_days": int(nh_days),
                        "models_used_csv": mname,
                        "max_input_effective_avail_utc": eff_ts,
                        "effective_avail_utc": eff_ts,
                        "upstream_last_modified_utc": up_ts,
                        "wall_clock_first_seen_utc": wc_ts,
                        "availability_tier": atier,
                        "snapshot_id": snap_id,
                        "domain_note": d_note,
                    }
                )

            # wind10m_ms (universally clamped >= 0.0 m/s!)
            eff_ts, up_ts, wc_ts, atier = forecast_group_arrival(r, "wind")
            wv = pd.to_numeric(r.get("fc_wind_ms"), errors="coerce")
            w_raw = pd.to_numeric(r.get("fc_wind_raw_ms"), errors="coerce")
            if pd.notna(wv) and math.isfinite(float(wv)):
                raw_f = float(w_raw) if (pd.notna(w_raw) and math.isfinite(float(w_raw))) else float(wv)
                clamped_f = max(0.0, raw_f)
                rows.append(
                    {
                        "station_id": sid,
                        "model_tag": mtag,
                        "forecast_init_time_utc": init_ts,
                        "forecast_lead_hours": lh,
                        "cutoff_channel": gate.cutoff_channel,
                        "target_var": "wind10m_ms",
                        "cutoff_mode": gate.cutoff_mode,
                        "forecast_valid_time_utc": vts,
                        "cutoff_utc": t_cut,
                        "pred_value": clamped_f,
                        "pred_raw_unclamped": raw_f,
                        "wind_clamped": bool(raw_f < 0.0),
                        "extrema_method": "instantaneous",
                        "is_official_agency": bool(is_off),
                        "provenance_class": prov,
                        "station_regime": reg_str,
                        "model_artifact_sha256": self._passthrough_sha(mtag, "wind10m_ms"),
                        "routed_model": mtag,
                        "n_models_used": 1,
                        "n_hist_unique_days": int(nh_days),
                        "models_used_csv": mname,
                        "max_input_effective_avail_utc": eff_ts,
                        "effective_avail_utc": eff_ts,
                        "upstream_last_modified_utc": up_ts,
                        "wall_clock_first_seen_utc": wc_ts,
                        "availability_tier": atier,
                        "snapshot_id": snap_id,
                        "domain_note": d_note,
                    }
                )

        # Zero-ML `eqw_big3` wind consensus (mean of clamped AIFS, IFS, GFS when all 3 available)
        big3_wind_sub = admitted_main.loc[
            admitted_main["model_name"].astype(str).isin({"ecmwf_aifs_single", "ecmwf_ifs_hres", "noaa_gfs"})
            & admitted_main["fc_wind_ms"].notna()
        ].copy()
        if len(big3_wind_sub) > 0:
            big3_wind_meta: dict[
                tuple[str, int, str], list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, str | None]]
            ] = {}
            for _, wr in big3_wind_sub.iterrows():
                big3_wind_meta.setdefault(
                    (str(wr["station_id"]), int(wr["forecast_lead_hours"]), str(wr["model_name"])), []
                ).append(forecast_group_arrival(wr, "wind"))
            piv_w = big3_wind_sub.pivot_table(
                index=["station_id", "forecast_lead_hours", "forecast_valid_time_utc"],
                columns="model_name",
                values="fc_wind_ms",
                aggfunc="first",
            )
            if all(m in piv_w.columns for m in ("ecmwf_aifs_single", "ecmwf_ifs_hres", "noaa_gfs")):
                for key_idx, wrow in piv_w.iterrows():
                    vals = [float(wrow["ecmwf_aifs_single"]), float(wrow["ecmwf_ifs_hres"]), float(wrow["noaa_gfs"])]
                    if all(math.isfinite(x) for x in vals):
                        sid, lh, vts = str(key_idx[0]), int(key_idx[1]), to_utc_ns(key_idx[2])
                        w_mean = max(0.0, float(np.mean(vals)))
                        b_items: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, str | None]] = []
                        for bm in ("ecmwf_aifs_single", "ecmwf_ifs_hres", "noaa_gfs"):
                            b_items.extend(big3_wind_meta.get((sid, lh, bm), []))
                        eff_ts, up_ts, wc_ts, atier = combine_arrivals(b_items)
                        reg_str, nh_days = regime_map.get(
                            (sid, lh),
                            ("new_cold_start" if is_hard_cold_start_station(sid) else "existing", 0),
                        )
                        rows.append(
                            {
                                "station_id": sid,
                                "model_tag": "eqw_big3_wind",
                                "forecast_init_time_utc": init_ts,
                                "forecast_lead_hours": lh,
                                "cutoff_channel": gate.cutoff_channel,
                                "target_var": "wind10m_ms",
                                "cutoff_mode": gate.cutoff_mode,
                                "forecast_valid_time_utc": vts,
                                "cutoff_utc": t_cut,
                                "pred_value": w_mean,
                                "pred_raw_unclamped": w_mean,
                                "wind_clamped": False,
                                "extrema_method": "instantaneous",
                                "is_official_agency": False,
                                "provenance_class": "zero_ml_wind_consensus",
                                "station_regime": reg_str,
                                "model_artifact_sha256": self._passthrough_sha("eqw_big3_wind", "wind10m_ms"),
                                "routed_model": "eqw_big3_wind",
                                "n_models_used": 3,
                                "n_hist_unique_days": int(nh_days),
                                "models_used_csv": "ecmwf_aifs_single,ecmwf_ifs_hres,noaa_gfs",
                                "max_input_effective_avail_utc": eff_ts,
                                "effective_avail_utc": eff_ts,
                                "upstream_last_modified_utc": up_ts,
                                "wall_clock_first_seen_utc": wc_ts,
                                "availability_tier": atier,
                                "snapshot_id": snap_id,
                                "domain_note": "zero_ml_big3_wind_consensus",
                            }
                        )

        # ------------------------------------------------------------------
        # C. 24-Hour Forecast Extrema (`tmax_24h_c`, `tmin_24h_c`, strictly `lead_h >= 24`)
        # ------------------------------------------------------------------
        # Honor caller-requested extrema_leads (including 12Z UTC day-end 36/60/84h comparators)
        # independently of the instantaneous t2m/wind target_lead_set.
        ext_targets = sorted({int(L) for L in extrema_leads if int(L) >= 24})
        if ext_targets:
            ext_df = aggregate_24h_forecast_extrema(
                admitted, target_leads=ext_targets, include_arrival_components=True
            )
            for _, er in ext_df.iterrows():
                mname = str(er["model_name"])
                spec = LIVE_MODEL_TO_SHADOW_TAG.get(mname)
                if spec is None:
                    continue
                mtag, is_off, prov = spec
                sid = str(er["station_id"])
                lh = int(er["forecast_lead_hours"])
                vts = to_utc_ns(er["forecast_valid_time_utc"])
                emeth = str(er["extrema_method"])
                eff_ts = er["max_input_effective_avail_utc"]
                up_ts, wc_ts = er["upstream_last_modified_utc"], er["wall_clock_first_seen_utc"]
                atier = er["availability_tier"]
                reg_str, nh_days = regime_map.get(
                    (sid, lh),
                    ("new_cold_start" if is_hard_cold_start_station(sid) else "existing", 0),
                )
                for tvar, col_n in (("tmax_24h_c", "fc_tmax_24h_c"), ("tmin_24h_c", "fc_tmin_24h_c")):
                    val = float(er[col_n])
                    if not math.isfinite(val):
                        continue
                    rows.append(
                        {
                            "station_id": sid,
                            "model_tag": mtag,
                            "forecast_init_time_utc": init_ts,
                            "forecast_lead_hours": lh,
                            "cutoff_channel": gate.cutoff_channel,
                            "target_var": tvar,
                            "cutoff_mode": gate.cutoff_mode,
                            "forecast_valid_time_utc": vts,
                            "cutoff_utc": t_cut,
                            "pred_value": val,
                            "pred_raw_unclamped": np.nan,
                            "wind_clamped": False,
                            "extrema_method": emeth,
                            "is_official_agency": bool(is_off),
                            "provenance_class": prov,
                            "station_regime": reg_str,
                            "model_artifact_sha256": self._passthrough_sha(mtag, tvar),
                            "routed_model": mtag,
                            "n_models_used": 1,
                            "n_hist_unique_days": int(nh_days),
                            "models_used_csv": mname,
                            "max_input_effective_avail_utc": eff_ts,
                            "effective_avail_utc": eff_ts,
                            "upstream_last_modified_utc": up_ts,
                            "wall_clock_first_seen_utc": wc_ts,
                            "availability_tier": atier,
                            "snapshot_id": snap_id,
                            "domain_note": f"24h_extrema_{emeth}",
                        }
                    )

        return rows, live_wide

    def seal_cutoff(
        self,
        live_forecasts_df: pd.DataFrame | None,
        live_obs_df: pd.DataFrame | None,
        *,
        cycle_utc: pd.Timestamp | str,
        cutoff_channel: str,
        cutoff_mode: str,
        issued_utc: pd.Timestamp | str | None = None,
        target_leads: Sequence[int] = DEFAULT_LEADS_V2,
        extrema_leads: Sequence[int] = (24, 48, 72, 120, 168),
        append_consolidated: bool = True,
        tp08_extrema_leads: Sequence[int] | None = None,
        input_commit: str | None = None,
        input_live_forecasts_sha256: str | None = None,
        require_live_input_for_prospective: bool = False,
        v2_start_seq: int | None = None,
        trusted_anchor: tuple[int, str] | None = None,
        trusted_checkpoint: Mapping[str, Any] | Path | str | None = None,
        require_git_ancestry: bool = False,
        write_audit_sidecar: bool = True,
    ) -> dict[str, Any]:
        """Idempotently seal a `(cycle_utc, cutoff_channel, cutoff_mode)` cutoff into immutable snapshot + hash chain!"""
        init_ts = to_utc_ns(cycle_utc)
        snap_id = build_snapshot_id(init_ts, cutoff_channel, cutoff_mode)
        expected_bundles = self.registry.ledger_bundle_map() if self.registry is not None else None
        expected_reg_sha = self.registry.registry_sha256() if self.registry is not None else None
        effective_v2_start_seq = v2_start_seq
        if trusted_checkpoint is not None:
            try:
                parsed_cp = load_trusted_checkpoint(trusted_checkpoint)
            except (OSError, ValueError, TypeError, RecursionError) as exc:
                raise LedgerIntegrityError(f"Invalid trusted checkpoint: {exc}") from exc
            if "v2_start_seq" in parsed_cp:
                cp_v2 = parsed_cp["v2_start_seq"]
                if effective_v2_start_seq is None:
                    effective_v2_start_seq = cp_v2
                elif effective_v2_start_seq != cp_v2:
                    raise LedgerIntegrityError(
                        f"v2_start_seq={effective_v2_start_seq} conflicts with trusted checkpoint v2_start_seq={cp_v2}"
                    )

        with ledger_write_lock(self.paths.ledger_path):
            root = self.paths.artifacts_dir
            if (root / ".git").exists() or require_git_ancestry or input_commit is not None or (
                trusted_checkpoint is not None and cutoff_mode.strip().lower() == "prospective_strict"
            ):
                try:
                    head = verify_ledger_git_ancestry(root, trusted_checkpoint, input_commit=input_commit,
                                                      require_git=require_git_ancestry)
                    if not head:
                        raise ValueError("Sealing a trusted forecast requires a Git worktree")
                    raw, digest = read_committed_forecasts(root, head, input_live_forecasts_sha256)
                except (OSError, ValueError) as exc:
                    raise LedgerIntegrityError(str(exc)) from exc
                committed = pd.read_parquet(io.BytesIO(raw))
                if live_forecasts_df is not None and not committed.equals(live_forecasts_df):
                    raise LedgerIntegrityError("Inference frame differs from committed forecasts")
                live_forecasts_df = committed
                input_commit, input_live_forecasts_sha256 = head, digest
                if not write_audit_sidecar:
                    raise LedgerIntegrityError("Git sealing requires an audit sidecar")
            if live_forecasts_df is None:
                raise LedgerIntegrityError("Missing forecast input")
            if require_live_input_for_prospective and cutoff_mode.strip().lower() == "prospective_strict" and not len(live_forecasts_df):
                raise RuntimeError("Refusing to forge L7 empty snapshot when live_forecasts_df is completely empty (harvest missing)")
            # Check the trusted prefix even on a retry that will return an existing entry.
            chain = verify_ledger_chain(
                self.paths.ledger_path,
                base_dir=self.paths.artifacts_dir,
                verify_parquet_contents=False,
                raise_on_error=True,
                v2_start_seq=effective_v2_start_seq,
                trusted_anchor=trusted_anchor,
                trusted_checkpoint=trusted_checkpoint,
                require_git_ancestry=require_git_ancestry,
                input_commit=input_commit,
                expected_registered_bundles=expected_bundles,
                expected_registry_sha256=expected_reg_sha,
            )
            existing_ent = next((e for e in chain.entries if e["snapshot_id"] == snap_id), None)
            if existing_ent is not None:
                reconciled: dict[str, bool] = {"audit_sidecar": False, "consolidated_shadow": False}
                audit_path = self.paths.snapshots_dir / f"{snap_id}.audit.json"
                if write_audit_sidecar:
                    if audit_path.is_symlink():
                        raise SnapshotImmutabilityError(f"Refusing symlink in audit path for {audit_path.name}")
                    if not audit_path.exists():
                        _write_audit_sidecar(audit_path, {
                            "snapshot_id": existing_ent["snapshot_id"],
                            "snapshot_sha256": existing_ent["snapshot_sha256"],
                            "issued_utc": existing_ent["issued_utc"],
                            "input_commit": existing_ent.get("input_commit"),
                            "input_live_forecasts_sha256": existing_ent.get("input_live_forecasts_sha256"),
                            "registry_sha256": expected_reg_sha,
                            "reconciled_from_ledger": True,
                            "tp08_audit": {},
                            "post_issued_expired_rows_dropped": None,
                            "post_issued_expired_leads": [],
                            "wind_audit": {},
                        })
                        reconciled["audit_sidecar"] = True
                if append_consolidated:
                    snap_path = (self.paths.artifacts_dir / existing_ent["snapshot_relpath"]).resolve()
                    existing_df = (
                        pd.read_parquet(snap_path)
                        if int(existing_ent["snapshot_rows"]) > 0
                        else empty_df_for_schema(SHADOW_FORECASTS_V2_SCHEMA)
                    )
                    _, cons_info = append_shadow_forecasts_v2(existing_df, self.paths.shadow_forecasts_path)
                    reconciled["consolidated_shadow"] = bool(cons_info.get("added_rows", 0) > 0)
                return {
                    "status": "already_sealed_immutable",
                    "ledger_entry": existing_ent,
                    "snapshot_sha256": existing_ent["snapshot_sha256"],
                    "snapshot_relpath": existing_ent["snapshot_relpath"],
                    "reconciled": reconciled,
                }

            if effective_v2_start_seq is not None and (chain.n_entries >= effective_v2_start_seq) != (self.registry is not None):
                raise LedgerIntegrityError("Registry availability conflicts with v2_start_seq")
            if chain.v2_count and self.registry is None:
                raise LedgerIntegrityError("A registry is required to append to a v2 ledger")
            shadow_df, gate, diag = self.generate_shadow_frame(
                live_forecasts_df,
                live_obs_df,
                cycle_utc=init_ts,
                cutoff_channel=cutoff_channel,
                cutoff_mode=cutoff_mode,
                issued_utc=issued_utc,
                target_leads=target_leads,
                extrema_leads=extrema_leads,
                tp08_extrema_leads=tp08_extrema_leads,
            )
            iss_ts = to_utc_ns(diag["issued_utc"] if issued_utc is None else issued_utc)
            if chain.entries and iss_ts < to_utc_ns(chain.entries[-1]["issued_utc"]):
                raise LedgerIntegrityError(f"Refusing non-monotonic issued_utc ({iss_ts})")
            if gate.cutoff_mode == "prospective_strict" and self.registry is not None and iss_ts <= gate.cutoff_utc:
                raise ValueError("v2 prospective_strict requires issued_utc > cutoff_utc")
            if shadow_df.empty and (
                gate.cutoff_mode != "prospective_strict" or gate.models_included
                or not gate.models_excluded_cutoff or iss_ts <= gate.cutoff_utc
                or bool(gate.models_missing_other)
            ):
                raise RuntimeError("Refusing illegal L7 empty snapshot without an exclusively cutoff-excluded harvest")

            # Atomic pre-flight check: reject any consolidated shadow PK conflict BEFORE writing
            # an immutable snapshot file or appending to ledger_chain.jsonl (zero dangling artifacts!)
            if append_consolidated and len(shadow_df) > 0:
                validate_shadow_append_no_conflict(shadow_df, self.paths.shadow_forecasts_path)

            audit_path = self.paths.snapshots_dir / f"{snap_id}.audit.json"
            if write_audit_sidecar and (audit_path.is_symlink() or audit_path.exists()):
                raise SnapshotImmutabilityError(f"Refusing to overwrite audit sidecar {audit_path}")

            snap_res: SnapshotWriteResult = write_immutable_snapshot(
                shadow_df,
                self.paths.snapshots_dir,
                cycle_utc=init_ts,
                cutoff_channel=gate.cutoff_channel,
                cutoff_mode=gate.cutoff_mode,
            )

            wrote_audit = False
            try:
                if write_audit_sidecar:
                    _write_audit_sidecar(audit_path, {
                        "snapshot_id": snap_res.snapshot_id,
                        "snapshot_sha256": snap_res.sha256,
                        "issued_utc": iss_ts.isoformat().replace("+00:00", "Z") if self.registry is not None else format_utc_iso(iss_ts),
                        "input_commit": input_commit,
                        "input_live_forecasts_sha256": input_live_forecasts_sha256,
                        "registry_sha256": expected_reg_sha,
                        "tp08_audit": diag["tp08_audit"],
                        "post_issued_expired_rows_dropped": diag["post_issued_expired_rows_dropped"],
                        "post_issued_expired_leads": diag["post_issued_expired_leads"],
                        "wind_audit": diag["wind_audit"],
                    })
                    wrote_audit = True
                entry, appended = append_ledger_entry(
                    self.paths.ledger_path,
                    snapshot_result=snap_res,
                    cycle_utc=init_ts,
                    cutoff_channel=gate.cutoff_channel,
                    cutoff_mode=gate.cutoff_mode,
                    issued_utc=iss_ts,
                    models_included=gate.models_included,
                    models_excluded_cutoff=gate.models_excluded_cutoff,
                    models_missing_other=gate.models_missing_other,
                    models_partially_excluded_cutoff=gate.models_partially_excluded_cutoff,
                    target_vars=diag["target_vars"],
                    leads_hours=diag["leads_hours"],
                    tp07_bundle_sha256=self.tp07_adapter.dir_bundle_sha256,
                    tp07_dual_head_bundle_sha256=self.tp07_adapter.dual_head_bundle_sha256,
                    tp07_ext_t2m_bundle_sha256=(
                        self.tp07_ext_adapter.bundle_sha256 if self.tp07_ext_adapter is not None else None
                    ),
                    registered_model_bundles_sha256=expected_bundles,
                    expected_registered_bundles=expected_bundles,
                    expected_registry_sha256=expected_reg_sha,
                    v2_start_seq=effective_v2_start_seq,
                    trusted_anchor=trusted_anchor,
                    trusted_checkpoint=trusted_checkpoint,
                    require_git_ancestry=require_git_ancestry,
                    input_commit=input_commit,
                    input_live_forecasts_sha256=input_live_forecasts_sha256,
                    base_dir=self.paths.artifacts_dir,
                )
            except Exception:
                if wrote_audit:
                    audit_path.unlink(missing_ok=True)
                if not snap_res.already_existed:
                    snap_res.path.unlink(missing_ok=True)
                raise

            cons_info: dict[str, Any] | None = None
            if append_consolidated:
                _, cons_info = append_shadow_forecasts_v2(shadow_df, self.paths.shadow_forecasts_path)

            return {
                "status": "sealed" if appended else "already_sealed_immutable",
                "snapshot": snap_res.to_dict(),
                "ledger_entry": entry,
                "cutoff_gate": gate.to_summary_dict(),
                "diagnostics": diag,
                "consolidated_shadow": cons_info,
            }
