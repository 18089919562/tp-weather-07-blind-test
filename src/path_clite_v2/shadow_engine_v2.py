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

import hashlib
import math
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
from path_clite_v2.cutoff import CutoffGateResult, apply_cutoff_gate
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
    is_cutoff_already_sealed,
    write_immutable_snapshot,
)
from path_clite_v2.schemas import (
    Arrival,
    DEFAULT_LEADS_V2,
    FROZEN_TP07_DIR_BUNDLE_SHA256,
    FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
    FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    SHADOW_FORECASTS_V2_PK,
    SHADOW_FORECASTS_V2_SCHEMA,
    PathConfig,
    append_shadow_forecasts_v2,
    combine_arrivals,
    empty_df_for_schema,
    forecast_group_arrival,
    format_utc_iso,
    is_hard_cold_start_station,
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


class ShadowEngineV2:
    """Hardened Path C-Lite v2 Shadow Engine sealing immutable snapshots into cryptographic hash-chain ledger."""

    def __init__(
        self,
        *,
        paths: PathConfig | None = None,
        seed_bundle: SeedBundle | None = None,
        enable_ext_t2m: bool = True,
        enable_legacy_comparators: bool = True,
        num_threads: int = 2,
    ) -> None:
        self.paths = paths or resolve_paths()
        self.num_threads = max(1, min(int(num_threads), 2))
        self.seed_bundle = seed_bundle or load_seed_bundle(self.paths.seed_dir, verify_sha256=True)

        self.tp07_adapter = TP07ShadowAdapter(
            self.paths.tp07_round1_dir,
            model_tag="tp07_round1",
            num_threads=self.num_threads,
        )

        self.tp07_ext_adapter: TP07ExtT2mShadowAdapter | None = None
        if enable_ext_t2m and (self.paths.tp07_ext_t2m_dir / "manifest.json").is_file():
            self.tp07_ext_adapter = TP07ExtT2mShadowAdapter(
                self.paths.tp07_ext_t2m_dir,
                model_tag="tp07_ext_t2m",
                num_threads=self.num_threads,
            )

        diurnal_prior_p = self.paths.tp07_ext_t2m_dir / "prior" / "diurnal_adaptive_lapse.json"
        self.fair_cal_adapter = FairCalSingleModelAdapter(
            prior_path=self.paths.tp07_round1_dir / "prior" / "adaptive_lapse.json",
            diurnal_prior_path=diurnal_prior_p if diurnal_prior_p.is_file() else None,
        )

        self.legacy_bundle: LegacyComparatorBundle | None = None
        if enable_legacy_comparators:
            self.legacy_bundle = LegacyComparatorBundle(
                self.paths.tp06_outputs_dir,
                num_threads=self.num_threads,
            )

        self._passthrough_sha_cache: dict[str, str] = {}

    def _passthrough_sha(self, model_tag: str, target_var: str) -> str:
        key = f"{model_tag}:{target_var}"
        if key not in self._passthrough_sha_cache:
            self._passthrough_sha_cache[key] = canonical_spec_sha256(
                {"adapter": "passthrough_v2", "model_tag": model_tag, "target_var": target_var}
            )
        return self._passthrough_sha_cache[key]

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
    ) -> tuple[pd.DataFrame, CutoffGateResult, dict[str, Any]]:
        """Execute strict cutoff gate + multi-variable shadow inference in memory (before disk sealing)."""
        init_ts = to_utc_ns(cycle_utc)
        gate = apply_cutoff_gate(
            live_forecasts_df,
            init_utc=init_ts,
            cutoff_channel=cutoff_channel,
            cutoff_mode=cutoff_mode,
        )
        t_cut = gate.cutoff_utc
        iss_ts = to_utc_ns(issued_utc) if issued_utc is not None else utc_now()
        if iss_ts < t_cut:
            raise ValueError(
                f"issued_utc ({format_utc_iso(iss_ts)}) MUST be >= cutoff_utc ({format_utc_iso(t_cut)})"
            )

        snap_id = build_snapshot_id(init_ts, gate.cutoff_channel, gate.cutoff_mode)
        admitted = gate.admitted_df
        target_lead_set = {int(x) for x in target_leads}

        if len(admitted) == 0:
            empty = empty_df_for_schema(SHADOW_FORECASTS_V2_SCHEMA)
            return empty, gate, {
                "snapshot_id": snap_id,
                "issued_utc": format_utc_iso(iss_ts),
                "n_rows": 0,
                "target_vars": [],
                "model_tags": [],
                "leads_hours": [],
                "wind_audit": {"wind_clipped_count": 0, "min_raw_wind_ms": None, "post_clamp_min_wind_ms": None, "clipped_by_model": {}},
                "note": "zero_admitted_models_at_cutoff",
            }

        # Clamp admitted wind universally and record audit metadata
        admitted, wind_audit = clamp_wind_non_negative(admitted)

        # Restrict point outputs (`t2m_c`, `wind10m_ms`) strictly to requested `target_leads`,
        # while keeping ALL admitted sub-steps available for 24h extrema aggregation!
        admitted_main = admitted.loc[
            pd.to_numeric(admitted["forecast_lead_hours"]).astype(int).isin(target_lead_set)
        ].copy()

        rows: list[dict[str, Any]] = []
        regime_map: dict[tuple[str, int], tuple[str, int]] = {}

        # ------------------------------------------------------------------
        # A. Build causal history & live_wide for ML + Fair-Cal + Legacy T2m
        # ------------------------------------------------------------------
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
                            "shadow_forecast_issued_utc": iss_ts,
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
                        "shadow_forecast_issued_utc": iss_ts,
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
                        "shadow_forecast_issued_utc": iss_ts,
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
                                "shadow_forecast_issued_utc": iss_ts,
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
        ext_targets = sorted({int(L) for L in extrema_leads if int(L) >= 24 and int(L) in target_lead_set})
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
                            "shadow_forecast_issued_utc": iss_ts,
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

        shadow_df = normalize_shadow_forecasts_v2_df(pd.DataFrame(rows)) if rows else empty_df_for_schema(SHADOW_FORECASTS_V2_SCHEMA)
        if len(shadow_df) > 0:
            shadow_df = shadow_df.sort_values(list(SHADOW_FORECASTS_V2_PK), kind="mergesort").reset_index(drop=True)

        diag = {
            "snapshot_id": snap_id,
            "issued_utc": format_utc_iso(iss_ts),
            "n_rows": int(len(shadow_df)),
            "target_vars": sorted(set(shadow_df["target_var"].astype(str))) if len(shadow_df) else [],
            "model_tags": sorted(set(shadow_df["model_tag"].astype(str))) if len(shadow_df) else [],
            "leads_hours": sorted(int(x) for x in shadow_df["forecast_lead_hours"].unique()) if len(shadow_df) else [],
            "wind_audit": wind_audit,
        }
        return shadow_df, gate, diag

    def seal_cutoff(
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
        append_consolidated: bool = True,
    ) -> dict[str, Any]:
        """Idempotently seal a `(cycle_utc, cutoff_channel, cutoff_mode)` cutoff into immutable snapshot + hash chain!"""
        init_ts = to_utc_ns(cycle_utc)
        existing_ent = is_cutoff_already_sealed(
            self.paths.ledger_path,
            cycle_utc=init_ts,
            cutoff_channel=cutoff_channel,
            cutoff_mode=cutoff_mode,
            base_dir=self.paths.artifacts_dir,
        )
        if existing_ent is not None:
            return {
                "status": "already_sealed_immutable",
                "ledger_entry": existing_ent,
                "snapshot_sha256": existing_ent["snapshot_sha256"],
                "snapshot_relpath": existing_ent["snapshot_relpath"],
            }

        iss_ts = to_utc_ns(issued_utc) if issued_utc is not None else utc_now()
        shadow_df, gate, diag = self.generate_shadow_frame(
            live_forecasts_df,
            live_obs_df,
            cycle_utc=init_ts,
            cutoff_channel=cutoff_channel,
            cutoff_mode=cutoff_mode,
            issued_utc=iss_ts,
            target_leads=target_leads,
            extrema_leads=extrema_leads,
        )

        # Atomic pre-flight check: reject any consolidated shadow PK conflict BEFORE writing
        # an immutable snapshot file or appending to ledger_chain.jsonl (zero dangling artifacts!)
        if append_consolidated and len(shadow_df) > 0:
            validate_shadow_append_no_conflict(shadow_df, self.paths.shadow_forecasts_path)

        snap_res: SnapshotWriteResult = write_immutable_snapshot(
            shadow_df,
            self.paths.snapshots_dir,
            cycle_utc=init_ts,
            cutoff_channel=gate.cutoff_channel,
            cutoff_mode=gate.cutoff_mode,
        )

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
            base_dir=self.paths.artifacts_dir,
        )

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
