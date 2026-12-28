"""In-memory inference for the six frozen lag-zero TP-0.8 shadow forecasts."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from tp08_extvars import tmax_tmin_model as extrema
from tp08_extvars import wind_model as wind
from tp08_extvars.pk_contract import OOFConformalQuantileCalibrator
from tp08_extvars.tmax_tmin_prior import (
    PureNWPCrossModelOffsetPrior,
    Seasonal6hToContOffsetPrior,
    TP08ExtremaLapsePrior,
)
from tp08_extvars.wind_prior import TP08WindPrior
from tp08_t2m.anti_leakage import check_al03_al04_features
from tp08_t2m.dual_head import CANONICAL_5_SEEDS, ModelConfig, TP08DualHeadModel
from tp08_t2m.features import FeatureConfig
from tp08_t2m.prior import AdaptiveLapseConfig, AdaptiveLapsePrior
from tp08_t2m.reliability import (
    AlignerConfig, PairedModelAligner, ReliabilityConfig, SharedReliabilityFuser,
)

from .artifact_store import FrozenArtifactStore, ModelIntegrityError
from .ledger import build_snapshot_id
from .registry import (
    ModelSpec, PredictionBatch, PredictionContext, ShadowAdapter, ShadowModelRegistry,
    _store_is_locked,
)
from .schemas import (
    SHADOW_FORECASTS_V2_SCHEMA, combine_arrivals, empty_df_for_schema, format_utc_iso,
    is_hard_cold_start_station, normalize_shadow_forecasts_v2_df, to_utc_ns,
)
from .tp08_feature_bridge import (
    EXTREMA_LEADS, WIND_LEADS, build_tp08_causal_t2m_history, build_tp08_extrema_panel,
    build_tp08_t2m_query_frame, build_tp08_wind_panel,
)

_CORE = "tp08_t2m_core_00z_24_72"
_EXT = "tp08_t2m_ext_12_168"
_APP = "tp08_t2m_app_6_18_g1"
_T2M_DOMAINS = {
    _CORE: ((0,), (24, 48, 72), "tp08_frozen_t2m_dual_head", "core_00z_24_48_72_lag0_obs3h"),
    _EXT: ((0, 12), WIND_LEADS, "tp08_frozen_t2m_diurnal_dual_head", "ext_00z_12z_12_168_lag0_obs3h"),
    _APP: ((0, 12), (6, 18), "tp08_frozen_t2m_appendix_g1", "app_6_18_valid06_18_g1_lag0_obs3h"),
}
_EXTREMA_INIT_HOURS: tuple[int, ...] = (0, 12)
_EXTREMA_CANONICAL_LEADS: tuple[int, ...] = (24, 36, 48, 60, 72, 84)
_WIND_INIT_HOURS: tuple[int, ...] = (0, 12)
_PAIR_KEYS = ["station_id", "forecast_init_time", "forecast_lead_hours", "cutoff_channel",
              "cutoff_mode", "forecast_valid_time"]
_COMPONENTS = ("y_hat", "y_cold", "gate", "n_eff", "q10", "q50", "q90")
_ARRIVAL = ["effective_avail_utc", "upstream_last_modified_utc",
            "wall_clock_first_seen_utc", "availability_tier"]


def _validate_domain_subset(
    values: Sequence[int], canonical: Sequence[int], *, model_tag: str, field_name: str,
) -> tuple[int, ...]:
    items = list(values)
    if not items or any(type(v) is not int for v in items):
        raise ModelIntegrityError(f"{model_tag}: invalid or empty {field_name} {items!r}")
    out = tuple(items)
    if len(set(out)) != len(out) or not set(out) <= set(canonical):
        raise ModelIntegrityError(
            f"{model_tag}: {field_name} {out!r} exceeds canonical frozen domain {tuple(canonical)!r}"
        )
    return out


def _is_exact_cycle_hour(ts: pd.Timestamp, allowed_hours: Sequence[int]) -> bool:
    utc_ts = to_utc_ns(ts)
    return (
        not pd.isna(utc_ts)
        and utc_ts.minute == 0
        and utc_ts.second == 0
        and utc_ts.nanosecond == 0
        and int(utc_ts.hour) in allowed_hours
    )


class _FrozenHead:
    """Bind the model identity and the verified artifact root before reading any state."""

    def __init__(
        self, artifact_store: FrozenArtifactStore, model_tag: str, artifact_id: str,
        expected_bundle_sha256: str | None, num_threads: int, target_var: str,
        provenance_class: str, domain_note: str,
    ) -> None:
        self.artifact_store = artifact_store
        self.model_tag = model_tag
        self.artifact_id = artifact_id
        self.expected_bundle_sha256 = expected_bundle_sha256
        self.num_threads = max(1, min(2, int(num_threads)))
        self.target_var = target_var
        self.provenance_class = provenance_class
        self.domain_note = domain_note
        self.bundle_sha256 = self.verify_integrity()[model_tag]
        self.prefix = ""
        if _store_is_locked(artifact_store):
            if hasattr(artifact_store, "artifact_root_relpath"):
                self.prefix = artifact_store.artifact_root_relpath(artifact_id)
            else:
                # The original store exposes roots only in its immutable lock snapshot.
                self.prefix = artifact_store._artifacts[artifact_id]["root_relpath"]

    def verify_integrity(self) -> dict[str, str]:
        store = self.artifact_store
        actual = (store.verify_bundle(self.artifact_id) if _store_is_locked(store)
                  else store.verify_sha256sums_dir())
        expected = getattr(self, "bundle_sha256", self.expected_bundle_sha256)
        if expected is not None and actual != expected:
            raise ModelIntegrityError(f"{self.model_tag}: bundle_sha256 mismatch {actual} != {expected}")
        return {self.model_tag: actual}

    def _path(self, name: str) -> str:
        return f"{self.prefix}/{name}" if self.prefix else name

    def read(self, name: str) -> dict[str, Any]:
        return self.artifact_store.read_verified_json(self._path(name))

    @contextmanager
    def loading(self):
        try:
            yield
        except ModelIntegrityError:
            raise
        except (KeyError, TypeError, ValueError, AssertionError, AttributeError, IndexError, OverflowError) as exc:
            raise ModelIntegrityError(f"{self.model_tag}: invalid frozen model: {exc}") from exc

    def check_members(self, config, names) -> None:
        seeds = config["seeds"]
        if tuple(seeds) != CANONICAL_5_SEEDS or any(type(s) is not int for s in seeds):
            raise ModelIntegrityError(f"{self.model_tag}: invalid seeds {seeds!r}")
        expected = {self._path(n) for n in (*names, "manifest.json", "SHA256SUMS")}
        if set(self.artifact_store.list_logical_files(self.prefix)) != expected:
            raise ModelIntegrityError(f"{self.model_tag}: unexpected frozen model file set")

    def ensemble(self, pattern: str, features: list[str]) -> dict:
        boosters = {}
        for seed in CANONICAL_5_SEEDS:
            path = self._path(pattern.format(seed))
            booster = self.artifact_store.load_booster(path, num_threads=self.num_threads)
            if booster.feature_name() != features:
                raise ModelIntegrityError(f"{path}: booster feature name or order mismatch")
            boosters[seed] = booster
        if len(boosters) != 5:
            raise ModelIntegrityError(f"{self.model_tag}: incomplete ensemble {pattern}")
        return boosters


def _load_t2m(head: _FrozenHead) -> TP08DualHeadModel:
    with head.loading():
        man = head.read("manifest.json")
        cfg = man["config"]
        files = ["prior.json", "aligner.json", "reliability.json"]
        for name in ("cold", "hist"):
            expected = {str(s): f"{name}_s{s}.txt" for s in CANONICAL_5_SEEDS}
            if man[f"{name}_booster_files"] != expected:
                raise ValueError(f"Invalid {name} booster map")
            files.extend(expected.values())
        head.check_members(cfg, files)
        align = cfg["aligner_cfg"]
        feats = FeatureConfig(**cfg["feat_cfg"])
        if man["format_version"] != "tp08_t2m_dual_head_v2" or feats.ewma_lag_days != 0:
            raise ValueError("Expected lag0 T2m dual head v2")
        cfg.update(
            prior_cfg=AdaptiveLapseConfig(**cfg["prior_cfg"]),
            aligner_cfg=AlignerConfig(**{**align, "align_models": tuple(align["align_models"])}),
            reliability_cfg=ReliabilityConfig(**cfg["reliability_cfg"]),
            feat_cfg=feats, seeds=tuple(cfg["seeds"]), num_threads=head.num_threads,
        )
        model = TP08DualHeadModel(ModelConfig(**cfg))
        model.prior_ = AdaptiveLapsePrior.from_dict(head.read("prior.json"))
        model.aligner_ = PairedModelAligner.from_dict(head.read("aligner.json"))
        model.fuser_ = SharedReliabilityFuser.from_dict(head.read("reliability.json"))
        model.lambda_cold_ = float(man["lambda_cold"])
        model.lambda_hist_ = float(man["lambda_hist"])
        model.quantile_cal_ = {k: float(v) for k, v in man["quantile_cal"].items()}
        for name, cols in (("cold", model.cold_features_), ("hist", model.hist_features_)):
            if cols != man[f"{name}_features"]:
                raise ValueError(f"Unexpected {name} feature schema")
            check_al03_al04_features(
                cols, head=name, forbid_utc_lon_proxies=feats.drop_utc_lon_proxies,
            ).raise_if_failed()
            setattr(model, f"{name}_boosters_", head.ensemble(name + "_s{}.txt", cols))
        model.fit_summary_ = man["fit_summary"]
        model.is_fitted_ = True
        return model


def _load_extrema(head: _FrozenHead, variable: str) -> extrema.TP08ExtremaDualHeadModel:
    with head.loading():
        meta = head.read("meta.json")
        man = head.read("manifest.json")
        cfg = extrema.TP08ExtremaConfig(**meta["config"])
        if (man["schema_version"] != "tp08_extrema_v1" or cfg.lag_days != 0
                or cfg.variable != variable or man["variable"] != variable
                or cfg.rubric != "official" or man["rubric"] != "official"):
            raise ValueError(f"Expected lag0 official {variable}")
        model = extrema.TP08ExtremaDualHeadModel(cfg)
        head.check_members(meta["config"], model._files())
        if set(man["files_sha256"]) != set(model._files()):
            raise ValueError("Incomplete extrema manifest")
        head.artifact_store.verify_file_map(head.prefix, man["files_sha256"])
        model.physics = extrema._Physics(cfg)
        model.physics.prior = TP08ExtremaLapsePrior.from_dict(head.read("prior.json"))
        model.physics.bridge = Seasonal6hToContOffsetPrior.from_dict(head.read("delta_6h_prior.json"))
        if cfg.lambda_gfs_align:
            model.physics.align = PureNWPCrossModelOffsetPrior.from_dict(head.read("gfs_align_prior.json"))
        model.quantile_calibrator = OOFConformalQuantileCalibrator.from_dict(head.read("quantile_calibrator.json"))
        for name in ("cold", "hist"):
            cols = meta[f"{name}_features"]
            extrema._clean(cols, name)
            setattr(model, f"{name}_features_", cols)
            setattr(model, f"{name}_boosters_", head.ensemble(name + "_seed_{}.txt", cols))
        model.fit_summary_ = summary = meta["fit_summary"]
        model.lambda_c_ = summary["lambda_c"]
        model.lambda_h_ = float(summary.get("lambda_h", 1.0))
        model.cold_median_iter_ = summary["cold_median_iter"]
        model.hist_median_iter_ = summary["hist_median_iter"]
        model.fitted_ = True
        return model


def _load_wind(head: _FrozenHead) -> wind.TP08WindDualHeadModel:
    with head.loading():
        man = head.read("manifest.json")
        cfg = man["config"]
        names = ("cold", "hist", "event_cold", "event_hist")
        files = ["prior.json", "event_calibrator.json", "quantile_calibrator.json"]
        files.extend(f"{name}_{seed}.txt" for name in names for seed in CANONICAL_5_SEEDS)
        head.check_members(cfg, files)
        if (man["schema_version"] != "tp08_wind10m_v1" or cfg["history_policy"] != "causal_lag0"
                or not cfg["enable_strong_event_head"]):
            raise ValueError("Expected lag0 wind10m with event heads")
        cfg.update(seeds=tuple(cfg["seeds"]), lambda_c_grid=tuple(cfg["lambda_c_grid"]))
        model = wind.TP08WindDualHeadModel(wind.TP08WindConfig(**cfg))
        model.prior = TP08WindPrior.from_dict(head.read("prior.json"))
        model.event_calibrator = wind.EventCalibration(**head.read("event_calibrator.json"))
        model.quantile_calibrator = OOFConformalQuantileCalibrator.from_dict(head.read("quantile_calibrator.json"))
        model.cold_features_ = man["cold_features"]
        model.hist_features_ = man["hist_features"]
        model.fit_summary_ = man["fit_summary"]
        model.lambda_c_ = model.fit_summary_["lambda_c"]
        for name, boosters in model._heads().items():
            cols = model.cold_features_ if name.endswith("cold") else model.hist_features_
            boosters.update(head.ensemble(name + "_{}.txt", cols))
        model._check_boosters()
        model.fitted_ = True
        return model


@dataclass(frozen=True)
class _Issue:
    cycle: pd.Timestamp
    cutoff: pd.Timestamp
    channel: str
    mode: str
    snapshot_id: str
    issued: pd.Timestamp
    report: Mapping[str, Any] | None


def _bridge_args(ctx: PredictionContext) -> dict[str, Any]:
    return dict(init_utc=ctx.cycle_utc, cutoff_utc=ctx.cutoff_utc,
                cutoff_channel=ctx.cutoff_channel, cutoff_mode=ctx.cutoff_mode)


def _issue_args(ctx: PredictionContext, report) -> dict[str, Any]:
    # PredictionContext describes a cutoff, with no separate wall-clock issuance.
    return dict(cycle_utc=ctx.cycle_utc, cutoff_utc=ctx.cutoff_utc,
                cutoff_channel=ctx.cutoff_channel, cutoff_mode=ctx.cutoff_mode,
                snapshot_id=build_snapshot_id(ctx.cycle_utc, ctx.cutoff_channel, ctx.cutoff_mode),
                issued_utc=ctx.cutoff_utc, degradation_report=report)


def _empty(head: _FrozenHead, issue: _Issue, skipped=None) -> PredictionBatch:
    report = issue.report or {}
    return PredictionBatch(
        head.model_tag, empty_df_for_schema(SHADOW_FORECASTS_V2_SCHEMA), (head.target_var,),
        diagnostics={"n_rows": 0, "degradation_report": report},
        skipped_reasons=dict(skipped if skipped is not None else report.get("skipped_reasons", {})),
    )


def _panel_queries(panel_df, issue, labels):
    """Keep row positions shared across the frozen heads and the output metadata."""
    panel = panel_df.reset_index(drop=True)
    mask = (panel["is_query"].eq(True).fillna(False).to_numpy(dtype=bool)
            if "is_query" in panel else np.ones(len(panel), dtype=bool))
    if not mask.any():
        return panel, mask, panel.iloc[:0]
    for col in ("forecast_init_time", "forecast_valid_time"):
        panel[col] = to_utc_ns(panel[col])
    for key, value in (("cutoff_channel", issue.channel), ("cutoff_mode", issue.mode),
                       ("cutoff_utc", to_utc_ns(issue.cutoff))):
        if key not in panel:
            panel[key] = value
        elif key == "cutoff_utc":
            panel[key] = to_utc_ns(panel[key])
        if not panel.loc[mask, key].eq(value).fillna(False).all():
            raise ValueError(f"Query {key} mismatch")
    for label in labels:
        panel.loc[mask, label] = np.nan
    # Extrema and wind use the split column to lock station families beyond HOLDOUT_9.
    locked = panel.station_id.astype(str).map(is_hard_cold_start_station).astype(bool)
    if "split" not in panel:
        panel["split"] = "test"
    panel.loc[locked & ~panel.split.eq("research_aws"), "split"] = "holdout_test"
    query = panel.loc[mask].reset_index(drop=True)
    keys = query[_PAIR_KEYS]
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("Null or duplicate forecast query key")
    expected = query.forecast_init_time + pd.to_timedelta(query.forecast_lead_hours, unit="h")
    if not (query.forecast_init_time.eq(to_utc_ns(issue.cycle)) & query.forecast_valid_time.eq(expected)).all():
        raise ValueError("Inconsistent query init, lead or valid time")
    return panel, mask, query


def _components(result, mask, *extras) -> dict[str, np.ndarray]:
    if isinstance(result, pd.DataFrame) and not result.index.equals(pd.RangeIndex(len(mask))):
        raise ValueError("Prediction rows are misaligned with the input panel")
    out = {}
    for name in (*_COMPONENTS, *extras):
        values = np.asarray(result[name], dtype=float)
        if values.shape != mask.shape:
            raise ValueError(f"Misaligned prediction component {name}")
        out[name] = values[mask]
    return out


def _check_components(comp, query, *, allow_missing=False) -> None:
    locked = query.station_id.map(is_hard_cold_start_station).to_numpy(dtype=bool)
    if (np.any(comp["n_eff"][locked] != 0) or np.any(comp["gate"][locked] != 0)
            or not np.array_equal(comp["y_hat"][locked], comp["y_cold"][locked])):
        raise ValueError("Hard cold-start identity violated")
    if "p_ge6" in comp and not np.array_equal(comp["p_ge6"][locked], comp["p_ge6_cold"][locked]):
        raise ValueError("Hard cold-start wind probability changed")
    if "y_raw_unclamped" in comp and "y_cold_raw_unclamped" in comp:
        if not np.array_equal(comp["y_raw_unclamped"][locked], comp["y_cold_raw_unclamped"][locked]):
            raise ValueError("Hard cold-start raw wind identity violated")
    lo, mid, hi = comp["q10"], comp["q50"], comp["q90"]
    finite = np.isfinite(lo) & np.isfinite(mid) & np.isfinite(hi)
    if not allow_missing and not finite.all():
        raise ValueError("Non-finite quantiles")
    if np.any(finite & ((lo > mid) | (mid > hi))):
        raise ValueError("Inverted prediction quantiles")


def _batch(
    head: _FrozenHead, issue: _Issue, query: pd.DataFrame, comp: dict[str, np.ndarray],
    *, skipped=None, arrivals=None, raw=None, tau_6=None,
) -> PredictionBatch:
    rows = query.reindex(columns=["station_id", "forecast_lead_hours", "models_used_csv",
                                  "n_models_used", "n_hist_unique_days", "max_input_effective_avail_utc",
                                  *_ARRIVAL]).copy()
    if arrivals is not None:
        rows[_ARRIVAL] = pd.DataFrame(arrivals, columns=_ARRIVAL)
        rows["max_input_effective_avail_utc"] = rows.effective_avail_utc
    elif "effective_avail_utc" not in query:
        rows["effective_avail_utc"] = rows.max_input_effective_avail_utc
    elif "max_input_effective_avail_utc" not in query:
        rows["max_input_effective_avail_utc"] = rows.effective_avail_utc
    warm = comp["n_eff"] > 0
    if "n_hist_unique_days" not in query:
        # Effective sample size is fractional and is not a count of distinct days.
        rows["n_hist_unique_days"] = np.where(warm, np.nan, 0)
    daily = arrivals is not None
    rows = rows.assign(
        model_tag=head.model_tag, target_var=head.target_var,
        forecast_init_time_utc=query.forecast_init_time, forecast_valid_time_utc=query.forecast_valid_time,
        cutoff_channel=issue.channel, cutoff_mode=issue.mode, cutoff_utc=issue.cutoff,
        shadow_forecast_issued_utc=issue.issued, snapshot_id=issue.snapshot_id,
        pred_value=comp["y_hat"] if raw is None else (np.maximum(0., raw) + 0.),
        pred_raw_unclamped=np.nan if raw is None else raw,
        wind_clamped=False if raw is None else raw < 0.,
        extrema_method="official_utc_day_joint_projected" if daily else "instantaneous",
        is_official_agency=False, provenance_class=head.provenance_class, domain_note=head.domain_note,
        station_regime=np.where(warm, "existing", "new_cold_start"),
        model_artifact_sha256=head.bundle_sha256, routed_model=head.model_tag,
    )
    rows = normalize_shadow_forecasts_v2_df(rows)
    audit = rows[["station_id", "model_tag", "target_var", "forecast_lead_hours", "cutoff_channel",
                  "cutoff_mode", "snapshot_id"]].assign(**comp)
    audit["forecast_init_time_utc"] = format_utc_iso(issue.cycle)
    audit["forecast_valid_time_utc"] = rows.forecast_valid_time_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if tau_6 is not None:
        audit["tau_6"] = float(tau_6)
    models = sorted({m for csv in rows.models_used_csv.dropna().unique() for m in csv.split(",") if m})
    groups = ("extrema", "t2m", "wind", "aux") if daily else (
        ("wind", "aux") if raw is not None else ("t2m", "wind", "aux")
    )
    diagnostics = dict(n_rows=len(rows), n_warm=int(warm.sum()), n_cold=int((~warm).sum()),
                       n_locked=int(query.station_id.map(is_hard_cold_start_station).sum()),
                       degradation_report=issue.report or {})
    if raw is not None:
        diagnostics["wind_clamped_count"] = int((raw < 0).sum())
    return PredictionBatch(
        head.model_tag, rows, (head.target_var,), tuple(models), groups,
        diagnostics=diagnostics, quantiles_audit=audit.to_dict("records"), skipped_reasons=skipped or {},
    )


class TP08T2mShadowAdapter:
    """In-memory shadow adapter for frozen lag0 TP-0.8 T2m dual-head suites (`core`, `ext`, `app`)."""

    def __init__(
        self,
        artifact_store: FrozenArtifactStore,
        *,
        model_tag: str,
        artifact_id: str | None = None,
        expected_bundle_sha256: str | None = None,
        init_hours: Sequence[int] | None = None,
        leads_hours: Sequence[int] | None = None,
        provenance_class: str | None = None,
        domain_note: str | None = None,
        allow_18h: bool = False,
        num_threads: int = 2,
    ) -> None:
        if model_tag not in _T2M_DOMAINS:
            raise ModelIntegrityError(f"Unsupported TP-0.8 T2m model_tag: {model_tag!r}")
        def_ih, def_leads, def_prov, def_note = _T2M_DOMAINS[model_tag]
        self.allow_18h = bool(allow_18h)
        self.init_hours: tuple[int, ...] = _validate_domain_subset(
            init_hours if init_hours is not None else def_ih,
            def_ih,
            model_tag=model_tag,
            field_name="init_hours",
        )
        if leads_hours is not None:
            req_leads = _validate_domain_subset(
                leads_hours, def_leads, model_tag=model_tag, field_name="leads_hours",
            )
            if model_tag == _APP and not self.allow_18h and 18 in req_leads:
                raise ModelIntegrityError(f"{model_tag}: lead 18h requires explicit allow_18h=True opt-in")
            allowed_leads = (6, 18) if (model_tag == _APP and self.allow_18h) else req_leads
        else:
            allowed_leads = ((6, 18) if self.allow_18h else (6,)) if model_tag == _APP else def_leads
        self.leads_hours: tuple[int, ...] = allowed_leads
        self.head = _FrozenHead(
            artifact_store,
            model_tag=model_tag,
            artifact_id=artifact_id or model_tag,
            expected_bundle_sha256=expected_bundle_sha256,
            num_threads=num_threads,
            target_var="t2m_c",
            provenance_class=provenance_class or def_prov,
            domain_note=domain_note or def_note,
        )
        self.model_tag = self.head.model_tag
        self.bundle_sha256 = self.head.bundle_sha256
        self.model: TP08DualHeadModel = _load_t2m(self.head)

    def verify_integrity(self) -> dict[str, str]:
        return self.head.verify_integrity()

    def supports(self, ctx: PredictionContext) -> bool:
        return _is_exact_cycle_hour(ctx.cycle_utc, self.init_hours)

    def predict_from_frames(
        self,
        query_df: pd.DataFrame,
        history_df: pd.DataFrame,
        *,
        cycle_utc: pd.Timestamp | str,
        cutoff_utc: pd.Timestamp | str,
        cutoff_channel: str,
        cutoff_mode: str,
        snapshot_id: str,
        issued_utc: pd.Timestamp | str,
        degradation_report: Mapping[str, Any] | None = None,
    ) -> PredictionBatch:
        issue = _Issue(
            cycle=to_utc_ns(cycle_utc),
            cutoff=to_utc_ns(cutoff_utc),
            channel=str(cutoff_channel),
            mode=str(cutoff_mode),
            snapshot_id=str(snapshot_id),
            issued=to_utc_ns(issued_utc),
            report=degradation_report,
        )
        if query_df.empty:
            return _empty(self.head, issue)
        skipped: dict[str, int] = {}
        if not _is_exact_cycle_hour(issue.cycle, self.init_hours):
            skipped["unsupported_init_hour"] = len(query_df)
            return _empty(self.head, issue, skipped)

        q = query_df.copy().reset_index(drop=True)
        q["forecast_init_time"] = to_utc_ns(q["forecast_init_time"])
        q["forecast_valid_time"] = to_utc_ns(q["forecast_valid_time"])
        leads = pd.to_numeric(q["forecast_lead_hours"], errors="coerce")
        keep = leads.isin(self.leads_hours)
        if self.model_tag == _APP:
            vh_ok = q["forecast_valid_time"].dt.hour.isin({6, 18})
            bad_vh = int((keep & ~vh_ok).sum())
            if bad_vh:
                skipped["unsupported_valid_hour"] = bad_vh
            keep &= vh_ok
        dropped_leads = int((~keep).sum()) - skipped.get("unsupported_valid_hour", 0)
        if dropped_leads > 0:
            skipped["unsupported_lead_hours"] = dropped_leads
        q = q.loc[keep].reset_index(drop=True)
        if q.empty:
            return _empty(self.head, issue, skipped)

        q["is_query"] = True
        q["observation_value"] = np.nan
        q_stns = set(q["station_id"].astype(str).unique())
        if history_df is not None and not history_df.empty:
            h = history_df.loc[history_df["station_id"].astype(str).isin(q_stns)].copy()
            h["is_query"] = False
            panel_in = pd.concat([h, q], axis=0, ignore_index=True)
        else:
            panel_in = q.copy()

        panel, mask, query = _panel_queries(panel_in, issue, ("observation_value",))
        locked_mask = panel["station_id"].astype(str).map(is_hard_cold_start_station).to_numpy(dtype=bool)
        raw_comp = self.model.predict_components(panel, locked_mask=locked_mask)
        comp = _components(raw_comp, mask)
        _check_components(comp, query, allow_missing=True)
        fin = np.isfinite(comp["y_hat"])
        if len(query) > 0 and not np.any(fin):
            raise ValueError(f"{self.model_tag}: degenerate all-NaN predictions on {len(query)} query rows")
        if not np.all(fin):
            skipped["non_finite_prediction"] = int((~fin).sum())
            query = query.loc[fin].reset_index(drop=True)
            comp = {k: v[fin] for k, v in comp.items()}
            if query.empty:
                return _empty(self.head, issue, skipped)
        return _batch(self.head, issue, query, comp, skipped=skipped)

    def predict(self, ctx: PredictionContext) -> PredictionBatch:
        if not self.supports(ctx):
            return _empty(
                self.head,
                _Issue(
                    cycle=to_utc_ns(ctx.cycle_utc),
                    cutoff=to_utc_ns(ctx.cutoff_utc),
                    channel=ctx.cutoff_channel,
                    mode=ctx.cutoff_mode,
                    snapshot_id=build_snapshot_id(ctx.cycle_utc, ctx.cutoff_channel, ctx.cutoff_mode),
                    issued=to_utc_ns(ctx.cutoff_utc),
                    report=None,
                ),
                skipped={"unsupported_init_hour": len(ctx.live_wide)},
            )
        hist = build_tp08_causal_t2m_history(
            ctx.seed_bundle,
            init_utc=ctx.cycle_utc,
            cutoff_utc=ctx.cutoff_utc,
            cutoff_mode=ctx.cutoff_mode,
        )
        qdf, rep = build_tp08_t2m_query_frame(
            ctx.admitted_df,
            ctx.live_wide,
            ctx.seed_bundle,
            **_bridge_args(ctx),
            history_df=hist,
        )
        return self.predict_from_frames(qdf, hist, **_issue_args(ctx, rep))


class TP08ExtremaOfficialPairAdapter:
    """Coupled in-memory adapter for frozen lag0 `tp08_tmax_official` & `tp08_tmin_official` with joint projection."""

    def __init__(
        self,
        artifact_store: FrozenArtifactStore,
        *,
        tmax_artifact_id: str = "tp08_tmax_official",
        tmin_artifact_id: str = "tp08_tmin_official",
        expected_tmax_sha256: str | None = None,
        expected_tmin_sha256: str | None = None,
        init_hours: Sequence[int] | None = None,
        leads_hours: Sequence[int] | None = None,
        num_threads: int = 2,
    ) -> None:
        self.init_hours: tuple[int, ...] = _validate_domain_subset(
            init_hours if init_hours is not None else _EXTREMA_INIT_HOURS,
            _EXTREMA_INIT_HOURS,
            model_tag="tp08_extrema_official",
            field_name="init_hours",
        )
        self.leads_hours: tuple[int, ...] = _validate_domain_subset(
            leads_hours if leads_hours is not None else _EXTREMA_CANONICAL_LEADS,
            _EXTREMA_CANONICAL_LEADS,
            model_tag="tp08_extrema_official",
            field_name="leads_hours",
        )
        self.tmax_head = _FrozenHead(
            artifact_store,
            model_tag="tp08_tmax_official",
            artifact_id=tmax_artifact_id,
            expected_bundle_sha256=expected_tmax_sha256,
            num_threads=num_threads,
            target_var="tmax_24h_c",
            provenance_class="tp08_frozen_extrema_official",
            domain_note="tmax_official_utc_day_causal_lag0",
        )
        self.tmin_head = _FrozenHead(
            artifact_store,
            model_tag="tp08_tmin_official",
            artifact_id=tmin_artifact_id,
            expected_bundle_sha256=expected_tmin_sha256,
            num_threads=num_threads,
            target_var="tmin_24h_c",
            provenance_class="tp08_frozen_extrema_official",
            domain_note="tmin_official_utc_day_causal_lag0",
        )
        self.tmax_model = _load_extrema(self.tmax_head, "tmax")
        self.tmin_model = _load_extrema(self.tmin_head, "tmin")

    def verify_integrity(self) -> dict[str, str]:
        return {**self.tmax_head.verify_integrity(), **self.tmin_head.verify_integrity()}

    def supports(self, ctx: PredictionContext) -> bool:
        return _is_exact_cycle_hour(ctx.cycle_utc, self.init_hours)

    def predict_pair(
        self,
        panel_df: pd.DataFrame,
        *,
        cycle_utc: pd.Timestamp | str,
        cutoff_utc: pd.Timestamp | str,
        cutoff_channel: str,
        cutoff_mode: str,
        snapshot_id: str,
        issued_utc: pd.Timestamp | str,
        degradation_report: Mapping[str, Any] | None = None,
    ) -> tuple[PredictionBatch, PredictionBatch, dict[str, Any]]:
        issue = _Issue(
            cycle=to_utc_ns(cycle_utc),
            cutoff=to_utc_ns(cutoff_utc),
            channel=str(cutoff_channel),
            mode=str(cutoff_mode),
            snapshot_id=str(snapshot_id),
            issued=to_utc_ns(issued_utc),
            report=degradation_report,
        )
        empty_audit = {
            "pre_joint_inversions": 0,
            "post_joint_inversions": 0,
            "max_joint_adjustment_c": 0.0,
            "one_sided_cold_pairs": 0,
            "total_paired_outputs": 0,
            "non_finite_pair_dropped": 0,
            "degradation_report": dict(degradation_report or {}),
        }
        if panel_df.empty:
            return _empty(self.tmax_head, issue), _empty(self.tmin_head, issue), empty_audit

        panel, mask, query = _panel_queries(panel_df, issue, ("obs_tmax_official", "obs_tmin_official"))
        if query.empty:
            return _empty(self.tmax_head, issue), _empty(self.tmin_head, issue), empty_audit

        if not _is_exact_cycle_hour(issue.cycle, self.init_hours):
            raise ValueError(f"TP-0.8 official extrema unsupported cycle boundary: {issue.cycle}")
        allowed_leads = tuple(h for h in EXTREMA_LEADS.get(int(issue.cycle.hour), ()) if h in self.leads_hours)
        bad_lead = ~query["forecast_lead_hours"].astype(int).isin(allowed_leads)
        bad_end = query["forecast_valid_time"].dt.hour != 0
        if bool((bad_lead | bad_end).any()):
            raise ValueError("TP-0.8 official extrema requires Option-A UTC calendar day-end leads (00Z:24/48/72, 12Z:36/60/84)")

        tx_raw = self.tmax_model.predict_components(panel)
        tn_raw = self.tmin_model.predict_components(panel)
        tx_pre = _components(tx_raw, mask)
        tn_pre = _components(tn_raw, mask)

        fin_pair = np.isfinite(tx_pre["y_hat"]) & np.isfinite(tn_pre["y_hat"])
        if len(query) > 0 and not np.any(fin_pair):
            raise ValueError(f"tp08_extrema_official: degenerate all-NaN predictions on {len(query)} query rows")

        pre_inv = int(np.sum((tx_pre["y_hat"] < tn_pre["y_hat"]) & fin_pair))
        tx_joint_all, tn_joint_all, _joint_reports = extrema.joint_components(
            tx_raw, tn_raw, cold_adjuster=None, warm_adjuster=None,
        )
        tx_post = _components(tx_joint_all, mask)
        tn_post = _components(tn_joint_all, mask)

        skipped: dict[str, int] = dict((degradation_report or {}).get("skipped_reasons", {}))
        non_finite_dropped = int((~fin_pair).sum())
        if non_finite_dropped > 0:
            skipped["non_finite_pair"] = skipped.get("non_finite_pair", 0) + non_finite_dropped
            query = query.loc[fin_pair].reset_index(drop=True)
            tx_pre = {k: v[fin_pair] for k, v in tx_pre.items()}
            tn_pre = {k: v[fin_pair] for k, v in tn_pre.items()}
            tx_post = {k: v[fin_pair] for k, v in tx_post.items()}
            tn_post = {k: v[fin_pair] for k, v in tn_post.items()}

        if not (np.isfinite(tx_post["y_hat"]).all() and np.isfinite(tn_post["y_hat"]).all()):
            raise ValueError("Non-finite post-joint Tmax/Tmin predictions")
        post_inv = int(np.sum(tx_post["y_hat"] < tn_post["y_hat"]))
        if post_inv != 0:
            raise ValueError(f"Post-joint Tmax < Tmin inversion remained: {post_inv}")

        _check_components(tx_post, query, allow_missing=False)
        _check_components(tn_post, query, allow_missing=False)

        tx_cold = tx_post["n_eff"] <= 0.0
        tn_cold = tn_post["n_eff"] <= 0.0
        one_sided = tx_cold ^ tn_cold
        if np.any(one_sided):
            tx_only_cold = tx_cold & ~tn_cold
            tn_only_cold = tn_cold & ~tx_cold
            if np.any(tx_only_cold) and not np.array_equal(tx_post["y_hat"][tx_only_cold], tx_post["y_cold"][tx_only_cold]):
                raise ValueError("One-sided cold Tmax side mutated by warm Tmin history")
            if np.any(tn_only_cold) and not np.array_equal(tn_post["y_hat"][tn_only_cold], tn_post["y_cold"][tn_only_cold]):
                raise ValueError("One-sided cold Tmin side mutated by warm Tmax history")

        adj_tx = np.abs(tx_post["y_hat"] - tx_pre["y_hat"])
        adj_tn = np.abs(tn_post["y_hat"] - tn_pre["y_hat"])
        max_adj = float(max(np.max(adj_tx), np.max(adj_tn))) if len(query) > 0 else 0.0
        adjusted_mask = (adj_tx > 0.0) | (adj_tn > 0.0)

        def _row_arrival(df_row: pd.Series, col: str) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, str | None]:
            if col in df_row and df_row[col] is not None:
                return df_row[col]
            return (
                df_row["effective_avail_utc"],
                df_row["upstream_last_modified_utc"],
                df_row["wall_clock_first_seen_utc"],
                df_row["availability_tier"],
            )

        tx_arrivals = []
        tn_arrivals = []
        for idx_r in range(len(query)):
            row_s = query.iloc[idx_r]
            a_tx = _row_arrival(row_s, "tmax_arrival")
            a_tn = _row_arrival(row_s, "tmin_arrival")
            if bool(adjusted_mask[idx_r]):
                a_both = combine_arrivals([a_tx, a_tn])
                tx_arrivals.append(a_both)
                tn_arrivals.append(a_both)
            else:
                tx_arrivals.append(a_tx)
                tn_arrivals.append(a_tn)

        audit = {
            "pre_joint_inversions": pre_inv,
            "post_joint_inversions": post_inv,
            "max_joint_adjustment_c": max_adj,
            "one_sided_cold_pairs": int(np.sum(one_sided)),
            "total_paired_outputs": int(len(query)),
            "non_finite_pair_dropped": non_finite_dropped,
            "degradation_report": dict(degradation_report or {}),
        }
        tx_batch = _batch(self.tmax_head, issue, query, tx_post, skipped=skipped, arrivals=tx_arrivals)
        tn_batch = _batch(self.tmin_head, issue, query, tn_post, skipped=skipped, arrivals=tn_arrivals)
        return tx_batch, tn_batch, audit


class TP08Wind10mShadowAdapter:
    """In-memory shadow adapter for frozen lag0 `tp08_wind10m` (20 boosters + event head + quantiles)."""

    def __init__(
        self,
        artifact_store: FrozenArtifactStore,
        *,
        artifact_id: str = "tp08_wind10m",
        expected_bundle_sha256: str | None = None,
        init_hours: Sequence[int] = _WIND_INIT_HOURS,
        leads_hours: Sequence[int] = WIND_LEADS,
        num_threads: int = 2,
    ) -> None:
        self.init_hours: tuple[int, ...] = _validate_domain_subset(
            init_hours, _WIND_INIT_HOURS, model_tag="tp08_wind10m", field_name="init_hours",
        )
        self.leads_hours: tuple[int, ...] = _validate_domain_subset(
            leads_hours, WIND_LEADS, model_tag="tp08_wind10m", field_name="leads_hours",
        )
        self.head = _FrozenHead(
            artifact_store,
            model_tag="tp08_wind10m",
            artifact_id=artifact_id,
            expected_bundle_sha256=expected_bundle_sha256,
            num_threads=num_threads,
            target_var="wind10m_ms",
            provenance_class="tp08_frozen_wind10m",
            domain_note="wind10m_causal_lag0_obs3h",
        )
        self.model_tag = self.head.model_tag
        self.bundle_sha256 = self.head.bundle_sha256
        self.model = _load_wind(self.head)

    def verify_integrity(self) -> dict[str, str]:
        return self.head.verify_integrity()

    def supports(self, ctx: PredictionContext) -> bool:
        return _is_exact_cycle_hour(ctx.cycle_utc, self.init_hours)

    def predict_from_panel(
        self,
        panel_df: pd.DataFrame,
        *,
        cycle_utc: pd.Timestamp | str,
        cutoff_utc: pd.Timestamp | str,
        cutoff_channel: str,
        cutoff_mode: str,
        snapshot_id: str,
        issued_utc: pd.Timestamp | str,
        degradation_report: Mapping[str, Any] | None = None,
    ) -> PredictionBatch:
        issue = _Issue(
            cycle=to_utc_ns(cycle_utc),
            cutoff=to_utc_ns(cutoff_utc),
            channel=str(cutoff_channel),
            mode=str(cutoff_mode),
            snapshot_id=str(snapshot_id),
            issued=to_utc_ns(issued_utc),
            report=degradation_report,
        )
        if panel_df.empty:
            return _empty(self.head, issue)
        panel, mask, query = _panel_queries(panel_df, issue, ("obs_wind_ms",))
        if query.empty:
            return _empty(self.head, issue)
        if not _is_exact_cycle_hour(issue.cycle, self.init_hours):
            return _empty(self.head, issue, {"unsupported_init_hour": len(query)})
        if bool((~query["forecast_lead_hours"].astype(int).isin(self.leads_hours)).any()):
            raise ValueError(f"tp08_wind10m: query lead hours outside configured domain {self.leads_hours!r}")

        raw_comp = self.model.predict_components(panel, obs_col="obs_wind_ms")
        comp = _components(raw_comp, mask, "p_ge6", "p_ge6_cold", "y_raw_unclamped", "y_cold_raw_unclamped")
        raw_vals = comp["y_raw_unclamped"]

        skipped: dict[str, int] = {}
        fin = np.isfinite(comp["y_hat"]) & np.isfinite(raw_vals)
        if len(query) > 0 and not np.any(fin):
            raise ValueError(f"{self.model_tag}: degenerate all-NaN predictions on {len(query)} query rows")
        if not np.all(fin):
            skipped["non_finite_prediction"] = int((~fin).sum())
            query = query.loc[fin].reset_index(drop=True)
            comp = {k: v[fin] for k, v in comp.items()}
            raw_vals = raw_vals[fin]

        expected_clamped = np.maximum(0.0, raw_vals) + 0.0
        if not np.array_equal(comp["y_hat"], expected_clamped):
            raise ValueError("Wind y_hat does not match non-negative clamp of y_raw_unclamped")
        if not (np.isfinite(comp["y_hat"]).all() and (comp["y_hat"] >= 0.0).all()):
            raise ValueError("Wind predictions must be finite and >= 0.0")
        if not ((comp["q10"] >= 0.0).all() and (comp["p_ge6"] >= 0.0).all() and (comp["p_ge6"] <= 1.0).all()):
            raise ValueError("Wind quantiles/probabilities out of physical bounds")
        _check_components(comp, query, allow_missing=False)
        tau_6 = getattr(self.model.event_calibrator, "tau_6", None)
        return _batch(self.head, issue, query, comp, skipped=skipped, raw=raw_vals, tau_6=tau_6)

    def predict(self, ctx: PredictionContext) -> PredictionBatch:
        panel, rep = build_tp08_wind_panel(
            ctx.admitted_df,
            ctx.seed_bundle,
            **_bridge_args(ctx),
            target_leads=self.leads_hours,
        )
        return self.predict_from_panel(panel, **_issue_args(ctx, rep))


@dataclass(frozen=True)
class TP08AdapterSuite:
    """Container holding all enabled frozen lag0 TP-0.8 adapters instantiated from a verified registry."""

    t2m_adapters: tuple[TP08T2mShadowAdapter, ...]
    extrema_pair: TP08ExtremaOfficialPairAdapter | None
    wind_adapter: TP08Wind10mShadowAdapter | None

    def __bool__(self) -> bool:
        return bool(self.t2m_adapters or self.extrema_pair is not None or self.wind_adapter is not None)

    def verify_all(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for ad in self.t2m_adapters:
            out.update(ad.verify_integrity())
        if self.extrema_pair is not None:
            out.update(self.extrema_pair.verify_integrity())
        if self.wind_adapter is not None:
            out.update(self.wind_adapter.verify_integrity())
        return out


def load_tp08_adapters(
    registry: ShadowModelRegistry,
    artifact_store: FrozenArtifactStore,
    *,
    allow_app_18h: bool = False,
    num_threads: int = 2,
) -> TP08AdapterSuite:
    """Instantiate all enabled frozen TP-0.8 suites declared in `registry` (never loading disabled slots)."""
    t2m_list: list[TP08T2mShadowAdapter] = []
    tmax_spec: ModelSpec | None = None
    tmin_spec: ModelSpec | None = None
    wind_spec: ModelSpec | None = None

    for spec in registry.enabled_tp08_specs():
        if spec.adapter_id == "tp08_t2m_dual_head":
            if tuple(spec.target_vars) != ("t2m_c",):
                raise ModelIntegrityError(f"{spec.model_tag}: expected target_vars=('t2m_c',), got {spec.target_vars!r}")
            t2m_list.append(
                TP08T2mShadowAdapter(
                    artifact_store,
                    model_tag=spec.model_tag,
                    artifact_id=spec.artifact_id,
                    expected_bundle_sha256=spec.bundle_sha256,
                    init_hours=spec.init_hours,
                    leads_hours=spec.leads_hours,
                    provenance_class=spec.provenance_class,
                    domain_note=spec.domain_note,
                    allow_18h=(allow_app_18h if spec.model_tag == _APP else False),
                    num_threads=num_threads,
                )
            )
        elif spec.model_tag == "tp08_tmax_official":
            if tuple(spec.target_vars) != ("tmax_24h_c",):
                raise ModelIntegrityError(f"{spec.model_tag}: expected target_vars=('tmax_24h_c',), got {spec.target_vars!r}")
            tmax_spec = spec
        elif spec.model_tag == "tp08_tmin_official":
            if tuple(spec.target_vars) != ("tmin_24h_c",):
                raise ModelIntegrityError(f"{spec.model_tag}: expected target_vars=('tmin_24h_c',), got {spec.target_vars!r}")
            tmin_spec = spec
        elif spec.model_tag == "tp08_wind10m":
            if tuple(spec.target_vars) != ("wind10m_ms",):
                raise ModelIntegrityError(f"{spec.model_tag}: expected target_vars=('wind10m_ms',), got {spec.target_vars!r}")
            wind_spec = spec
        else:
            raise ModelIntegrityError(f"No TP-0.8 adapter for enabled tag {spec.model_tag!r}")

    extrema_pair: TP08ExtremaOfficialPairAdapter | None = None
    if tmax_spec is not None and tmin_spec is not None:
        if tmax_spec.init_hours != tmin_spec.init_hours or tmax_spec.leads_hours != tmin_spec.leads_hours:
            raise ModelIntegrityError("tp08_tmax_official and tp08_tmin_official must declare identical init_hours and leads_hours")
        extrema_pair = TP08ExtremaOfficialPairAdapter(
            artifact_store,
            tmax_artifact_id=tmax_spec.artifact_id or "tp08_tmax_official",
            tmin_artifact_id=tmin_spec.artifact_id or "tp08_tmin_official",
            expected_tmax_sha256=tmax_spec.bundle_sha256,
            expected_tmin_sha256=tmin_spec.bundle_sha256,
            init_hours=tmax_spec.init_hours,
            leads_hours=tmax_spec.leads_hours,
            num_threads=num_threads,
        )
    elif (tmax_spec is None) != (tmin_spec is None):
        raise ModelIntegrityError("tp08_tmax_official and tp08_tmin_official must be enabled together as a coupled pair")

    wind_adapter: TP08Wind10mShadowAdapter | None = None
    if wind_spec is not None:
        wind_adapter = TP08Wind10mShadowAdapter(
            artifact_store,
            artifact_id=wind_spec.artifact_id or "tp08_wind10m",
            expected_bundle_sha256=wind_spec.bundle_sha256,
            init_hours=wind_spec.init_hours,
            leads_hours=wind_spec.leads_hours,
            num_threads=num_threads,
        )

    return TP08AdapterSuite(
        t2m_adapters=tuple(t2m_list),
        extrema_pair=extrema_pair,
        wind_adapter=wind_adapter,
    )

