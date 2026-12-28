"""Strict, immutable model registry snapshots and explicit shadow adapter dispatch."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import InitVar, dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Mapping, Protocol

import pandas as pd

from .artifact_store import (
    FrozenArtifactStore,
    ModelIntegrityError,
    _assert_no_symlinks_and_regular_file,
    _file_map_digest,
    _read_file,
    _validate_logical_path,
    load_json_strict,
)
from .feature_bridge import SeedBundle
from .schemas import (
    FROZEN_DIURNAL_PRIOR_SHA256,
    FROZEN_TP06_D100_SHA256,
    FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256,
    FROZEN_TP07_EXT_T2M_BUNDLE_SHA256,
    FROZEN_TP07_PRIOR_SHA256,
    FROZEN_V04_LEGACY_SHA256,
    TARGET_VARS,
    Arrival,
)


MODEL_REGISTRY_SCHEMA_VERSION: Final = "path_clite_v22_model_registry_v1"
TP08_ADAPTER_IDS: Final = MappingProxyType({
    "tp08_t2m_core_00z_24_72": "tp08_t2m_dual_head",
    "tp08_t2m_ext_12_168": "tp08_t2m_dual_head",
    "tp08_t2m_app_6_18_g1": "tp08_t2m_dual_head",
    "tp08_tmax_official": "tp08_extrema_official",
    "tp08_tmin_official": "tp08_extrema_official",
    "tp08_wind10m": "tp08_wind10m",
})
FROZEN_ARTIFACT_ADAPTER_IDS: Final[frozenset[str]] = frozenset({
    "tp07_dual_head",
    "tp07_ext_t2m",
    "fair_cal_single",
    "fair_cal_diurnal",
    "tp06_d100",
    "v04_legacy",
    "tp08_t2m_dual_head",
    "tp08_extrema_official",
    "tp08_wind10m",
})
ALLOWED_ADAPTER_IDS: Final[frozenset[str]] = FROZEN_ARTIFACT_ADAPTER_IDS | {
    "legacy_adapt_lapse",
    "legacy_fixed_cal",
    "zero_ml_wind_consensus",
    "official_passthrough",
    "class4_passthrough",
    "tp085_reserved",
}

_V21_ALL_LEADS: Final[tuple[int, ...]] = (6, 12, 24, 48, 72, 120, 168)
_V21_ALL_TARGETS: Final[tuple[str, ...]] = ("t2m_c", "wind10m_ms", "tmax_24h_c", "tmin_24h_c")

# Keep full baseline pins independent of the registry being checked, including when a
# caller loads an edited registry or omits the artifact store for inspection.
# Tuple order: (model_tag, adapter_id, artifact_id, target_vars, init_hours, leads_hours,
#               provenance_class, is_official_agency, bundle_sha256)
_V21_PINS: Final[tuple[tuple[str, str, str | None, tuple[str, ...], tuple[int, ...], tuple[int, ...], str, bool, str], ...]] = (
    ("tp07_round1", "tp07_dual_head", "tp07_round1_frozen", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "tp07_frozen_dual_head", False, FROZEN_TP07_DUAL_HEAD_BUNDLE_SHA256),
    ("tp07_ext_t2m", "tp07_ext_t2m", "tp07_ext_t2m", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "tp07_ext_t2m_diurnal_dual_head", False, FROZEN_TP07_EXT_T2M_BUNDLE_SHA256),
    ("fair_cal_aifs", "fair_cal_single", "tp07_round1_prior", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "fair_cal_single_model_t3a", False, FROZEN_TP07_PRIOR_SHA256),
    ("fair_cal_ifs", "fair_cal_single", "tp07_round1_prior", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "fair_cal_single_model_t3a", False, FROZEN_TP07_PRIOR_SHA256),
    ("fair_cal_gfs", "fair_cal_single", "tp07_round1_prior", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "fair_cal_single_model_t3a", False, FROZEN_TP07_PRIOR_SHA256),
    ("fair_cal_eqw_big3", "fair_cal_single", "tp07_round1_prior", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "fair_cal_zero_ml_bridge_t4a", False, FROZEN_TP07_PRIOR_SHA256),
    ("fair_cal_diurnal_aifs", "fair_cal_diurnal", "tp07_diurnal_prior", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "fair_cal_diurnal_single_model_t3a", False, FROZEN_DIURNAL_PRIOR_SHA256),
    ("fair_cal_diurnal_ifs", "fair_cal_diurnal", "tp07_diurnal_prior", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "fair_cal_diurnal_single_model_t3a", False, FROZEN_DIURNAL_PRIOR_SHA256),
    ("fair_cal_diurnal_gfs", "fair_cal_diurnal", "tp07_diurnal_prior", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "fair_cal_diurnal_single_model_t3a", False, FROZEN_DIURNAL_PRIOR_SHA256),
    ("fair_cal_diurnal_eqw_big3", "fair_cal_diurnal", "tp07_diurnal_prior", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "fair_cal_diurnal_zero_ml_bridge_t4a", False, FROZEN_DIURNAL_PRIOR_SHA256),
    ("adapt_lapse", "legacy_adapt_lapse", None, ("t2m_c",), (0, 12), _V21_ALL_LEADS, "physics_adaptive_lapse_prior", False, "cf89bdf30e6741e1f43a99a8692dfdc53b6e396f4ade5ed7c76846d218c28022"),
    ("fixed_cal", "legacy_fixed_cal", None, ("t2m_c",), (0, 12), _V21_ALL_LEADS, "legacy_fixed_cal_120d", False, "a7ae50c90002533114c6a53ee5fc6bb503f490ad85065253eea39c674fcc78bf"),
    ("tp06_d100", "tp06_d100", "tp06_d100", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "tp06_frozen_lgbm_existing_only", False, _file_map_digest(FROZEN_TP06_D100_SHA256)),
    ("v04_legacy", "v04_legacy", "v04_legacy", ("t2m_c",), (0, 12), _V21_ALL_LEADS, "tp04_frozen_neural_solar_fixed", False, FROZEN_V04_LEGACY_SHA256["legacy_weights.npz"]),
    ("eqw_big3_wind", "zero_ml_wind_consensus", None, ("wind10m_ms",), (0, 12), _V21_ALL_LEADS, "zero_ml_wind_consensus", False, "58649e6a7574ad31e639342b4f8088c4a4dc86eaaec1c52c5fd17a11af3418ec"),
    ("raw_ecmwf_aifs_single", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_raw_nwp", True, "87df5ab2873eb6de8b0d662e0fd6cfe42e1b4055038750a6e5599fe418b7a6a4"),
    ("raw_ecmwf_ifs_hres", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_raw_nwp", True, "9783167795ae744a9d80479cc78cb6fb5cfabdf9fdf4a818e0e2237703967b22"),
    ("raw_noaa_gfs", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_raw_nwp", True, "14b4f09c14e9f7865bbc2e147fcda60d614b796ecd5cf1ab95c5042879749c7c"),
    ("raw_noaa_aigfs", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_raw_nwp", True, "d009a9eb19f9fc46e91cfd31f8c849926edcb87b9ec29c64bc6028a26fe8819c"),
    ("raw_noaa_gefs_avg", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_raw_nwp", True, "40b7af530bd1b28e46e635cbf117fddaf972a58f6b9bbf2fc5b9653e244d477c"),
    ("raw_dwd_icon_global", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_raw_nwp", True, "cc15efa42e9ffee1d467cc11e3eb20302b12201080f037ebdfb8d8c5c5dd6c32"),
    ("raw_cma_grapes_global", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_raw_nwp", True, "75f19f04480a95055bbf866303380e5feb186e9f0f3aa01110904f5c0d006a3f"),
    ("dwd_mosmix", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_station_mos", True, "d6683ab5097289e5aefc209b4d4a901e4934af75ea7c35c3b7153f29dd075b6b"),
    ("naefs_bc_mean", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_gridded_bc_ensemble", True, "d06294143442d9495243a7324e23a16725af54c33394cd2af0f586c1fdafdc1c"),
    ("naefs_bc_p50", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_gridded_bc_ensemble", True, "4751dd599a1a41d532abea95b39e5221ea3a3994bb30e1b90efb1e9b35ebf689"),
    ("ecmwf_ifs_0p1", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_highres_nwp", True, "1001e66bb7c0c02bc1b571f522d330314edb34adf2fb10adce07797dcc2c4235"),
    ("ecmwf_ifs_0p1_ens_mean", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_highres_nwp", True, "89af3c7bc69b5adac31a7a9c7d9df2b98356b1521cac00ee1e4c5f08fb7f8f85"),
    ("ecmwf_aifs_ens_mean", "official_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "official_ai_ensemble", True, "588f4656f7a710db31985c617ecc7a1b5c2e386a884b7900aa1110482e235da0"),
    ("ref_class4_open_meteo_ecmwf_ifs025", "class4_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "class4_third_party_dem_ref", False, "08ff61d034b2a649a02df3f8350520eb61700a52a04ded9fa1e772cb53721680"),
    ("ref_class4_open_meteo_ecmwf_aifs025_single", "class4_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "class4_third_party_dem_ref", False, "73aabfd90787d4a0b8deb9b433899076e52676a41dd9c9445acbb742e770daa4"),
    ("ref_class4_open_meteo_gfs_global", "class4_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "class4_third_party_dem_ref", False, "3abc6fc1070600a7d7008507bca13b4c864b97ffd6248fabc4d28d62c3b8e7a1"),
    ("ref_class4_open_meteo_ecmwf_ifs", "class4_passthrough", None, _V21_ALL_TARGETS, (0, 12), _V21_ALL_LEADS, "class4_third_party_dem_ref", False, "5da5d511874b21c210695d6d42fb8077622bd34030767f4d0eadfafd95246bf4"),
)
REQUIRED_V21_MODELS: Final[dict[str, dict[str, Any]]] = {
    tag: {
        "model_tag": tag,
        "adapter_id": adapter_id,
        "artifact_id": artifact_id,
        "target_vars": target_vars,
        "init_hours": init_hours,
        "leads_hours": leads_hours,
        "provenance_class": provenance,
        "is_official_agency": official,
        "bundle_sha256": digest,
    }
    for (
        tag,
        adapter_id,
        artifact_id,
        target_vars,
        init_hours,
        leads_hours,
        provenance,
        official,
        digest,
    ) in _V21_PINS
}


@dataclass(frozen=True)
class ModelSpec:
    model_tag: str
    adapter_id: str
    enabled: bool
    artifact_id: str | None
    bundle_sha256: str | None
    target_vars: tuple[str, ...]
    init_hours: tuple[int, ...]
    leads_hours: tuple[int, ...]
    provenance_class: str
    domain_note: str
    is_official_agency: bool
    history_policy: str
    feature_policy: str

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ModelSpec:
        return cls(**{k: tuple(v) if k in _ARRAYS else v for k, v in d.items()})

    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if k in _ARRAYS else v for k, v in vars(self).items()}


@dataclass(frozen=True)
class PredictionContext:
    cycle_utc: pd.Timestamp
    cutoff_utc: pd.Timestamp
    cutoff_channel: str
    cutoff_mode: str
    admitted_df: pd.DataFrame
    live_wide: pd.DataFrame
    history_df: pd.DataFrame
    arrivals: Mapping[tuple[str, int, str, str], Arrival]
    seed_bundle: SeedBundle


@dataclass(frozen=True)
class PredictionBatch:
    model_tag: str
    rows_df: pd.DataFrame
    target_vars: tuple[str, ...] = ()
    models_used: tuple[str, ...] = ()
    field_groups_used: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)
    quantiles_audit: list[dict[str, Any]] = field(default_factory=list)
    skipped_reasons: dict[str, int] = field(default_factory=dict)


class ShadowAdapter(Protocol):
    def verify_integrity(self) -> Mapping[str, str]: ...

    def supports(self, ctx: PredictionContext) -> bool: ...

    def predict(self, ctx: PredictionContext) -> PredictionBatch: ...


_MODEL_KEYS = frozenset(f.name for f in fields(ModelSpec))
_MODEL_TAG = re.compile(r"[a-z][a-z0-9_]{0,95}")
_ADAPTER_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DESCRIPTORS = ("provenance_class", "domain_note", "history_policy", "feature_policy")
_ARRAYS = ("target_vars", "init_hours", "leads_hours")
_UNOFFICIAL_PREFIXES = (
    "tp06_", "tp07_", "tp08_", "tp085_", "fair_cal_", "adapt_lapse",
    "fixed_cal", "v04_", "eqw_", "ref_class4_",
)
_EXECUTION_PATTERN = re.compile(
    r"__import__|\b(?:eval|exec|compile|os\.system|os\.popen)\s*\(|\bsubprocess\.|\$\(|\x60",
    re.IGNORECASE,
)


def validate_registry_payload(payload: Any) -> None:
    """Validate the closed v1 schema before constructing specs or interpreting IDs."""
    if not isinstance(payload, dict) or payload.keys() != {"schema_version", "models"}:
        raise ModelIntegrityError("Registry requires exactly schema_version and models")
    if payload["schema_version"] != MODEL_REGISTRY_SCHEMA_VERSION:
        raise ModelIntegrityError("Unsupported model registry schema_version")
    models = payload["models"]
    if not isinstance(models, list) or not models:
        raise ModelIntegrityError("Registry models must be a non-empty list")
    for index, item in enumerate(models):
        if not isinstance(item, dict) or item.keys() != _MODEL_KEYS:
            raise ModelIntegrityError(f"Missing or unexpected properties in models[{index}]")
        for key, pattern in (("model_tag", _MODEL_TAG), ("adapter_id", _ADAPTER_ID)):
            if not isinstance(item[key], str) or not pattern.fullmatch(item[key]):
                raise ModelIntegrityError(f"Invalid {key} in models[{index}]")
        tag = item["model_tag"]
        for key in ("enabled", "is_official_agency"):
            if type(item[key]) is not bool:
                raise ModelIntegrityError(f"{tag}: {key} must be a boolean")
        for key in (*_DESCRIPTORS, "artifact_id"):
            if key == "artifact_id" and item[key] is None:
                continue
            if not isinstance(item[key], str) or not item[key]:
                raise ModelIntegrityError(f"{tag}: {key} must be a non-empty string")
        digest = item["bundle_sha256"]
        if digest is not None and (not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
            raise ModelIntegrityError(f"{tag}: invalid bundle_sha256")
        for key in _ARRAYS:
            values = item[key]
            if not isinstance(values, list) or not values:
                raise ModelIntegrityError(f"{tag}: {key} must be a non-empty list")
            if key == "target_vars":
                valid = all(isinstance(v, str) and v in TARGET_VARS for v in values)
            elif key == "init_hours":
                valid = all(type(v) is int and v in (0, 12) for v in values)
            else:
                valid = all(type(v) is int and 1 <= v <= 32767 for v in values)
            if not valid or len(set(values)) != len(values):
                raise ModelIntegrityError(f"{tag}: invalid or duplicate values in {key}")


def _is_placeholder_sha256(sha: str) -> bool:
    return sha == "0" * 64 or len(set(sha)) <= 2


def validate_registry_specs(
    specs: tuple[ModelSpec, ...], *, require_v21_baseline: bool = True,
) -> None:
    by_tag: dict[str, ModelSpec] = {}
    for spec in specs:
        tag = spec.model_tag
        if not _MODEL_TAG.fullmatch(tag) or tag in by_tag:
            raise ModelIntegrityError(f"Duplicate or non-canonical model_tag: {tag!r}")
        by_tag[tag] = spec
        if spec.adapter_id not in ALLOWED_ADAPTER_IDS:
            raise ModelIntegrityError(f"{tag}: unknown adapter_id {spec.adapter_id!r}")
        for key in (*_DESCRIPTORS, "artifact_id"):
            value = getattr(spec, key)
            if value is not None and _EXECUTION_PATTERN.search(value):
                raise ModelIntegrityError(f"{tag}: executable expression in {key}")
        if (tag.startswith(_UNOFFICIAL_PREFIXES) or spec.adapter_id != "official_passthrough") and spec.is_official_agency is not False:
            raise ModelIntegrityError(f"{tag}: is_official_agency must be false")

        artifact = spec.artifact_id
        if artifact is not None:
            _validate_logical_path(artifact)
            if "/" in artifact or ".." in artifact:
                raise ModelIntegrityError(f"{tag}: unsafe artifact_id {artifact!r}")
        reserved = (
            tag.startswith("tp085_")
            or spec.adapter_id == "tp085_reserved"
            or spec.provenance_class == "tp085_reserved"
            or spec.domain_note == "reserved_disabled_unreleased"
        )
        digest = spec.bundle_sha256
        if reserved:
            if spec.enabled:
                raise ModelIntegrityError(f"{tag}: reserved TP-0.8.5 slot cannot be enabled in v2.2")
            if (
                spec.adapter_id != "tp085_reserved"
                or artifact is not None
                or digest is not None
                or spec.provenance_class != "tp085_reserved"
                or spec.domain_note != "reserved_disabled_unreleased"
            ):
                raise ModelIntegrityError(f"{tag}: invalid disabled TP-0.8.5 slot")
        elif spec.enabled:
            if digest is None or not _SHA256.fullmatch(digest) or _is_placeholder_sha256(digest):
                raise ModelIntegrityError(f"{tag}: missing, invalid or placeholder bundle_sha256")
            if artifact is None and spec.adapter_id in FROZEN_ARTIFACT_ADAPTER_IDS:
                raise ModelIntegrityError(f"{tag}: enabled model requires artifact_id")
        if tag.startswith("tp08_") or spec.adapter_id.startswith("tp08_"):
            if TP08_ADAPTER_IDS.get(tag) != spec.adapter_id:
                raise ModelIntegrityError(f"{tag}: non-canonical model_tag / adapter_id binding {spec.adapter_id!r}")

    if require_v21_baseline:
        for tag, pins in REQUIRED_V21_MODELS.items():
            spec = by_tag.get(tag)
            if spec is None or spec.enabled is not True:
                raise ModelIntegrityError(f"Required v2.1 baseline missing or disabled: {tag}")
            for key, expected in pins.items():
                if getattr(spec, key) != expected:
                    raise ModelIntegrityError(f"{tag}: v2.1 baseline {key} mismatch")


def _store_is_locked(store: FrozenArtifactStore) -> bool:
    # Older stores expose the lock path directly.
    return store.is_locked if hasattr(store, "is_locked") else store.lock_path is not None


@dataclass(frozen=True, eq=False)
class ShadowModelRegistry:
    """Keep immutable model declarations separate from runtime adapter bindings."""

    _specs: tuple[ModelSpec, ...]
    artifact_store: FrozenArtifactStore | None = None
    source_path: Path | None = None
    require_v21_baseline: InitVar[bool] = True
    _by_tag: Mapping[str, ModelSpec] = field(init=False, repr=False)
    _canonical_bytes: bytes = field(init=False, repr=False)
    _registry_sha256: str = field(init=False)
    _adapters: dict[str, ShadowAdapter] = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self, require_v21_baseline: bool) -> None:
        self.validate(require_v21_baseline=require_v21_baseline)
        payload = {
            "schema_version": MODEL_REGISTRY_SCHEMA_VERSION,
            "models": [s.to_dict() for s in self._specs],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        object.__setattr__(self, "_by_tag", MappingProxyType({s.model_tag: s for s in self._specs}))
        object.__setattr__(self, "_canonical_bytes", canonical)
        object.__setattr__(self, "_registry_sha256", hashlib.sha256(canonical).hexdigest())

    @classmethod
    def load(
        cls, path: Path | str, *, artifact_store: FrozenArtifactStore | None = None,
        require_v21_baseline: bool = True,
    ) -> ShadowModelRegistry:
        raw_path = Path(path).absolute()
        checked = _assert_no_symlinks_and_regular_file(raw_path.parent, raw_path.name)
        payload = load_json_strict(_read_file(checked), source_name=str(checked))
        return cls._snapshot(payload, artifact_store, checked, require_v21_baseline)

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, Any], *, artifact_store: FrozenArtifactStore | None = None,
        require_v21_baseline: bool = True,
    ) -> ShadowModelRegistry:
        if isinstance(payload, Mapping):
            payload = dict(payload)
        return cls._snapshot(payload, artifact_store, None, require_v21_baseline)

    @classmethod
    def _snapshot(
        cls, payload: Any, store: FrozenArtifactStore | None, source: Path | None, baseline: bool,
    ) -> ShadowModelRegistry:
        validate_registry_payload(payload)
        specs = tuple(ModelSpec.from_dict(item) for item in payload["models"])
        return cls(specs, store, source, baseline)

    def validate(self, *, require_v21_baseline: bool = True) -> None:
        validate_registry_specs(self._specs, require_v21_baseline=require_v21_baseline)

    def verify_all(self) -> dict[str, str]:
        store = self.artifact_store
        if store is None:
            raise ModelIntegrityError("An artifact store is required to verify the registry")
        if _store_is_locked(store):
            store.verify_all_locked()
        for spec in self.enabled_specs():
            if spec.artifact_id is not None:
                actual = store.verify_bundle(spec.artifact_id)
                if actual != spec.bundle_sha256:
                    raise ModelIntegrityError(
                        f"{spec.model_tag}: bundle_sha256 mismatch {actual} != {spec.bundle_sha256}"
                    )
        return self.ledger_bundle_map()

    def specs(self) -> tuple[ModelSpec, ...]:
        return self._specs

    def enabled_specs(self) -> tuple[ModelSpec, ...]:
        return tuple(s for s in self._specs if s.enabled)

    def disabled_specs(self) -> tuple[ModelSpec, ...]:
        return tuple(s for s in self._specs if not s.enabled)

    def get_spec(self, model_tag: str) -> ModelSpec | None:
        return self._by_tag.get(model_tag)

    def enabled_tp08_specs(self) -> tuple[ModelSpec, ...]:
        return tuple(s for s in self.enabled_specs() if s.model_tag.startswith("tp08_"))

    def ledger_bundle_map(self) -> dict[str, str]:
        return dict(sorted((s.model_tag, str(s.bundle_sha256)) for s in self.enabled_specs()))

    def registry_sha256(self) -> str:
        return self._registry_sha256

    def register_adapter(self, model_tag: str, adapter: ShadowAdapter) -> None:
        if model_tag not in self._by_tag:
            raise ModelIntegrityError(f"Cannot register adapter for unknown tag {model_tag!r}")
        self._adapters[model_tag] = adapter

    def predict_all(self, ctx: PredictionContext) -> list[PredictionBatch]:
        batches = []
        for spec in self.enabled_specs():
            adapter = self._adapters.get(spec.model_tag)
            if adapter is not None and adapter.supports(ctx):
                batches.append(adapter.predict(ctx))
        return batches
