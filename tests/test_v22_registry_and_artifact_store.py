"""Offline adversarial checks for the v2.2 registry, frozen models and release boundary."""

from __future__ import annotations

import builtins
import gzip
import hashlib
import io
import json
import os
import shutil
import socket
import tarfile
import tempfile
import tracemalloc
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import lightgbm as lgb
import numpy as np
import pytest

from path_clite_v2.artifact_store import (
    ExternalReleaseAssetLock,
    FrozenArtifactStore,
    ModelIntegrityError,
    bounded_gzip_decompress,
    verify_external_release_asset,
)
from path_clite_v2.deploy_repo import _audit_staging_main_tree, _check_byte_budgets
from path_clite_v2.registry import PredictionContext, ShadowAdapter, ShadowModelRegistry
from path_clite_v2.schemas import resolve_paths
from path_clite_v2.shadow_engine_v2 import ShadowEngineV2
from path_clite_v2.tp08_adapters import load_tp08_adapters
from tp07.models.cold_head import ColdStartHead
from tp07.models.hist_head import HistoryResidualHead


BUNDLE = Path(__file__).resolve().parents[1] / "bundle"
MODELS = BUNDLE / "models"
REGISTRY = BUNDLE / "registry" / "model_registry.json"
LOCK = BUNDLE / "registry" / "artifact_lock.json"
MIB = 1024**2

# Independent inventories keep a missing pin or model from reducing test coverage.
TP07 = {"tp07_round1", "tp07_ext_t2m"}
FAIR_CAL = {
    f"fair_cal_{variant}{source}"
    for variant in ("", "diurnal_")
    for source in ("aifs", "ifs", "gfs", "eqw_big3")
}
CLASS4 = {
    f"ref_class4_open_meteo_{source}"
    for source in ("ecmwf_ifs025", "ecmwf_aifs025_single", "gfs_global", "ecmwf_ifs")
}
PINNED_ARTIFACTS = TP07 | FAIR_CAL | {"tp06_d100", "v04_legacy"}
V21 = PINNED_ARTIFACTS | CLASS4 | {
    "adapt_lapse", "fixed_cal", "eqw_big3_wind", "raw_ecmwf_aifs_single",
    "raw_ecmwf_ifs_hres", "raw_noaa_gfs", "raw_noaa_aigfs", "raw_noaa_gefs_avg",
    "raw_dwd_icon_global", "raw_cma_grapes_global", "dwd_mosmix", "naefs_bc_mean",
    "naefs_bc_p50", "ecmwf_ifs_0p1", "ecmwf_ifs_0p1_ens_mean", "ecmwf_aifs_ens_mean",
}
TP08 = {
    "tp08_t2m_core_00z_24_72", "tp08_t2m_ext_12_168", "tp08_t2m_app_6_18_g1",
    "tp08_tmax_official", "tp08_tmin_official", "tp08_wind10m",
}
RESERVED = {
    "tp085_t2m_core", "tp085_t2m_ext", "tp085_t2m_app",
    "tp085_tmax_official", "tp085_tmin_official", "tp085_wind10m",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def payload():
    return json.loads(REGISTRY.read_bytes())


def _row(payload, tag):
    return next(row for row in payload["models"] if row["model_tag"] == tag)


def _write_registry(tmp_path, payload):
    path = tmp_path / "model_registry.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_r01_duplicate_model_tag_rejected(tmp_path, payload):
    duplicate = dict(_row(payload, "tp07_round1"), domain_note="different_declaration")
    payload["models"].append(duplicate)
    path = _write_registry(tmp_path, payload)
    with pytest.raises(ModelIntegrityError, match="Duplicate.*model_tag"):
        ShadowModelRegistry.load(path)


@pytest.mark.parametrize("tag", [
    "Tp08_wind", "tp08 wind", " tp08_wind", "tp08_wind\n", "tp08\twind",
    "tp08-wind", "tp08.wind", "a/b", "_wind", "8wind", "café", "", "a" * 97,
])
def test_r02_illegal_model_tag_rejected(tmp_path, payload, tag):
    # Rename an optional model so the required baseline remains complete.
    _row(payload, "tp08_wind10m")["model_tag"] = tag
    path = _write_registry(tmp_path, payload)
    with pytest.raises(ModelIntegrityError, match="model_tag"):
        ShadowModelRegistry.load(path)


def test_r03_unknown_adapter_id_rejected(tmp_path, payload):
    _row(payload, "tp08_wind10m")["adapter_id"] = "unregistered_weather_adapter"
    path = _write_registry(tmp_path, payload)
    with pytest.raises(ModelIntegrityError, match="unknown adapter_id"):
        ShadowModelRegistry.load(path)


@pytest.mark.parametrize(("scope", "key", "value"), [
    ("root", "python_module", "os"),
    ("model", "python_module", "os"),
    ("model", "python_class", "Booster"),
    ("model", "eval", "1 + 1"),
    ("model", "command", "echo invalid"),
    ("model", "domain_note", "__import__('os').getcwd()"),
    ("model", "domain_note", "eval ('2 + 2')"),
    ("model", "domain_note", "subprocess.run(['true'])"),
    ("model", "artifact_id", "$(echo model)"),
    ("model", "artifact_id", "os.system('true')"),
])
def test_r04_registry_execution_keys_and_expressions_rejected(tmp_path, payload, scope, key, value):
    target = payload if scope == "root" else _row(payload, "tp08_wind10m")
    target[key] = value
    path = _write_registry(tmp_path, payload)
    with pytest.raises(ModelIntegrityError):
        ShadowModelRegistry.load(path)


@pytest.mark.parametrize("tag", sorted(RESERVED))
@pytest.mark.parametrize(("artifact_id", "digest"), [
    (None, None),
    (None, "0" * 64),
    (None, _sha(b"non-placeholder")),
    ("tp08_wind10m", None),
    ("tp08_wind10m", "0" * 64),
])
def test_r05_enabled_empty_or_placeholder_slot_rejected(payload, tag, artifact_id, digest):
    _row(payload, tag).update(enabled=True, artifact_id=artifact_id, bundle_sha256=digest)
    with pytest.raises(ModelIntegrityError, match=tag):
        ShadowModelRegistry.from_payload(payload)


def test_r06_disabled_slots_never_download_register_in_ledger_or_predict(tmp_path, payload, monkeypatch):
    network = Mock(side_effect=AssertionError("disabled slot attempted network access"))
    monkeypatch.setattr(socket, "getaddrinfo", network)
    monkeypatch.setattr(socket.socket, "connect", network)
    monkeypatch.setattr(socket.socket, "connect_ex", network)
    payload["models"] = [row for row in payload["models"] if row["model_tag"].startswith("tp085_")]
    store = FrozenArtifactStore.from_directory(tmp_path)
    registry = ShadowModelRegistry.from_payload(
        payload, artifact_store=store, require_v21_baseline=False,
    )
    assert {s.model_tag for s in registry.disabled_specs()} == RESERVED
    assert all(s.artifact_id is None and s.bundle_sha256 is None for s in registry.specs())
    assert registry.enabled_specs() == ()
    assert registry.ledger_bundle_map() == {}
    assert registry.verify_all() == {}
    assert not load_tp08_adapters(registry, store)

    # Even explicitly bound adapters that would accept this cycle must stay idle.
    adapter = Mock(spec=ShadowAdapter)
    adapter.supports.return_value = True
    for tag in RESERVED:
        registry.register_adapter(tag, adapter)
    assert registry.predict_all(Mock(spec=PredictionContext)) == []
    adapter.supports.assert_not_called()
    adapter.predict.assert_not_called()
    network.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("tag", sorted(V21))
@pytest.mark.parametrize("change", ["delete", "disable"])
def test_r07_every_required_v21_model_must_remain_enabled(payload, tag, change):
    model = _row(payload, tag)
    if change == "delete":
        payload["models"].remove(model)
    else:
        model["enabled"] = False
    with pytest.raises(ModelIntegrityError, match=tag):
        ShadowModelRegistry.from_payload(payload)


@pytest.mark.parametrize("tag", sorted(TP08 | TP07 | FAIR_CAL | CLASS4))
def test_r08_non_agency_models_cannot_claim_official_status(payload, tag):
    _row(payload, tag)["is_official_agency"] = True
    with pytest.raises(ModelIntegrityError, match="is_official_agency"):
        ShadowModelRegistry.from_payload(payload, require_v21_baseline=False)


@pytest.mark.parametrize(("artifact_id", "relative"), [
    ("tp07_round1_frozen", "tp07_round1_frozen/hist_head/hist_s7001_f0.txt.gz"),
    ("tp08_wind10m", "tp08_extvars_frozen/tp08_ext_wind10m/causal_lag0/event_hist_7005.txt.gz"),
])
@pytest.mark.parametrize("change", ["missing", "extra"])
def test_r09_locked_file_set_changes_rejected(tmp_path, artifact_id, relative, change):
    models = shutil.copytree(MODELS, tmp_path / "models")
    store = FrozenArtifactStore(models, LOCK)
    assert store.verify_all_locked()[artifact_id] == store.verify_bundle(artifact_id)
    file = models / relative
    if change == "missing":
        file.unlink()
    else:
        file.with_name(".unapproved").write_bytes(b"unexpected hidden file")
    with pytest.raises(ModelIntegrityError, match="File set mismatch"):
        store.verify_bundle(artifact_id)
    with pytest.raises(ModelIntegrityError, match="File set mismatch"):
        store.verify_all_locked()


@pytest.mark.parametrize(("head", "loader"), [("cold", ColdStartHead), ("hist", HistoryResidualHead)])
@pytest.mark.parametrize(("change", "reason"), [
    ("feature_order", "feature mismatch"),
    ("missing_seed", "booster seeds"),
    ("wrong_head", "Expected .* head"),
])
def test_r10_inconsistent_booster_metadata_rejected(tmp_path, head, loader, change, reason):
    # Standalone head loading avoids an outer manifest failure. All booster hashes stay valid.
    root = shutil.copytree(MODELS / "tp07_round1_frozen" / f"{head}_head", tmp_path / "head")
    store = FrozenArtifactStore.from_directory(root)
    assert loader.load_from_store(store, num_threads=1).is_fitted_
    path = root / "meta.json"
    meta = json.loads(path.read_bytes())
    if change == "feature_order":
        names = meta["feature_names"]
        names[0], names[1] = names[1], names[0]
    elif change == "missing_seed":
        del meta["booster_files"]["7003"]
    else:
        meta["head"] = "hist" if head == "cold" else "cold"
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        loader.load_from_store(store, num_threads=1)


def test_r11_registry_snapshot_survives_valid_on_disk_replacement(tmp_path, payload):
    path = _write_registry(tmp_path, payload)
    original = ShadowModelRegistry.load(path)
    digest = _sha(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    enabled = [row for row in payload["models"] if row["enabled"]]
    ledger = {row["model_tag"]: row["bundle_sha256"] for row in enabled}
    assert original.registry_sha256() == digest
    assert [s.to_dict() for s in original.enabled_specs()] == enabled
    assert original.ledger_bundle_map() == ledger

    replacement = json.loads(path.read_bytes())
    _row(replacement, "tp08_wind10m")["enabled"] = False
    _row(replacement, "tp08_tmax_official")["domain_note"] = "changed_on_disk"
    _write_registry(tmp_path, replacement)
    fresh = ShadowModelRegistry.load(path)
    assert fresh.registry_sha256() != digest
    assert "tp08_wind10m" not in fresh.ledger_bundle_map()
    assert original.registry_sha256() == digest
    assert [s.to_dict() for s in original.enabled_specs()] == enabled
    assert original.ledger_bundle_map() == ledger


@pytest.mark.parametrize(("tag", "field"), [
    (tag, field) for tag in sorted(V21)
    for field in ("provenance_class", "is_official_agency", "bundle_sha256")
    if field != "bundle_sha256" or tag in PINNED_ARTIFACTS
])
def test_r12_v21_provenance_agency_and_bundle_pins_enforced(payload, tag, field):
    model = _row(payload, tag)
    model[field] = {
        "provenance_class": "different_provenance",
        "is_official_agency": not model["is_official_agency"],
        "bundle_sha256": _sha(b"plausible but substituted model"),
    }[field]
    with pytest.raises(ModelIntegrityError, match=field):
        ShadowModelRegistry.from_payload(payload)


LOGICAL = "tp06_frozen/D100_4041.txt"


@pytest.fixture
def booster_gz(tmp_path):
    """A private copy for direct logical reads against the production lock."""
    path = tmp_path / (LOGICAL + ".gz")
    path.parent.mkdir()
    shutil.copyfile(MODELS / (LOGICAL + ".gz"), path)
    store = FrozenArtifactStore(tmp_path, LOCK)
    assert store.read_verified_bytes(LOGICAL) == gzip.decompress(path.read_bytes())
    return path


def _store_with_changed_lock(tmp_path, **changes):
    lock = json.loads(LOCK.read_bytes())
    entry = next(item for item in lock["files"] if item["logical_path"] == LOGICAL)
    entry.update(changes)
    for field in ("compressed_bytes", "raw_bytes"):
        lock[f"total_{field}"] = sum(item[field] for item in lock["files"])
    path = tmp_path / "artifact_lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    return FrozenArtifactStore(tmp_path, path)


def _flip_byte(data):
    altered = bytearray(data)
    altered[len(data) // 2] ^= 1
    return bytes(altered)


def test_c01_flipped_compressed_byte_fails_stored_sha256(tmp_path, booster_gz):
    booster_gz.write_bytes(_flip_byte(booster_gz.read_bytes()))
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch for stored"):
        FrozenArtifactStore(tmp_path, LOCK).read_verified_bytes(LOGICAL)


def test_c02_rehashed_modified_plaintext_still_fails_raw_sha256(tmp_path, booster_gz):
    raw = gzip.decompress(booster_gz.read_bytes())
    forged = gzip.compress(_flip_byte(raw), compresslevel=9, mtime=0)
    booster_gz.write_bytes(forged)
    store = _store_with_changed_lock(
        tmp_path, compressed_bytes=len(forged), compressed_sha256=_sha(forged),
    )
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch for raw"):
        store.read_verified_bytes(LOGICAL)


def test_c03_identical_plaintext_with_new_gzip_timestamp_fails_stored_sha256(tmp_path, booster_gz):
    original = booster_gz.read_bytes()
    raw = gzip.decompress(original)
    recompressed = gzip.compress(raw, compresslevel=9, mtime=12345)
    assert recompressed != original and len(recompressed) == len(original)
    assert gzip.decompress(recompressed) == raw
    booster_gz.write_bytes(recompressed)
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch for stored"):
        FrozenArtifactStore(tmp_path, LOCK).read_verified_bytes(LOGICAL)


@pytest.mark.parametrize("cut", [1, 8, 15])
def test_c04_truncated_gzip_rejected(cut):
    data = gzip.compress(b"booster payload" * 100, mtime=0)
    with pytest.raises(ModelIntegrityError, match="Truncated gzip"):
        bounded_gzip_decompress(data[:-cut])


@pytest.mark.parametrize("suffix", [
    pytest.param(gzip.compress(b"second", mtime=0), id="multiple-members"),
    pytest.param(b"\x00unparsed garbage", id="trailing-garbage"),
])
def test_c05_gzip_requires_exactly_one_member_and_no_trailing_bytes(suffix):
    data = gzip.compress(b"first", mtime=0)
    with pytest.raises(ModelIntegrityError, match="Trailing data|multiple gzip members"):
        bounded_gzip_decompress(data + suffix)


@pytest.mark.parametrize("delta", [-1, 1])
def test_c06_valid_gzip_must_match_exact_locked_raw_length(tmp_path, booster_gz, delta):
    raw_length = len(gzip.decompress(booster_gz.read_bytes()))
    store = _store_with_changed_lock(tmp_path, raw_bytes=raw_length + delta)
    with pytest.raises(ModelIntegrityError, match="byte bound|Raw byte length mismatch"):
        store.read_verified_bytes(LOGICAL)


def test_c07_gzip_bomb_stops_at_one_mib_without_materializing_the_payload():
    # Generate the 50 MiB member incrementally, outside the measured operation.
    block = bytes(MIB)
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=9, mtime=0) as stream:
        for _ in range(50):
            stream.write(block)
    bomb = buffer.getvalue()
    assert len(bomb) < 64 * 1024
    assert int.from_bytes(bomb[-4:], "little") == 50 * MIB
    assert bounded_gzip_decompress(gzip.compress(block), max_bytes=MIB) == block

    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        baseline = tracemalloc.get_traced_memory()[0]
        with pytest.raises(ModelIntegrityError, match="exceeded byte bound"):
            bounded_gzip_decompress(bomb, max_bytes=MIB)
        peak = tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not tracing:
            tracemalloc.stop()
    # Allow for both an output buffer and intermediate chunks during inflation.
    assert peak < 4 * MIB


@pytest.mark.parametrize("locked", [False, True], ids=["standalone", "locked"])
@pytest.mark.parametrize("path", ["../outside", "/etc/passwd", "a\\b", "a\x00b", "a/../b"])
def test_c08_unsafe_logical_paths_rejected_before_lookup(tmp_path, path, locked):
    store = FrozenArtifactStore(tmp_path, LOCK if locked else None)
    with pytest.raises(ModelIntegrityError, match="Unsafe or non-canonical artifact path"):
        store.read_verified_bytes(path)


@pytest.mark.parametrize("locked", [False, True], ids=["standalone", "locked"])
@pytest.mark.parametrize("component", ["file", "parent"])
def test_c08_symlink_to_valid_in_bundle_content_rejected(tmp_path, booster_gz, locked, component):
    # Even resolving the link inside the root would return exactly the pinned bytes.
    link = booster_gz if component == "file" else booster_gz.parent
    target = link.rename(link.with_name("real_" + link.name))
    link.symlink_to(target, target_is_directory=target.is_dir())
    assert booster_gz.read_bytes() == (MODELS / (LOGICAL + ".gz")).read_bytes()
    store = FrozenArtifactStore(tmp_path, LOCK if locked else None)
    with pytest.raises(ModelIntegrityError, match="Symlink"):
        store.read_verified_bytes(LOGICAL)


@pytest.mark.parametrize("locked", [False, True], ids=["standalone", "locked"])
def test_c09_dual_plaintext_and_gzip_paths_always_rejected(tmp_path, booster_gz, locked):
    store = FrozenArtifactStore(tmp_path, LOCK if locked else None)
    raw = store.read_verified_bytes(LOGICAL)
    (tmp_path / LOGICAL).write_bytes(raw)
    with pytest.raises(ModelIntegrityError, match="Ambiguous dual"):
        store.read_verified_bytes(LOGICAL)
    with pytest.raises(ModelIntegrityError, match="Ambiguous dual"):
        store.exists(LOGICAL)


def test_c10_load_and_verify_all_enabled_models_without_temporary_files(tmp_path, monkeypatch, payload):
    paths = resolve_paths(bundle_dir=BUNDLE, seed_dir=BUNDLE / "seed", artifacts_dir=tmp_path)
    expected = {m["model_tag"]: m["bundle_sha256"] for m in payload["models"] if m["enabled"]}
    assert set(expected) == V21 | TP08
    expected_boosters = {
        entry["logical_path"] for entry in json.loads(LOCK.read_bytes())["files"]
        if entry["codec"] == "gzip"
    }
    assert len(expected_boosters) == 92
    loaded = set()
    load_booster = FrozenArtifactStore.load_booster

    def record_load(store, logical_path, **kwargs):
        assert store.models_root == MODELS and store.lock_path == LOCK
        booster = load_booster(store, logical_path, **kwargs)
        loaded.add(logical_path)
        return booster

    # Catch short-lived files and explicit /tmp paths even if TMPDIR is bypassed.
    file_open, os_open = io.open, os.open

    def read_only_open(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            pytest.fail(f"model loading requested writable file {file!r}")
        return file_open(file, mode, *args, **kwargs)

    def read_only_os_open(path, flags, *args, **kwargs):
        if flags & (os.O_CREAT | os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_TRUNC):
            pytest.fail(f"model loading requested writable descriptor for {path!r}")
        return os_open(path, flags, *args, **kwargs)

    def no_tempfiles(*args, **kwargs):
        pytest.fail("model loading requested temporary storage")

    tmp_path.chmod(0o500)
    try:
        with monkeypatch.context() as guard:
            guard.setenv("TMPDIR", str(tmp_path))
            guard.setattr(tempfile, "tempdir", str(tmp_path))
            for name in ("mkstemp", "mkdtemp", "TemporaryDirectory", "NamedTemporaryFile", "TemporaryFile"):
                guard.setattr(tempfile, name, no_tempfiles)
            guard.setattr(builtins, "open", read_only_open)
            guard.setattr(io, "open", read_only_open)
            guard.setattr(os, "open", read_only_os_open)
            guard.setattr(FrozenArtifactStore, "load_booster", record_load)
            engine = ShadowEngineV2(paths=paths, num_threads=1)
            assert engine.registry.verify_all() == expected
            assert engine.tp08_adapters.verify_all() == {tag: expected[tag] for tag in TP08}
    finally:
        tmp_path.chmod(0o700)

    assert list(tmp_path.iterdir()) == []
    assert loaded == expected_boosters
    assert engine.tp07_adapter.model.is_fitted_ and engine.tp07_ext_adapter.model.is_fitted_
    assert engine.fair_cal_adapter.prior_sha256 == expected["fair_cal_aifs"]
    assert engine.fair_cal_adapter.diurnal_prior_sha256 == expected["fair_cal_diurnal_aifs"]
    assert engine.legacy_bundle.d100_sha256 == expected["tp06_d100"]
    assert engine.legacy_bundle.v04_sha256 == expected["v04_legacy"]
    assert len(engine.legacy_bundle._d100_boosters) == 2
    assert len(engine.legacy_bundle._v04_states) == 2 and all(engine.legacy_bundle._v04_states)


@pytest.mark.parametrize(("tag", "directory", "count"), [
    ("tp07_round1", "tp07_round1_frozen", 10),
    ("tp07_ext_t2m", "tp07_ext_t2m", 10),
    ("tp06_d100", "tp06_frozen", 2),
    ("tp08_t2m_core_00z_24_72", "tp08_t2m_frozen/core_00z_24_72", 10),
    ("tp08_t2m_ext_12_168", "tp08_t2m_frozen/ext_12_168", 10),
    ("tp08_t2m_app_6_18_g1", "tp08_t2m_frozen/app_6_18_g1", 10),
    ("tp08_tmax_official", "tp08_extvars_frozen/tp08_ext_tmax/official", 10),
    ("tp08_tmin_official", "tp08_extvars_frozen/tp08_ext_tmin/official", 10),
    ("tp08_wind10m", "tp08_extvars_frozen/tp08_ext_wind10m/causal_lag0", 20),
])
def test_c11_pointwise_plaintext_and_gzip_booster_parity(tmp_path, tag, directory, count):
    store = FrozenArtifactStore.from_bundle_dir(BUNDLE)
    files = sorted((MODELS / directory).rglob("*.txt.gz"))
    assert len(files) == count, tag
    rng = np.random.default_rng(20261226)
    for path in files:
        # Build the reference independently of the store and LightGBM's model_str path.
        logical = path.with_suffix("").relative_to(MODELS).as_posix()
        plaintext = tmp_path / path.with_suffix("").name
        plaintext.write_bytes(gzip.decompress(path.read_bytes()))
        reference = lgb.Booster(model_file=str(plaintext))
        candidate = store.load_booster(logical, num_threads=1)
        assert reference.feature_name() == candidate.feature_name(), logical
        features = rng.normal(size=(64, reference.num_feature()))
        features *= np.geomspace(0.01, 5000, len(features))[:, None]
        features[::3, ::4] = np.nan
        features[0] = 0.0
        features[1] = np.nan
        expected = reference.predict(features, num_threads=1)
        actual = candidate.predict(features, num_threads=1)
        assert actual.shape == expected.shape == (len(features),), logical
        assert np.isfinite(expected).all() and np.ptp(expected) > 0, logical
        max_abs_diff = np.max(np.abs(actual - expected))
        assert max_abs_diff == 0.0, logical


def test_c12_recompute_frozen_v21_digests_from_compressed_models():
    store = FrozenArtifactStore.from_bundle_dir(BUNDLE)
    # These literals anchor the test independently of registry, lock and schema edits.
    round1 = "7f3f9c386c66f56cc60226dc271fac962401ec8f01e7ecc00e664348d377e2ac"
    directory = "3384fae9054ab782704c87ecdbf7497be8d310d561d02182e80f310bedbd4134"
    ext = "25c099b356d856671b4a298084a7dcdc25b694d6cdc64264322bdb312181df82"
    prior = "0114ee514cb7d561149615243967bb94e81304307db6d9b6e2a6dc73e9b0c89d"
    diurnal = "f7a2dd46b4b73e0f08a828e60ada65ba43d20507864c8cfe6a5f15299acb70f2"
    d100 = "4083286b1034e537a3b925aaddaff26db39fad933ea837be720ac1aa065cc6e0"
    v04 = "4efbf9604865f3a4accf7bc7bbc012807f679dcb8f3ad1916c45c5be9c2faf68"
    seeds = {
        "D100_4041.txt": "2f2a897dfc14f6b2e2522e610f5aceebb9c4bad246ef60bc73a9a04fb01430cd",
        "D100_4049.txt": "483600a968e651efbd118acbc79bed51e6319017da8da4467cfcf976d19d9290",
    }
    assert store.compute_manifest_file_sha256("tp07_round1_frozen") == round1
    assert store.compute_dir_bundle_sha256("tp07_round1_frozen") == directory
    assert store.compute_manifest_file_sha256("tp07_ext_t2m") == ext
    assert store.read_verified_sha256("tp07_round1_frozen/prior/adaptive_lapse.json") == prior
    assert store.read_verified_sha256("tp07_ext_t2m/prior/diurnal_adaptive_lapse.json") == diurnal
    assert store.verify_file_map("tp06_frozen", seeds) == d100
    assert store.read_verified_sha256("tp06_frozen/legacy_weights.npz") == v04
    for artifact, digest in {
        "tp07_round1_frozen": round1, "tp07_ext_t2m": ext, "tp07_round1_prior": prior,
        "tp07_diurnal_prior": diurnal, "tp06_d100": d100, "v04_legacy": v04,
    }.items():
        assert store.verify_bundle(artifact) == digest


def _sparse_file(path, size):
    with path.open("wb") as stream:
        stream.truncate(size)


@pytest.mark.parametrize("total", [30_000_000, 30 * MIB])
def test_c13_staging_total_byte_budget_is_strict(tmp_path, total):
    # Keep every file below the smaller individual limit, even at 30 MiB.
    for i in range(6):
        _sparse_file(tmp_path / f"part-{i}", 4_500_000)
    remainder = tmp_path / "remainder"
    _sparse_file(remainder, 2_999_999)
    assert _audit_staging_main_tree(tmp_path)["total_bytes"] == 29_999_999
    _sparse_file(remainder, total - 27_000_000)
    sizes = [path.stat().st_size for path in tmp_path.iterdir()]
    assert sum(sizes) == total and max(sizes) < 5_000_000
    with pytest.raises(ValueError, match="total byte budget"):
        _check_byte_budgets(total, max(sizes))
    with pytest.raises(ValueError, match="total byte budget"):
        _audit_staging_main_tree(tmp_path)


@pytest.mark.parametrize("size", [5_000_000, 5 * MIB])
def test_c14_staging_individual_file_byte_budget_is_strict(tmp_path, size):
    path = tmp_path / "weights.bin"
    _sparse_file(path, 4_999_999)
    assert _audit_staging_main_tree(tmp_path)["max_file_bytes"] == 4_999_999
    _sparse_file(path, size)
    assert path.stat().st_size == size
    with pytest.raises(ValueError, match="file byte budget"):
        _check_byte_budgets(size, size)
    with pytest.raises(ValueError, match="file byte budget"):
        _audit_staging_main_tree(tmp_path)


RELEASE_URL = "https://github.com/weather/models/releases/download/v2.2.0/models.tar.gz"
RELEASE_FILES = {"models/weights.txt": b"frozen weights", "models/meta.json": b'{"seed":7001}'}


def _release(files):
    tar = io.BytesIO()
    with tarfile.open(fileobj=tar, mode="w") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o755 if name.endswith(".py") else 0o644
            archive.addfile(member, io.BytesIO(data))
    # Stored deflate blocks give both substitutions the same compressed length.
    asset = gzip.compress(tar.getvalue(), compresslevel=0, mtime=0)
    hashes = {name: _sha(data) for name, data in files.items()}
    sums = "".join(f"{hashes[name]}  {name}\n" for name in sorted(files))
    lock = ExternalReleaseAssetLock(
        repository="weather/models", release_id=220, release_tag="v2.2.0",
        asset_id=117, asset_name="models.tar.gz",
        compressed_bytes=len(asset), compressed_sha256=_sha(asset),
        raw_file_map=hashes, bundle_sha256=_sha(sums.encode()),
        approved_registry_version="path_clite_v22_model_registry_v1",
    )
    return lock, asset


@pytest.mark.parametrize("ref", ["releases/latest/download", "refs/heads/main"])
def test_c15_mutable_release_url_rejected(ref):
    lock, asset = _release(RELEASE_FILES)
    url = f"https://github.com/weather/models/{ref}/models.tar.gz"
    with pytest.raises(ModelIntegrityError, match="Mutable release reference"):
        verify_external_release_asset(lock, asset, download_url=url)


def test_c15_release_asset_tamper_and_poisoned_cache_rejected(tmp_path):
    lock, asset = _release(RELEASE_FILES)
    cache = tmp_path / "cache"
    cached = cache / f"{_sha(asset)}.bin"
    assert verify_external_release_asset(
        lock, asset, cache_dir=cache, download_url=RELEASE_URL,
    ) == RELEASE_FILES
    assert list(cache.iterdir()) == [cached]
    assert cached.read_bytes() == asset
    assert verify_external_release_asset(lock, asset, cache_dir=cache) == RELEASE_FILES

    # A second valid, same-length archive must fail even with a genuine cached copy.
    forged_lock, forged = _release({**RELEASE_FILES, "models/weights.txt": b"forged weights"})
    assert len(forged) == len(asset) and forged != asset
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch for models.tar.gz"):
        verify_external_release_asset(lock, forged, cache_dir=cache)
    assert cached.read_bytes() == asset
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch for models/weights.txt"):
        verify_external_release_asset(replace(lock, compressed_sha256=forged_lock.compressed_sha256), forged)

    cached.write_bytes(forged)
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch for cached release asset"):
        verify_external_release_asset(lock, asset, cache_dir=cache)
    assert cached.read_bytes() == forged


@pytest.mark.parametrize("declared", [False, True], ids=["unlisted-script", "pinned-script"])
def test_c15_executable_python_member_rejected_even_with_matching_archive_hash(tmp_path, declared):
    lock, asset = _release({**RELEASE_FILES, "models/setup.py": b"print('unexpected')\n"})
    if not declared:
        clean, _ = _release(RELEASE_FILES)
        lock = replace(lock, raw_file_map=clean.raw_file_map, bundle_sha256=clean.bundle_sha256)
    with pytest.raises(ModelIntegrityError, match="Executable release member forbidden"):
        verify_external_release_asset(lock, asset, cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_r05_tp085_reserved_enabled_with_borrowed_valid_artifact_and_sha_rejected(payload):
    store = FrozenArtifactStore.from_bundle_dir(BUNDLE)
    core_spec = next(m for m in payload["models"] if m["model_tag"] == "tp08_t2m_core_00z_24_72")

    # 1. Enabling tp085_t2m_core with borrowed real artifact_id + real SHA-256 (original or swapped adapter)
    for adapter in ("tp085_reserved", "tp08_t2m_dual_head"):
        bad = json.loads(json.dumps(payload))
        for item in bad["models"]:
            if item["model_tag"] == "tp085_t2m_core":
                item["enabled"] = True
                item["adapter_id"] = adapter
                item["artifact_id"] = core_spec["artifact_id"]
                item["bundle_sha256"] = core_spec["bundle_sha256"]
        with pytest.raises(ModelIntegrityError, match="reserved TP-0.8.5 slot cannot be enabled"):
            ShadowModelRegistry.from_payload(bad, artifact_store=store)

    # 2. Non-tp085_ tag claiming reserved adapter_id / provenance_class / domain_note while enabled
    for field, val in (
        ("adapter_id", "tp085_reserved"),
        ("provenance_class", "tp085_reserved"),
        ("domain_note", "reserved_disabled_unreleased"),
    ):
        bad = json.loads(json.dumps(payload))
        bad["models"].append({
            **core_spec,
            "model_tag": "custom_sneak_slot",
            "enabled": True,
            field: val,
        })
        with pytest.raises(ModelIntegrityError, match="reserved TP-0.8.5 slot cannot be enabled"):
            ShadowModelRegistry.from_payload(bad, artifact_store=store)


@pytest.mark.parametrize(
    "tag,field,mutated",
    [
        ("tp07_round1", "adapter_id", "tp07_ext_t2m"),
        ("tp07_round1", "artifact_id", "tp07_ext_t2m"),
        ("tp07_round1", "target_vars", ["wind10m_ms"]),
        ("tp07_round1", "init_hours", [0]),
        ("tp07_round1", "leads_hours", [24, 48, 72]),
        ("adapt_lapse", "bundle_sha256", "a" * 64),
        ("raw_noaa_gfs", "adapter_id", "class4_passthrough"),
        ("raw_noaa_gfs", "bundle_sha256", "b" * 64),
        ("ref_class4_open_meteo_gfs_global", "target_vars", ["t2m_c"]),
    ],
)
def test_r12_v21_full_32_baseline_8_field_pins_enforced(payload, tag, field, mutated):
    bad = json.loads(json.dumps(payload))
    for item in bad["models"]:
        if item["model_tag"] == tag:
            item[field] = mutated
    with pytest.raises(ModelIntegrityError, match=f"{tag}:"):
        ShadowModelRegistry.from_payload(bad, require_v21_baseline=True)


def test_r13_symlinked_model_registry_json_rejected(tmp_path):
    target = tmp_path / "real_registry.json"
    target.write_bytes(REGISTRY.read_bytes())
    link = tmp_path / "model_registry.json"
    link.symlink_to(target)
    with pytest.raises(ModelIntegrityError, match="Symlink"):
        ShadowModelRegistry.load(link)


def test_a03_standalone_head_booster_seed_swap_rejected(tmp_path):
    from tp07_eval.ext_t2m.diurnal_model import ExtColdStartHead, ExtHistoryResidualHead

    # 1. Swap meta["booster_files"]["7001"] <-> ["7002"] in ColdStartHead & HistoryResidualHead
    for sub, cls in (("cold_head", ColdStartHead), ("hist_head", HistoryResidualHead)):
        d = tmp_path / f"swap_meta_{sub}"
        shutil.copytree(MODELS / "tp07_round1_frozen" / sub, d)
        meta = json.loads((d / "meta.json").read_bytes())
        meta["booster_files"]["7001"], meta["booster_files"]["7002"] = (
            meta["booster_files"]["7002"],
            meta["booster_files"]["7001"],
        )
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="Canonical .* booster filename mismatch"):
            cls.load(d, verify_sha256=True, num_threads=1)

    # 2. Swap actual file contents of s7001 <-> s7002 WITH re-hashed meta.json (caught by embedded [seed: ...])
    for sub, cls, prefix in (
        ("cold_head", ColdStartHead, "cold"),
        ("hist_head", HistoryResidualHead, "hist"),
    ):
        d = tmp_path / f"swap_bytes_{sub}"
        shutil.copytree(MODELS / "tp07_round1_frozen" / sub, d)
        f1 = d / f"{prefix}_s7001_f0.txt.gz"
        f2 = d / f"{prefix}_s7002_f0.txt.gz"
        b1, b2 = f1.read_bytes(), f2.read_bytes()
        f1.write_bytes(b2)
        f2.write_bytes(b1)
        meta = json.loads((d / "meta.json").read_bytes())
        meta["booster_files"]["7001"][0]["sha256"], meta["booster_files"]["7002"][0]["sha256"] = (
            meta["booster_files"]["7002"][0]["sha256"],
            meta["booster_files"]["7001"][0]["sha256"],
        )
        if "booster_sha256" in meta:
            k1, k2 = f"{prefix}_s7001_f0.txt", f"{prefix}_s7002_f0.txt"
            meta["booster_sha256"][k1], meta["booster_sha256"][k2] = (
                meta["booster_sha256"][k2],
                meta["booster_sha256"][k1],
            )
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="Embedded booster seed mismatch"):
            cls.load(d, verify_sha256=True, num_threads=1)

    # 3. Same check on ExtColdStartHead / ExtHistoryResidualHead
    for sub, cls in (("cold_head", ExtColdStartHead), ("hist_head", ExtHistoryResidualHead)):
        d = tmp_path / f"swap_ext_{sub}"
        shutil.copytree(MODELS / "tp07_ext_t2m" / sub, d)
        meta = json.loads((d / "meta.json").read_bytes())
        meta["booster_files"]["7001"], meta["booster_files"]["7002"] = (
            meta["booster_files"]["7002"],
            meta["booster_files"]["7001"],
        )
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="Canonical .* booster filename mismatch"):
            cls.load(d, verify_sha256=True, num_threads=1)


def test_a04_verify_bundle_rejects_extra_file_in_single_file_and_tp06_dirs(tmp_path):
    b_copy = tmp_path / "bundle_a04"
    shutil.copytree(BUNDLE, b_copy)
    store = FrozenArtifactStore.from_bundle_dir(b_copy)
    assert store.verify_bundle("tp06_d100")
    assert store.verify_bundle("v04_legacy")
    assert store.verify_bundle("tp07_round1_prior")

    (b_copy / "models" / "tp06_frozen" / ".rogue").write_bytes(b"sneak")
    with pytest.raises(ModelIntegrityError, match="File set mismatch"):
        store.verify_bundle("tp06_d100")
    with pytest.raises(ModelIntegrityError, match="File set mismatch"):
        store.verify_bundle("v04_legacy")
    (b_copy / "models" / "tp06_frozen" / ".rogue").unlink()

    (b_copy / "models" / "tp07_round1_frozen" / "prior" / ".rogue").write_bytes(b"sneak")
    with pytest.raises(ModelIntegrityError, match="File set mismatch"):
        store.verify_bundle("tp07_round1_prior")


def test_a07_bounded_gzip_decompress_rejects_none_max_bytes():
    valid_gz = gzip.compress(b"hello", mtime=0)
    with pytest.raises(ModelIntegrityError, match="max_bytes"):
        bounded_gzip_decompress(valid_gz, max_bytes=None)  # type: ignore[arg-type]
    with pytest.raises(ModelIntegrityError, match="max_decompressed_bytes"):
        FrozenArtifactStore(MODELS, max_decompressed_bytes=None)  # type: ignore[arg-type]


def test_p104_cache_verified_asset_blocks_all_6_ro_roots(tmp_path):
    from path_clite_v2.schemas import FORBIDDEN_WRITE_ROOTS_V2

    lock, asset = _release(RELEASE_FILES)
    for ro_root in FORBIDDEN_WRITE_ROOTS_V2:
        with pytest.raises(PermissionError):
            verify_external_release_asset(lock, asset, cache_dir=ro_root / "should_never_exist")
    sym = tmp_path / "ro_link"
    sym.symlink_to(FORBIDDEN_WRITE_ROOTS_V2[0])
    with pytest.raises(PermissionError):
        verify_external_release_asset(lock, asset, cache_dir=sym / "nested")

