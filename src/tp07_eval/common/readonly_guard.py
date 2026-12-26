"""Programmatic pre/post SHA-256 read-only red-line guard covering all 11 immutable asset groups.

Covers:
  1. `root_readonly_docs`        (`/home/antigravity/{PROJECT,TEST_INFRA,TEST_READY}.md`)
  2. `d4_d8_v1.1`                (22 files via `tp07.common.checksums.verify_v11_22_files`)
  3. `d4_d8_v1.0`                (155 files via `tp07.common.checksums.verify_v10_155_files`)
  4. `d1_d3_readonly`            (15 manifested files + 3 manifest SHA-256 anchors)
  5. `baseline_tp06_readonly`    (76 hashed files, zero write bits, EACCES probe)
  6. `tp07_round1_frozen`        (16 files / 14 hashed; BOTH 16-file `3384fae9...134` & 13-file dual_head_bundle_sha256 `7f3f9c38...2ac`)
  7. `artifacts_gate1`           (11 files / 10 hashed; cert `f1ab60a8...107`, locked parquets)
  8. `tp07_readonly_docs`        (`/home/antigravity/tp_weather_07/{PROJECT,TEST_INFRA,TEST_READY}.md`)
  9. `tp07_src_tree`             (30 `.py` files bundle SHA-256 + exact 65-file count)
 10. `tp07_path_clite_artifacts` (7 files bundle SHA-256 + `artifacts/` top-level dir listing)
 11. `tp07_venv_site_packages`   (`.venv` site-packages metadata/pth digest + `.venv/bin/` listing digest)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping

from tp07.common.checksums import (
    ChecksumReport,
    parse_sha256sums,
    sha256_bytes,
    sha256_file,
    verify_all_readonly_inputs,
)
from tp07.gate1.evaluate import compute_directory_sha256_bundle

from tp07_eval.common.config import (
    DEFAULT_D1_D3_ROOT,
    DEFAULT_STAGING_ROOT,
    DEFAULT_TP06_ROOT,
    DEFAULT_V11_ROOT,
    FROZEN_MODEL_DIR,
    LEGACY_GATE1_DIR,
    LEGACY_PATH_CLITE_DIR,
    LEGACY_TP07_ARTIFACTS_ROOT,
    LEGACY_TP07_ROOT,
    LEGACY_TP07_SRC_DIR,
    LEGACY_TP07_VENV_BIN,
    LEGACY_TP07_VENV_SITE_PACKAGES,
    WORKSPACE_PARENT,
    json_sanitize,
)

# ---------------------------------------------------------------------------
# Pinned SHA-256 Anchors (Verified Read-Only 2026-12-25)
# ---------------------------------------------------------------------------
V11_SHA256_MANIFEST_CSV_REL: str = "Manifest/v1.1_sha256_manifest.csv"
V11_SHA256_MANIFEST_CSV_DIGEST: str = "2fdb2d45dd36d443b4fb5e570a6adcac1e35b4c66aaed1bfd1ad31a34640a622"
V11_DRIVE_UPLOAD_MANIFEST_JSON_REL: str = "Manifest/v1.1_drive_upload_manifest.json"
V11_DRIVE_UPLOAD_MANIFEST_JSON_DIGEST: str = "511923dbd69a426e5e2ef36ee13da7e84f753add7fc6a4a225d728c43f0e83bc"
V11_MANIFEST_ANCHORS: dict[str, tuple[int, str]] = {
    V11_SHA256_MANIFEST_CSV_REL: (3_667, V11_SHA256_MANIFEST_CSV_DIGEST),
    V11_DRIVE_UPLOAD_MANIFEST_JSON_REL: (22_095, V11_DRIVE_UPLOAD_MANIFEST_JSON_DIGEST),
}

D1_D3_MANIFEST_ANCHORS: dict[str, tuple[int, str]] = {
    "D1/SHA256SUMS.txt": (545, "03bacefef1c588621b5e74a66aa2b3b3b20c9c1312c594b14529f70c2eec8f46"),
    "D2/D2_SHA256SUMS.txt": (454, "e1e47f8fd078d1fd99577e3d82dbc759a46db1fe7cb5b13d45f40234de9b5a51"),
    "D3/D3_SHA256SUMS.txt": (338, "ede72715acf8e867a6fd101a1b032d76ef0a318e79616a7eff15b3757f6bb13c"),
}

FROZEN_MODEL_EXPECTED_FILE_COUNT: int = 16
FROZEN_MODEL_EXPECTED_HASHED_COUNT: int = 14
FROZEN_MODEL_EXPECTED_TOTAL_BYTES: int = 7_518_477
FROZEN_MODEL_DIR_BUNDLE_SHA256: str = "3384fae9054ab782704c87ecdbf7497be8d310d561d02182e80f310bedbd4134"
FROZEN_MODEL_DUAL_HEAD_BUNDLE_SHA256: str = "7f3f9c386c66f56cc60226dc271fac962401ec8f01e7ecc00e664348d377e2ac"
FROZEN_MODEL_SHA256SUMS_DIGEST: str = "5cbd09d05bde4720f0ee3f4d5a0e4b2dbc8baefe57fdbef4a36395c81114b33f"
FROZEN_MODEL_MANIFEST_DIGEST: str = "dce13d11737d69e2f9362c9bedcd4c7dc1d5cf5d80fb308f693d91178b9ae101"
FROZEN_PRIOR_DIGEST: str = "0114ee514cb7d561149615243967bb94e81304307db6d9b6e2a6dc73e9b0c89d"

GATE1_EXPECTED_FILE_COUNT: int = 11
GATE1_EXPECTED_HASHED_COUNT: int = 10
GATE1_EXPECTED_TOTAL_BYTES: int = 24_197_513
GATE1_DIR_BUNDLE_SHA256: str = "b3000380aadd17a80a727532fedd33adf88ed6caed90bb93ff92012605edd736"
GATE1_SHA256SUMS_DIGEST: str = "697b78db77f0f4271e25534b1fc1098dfeba87f575e21df3bca0223bf184cfbc"
GATE1_KEY_FILE_DIGESTS: dict[str, str] = {
    "gate1_certificate.json": "f1ab60a8c033a15061cb03a44827850754061fe05ea0837ff61310e92673b107",
    "locked_predictions.parquet": "3cb9b816a62b350fb12d56c650317c3a0549094b6842303377564f276d5f9aa1",
    "locked_lto_predictions.parquet": "1b5f4727532391c54496f456b01f1f3dbb6bf6d473d0ee7dfa4e4e0e90fe673a",
    "locked_aws_slots_predictions.parquet": "daa06b8f4e0873c199bbb14bb726fd36f96ea6a4b92f322b06a126cf6596cb0a",
    "locked_aws_pairs_predictions.parquet": "c494e1b34a5b24313e22bfca7135fa4207b6996d55247336dfcbb43c184619f5",
}

TP07_READONLY_DOCS_MANIFEST: dict[str, tuple[int, str]] = {
    "PROJECT.md": (25_497, "98cd231cff2d7381cbf5f623ea10f37ee433ea2d7178bf4b776dfe89f85daf8b"),
    "TEST_INFRA.md": (7_913, "421aea04f93eb3c16d1283de14eff15d4e98e9f3d3aa3dc4f4951aa70d50883f"),
    "TEST_READY.md": (3_390, "a0d38f56c3f56cae6db6061b8831689df71b0117184d69719e7ad49630239397"),
}

TP07_SRC_EXPECTED_PY_COUNT: int = 30
TP07_SRC_EXPECTED_TOTAL_FILE_COUNT: int = 65
TP07_SRC_PY_BUNDLE_SHA256: str = "d42e0205182825f4cb11df71e30799c0ff3be5d88c156ec7d1ceaab045e682c0"

TP07_PATH_CLITE_EXPECTED_FILE_COUNT: int = 7
TP07_PATH_CLITE_EXPECTED_TOTAL_BYTES: int = 333_577
TP07_PATH_CLITE_BUNDLE_SHA256: str = "cd605e3b44ff1fd786e9b76534f3d37ba25432dd896f00f641c8523acf6ab5c5"
TP07_ARTIFACTS_EXPECTED_TOP_DIRS: tuple[str, ...] = (
    "ablation",
    "gate1",
    "m1_baseline_check",
    "models",
    "path_clite",
)

VENV_EXPECTED_TOP_COUNT: int = 122
VENV_EXPECTED_DIST_INFO_COUNT: int = 54
VENV_EXPECTED_PTH_COUNT: int = 2
VENV_EXPECTED_BIN_COUNT: int = 22
VENV_SITE_META_BUNDLE_SHA256: str = "e6107c3b547a4da78269b47a0e6eb5a558b0e7817dd7d0340a743a025e8d2dcf"
VENV_BIN_LISTING_SHA256: str = "37b460379a16beea9249a374ee6eaf6d6d06d8442f2549c0ef3cec9a1e8c2d47"
VENV_TP07_EDITABLE_PTH_DIGEST: str = "f7459753293d386e9d7a7002c0bdcb66b990c749fd9b01b3edeb2fbccb0853c4"

ALL_11_REDLINE_GROUPS: tuple[str, ...] = (
    "root_readonly_docs",
    "d4_d8_v1.1",
    "d4_d8_v1.0",
    "d1_d3_readonly",
    "baseline_tp06_readonly",
    "tp07_round1_frozen",
    "artifacts_gate1",
    "tp07_readonly_docs",
    "tp07_src_tree",
    "tp07_path_clite_artifacts",
    "tp07_venv_site_packages",
)


# ---------------------------------------------------------------------------
# Generic Directory Bundle & Safe File Helpers (Also Used in Tamper Tests)
# ---------------------------------------------------------------------------
_PARSE_FAILED: Any = object()


def _check_file_exists(path: Path, label: str, violations: list[str]) -> bool:
    """Return True if `path` is a regular file; record structured violation on missing or `OSError`."""
    try:
        exists = path.is_file()
    except OSError as exc:
        violations.append(f"Failed to access {label}: {type(exc).__name__}: {exc}")
        return False
    if not exists:
        violations.append(f"Missing {label}")
        return False
    return True


def _lazy_sha256_from_cache(
    files_sha: Mapping[str, str],
    key: str,
    path: Path,
    label: str,
    violations: list[str],
) -> str | None:
    """Lookup cached SHA-256 or compute lazily with `OSError` protection (never double-hashing healthy dirs)."""
    digest = files_sha.get(key)
    if digest is None:
        try:
            digest = sha256_file(path)
        except OSError as exc:
            violations.append(f"Failed to hash {label}: {type(exc).__name__}: {exc}")
            return None
    return digest


def verify_directory_bundle(
    root_dir: Path | str,
    expected_bundle_sha256: str,
    *,
    expected_file_count: int | None = None,
    expected_total_bytes: int | None = None,
) -> dict[str, Any]:
    """Verify a directory's exact `compute_directory_sha256_bundle` digest, file count, and byte count."""
    violations: list[str] = []
    try:
        root = Path(root_dir).resolve()
        is_dir = root.is_dir()
    except OSError as exc:
        return {
            "passed": False,
            "path": str(root_dir),
            "checked_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "violations": [f"Failed to access directory {root_dir}: {type(exc).__name__}: {exc}"],
        }
    if not is_dir:
        return {
            "passed": False,
            "path": str(root),
            "checked_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "violations": [f"Directory missing: {root}"],
        }
    try:
        bundle = compute_directory_sha256_bundle(root)
    except OSError as exc:
        return {
            "passed": False,
            "path": str(root),
            "checked_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "violations": [f"Failed to hash directory bundle {root}: {type(exc).__name__}: {exc}"],
        }
    if bundle["bundle_sha256"] != expected_bundle_sha256:
        violations.append(
            f"bundle_sha256 mismatch: {bundle['bundle_sha256']} != {expected_bundle_sha256}"
        )
    if expected_file_count is not None and bundle["file_count"] != expected_file_count:
        violations.append(
            f"file_count mismatch: {bundle['file_count']} != {expected_file_count}"
        )
    if expected_total_bytes is not None and bundle["total_bytes"] != expected_total_bytes:
        violations.append(
            f"total_bytes mismatch: {bundle['total_bytes']} != {expected_total_bytes}"
        )
    return {
        "passed": len(violations) == 0,
        "path": str(root),
        "checked_count": int(bundle["file_count"]),
        "total_bytes": int(bundle["total_bytes"]),
        "anchor_sha256": str(bundle["bundle_sha256"]),
        "files_sha256": dict(bundle["files_sha256"]),
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Per-Group Verifiers
# ---------------------------------------------------------------------------
def _report_to_group_entry(
    report: ChecksumReport,
    *,
    anchor_sha256: str = "",
    extra_violations: list[str] | None = None,
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    violations: list[str] = []
    for m in report.missing:
        violations.append(f"missing: {m}")
    for sm in report.size_mismatches:
        violations.append(f"size_mismatch: {sm}")
    for hm in report.hash_mismatches:
        violations.append(f"hash_mismatch: {hm}")
    for wv in report.writable_violations:
        violations.append(f"writable_violation: {wv}")
    for ef in report.extra_files:
        violations.append(f"extra_file: {ef}")
    if extra_violations:
        violations.extend(extra_violations)

    passed = bool(report.passed) and len(violations) == 0
    entry: dict[str, Any] = {
        "passed": passed,
        "checked_count": int(report.checked_count),
        "total_bytes": int(report.total_bytes),
        "anchor_sha256": anchor_sha256,
        "writable_violations": len(report.writable_violations),
        "violations": violations,
        "details": json_sanitize(report.details),
    }
    if extra_fields:
        entry.update(json_sanitize(dict(extra_fields)))
    return entry


def _verify_v11_manifests(v11_root: Path = DEFAULT_V11_ROOT) -> tuple[str, list[str], dict[str, str]]:
    """Pin & verify both D4_D8_v1.1 manifest files; return verified CSV manifest SHA-256 anchor."""
    root = Path(v11_root)
    violations: list[str] = []
    digests: dict[str, str] = {}
    for rel, (exp_size, exp_sha) in sorted(V11_MANIFEST_ANCHORS.items()):
        fp = root / rel
        try:
            if not fp.is_file():
                violations.append(f"D4_D8_v1.1 manifest missing: {rel}")
                continue
            actual_size = fp.stat().st_size
            actual_sha = sha256_file(fp)
        except OSError as exc:
            violations.append(f"D4_D8_v1.1 manifest unreadable {rel}: {type(exc).__name__}: {exc}")
            continue
        digests[rel] = actual_sha
        if actual_size != exp_size:
            violations.append(f"D4_D8_v1.1 manifest size mismatch {rel}: {actual_size} != {exp_size}")
        if actual_sha != exp_sha:
            violations.append(f"D4_D8_v1.1 manifest sha256 mismatch {rel}: {actual_sha} != {exp_sha}")
    anchor = digests.get(V11_SHA256_MANIFEST_CSV_REL, "")
    if not anchor and not any(V11_SHA256_MANIFEST_CSV_REL in v for v in violations):
        violations.append(f"D4_D8_v1.1 anchor digest unavailable for {V11_SHA256_MANIFEST_CSV_REL}")
    return anchor, violations, digests


def _verify_d1_d3_manifests(d13_root: Path = DEFAULT_D1_D3_ROOT) -> tuple[str, list[str], dict[str, str]]:
    root = Path(d13_root)
    violations: list[str] = []
    digests: dict[str, str] = {}
    lines: list[str] = []
    for rel, (exp_size, exp_sha) in sorted(D1_D3_MANIFEST_ANCHORS.items()):
        fp = root / rel
        try:
            if not fp.is_file():
                violations.append(f"D1-D3 manifest missing: {rel}")
                continue
            actual_size = fp.stat().st_size
            actual_sha = sha256_file(fp)
        except OSError as exc:
            violations.append(f"D1-D3 manifest unreadable {rel}: {type(exc).__name__}: {exc}")
            continue
        digests[rel] = actual_sha
        lines.append(f"{actual_sha}  {rel}\n")
        if actual_size != exp_size:
            violations.append(f"D1-D3 manifest size mismatch {rel}: {actual_size} != {exp_size}")
        if actual_sha != exp_sha:
            violations.append(f"D1-D3 manifest sha256 mismatch {rel}: {actual_sha} != {exp_sha}")
    anchor = sha256_bytes("".join(lines).encode("utf-8")) if lines else ""
    return anchor, violations, digests


def _verify_tp07_round1_frozen(frozen_dir: Path = FROZEN_MODEL_DIR) -> dict[str, Any]:
    res = verify_directory_bundle(
        frozen_dir,
        FROZEN_MODEL_DIR_BUNDLE_SHA256,
        expected_file_count=FROZEN_MODEL_EXPECTED_FILE_COUNT,
        expected_total_bytes=FROZEN_MODEL_EXPECTED_TOTAL_BYTES,
    )
    root = Path(res["path"])
    violations = list(res["violations"])
    files_sha: dict[str, str] = res.get("files_sha256", {})

    sums_path = root / "SHA256SUMS"
    manifest_path = root / "frozen_manifest.json"
    dual_head_bundle_sha = ""
    hashed_count = 0

    if _check_file_exists(sums_path, "tp07_round1_frozen/SHA256SUMS", violations):
        sums_digest = _lazy_sha256_from_cache(
            files_sha, "SHA256SUMS", sums_path, "tp07_round1_frozen/SHA256SUMS", violations
        )
        if sums_digest is not None and sums_digest != FROZEN_MODEL_SHA256SUMS_DIGEST:
            violations.append(f"SHA256SUMS digest mismatch: {sums_digest} != {FROZEN_MODEL_SHA256SUMS_DIGEST}")
        try:
            raw_entries = parse_sha256sums(sums_path)
        except (ValueError, OSError) as exc:
            violations.append(f"Failed to parse tp07_round1_frozen/SHA256SUMS: {type(exc).__name__}: {exc}")
            raw_entries = None
        if raw_entries is not None:
            entries = {rel.lstrip("./"): digest.lower() for digest, rel in raw_entries}
            hashed_count = len(entries)
            if hashed_count != FROZEN_MODEL_EXPECTED_HASHED_COUNT:
                violations.append(
                    f"SHA256SUMS entry count mismatch: {hashed_count} != {FROZEN_MODEL_EXPECTED_HASHED_COUNT}"
                )
            for rel, exp_sha in sorted(entries.items()):
                actual_sha = files_sha.get(rel)
                if actual_sha is None:
                    violations.append(f"Missing frozen model file: {rel}")
                elif actual_sha != exp_sha:
                    violations.append(f"Frozen model file digest mismatch {rel}: {actual_sha} != {exp_sha}")
            # Verify 0 extra files beyond SHA256SUMS + frozen_manifest.json + 14 hashed files
            expected_rel = set(entries.keys()) | {"SHA256SUMS", "frozen_manifest.json"}
            extra = sorted(set(files_sha.keys()) - expected_rel)
            if extra:
                violations.append(f"Extra untracked files in tp07_round1_frozen: {extra}")

    if _check_file_exists(manifest_path, "tp07_round1_frozen/frozen_manifest.json", violations):
        man_digest = _lazy_sha256_from_cache(
            files_sha,
            "frozen_manifest.json",
            manifest_path,
            "tp07_round1_frozen/frozen_manifest.json",
            violations,
        )
        if man_digest is not None and man_digest != FROZEN_MODEL_MANIFEST_DIGEST:
            violations.append(
                f"frozen_manifest.json digest mismatch: {man_digest} != {FROZEN_MODEL_MANIFEST_DIGEST}"
            )
        try:
            manifest_obj: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            violations.append(
                f"Failed to parse tp07_round1_frozen/frozen_manifest.json: {type(exc).__name__}: {exc}"
            )
            manifest_obj = _PARSE_FAILED
        if manifest_obj is not _PARSE_FAILED:
            if not isinstance(manifest_obj, Mapping):
                violations.append(
                    f"Invalid tp07_round1_frozen/frozen_manifest.json root type: {type(manifest_obj).__name__}"
                )
            else:
                declared_dual = str(manifest_obj.get("dual_head_bundle_sha256", "")).strip().lower()
                if declared_dual != FROZEN_MODEL_DUAL_HEAD_BUNDLE_SHA256:
                    violations.append(
                        f"manifest dual_head_bundle_sha256 mismatch: {declared_dual} != {FROZEN_MODEL_DUAL_HEAD_BUNDLE_SHA256}"
                    )

    # Verify exact 13-file dual_head_bundle_sha256 matching TP07DualHeadModel.save (prior/*, cold_head/*, hist_head/*)
    if files_sha:
        constituent_13 = sorted(
            k for k in files_sha if k not in {"SHA256SUMS", "frozen_manifest.json", "manifest.json"}
        )
        computed_dual_head_sha = sha256_bytes(
            "".join(f"{files_sha[k]}  {k}\n" for k in constituent_13).encode("utf-8")
        )
        dual_head_bundle_sha = computed_dual_head_sha
        if computed_dual_head_sha != FROZEN_MODEL_DUAL_HEAD_BUNDLE_SHA256:
            violations.append(
                f"dual_head_bundle_sha256 mismatch: {computed_dual_head_sha} != {FROZEN_MODEL_DUAL_HEAD_BUNDLE_SHA256}"
            )

    prior_sha = files_sha.get("prior/adaptive_lapse.json", "")
    if prior_sha != FROZEN_PRIOR_DIGEST:
        violations.append(f"prior/adaptive_lapse.json digest mismatch: {prior_sha} != {FROZEN_PRIOR_DIGEST}")

    return {
        "passed": len(violations) == 0,
        "path": str(root),
        "checked_count": int(res["checked_count"]),
        "hashed_count": int(hashed_count),
        "total_bytes": int(res["total_bytes"]),
        "anchor_sha256": str(res["anchor_sha256"]),
        "bundle_sha256": str(res["anchor_sha256"]),
        "dual_head_bundle_sha256": dual_head_bundle_sha,
        "prior_sha256": prior_sha,
        "files_sha256": files_sha,
        "violations": violations,
    }


def _verify_artifacts_gate1(gate1_dir: Path = LEGACY_GATE1_DIR) -> dict[str, Any]:
    res = verify_directory_bundle(
        gate1_dir,
        GATE1_DIR_BUNDLE_SHA256,
        expected_file_count=GATE1_EXPECTED_FILE_COUNT,
        expected_total_bytes=GATE1_EXPECTED_TOTAL_BYTES,
    )
    root = Path(res["path"])
    violations = list(res["violations"])
    files_sha: dict[str, str] = res.get("files_sha256", {})

    sums_path = root / "SHA256SUMS"
    hashed_count = 0
    if _check_file_exists(sums_path, "artifacts/gate1/SHA256SUMS", violations):
        sums_digest = _lazy_sha256_from_cache(
            files_sha, "SHA256SUMS", sums_path, "artifacts/gate1/SHA256SUMS", violations
        )
        if sums_digest is not None and sums_digest != GATE1_SHA256SUMS_DIGEST:
            violations.append(f"gate1 SHA256SUMS digest mismatch: {sums_digest} != {GATE1_SHA256SUMS_DIGEST}")
        try:
            raw_entries = parse_sha256sums(sums_path)
        except (ValueError, OSError) as exc:
            violations.append(f"Failed to parse artifacts/gate1/SHA256SUMS: {type(exc).__name__}: {exc}")
            raw_entries = None
        if raw_entries is not None:
            entries = {rel.lstrip("./"): digest.lower() for digest, rel in raw_entries}
            hashed_count = len(entries)
            if hashed_count != GATE1_EXPECTED_HASHED_COUNT:
                violations.append(
                    f"gate1 SHA256SUMS entry count mismatch: {hashed_count} != {GATE1_EXPECTED_HASHED_COUNT}"
                )
            for rel, exp_sha in sorted(entries.items()):
                actual_sha = files_sha.get(rel)
                if actual_sha is None:
                    violations.append(f"Missing gate1 file: {rel}")
                elif actual_sha != exp_sha:
                    violations.append(f"gate1 file digest mismatch {rel}: {actual_sha} != {exp_sha}")
            extra = sorted(set(files_sha.keys()) - (set(entries.keys()) | {"SHA256SUMS"}))
            if extra:
                violations.append(f"Extra untracked files in artifacts/gate1: {extra}")

    for rel, exp_sha in sorted(GATE1_KEY_FILE_DIGESTS.items()):
        actual = files_sha.get(rel, "")
        if actual != exp_sha:
            violations.append(f"gate1 key file {rel} digest mismatch: {actual} != {exp_sha}")

    return {
        "passed": len(violations) == 0,
        "path": str(root),
        "checked_count": int(res["checked_count"]),
        "hashed_count": int(hashed_count),
        "total_bytes": int(res["total_bytes"]),
        "anchor_sha256": str(res["anchor_sha256"]),
        "certificate_sha256": files_sha.get("gate1_certificate.json", ""),
        "files_sha256": files_sha,
        "violations": violations,
    }


def _verify_tp07_readonly_docs(tp07_root: Path = LEGACY_TP07_ROOT) -> dict[str, Any]:
    violations: list[str] = []
    try:
        root = Path(tp07_root).resolve()
    except OSError as exc:
        return {
            "passed": False,
            "path": str(tp07_root),
            "checked_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "files_sha256": {},
            "violations": [f"Failed to access tp07 root dir {tp07_root}: {type(exc).__name__}: {exc}"],
        }
    files_sha: dict[str, str] = {}
    lines: list[str] = []
    total_bytes = 0
    checked = 0
    for name, (exp_size, exp_sha) in sorted(TP07_READONLY_DOCS_MANIFEST.items()):
        fp = root / name
        try:
            if not fp.is_file():
                violations.append(f"Missing tp07 readonly doc: {fp}")
                continue
            actual_size = fp.stat().st_size
            actual_sha = sha256_file(fp)
        except OSError as exc:
            violations.append(f"tp07 readonly doc unreadable {name}: {type(exc).__name__}: {exc}")
            continue
        checked += 1
        total_bytes += actual_size
        files_sha[name] = actual_sha
        lines.append(f"{actual_sha}  {name}\n")
        if actual_size != exp_size:
            violations.append(f"tp07 doc size mismatch {name}: {actual_size} != {exp_size}")
        if actual_sha != exp_sha:
            violations.append(f"tp07 doc sha256 mismatch {name}: {actual_sha} != {exp_sha}")
    anchor = sha256_bytes("".join(lines).encode("utf-8")) if lines else ""
    return {
        "passed": len(violations) == 0 and checked == len(TP07_READONLY_DOCS_MANIFEST),
        "path": str(root),
        "checked_count": checked,
        "total_bytes": int(total_bytes),
        "anchor_sha256": anchor,
        "files_sha256": files_sha,
        "violations": violations,
    }


def _verify_tp07_src_tree(src_dir: Path = LEGACY_TP07_SRC_DIR) -> dict[str, Any]:
    violations: list[str] = []
    try:
        root = Path(src_dir).resolve()
        is_dir = root.is_dir()
    except OSError as exc:
        return {
            "passed": False,
            "path": str(src_dir),
            "checked_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "violations": [f"Failed to access src dir {src_dir}: {type(exc).__name__}: {exc}"],
        }
    if not is_dir:
        return {
            "passed": False,
            "path": str(root),
            "checked_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "violations": [f"Missing src dir: {root}"],
        }
    try:
        _ = list(root.iterdir())
        all_files = sorted(p for p in root.rglob("*") if p.is_file())
        py_files = sorted(p for p in root.rglob("*.py") if p.is_file())
    except OSError as exc:
        return {
            "passed": False,
            "path": str(root),
            "checked_count": 0,
            "total_file_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "files_sha256": {},
            "violations": [f"Failed to scan tp07 src dir {root}: {type(exc).__name__}: {exc}"],
        }
    files_sha: dict[str, str] = {}
    lines: list[str] = []
    total_bytes = 0
    for fp in py_files:
        rel = fp.relative_to(root).as_posix()
        try:
            digest = sha256_file(fp)
            fsize = fp.stat().st_size
        except OSError as exc:
            violations.append(f"tp07 src file unreadable {rel}: {type(exc).__name__}: {exc}")
            continue
        files_sha[rel] = digest
        total_bytes += fsize
        lines.append(f"{digest}  {rel}\n")
    py_bundle_sha = sha256_bytes("".join(lines).encode("utf-8")) if lines else ""
    if len(py_files) != TP07_SRC_EXPECTED_PY_COUNT:
        violations.append(f"tp07 src .py count mismatch: {len(py_files)} != {TP07_SRC_EXPECTED_PY_COUNT}")
    if len(all_files) != TP07_SRC_EXPECTED_TOTAL_FILE_COUNT:
        violations.append(
            f"tp07 src total file count mismatch (bytecode/file drift?): "
            f"{len(all_files)} != {TP07_SRC_EXPECTED_TOTAL_FILE_COUNT}"
        )
    if py_bundle_sha != TP07_SRC_PY_BUNDLE_SHA256:
        violations.append(f"tp07 src py_bundle_sha256 mismatch: {py_bundle_sha} != {TP07_SRC_PY_BUNDLE_SHA256}")
    return {
        "passed": len(violations) == 0,
        "path": str(root),
        "checked_count": len(py_files),
        "total_file_count": len(all_files),
        "total_bytes": int(total_bytes),
        "anchor_sha256": py_bundle_sha,
        "files_sha256": files_sha,
        "violations": violations,
    }


def _verify_tp07_path_clite_artifacts(
    path_clite_dir: Path = LEGACY_PATH_CLITE_DIR,
    artifacts_root: Path = LEGACY_TP07_ARTIFACTS_ROOT,
) -> dict[str, Any]:
    res = verify_directory_bundle(
        path_clite_dir,
        TP07_PATH_CLITE_BUNDLE_SHA256,
        expected_file_count=TP07_PATH_CLITE_EXPECTED_FILE_COUNT,
        expected_total_bytes=TP07_PATH_CLITE_EXPECTED_TOTAL_BYTES,
    )
    violations = list(res["violations"])
    artifacts_root_p = Path(artifacts_root)
    top_dirs: list[str] = []
    try:
        is_art_dir = artifacts_root_p.is_dir()
    except OSError as exc:
        is_art_dir = False
        violations.append(f"Failed to access tp07/artifacts root directory {artifacts_root_p}: {type(exc).__name__}: {exc}")
    else:
        if not is_art_dir:
            violations.append(f"Missing tp07/artifacts root directory: {artifacts_root_p}")
        else:
            try:
                top_dirs = sorted(p.name for p in artifacts_root_p.iterdir() if not p.name.startswith("."))
            except OSError as exc:
                violations.append(
                    f"Failed to list tp07/artifacts root directory {artifacts_root_p}: {type(exc).__name__}: {exc}"
                )
            else:
                if tuple(top_dirs) != TP07_ARTIFACTS_EXPECTED_TOP_DIRS:
                    violations.append(
                        f"tp07/artifacts top-level entries mismatch: {top_dirs} != {list(TP07_ARTIFACTS_EXPECTED_TOP_DIRS)}"
                    )
    res["artifacts_top_entries"] = top_dirs
    res["violations"] = violations
    res["passed"] = len(violations) == 0
    return res


def _verify_tp07_venv_site_packages(
    site_packages_dir: Path = LEGACY_TP07_VENV_SITE_PACKAGES,
    venv_bin_dir: Path = LEGACY_TP07_VENV_BIN,
) -> dict[str, Any]:
    violations: list[str] = []
    try:
        sp = Path(site_packages_dir).resolve()
        vb = Path(venv_bin_dir).resolve()
        sp_ok = sp.is_dir()
        vb_ok = vb.is_dir()
    except OSError as exc:
        return {
            "passed": False,
            "path": str(site_packages_dir),
            "checked_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "violations": [f"Failed to access venv directory: {type(exc).__name__}: {exc}"],
        }
    if not sp_ok or not vb_ok:
        return {
            "passed": False,
            "path": str(sp),
            "checked_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "violations": [f"Missing venv directory: sp={sp_ok}, bin={vb_ok}"],
        }
    try:
        sp_entries = list(sp.iterdir())
        top_entries = sorted(p.name for p in sp_entries)
        dist_infos = sorted(p for p in sp_entries if p.name.endswith(".dist-info") and p.is_dir())
        pths = sorted(p for p in sp_entries if p.name.endswith(".pth") and p.is_file())
        bin_entries = sorted(p.name for p in vb.iterdir())
    except OSError as exc:
        return {
            "passed": False,
            "path": str(sp),
            "checked_count": 0,
            "total_bytes": 0,
            "anchor_sha256": "",
            "violations": [f"Failed to list venv directory: {type(exc).__name__}: {exc}"],
        }

    meta_files: list[Path] = []
    for d in dist_infos:
        for fn in ("METADATA", "RECORD"):
            fp = d / fn
            try:
                if fp.is_file():
                    meta_files.append(fp)
            except OSError as exc:
                violations.append(
                    f"venv metadata file inaccessible {fp.relative_to(sp).as_posix()}: {type(exc).__name__}: {exc}"
                )
    meta_files.extend(pths)
    meta_files = sorted(meta_files, key=lambda p: p.relative_to(sp).as_posix())

    total_bytes = 0
    lines = [f"ENTRY {name}\n" for name in top_entries]
    meta_sha_map: dict[str, str] = {}
    for fp in meta_files:
        rel = fp.relative_to(sp).as_posix()
        try:
            fsize = fp.stat().st_size
            digest = sha256_file(fp)
        except OSError as exc:
            violations.append(f"venv metadata file unreadable {rel}: {type(exc).__name__}: {exc}")
            continue
        total_bytes += fsize
        meta_sha_map[rel] = digest
        lines.append(f"{digest}  {rel}\n")
    meta_bundle_sha = sha256_bytes("".join(lines).encode("utf-8"))
    bin_listing_sha = sha256_bytes("\n".join(bin_entries).encode("utf-8"))

    if len(top_entries) != VENV_EXPECTED_TOP_COUNT:
        violations.append(f"venv site-packages top count mismatch: {len(top_entries)} != {VENV_EXPECTED_TOP_COUNT}")
    if len(dist_infos) != VENV_EXPECTED_DIST_INFO_COUNT:
        violations.append(f"venv dist-info count mismatch: {len(dist_infos)} != {VENV_EXPECTED_DIST_INFO_COUNT}")
    if len(pths) != VENV_EXPECTED_PTH_COUNT:
        violations.append(f"venv .pth count mismatch: {len(pths)} != {VENV_EXPECTED_PTH_COUNT}")
    if len(bin_entries) != VENV_EXPECTED_BIN_COUNT:
        violations.append(f"venv bin count mismatch: {len(bin_entries)} != {VENV_EXPECTED_BIN_COUNT}")
    if meta_bundle_sha != VENV_SITE_META_BUNDLE_SHA256:
        violations.append(
            f"venv site-packages metadata digest mismatch: {meta_bundle_sha} != {VENV_SITE_META_BUNDLE_SHA256}"
        )
    if bin_listing_sha != VENV_BIN_LISTING_SHA256:
        violations.append(f"venv bin listing digest mismatch: {bin_listing_sha} != {VENV_BIN_LISTING_SHA256}")

    pth_name = "__editable__.tp_weather_07-0.7.0.pth"
    pth_fp = sp / pth_name
    if _check_file_exists(pth_fp, f"{pth_name} in legacy venv", violations):
        pth_sha = _lazy_sha256_from_cache(meta_sha_map, pth_name, pth_fp, pth_name, violations)
        if pth_sha is not None and pth_sha != VENV_TP07_EDITABLE_PTH_DIGEST:
            violations.append(f"editable .pth digest mismatch: {pth_sha} != {VENV_TP07_EDITABLE_PTH_DIGEST}")

    combined_anchor = sha256_bytes(f"{meta_bundle_sha}:{bin_listing_sha}".encode("utf-8"))
    return {
        "passed": len(violations) == 0,
        "path": str(sp),
        "checked_count": len(meta_files),
        "top_entry_count": len(top_entries),
        "dist_info_count": len(dist_infos),
        "pth_count": len(pths),
        "bin_count": len(bin_entries),
        "total_bytes": int(total_bytes),
        "anchor_sha256": combined_anchor,
        "site_meta_bundle_sha256": meta_bundle_sha,
        "bin_listing_sha256": bin_listing_sha,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Public Snapshot, Assertion & Context Manager API
# ---------------------------------------------------------------------------
def _compute_snapshot_digest(groups: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 over group structural/hash state (excluding volatile timestamps)."""
    canonical: dict[str, Any] = {}
    for gname in sorted(groups.keys()):
        g = groups[gname]
        canonical[gname] = {
            "passed": bool(g["passed"]),
            "checked_count": int(g["checked_count"]),
            "total_bytes": int(g["total_bytes"]),
            "anchor_sha256": str(g.get("anchor_sha256", "")),
            "files_sha256": g.get("files_sha256"),
        }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def snapshot_readonly_hashes(
    include_v10_full_hash: bool = False,
) -> dict[str, Any]:
    """Capture complete SHA-256 & structural integrity snapshot of all 11 read-only red-line groups."""
    t0 = time.perf_counter()

    # Groups 1–5: delegate directly to tp07.common.checksums (avoids duplicating banned filenames)
    base_reports = verify_all_readonly_inputs(
        include_v10_full_hash=include_v10_full_hash,
        include_d1_d3=True,
        include_tp06=True,
        v11_root=DEFAULT_V11_ROOT,
        staging_root=DEFAULT_STAGING_ROOT,
        d13_root=DEFAULT_D1_D3_ROOT,
        tp06_root=DEFAULT_TP06_ROOT,
        workspace_parent=WORKSPACE_PARENT,
    )

    groups: dict[str, dict[str, Any]] = {}

    # 1. root_readonly_docs
    r_docs = base_reports["root_readonly_docs"]
    root_doc_hashes: dict[str, str] = {}
    root_doc_viols: list[str] = []
    for name in ("PROJECT.md", "TEST_INFRA.md", "TEST_READY.md"):
        fp = WORKSPACE_PARENT / name
        try:
            if fp.is_file():
                root_doc_hashes[name] = sha256_file(fp)
        except OSError as exc:
            root_doc_viols.append(f"root readonly doc unreadable {name}: {type(exc).__name__}: {exc}")
    root_anchor = (
        sha256_bytes("".join(f"{h}  {k}\n" for k, h in sorted(root_doc_hashes.items())).encode("utf-8"))
        if root_doc_hashes
        else ""
    )
    groups["root_readonly_docs"] = _report_to_group_entry(
        r_docs,
        anchor_sha256=root_anchor,
        extra_violations=root_doc_viols,
        extra_fields={"files_sha256": root_doc_hashes},
    )

    # 2. d4_d8_v1.1 (22 files + pinned CSV & JSON manifest anchors)
    r_v11 = base_reports["d4_d8_v1.1"]
    v11_anchor, v11_extra_viol, v11_man_digests = _verify_v11_manifests(DEFAULT_V11_ROOT)
    groups["d4_d8_v1.1"] = _report_to_group_entry(
        r_v11,
        anchor_sha256=v11_anchor,
        extra_violations=v11_extra_viol,
        extra_fields={"manifest_digests": v11_man_digests},
    )

    # 3. d4_d8_v1.0 (155 files)
    r_v10 = base_reports["d4_d8_v1.0"]
    v10_man_json = DEFAULT_STAGING_ROOT / "D4_D8_Manifest" / "sha256_manifest.json"
    v10_viols: list[str] = []
    v10_anchor = ""
    try:
        if v10_man_json.is_file():
            v10_anchor = sha256_file(v10_man_json)
    except OSError as exc:
        v10_viols.append(f"D4_D8_v1.0 manifest unreadable: {type(exc).__name__}: {exc}")
    groups["d4_d8_v1.0"] = _report_to_group_entry(
        r_v10,
        anchor_sha256=v10_anchor,
        extra_violations=v10_viols,
        extra_fields={"full_hash_mode": bool(include_v10_full_hash)},
    )

    # 4. d1_d3_readonly (15 manifested files + 3 manifest digests)
    r_d13 = base_reports["d1_d3_readonly"]
    d13_anchor, d13_extra_viol, d13_man_digests = _verify_d1_d3_manifests(DEFAULT_D1_D3_ROOT)
    groups["d1_d3_readonly"] = _report_to_group_entry(
        r_d13,
        anchor_sha256=d13_anchor,
        extra_violations=d13_extra_viol,
        extra_fields={"manifest_digests": d13_man_digests},
    )

    # 5. baseline_tp06_readonly (76 hashed files + 0 write bits + EACCES)
    r_tp06 = base_reports["baseline_tp06_readonly"]
    tp06_sums = DEFAULT_TP06_ROOT / "TP06" / "SHA256SUMS"
    tp06_viols: list[str] = []
    tp06_anchor = ""
    try:
        if tp06_sums.is_file():
            tp06_anchor = sha256_file(tp06_sums)
    except OSError as exc:
        tp06_viols.append(f"baseline_tp06_readonly SHA256SUMS unreadable: {type(exc).__name__}: {exc}")
    groups["baseline_tp06_readonly"] = _report_to_group_entry(
        r_tp06,
        anchor_sha256=tp06_anchor,
        extra_violations=tp06_viols,
    )

    # 6–11. Additional red-line groups mandated by PROJECT.md
    groups["tp07_round1_frozen"] = _verify_tp07_round1_frozen(FROZEN_MODEL_DIR)
    groups["artifacts_gate1"] = _verify_artifacts_gate1(LEGACY_GATE1_DIR)
    groups["tp07_readonly_docs"] = _verify_tp07_readonly_docs(LEGACY_TP07_ROOT)
    groups["tp07_src_tree"] = _verify_tp07_src_tree(LEGACY_TP07_SRC_DIR)
    groups["tp07_path_clite_artifacts"] = _verify_tp07_path_clite_artifacts(
        LEGACY_PATH_CLITE_DIR, LEGACY_TP07_ARTIFACTS_ROOT
    )
    groups["tp07_venv_site_packages"] = _verify_tp07_venv_site_packages(
        LEGACY_TP07_VENV_SITE_PACKAGES, LEGACY_TP07_VENV_BIN
    )

    all_passed = all(bool(groups[k]["passed"]) for k in ALL_11_REDLINE_GROUPS)
    elapsed = time.perf_counter() - t0
    snapshot_digest = _compute_snapshot_digest(groups)

    return {
        "schema_version": "tp07_eval_readonly_snapshot_v1",
        "captured_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "include_v10_full_hash": bool(include_v10_full_hash),
        "groups_checked": len(ALL_11_REDLINE_GROUPS),
        "all_passed": bool(all_passed),
        "elapsed_seconds": float(elapsed),
        "snapshot_digest": snapshot_digest,
        "groups": groups,
    }


def assert_readonly_intact(
    before_snapshot: Mapping[str, Any] | None = None,
    include_v10_full_hash: bool = False,
) -> dict[str, Any]:
    """Re-verify all 11 read-only groups against pinned anchors and optional `before_snapshot`."""
    after = snapshot_readonly_hashes(include_v10_full_hash=include_v10_full_hash)
    failed_groups: list[str] = []
    violation_msgs: list[str] = []

    for gname in ALL_11_REDLINE_GROUPS:
        g = after["groups"][gname]
        if not g["passed"]:
            failed_groups.append(gname)
            for v in g.get("violations", []):
                violation_msgs.append(f"[{gname}] {v}")

    changed_groups: list[str] = []
    before_digest: str | None = None
    if before_snapshot is not None:
        before_digest = str(before_snapshot.get("snapshot_digest", ""))
        before_groups = before_snapshot.get("groups", {})
        for gname in ALL_11_REDLINE_GROUPS:
            if gname not in before_groups:
                changed_groups.append(gname)
                violation_msgs.append(f"[{gname}] missing from before_snapshot")
                continue
            bg = before_groups[gname]
            ag = after["groups"][gname]
            diffs: list[str] = []
            for key in ("checked_count", "total_bytes", "anchor_sha256"):
                if bg.get(key) != ag.get(key):
                    diffs.append(f"{key}: {bg.get(key)!r} -> {ag.get(key)!r}")
            if bg.get("files_sha256") is not None and ag.get("files_sha256") is not None:
                if bg["files_sha256"] != ag["files_sha256"]:
                    diffs.append("files_sha256 changed")
            if diffs:
                changed_groups.append(gname)
                violation_msgs.append(f"[{gname}] drifted between before and after: {'; '.join(diffs)}")

        if (
            before_snapshot.get("include_v10_full_hash") == after["include_v10_full_hash"]
            and before_digest != after["snapshot_digest"]
            and not changed_groups
        ):
            violation_msgs.append(
                f"snapshot_digest drifted: {before_digest} -> {after['snapshot_digest']}"
            )

    if failed_groups or changed_groups or violation_msgs:
        raise AssertionError(
            "Read-only red-line integrity check FAILED! "
            f"failed_groups={failed_groups}, changed_groups={changed_groups}. "
            + " | ".join(violation_msgs[:10])
        )

    return {
        "passed": True,
        "groups_verified": len(ALL_11_REDLINE_GROUPS),
        "before_digest": before_digest,
        "after_digest": after["snapshot_digest"],
        "changed_groups": [],
        "zero_mutations_detected": True,
        "include_v10_full_hash": bool(include_v10_full_hash),
        "after_snapshot": after,
    }


class ReadOnlyGuard:
    """Context manager taking a pre-run red-line snapshot and asserting zero mutations on exit."""

    def __init__(self, *, include_v10_full_hash: bool = False) -> None:
        self.include_v10_full_hash = bool(include_v10_full_hash)
        self.before_snapshot: dict[str, Any] | None = None
        self.verification_result: dict[str, Any] | None = None

    def __enter__(self) -> dict[str, Any]:
        self.before_snapshot = snapshot_readonly_hashes(
            include_v10_full_hash=self.include_v10_full_hash
        )
        if not self.before_snapshot["all_passed"]:
            bad = [k for k, v in self.before_snapshot["groups"].items() if not v["passed"]]
            raise AssertionError(f"Pre-run read-only guard FAILED on groups: {bad}")
        return self.before_snapshot

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Always check read-only integrity even if the body raised an exception.
        post_result = assert_readonly_intact(
            before_snapshot=self.before_snapshot,
            include_v10_full_hash=self.include_v10_full_hash,
        )
        self.verification_result = post_result


__all__ = [
    "ALL_11_REDLINE_GROUPS",
    "FROZEN_MODEL_DIR_BUNDLE_SHA256",
    "FROZEN_MODEL_DUAL_HEAD_BUNDLE_SHA256",
    "FROZEN_PRIOR_DIGEST",
    "GATE1_DIR_BUNDLE_SHA256",
    "ReadOnlyGuard",
    "V11_DRIVE_UPLOAD_MANIFEST_JSON_DIGEST",
    "V11_SHA256_MANIFEST_CSV_DIGEST",
    "assert_readonly_intact",
    "snapshot_readonly_hashes",
    "verify_directory_bundle",
]
