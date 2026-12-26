"""SHA-256 checksum primitives and read-only immutability verifiers for TP-Weather 0.7."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import stat
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from tp07.common.constants import (
    DEFAULT_D1_D3_ROOT,
    DEFAULT_STAGING_ROOT,
    DEFAULT_TP06_ROOT,
    DEFAULT_V11_ROOT,
    WORKSPACE_PARENT,
)

# ---------------------------------------------------------------------------
# Authoritative Embedded SHA-256 Digests for Strictly Read-Only Inputs
# ---------------------------------------------------------------------------
TP06_ZIP_SHA256: str = "874dc2515182ae19dd990289361ae7a12720b979f2a2a4684852706cecded979"
TP06_SHA256SUMS_DIGEST: str = "46411eb177d594862213b2615484f53b7e66075b9cc7ec34dfab72017b0d7061"
V10_MANIFEST_SHA256: str = "b20342e0c3669a212fc4eb267f8aed2cc494bf39acb563e9f8332d2561186f16"

WRITE_BITS: int = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH  # 0o222
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

ROOT_READONLY_DOCS_MANIFEST: dict[str, tuple[int, str]] = {
    "PROJECT.md": (
        31_696,
        "f61e1e1d588318c88a1df26c78915f67a192ac667ec8c7d519f5ea10751b7ae4",
    ),
    "TEST_INFRA.md": (
        28_204,
        "b84d54d9289bb4d1c6b5ee847c2ac7d8de3d69525de56b7549c97de843b47ce9",
    ),
    "TEST_READY.md": (
        6_637,
        "610d7fda86325b556566b66e69949a83ba5ce5c353d17c7c324eddab03725764",
    ),
}

# Complete authoritative 22-file D4_D8_v1.1 manifest (exact total: 435,413,894 bytes)
V11_22_FILES_MANIFEST: dict[str, tuple[int, str]] = {
    "D4_gfs_aux_backfill/gfs_aux_backfill_summary.json": (
        25_533,
        "dcadf431f778622bd42328ea323172746ba4d921871f43614c636071cf1cec42",
    ),
    "D4_gfs_aux_backfill/gfs_aux_backfill_v1.1.parquet": (
        31_174_138,
        "40bac21e16b5b40c5673ae81c53d824f02dd552ce0fa79544efa321c8c3731b7",
    ),
    "D4_research_aws_pairs/research_aws_forecast_pairs_v1.1.parquet": (
        2_389_119,
        "8ff555c216def2b0d82e682ca24453184c7e8c495d8ec2e9d88172b5bc850fd7",
    ),
    "D4_research_aws_pairs/research_aws_pairs_summary.json": (
        72_069,
        "40f9a8e8e057280813148e496a9bff9b9159ecd4d99acd328ba6b270dfa62b16",
    ),
    "D4_research_aws_pairs/research_aws_stations_v1.1.csv": (
        26_117,
        "adb89b116b43f480c0426666720ddcc536a7f2be1698cb73d2c3331ef8a90a34",
    ),
    "D5_modis_uniform/d5_lst_modis_v1.1.parquet": (
        12_311_702,
        "000edf852ee6d0082c89dc6f4344ed5cbb993edac1c089ce5ba4613287c9aca0",
    ),
    "D5_modis_uniform/d5_modis_v1.1_summary.json": (
        33_221,
        "316ec3bad232eb393dbdeaad1981d1b4877f318ddd83fb4eb4132109724c7116",
    ),
    "D5_modis_uniform/d5_snow_modis_v1.1.parquet": (
        1_994_983,
        "6f286d69f5999bf7d8e9c310479a8165acef1c28e2a970f6943dfdb41eff24cd",
    ),
    "D7_gfs_aligned/circulation_indices_v1.1.parquet": (
        1_875_910,
        "eb5485f4161db27baa58351392d702fc68d60c7d52af4816ac5f9c1aae8173a5",
    ),
    "D7_gfs_aligned/d7_gfs_v1.1_summary.json": (
        95_371,
        "f0beb6b38681de8ca3ee3cf779c43939f31e9338c7d73ca3117a8107b95dc90c",
    ),
    "D7_gfs_aligned/d7_pressure_levels_derived_gfs_v1.1.parquet": (
        21_423_068,
        "0afabe7398b9a8e72e3ebd8cbbe5f88727aa6b7896177d22d11cdf09b1c71f9e",
    ),
    "D7_gfs_aligned/d7_pressure_levels_gfs_v1.1.parquet": (
        22_023_549,
        "cf95e17dc33b7e9ed31dae05e56407301b1666612f71f8fc3a303eb924941c6a",
    ),
    "D8_detrended_errors/d8_detrended_spatial_v1.1.parquet": (
        28_653_959,
        "3673085c43fd9703f44e8edb76db3eb3a08ba7dba34bd8fcc7f0b614eb1a5937",
    ),
    "D8_detrended_errors/d8_detrended_spatial_v1.1_summary.json": (
        1_732,
        "3d60cc31ff20b4feffdbf5f9a50f34fe464a101b0b1987bf901d6d91234d1839",
    ),
    "Documentation/TP_Weather_D4_D8_v1.1_升级审计报告.md": (
        39_005,
        "c28508dba3a4cc335b9342146b2f3d044c9edd84776be3341643ae587739149b",
    ),
    "Integrated_Dataset/integrated_dataset_v1.1_summary.json": (
        11_552,
        "672cd16587dbbbb2a01bb87aa89ea05f3f7667651d699c44153f006423f42a9b",
    ),
    "Integrated_Dataset/operational_strict_dataset_v1.1.parquet": (
        297_144_273,
        "b205ecd2081f7e3454e45ee2e366cecd08b91e5372df2366aea4acf3b8d4cc73",
    ),
    "Integrated_Dataset/research_candidate_dataset_v1.1.parquet": (
        16_072_151,
        "c80961820fc1b1e09ced918bcb3d88d1500be6b201b03e356f7c1d42669e99aa",
    ),
    "Integrated_Dataset/v1.0_vs_v1.1_diff_audit.json": (
        9_875,
        "9f90be40e5a4066bb8c9d4d4c0ea6e8032731fbc4893f8e001ffb96e5c00ea14",
    ),
    "Manifest/v1.1_drive_links.md": (
        10_805,
        "e8bfc0a70de223ba334a69d302ef4743bef5dc7a6aef69179c882d15d445f9d8",
    ),
    "Manifest/v1.1_drive_upload_manifest.json": (
        22_095,
        "511923dbd69a426e5e2ef36ee13da7e84f753add7fc6a4a225d728c43f0e83bc",
    ),
    "Manifest/v1.1_sha256_manifest.csv": (
        3_667,
        "2fdb2d45dd36d443b4fb5e570a6adcac1e35b4c66aaed1bfd1ad31a34640a622",
    ),
}

V11_EXPECTED_TOTAL_BYTES: int = 435_413_894


@dataclass(frozen=True)
class ChecksumReport:
    """Structured integrity verification result for a read-only input directory or manifest."""

    name: str
    passed: bool
    checked_count: int
    total_bytes: int
    missing: tuple[str, ...] = ()
    size_mismatches: tuple[str, ...] = ()
    hash_mismatches: tuple[str, ...] = ()
    writable_violations: tuple[str, ...] = ()
    extra_files: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def raise_if_failed(self) -> None:
        if not self.passed:
            parts: list[str] = []
            if self.missing:
                parts.append(f"missing={len(self.missing)} ({self.missing[:3]})")
            if self.size_mismatches:
                parts.append(
                    f"size_mismatches={len(self.size_mismatches)} ({self.size_mismatches[:3]})"
                )
            if self.hash_mismatches:
                parts.append(
                    f"hash_mismatches={len(self.hash_mismatches)} ({self.hash_mismatches[:3]})"
                )
            if self.writable_violations:
                parts.append(
                    f"writable_violations={len(self.writable_violations)} ({self.writable_violations[:3]})"
                )
            if self.extra_files:
                parts.append(f"extra_files={len(self.extra_files)} ({self.extra_files[:3]})")
            raise AssertionError(f"ChecksumReport[{self.name}] FAILED: " + "; ".join(parts))


# ---------------------------------------------------------------------------
# Core Cryptographic & Manifest Primitives
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 digest of an in-memory bytes buffer."""
    return hashlib.sha256(data).hexdigest()


def verify_file_digest(
    path: Path,
    expected_sha256: str,
    expected_size: int | None = None,
) -> tuple[bool, str]:
    """Verify exact existence, optional byte size, and SHA-256 digest of a file."""
    p = Path(path)
    if not p.is_file():
        return False, f"missing file: {p}"
    actual_size = p.stat().st_size
    if expected_size is not None and actual_size != int(expected_size):
        return False, f"size mismatch for {p}: actual={actual_size} != expected={expected_size}"
    actual_sha = sha256_file(p)
    if actual_sha.lower() != expected_sha256.strip().lower():
        return (
            False,
            f"sha256 mismatch for {p}: actual={actual_sha} != expected={expected_sha256}",
        )
    return True, "ok"


def parse_sha256sums(path: Path) -> list[tuple[str, str]]:
    """Parse GNU coreutils SHA256SUMS file (`<64-hex>  <relpath>` or `<64-hex> *<relpath>`).

    Strips leading `./` and rejects absolute paths or `..` traversal components.
    """
    p = Path(path)
    entries: list[tuple[str, str]] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "  " in line:
            digest, rel = line.split("  ", 1)
        elif " *" in line:
            digest, rel = line.split(" *", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"Malformed SHA256SUMS line {line_no} in {p}: {raw!r}")
            digest, rel = parts
        digest = digest.strip().lower()
        if not _HEX64_RE.match(digest):
            raise ValueError(f"Invalid SHA-256 digest on line {line_no} in {p}: {digest!r}")
        rel = rel.strip()
        if rel.startswith("*"):
            rel = rel[1:]
        while rel.startswith("./"):
            rel = rel[2:]
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts or rel == "":
            raise ValueError(f"Unsafe relative path on line {line_no} in {p}: {rel!r}")
        entries.append((digest, rel_path.as_posix()))
    return entries


def verify_bundle_sha256sums(
    root: Path,
    *,
    manifest: str = "SHA256SUMS",
    required: Iterable[str] = (),
) -> dict[str, str]:
    """Verify every regular file in a bundle against exactly one manifest entry."""
    sums = root / manifest
    if sums.is_symlink():
        raise ValueError(f"Symlinked manifest: {sums}")
    if not sums.is_file():
        raise FileNotFoundError(sums)
    expected: dict[str, str] = {}
    for line_no, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9A-Fa-f]{64})\s+(\S.*)", line)
        if match is None:
            raise ValueError(f"Malformed {manifest} line {line_no}")
        digest, raw = match.groups()
        rel = Path(raw)
        if rel.is_absolute() or ".." in rel.parts or "\\" in raw or ":" in raw or not rel.parts:
            raise ValueError(f"Unsafe relative path in {manifest}: {raw!r}")
        key = rel.as_posix()
        if key in expected:
            raise ValueError(f"Duplicate relative path in {manifest}: {key!r}")
        expected[key] = digest.lower()
    if not expected:
        raise ValueError(f"Empty {manifest}")

    actual: set[str] = set()
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            if path.is_symlink():
                raise ValueError(f"Symlink in bundle: {path}")
            if path.is_dir():
                pending.append(path)
            elif not path.is_file():
                raise ValueError(f"Non-regular file in bundle: {path}")
            elif path != sums:
                actual.add(path.relative_to(root).as_posix())
    missing = (set(expected) | set(required)) - actual
    extra = actual - set(expected)
    if missing or extra:
        raise ValueError(f"{manifest} missing files={sorted(missing)}, unhashed files={sorted(extra)}")
    for name, digest in expected.items():
        if sha256_file(root / name) != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
    return expected


def write_sha256sums(
    root_dir: Path,
    files: Iterable[Path],
    out_path: Path,
) -> Path:
    """Atomically write GNU coreutils-formatted SHA256SUMS relative to `root_dir`."""
    root = Path(root_dir).resolve()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for fp in sorted(Path(f).resolve() for f in files):
        if not fp.is_file():
            raise FileNotFoundError(f"Cannot hash non-file: {fp}")
        rel = fp.relative_to(root).as_posix()
        lines.append(f"{sha256_file(fp)}  {rel}\n")
    content = "".join(lines)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Read-Only Input Integrity Verifiers
# ---------------------------------------------------------------------------
def verify_v11_22_files(
    v11_root: Path = DEFAULT_V11_ROOT,
    *,
    check_no_extra: bool = True,
) -> ChecksumReport:
    """Verify all 22 D4_D8_v1.1 files (435,413,894 B), cross-checking CSV & JSON manifests."""
    root = Path(v11_root)
    missing: list[str] = []
    size_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    extra_files: list[str] = []
    total_bytes = 0
    checked = 0

    for rel, (exp_size, exp_sha) in sorted(V11_22_FILES_MANIFEST.items()):
        fp = root / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        actual_size = fp.stat().st_size
        total_bytes += actual_size
        checked += 1
        if actual_size != exp_size:
            size_mismatches.append(f"{rel}: {actual_size} != {exp_size}")
        actual_sha = sha256_file(fp)
        if actual_sha != exp_sha:
            hash_mismatches.append(f"{rel}: {actual_sha} != {exp_sha}")

    # Cross-check CSV (19 core files) & JSON (21 files) internal manifest agreement
    manifest_checks: dict[str, Any] = {}
    csv_path = root / "Manifest/v1.1_sha256_manifest.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        manifest_checks["csv_rows"] = len(rows)
        if len(rows) != 19:
            hash_mismatches.append(f"v1.1_sha256_manifest.csv row count {len(rows)} != 19")
        for row in rows:
            rel = row["relative_path"].strip()
            exp = V11_22_FILES_MANIFEST.get(rel)
            if exp is None or int(row["size_bytes"]) != exp[0] or row["sha256"].strip() != exp[1]:
                hash_mismatches.append(f"csv manifest disagreement on {rel}")

    json_path = root / "Manifest/v1.1_drive_upload_manifest.json"
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        entries = data.get("files", [])
        manifest_checks["json_files_rows"] = len(entries)
        if len(entries) != 21:
            hash_mismatches.append(
                f"v1.1_drive_upload_manifest.json files[] count {len(entries)} != 21"
            )
        for item in entries:
            rel = str(item["relative_path"]).strip()
            exp = V11_22_FILES_MANIFEST.get(rel)
            if exp is None or int(item["size_bytes"]) != exp[0] or str(item["sha256"]).strip() != exp[1]:
                hash_mismatches.append(f"json manifest disagreement on {rel}")

    if check_no_extra and root.is_dir():
        on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        extra_files = sorted(on_disk - set(V11_22_FILES_MANIFEST.keys()))

    passed = (
        len(missing) == 0
        and len(size_mismatches) == 0
        and len(hash_mismatches) == 0
        and len(extra_files) == 0
        and checked == 22
        and total_bytes == V11_EXPECTED_TOTAL_BYTES
    )
    return ChecksumReport(
        name="d4_d8_v1.1_22_files",
        passed=passed,
        checked_count=checked,
        total_bytes=total_bytes,
        missing=tuple(missing),
        size_mismatches=tuple(size_mismatches),
        hash_mismatches=tuple(hash_mismatches),
        extra_files=tuple(extra_files),
        details={"expected_total_bytes": V11_EXPECTED_TOTAL_BYTES, **manifest_checks},
    )


def verify_v10_155_files(
    staging_root: Path = DEFAULT_STAGING_ROOT,
    *,
    full_hash: bool = True,
) -> ChecksumReport:
    """Verify all 155 D4_D8 v1.0 files listed in `D4_D8_Manifest/sha256_manifest.json`."""
    root = Path(staging_root)
    manifest_path = root / "D4_D8_Manifest/sha256_manifest.json"
    if not manifest_path.is_file():
        return ChecksumReport(
            name="d4_d8_v1.0_155_files",
            passed=False,
            checked_count=0,
            total_bytes=0,
            missing=(str(manifest_path),),
        )

    hash_mismatches: list[str] = []
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != V10_MANIFEST_SHA256:
        hash_mismatches.append(
            f"D4_D8_Manifest/sha256_manifest.json: {manifest_sha} != {V10_MANIFEST_SHA256}"
        )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = payload.get("files", [])
    missing: list[str] = []
    size_mismatches: list[str] = []
    total_bytes = 0
    checked = 0

    for item in files:
        rel = str(item["relpath"])
        exp_size = int(item["size_bytes"])
        exp_sha = str(item["sha256"]).lower()
        fp = root / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        actual_size = fp.stat().st_size
        total_bytes += actual_size
        checked += 1
        if actual_size != exp_size:
            size_mismatches.append(f"{rel}: {actual_size} != {exp_size}")
        if full_hash:
            actual_sha = sha256_file(fp)
            if actual_sha != exp_sha:
                hash_mismatches.append(f"{rel}: {actual_sha} != {exp_sha}")

    passed = (
        len(missing) == 0
        and len(size_mismatches) == 0
        and len(hash_mismatches) == 0
        and checked == 155
    )
    return ChecksumReport(
        name="d4_d8_v1.0_155_files",
        passed=passed,
        checked_count=checked,
        total_bytes=total_bytes,
        missing=tuple(missing),
        size_mismatches=tuple(size_mismatches),
        hash_mismatches=tuple(hash_mismatches),
        details={"full_hash": full_hash, "expected_count": 155},
    )


def verify_d1_d3_readonly(d13_root: Path = DEFAULT_D1_D3_ROOT) -> ChecksumReport:
    """Verify all 15 read-only D1–D3 archive files against their SHA256SUMS manifests."""
    root = Path(d13_root)
    manifests = (
        (root / "D1", root / "D1" / "SHA256SUMS.txt", 6),
        (root / "D2", root / "D2" / "D2_SHA256SUMS.txt", 5),
        (root / "D3", root / "D3" / "D3_SHA256SUMS.txt", 4),
    )
    missing: list[str] = []
    hash_mismatches: list[str] = []
    checked = 0
    total_bytes = 0

    for sub_dir, sum_file, exp_n in manifests:
        if not sum_file.is_file():
            missing.append(str(sum_file))
            continue
        entries = parse_sha256sums(sum_file)
        if len(entries) != exp_n:
            hash_mismatches.append(f"{sum_file}: entry count {len(entries)} != {exp_n}")
        for exp_sha, rel in entries:
            fp = sub_dir / rel
            if not fp.is_file():
                missing.append(f"{sub_dir.name}/{rel}")
                continue
            total_bytes += fp.stat().st_size
            checked += 1
            actual_sha = sha256_file(fp)
            if actual_sha != exp_sha:
                hash_mismatches.append(f"{sub_dir.name}/{rel}: {actual_sha} != {exp_sha}")

    passed = len(missing) == 0 and len(hash_mismatches) == 0 and checked == 15
    return ChecksumReport(
        name="d1_d3_readonly_15_files",
        passed=passed,
        checked_count=checked,
        total_bytes=total_bytes,
        missing=tuple(missing),
        hash_mismatches=tuple(hash_mismatches),
        details={"expected_count": 15},
    )


def verify_tp06_readonly(
    tp06_root: Path = DEFAULT_TP06_ROOT,
    *,
    check_read_only_perms: bool = True,
) -> ChecksumReport:
    """Verify TP06 mirror contents, mode bits and access without opening anything for writing."""
    base = Path(tp06_root)
    if (base / "TP06" / "SHA256SUMS").is_file():
        tp06_dir = base / "TP06"
    elif (base / "SHA256SUMS").is_file():
        tp06_dir = base
    else:
        return ChecksumReport(
            name="baseline_tp06_readonly",
            passed=False,
            checked_count=0,
            total_bytes=0,
            missing=(str(base / "TP06" / "SHA256SUMS"),),
        )

    missing: list[str] = []
    hash_mismatches: list[str] = []
    writable_violations: list[str] = []
    extra_files: list[str] = []

    sums_path = tp06_dir / "SHA256SUMS"
    sums_sha = sha256_file(sums_path)
    if sums_sha != TP06_SHA256SUMS_DIGEST:
        hash_mismatches.append(f"SHA256SUMS: {sums_sha} != {TP06_SHA256SUMS_DIGEST}")

    entries = parse_sha256sums(sums_path)
    if len(entries) != 76:
        hash_mismatches.append(f"SHA256SUMS entry count {len(entries)} != 76")

    total_bytes = sums_path.stat().st_size
    expected_rels = {"SHA256SUMS"}
    checked = 0
    for exp_sha, rel in entries:
        expected_rels.add(rel)
        fp = tp06_dir / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        total_bytes += fp.stat().st_size
        checked += 1
        actual_sha = sha256_file(fp)
        if actual_sha != exp_sha:
            hash_mismatches.append(f"{rel}: {actual_sha} != {exp_sha}")

    all_files = sorted(p for p in base.rglob("*") if p.is_file())
    on_disk_rels = {p.relative_to(tp06_dir).as_posix() for p in tp06_dir.rglob("*") if p.is_file()}
    extra_files = sorted(on_disk_rels - expected_rels)

    write_probe_blocked = False
    if check_read_only_perms:
        for p in [base, *sorted(base.rglob("*"))]:
            mode = os.lstat(p).st_mode
            if mode & WRITE_BITS:
                writable_violations.append(f"{p} (mode={oct(stat.S_IMODE(mode))})")
        readme = tp06_dir / "README.md"
        if readme.is_file():
            write_probe_blocked = os.geteuid() == 0 or not os.access(readme, os.W_OK)
            if not write_probe_blocked:
                writable_violations.append(f"{readme} is writable")

    passed = (
        len(missing) == 0
        and len(hash_mismatches) == 0
        and len(writable_violations) == 0
        and len(extra_files) == 0
        and len(all_files) == 77
        and checked == 76
    )
    return ChecksumReport(
        name="baseline_tp06_readonly",
        passed=passed,
        checked_count=checked,
        total_bytes=total_bytes,
        missing=tuple(missing),
        hash_mismatches=tuple(hash_mismatches),
        writable_violations=tuple(writable_violations),
        extra_files=tuple(extra_files),
        details={
            "tp06_dir": str(tp06_dir),
            "files_total": len(all_files),
            "sha256_checked": checked,
            "sha256sums_digest_ok": sums_sha == TP06_SHA256SUMS_DIGEST,
            "readonly_verified": len(writable_violations) == 0,
            "write_probe_blocked": write_probe_blocked,
        },
    )


def verify_root_readonly_docs(workspace_parent: Path = WORKSPACE_PARENT) -> ChecksumReport:
    """Verify legacy root immutable docs (`/home/antigravity/{PROJECT,TEST_INFRA,TEST_READY}.md`)."""
    root = Path(workspace_parent)
    missing: list[str] = []
    size_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    total_bytes = 0
    checked = 0

    for name, (exp_size, exp_sha) in sorted(ROOT_READONLY_DOCS_MANIFEST.items()):
        fp = root / name
        if not fp.is_file():
            missing.append(str(fp))
            continue
        actual_size = fp.stat().st_size
        total_bytes += actual_size
        checked += 1
        if actual_size != exp_size:
            size_mismatches.append(f"{name}: {actual_size} != {exp_size}")
        actual_sha = sha256_file(fp)
        if actual_sha != exp_sha:
            hash_mismatches.append(f"{name}: {actual_sha} != {exp_sha}")

    passed = (
        len(missing) == 0
        and len(size_mismatches) == 0
        and len(hash_mismatches) == 0
        and checked == len(ROOT_READONLY_DOCS_MANIFEST)
    )
    return ChecksumReport(
        name="root_readonly_docs",
        passed=passed,
        checked_count=checked,
        total_bytes=total_bytes,
        missing=tuple(missing),
        size_mismatches=tuple(size_mismatches),
        hash_mismatches=tuple(hash_mismatches),
    )


def verify_all_readonly_inputs(
    *,
    include_v10_full_hash: bool = False,
    include_d1_d3: bool = True,
    include_tp06: bool = True,
    v11_root: Path = DEFAULT_V11_ROOT,
    staging_root: Path = DEFAULT_STAGING_ROOT,
    d13_root: Path = DEFAULT_D1_D3_ROOT,
    tp06_root: Path = DEFAULT_TP06_ROOT,
    workspace_parent: Path = WORKSPACE_PARENT,
) -> dict[str, ChecksumReport]:
    """Run all read-only input integrity checks and return keyed `ChecksumReport` dict."""
    reports: dict[str, ChecksumReport] = {
        "root_readonly_docs": verify_root_readonly_docs(workspace_parent),
        "d4_d8_v1.1": verify_v11_22_files(v11_root),
        "d4_d8_v1.0": verify_v10_155_files(staging_root, full_hash=include_v10_full_hash),
    }
    if include_d1_d3:
        reports["d1_d3_readonly"] = verify_d1_d3_readonly(d13_root)
    if include_tp06:
        reports["baseline_tp06_readonly"] = verify_tp06_readonly(tp06_root)
    return reports
