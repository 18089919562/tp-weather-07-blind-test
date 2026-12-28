"""Verify frozen models in their stored and logical representations, entirely in memory."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import stat
import tarfile
import zlib
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, NoReturn
from urllib.parse import unquote

import lightgbm as lgb
import numpy as np

from .schemas import ModelIntegrityError as _LegacyModelIntegrityError, assert_safe_v2_output_path


_LOCK_VERSION = "path_clite_v22_artifact_lock_v1"
_MAX_BYTES = 16 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ModelIntegrityError(RuntimeError, _LegacyModelIntegrityError):
    """Also catchable by existing adapters and callers using schemas.ModelIntegrityError."""


def load_json_strict(raw_bytes: bytes | str, *, source_name: str = "<json>") -> Any:
    """Reject duplicate keys at any depth, invalid UTF-8 and non-finite numbers."""
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ModelIntegrityError(f"Duplicate JSON key {key!r} in {source_name}")
            result[key] = value
        return result

    def reject_constant(token: str) -> NoReturn:
        raise ModelIntegrityError(f"Non-finite JSON number {token} in {source_name}")

    def finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            reject_constant(token)
        return value

    try:
        text = raw_bytes.decode("utf-8", errors="strict") if isinstance(raw_bytes, bytes) else raw_bytes
        return json.loads(
            text, object_pairs_hook=unique_object, parse_constant=reject_constant, parse_float=finite_float
        )
    except ModelIntegrityError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ModelIntegrityError(f"Invalid JSON in {source_name}: {exc}") from exc


def bounded_gzip_decompress(
    compressed_bytes: bytes,
    *,
    expected_raw_bytes: int | None = None,
    max_bytes: int = _MAX_BYTES,
    source_name: str = "<gzip>",
) -> bytes:
    """Accept exactly one complete member. Keep one byte of headroom to detect overflow."""
    if type(max_bytes) is not int or max_bytes < 0:
        raise ModelIntegrityError(f"Invalid gzip max_bytes bound for {source_name}")
    if expected_raw_bytes is not None and (type(expected_raw_bytes) is not int or expected_raw_bytes < 0):
        raise ModelIntegrityError(f"Invalid gzip expected_raw_bytes bound for {source_name}")
    limit = max_bytes if expected_raw_bytes is None else min(max_bytes, expected_raw_bytes)
    stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = bytearray()
    chunk_size = 64 * 1024

    def append(block: bytes) -> None:
        if len(out) + len(block) > limit:
            raise ModelIntegrityError(f"Gzip decompression exceeded byte bound {limit} for {source_name}")
        out.extend(block)

    try:
        for offset in range(0, len(compressed_bytes), chunk_size):
            if stream.eof:
                raise ModelIntegrityError(f"Trailing data or multiple gzip members in {source_name}")
            chunk = compressed_bytes[offset : offset + chunk_size]
            while chunk:
                append(stream.decompress(chunk, max_length=min(chunk_size, limit + 1 - len(out))))
                chunk = stream.unconsumed_tail
                if stream.eof:
                    break
        append(stream.flush())
    except zlib.error as exc:
        raise ModelIntegrityError(f"Invalid gzip stream in {source_name}: {exc}") from exc
    if not stream.eof:
        raise ModelIntegrityError(f"Truncated gzip stream in {source_name}")
    if stream.unused_data:
        raise ModelIntegrityError(f"Trailing data or multiple gzip members in {source_name}")
    if expected_raw_bytes is not None and len(out) != expected_raw_bytes:
        raise ModelIntegrityError(f"Raw byte length mismatch for {source_name}: {len(out)} != {expected_raw_bytes}")
    return bytes(out)


def _validate_logical_path(logical_path: str) -> str:
    if (
        not isinstance(logical_path, str)
        or any(c in logical_path for c in ("\x00", "\\", ":", "\n", "\r"))
        or any(part in ("", ".", "..") for part in logical_path.split("/"))
    ):
        raise ModelIntegrityError(f"Unsafe or non-canonical artifact path: {logical_path!r}")
    return logical_path


def _under(prefix: str, rel: str) -> str:
    _validate_logical_path(rel)
    return f"{_validate_logical_path(prefix)}/{rel}" if prefix != "" else rel


class _MissingArtifact(ModelIntegrityError):
    pass


def _checked_path(root: Path, rel: str, *, directory: bool = False) -> Path:
    """Check the root and every component before following a path into the tree."""
    parts = [] if directory and rel == "" else _validate_logical_path(rel).split("/")
    path = root
    try:
        for i, part in enumerate(["", *parts]):
            path = path / part
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ModelIntegrityError(f"Symlink forbidden in artifact path: {path}")
            if directory or i < len(parts):
                if not stat.S_ISDIR(mode):
                    raise ModelIntegrityError(f"Expected artifact directory: {path}")
            elif not stat.S_ISREG(mode):
                raise ModelIntegrityError(f"Expected regular artifact file: {path}")
        if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
            raise ModelIntegrityError(f"Artifact path escapes root: {path}")
    except FileNotFoundError as exc:
        raise _MissingArtifact(f"Missing artifact path: {path}") from exc
    except OSError as exc:
        raise ModelIntegrityError(f"Cannot inspect artifact path {path}: {exc}") from exc
    return path


def _assert_no_symlinks_and_regular_file(root: Path, rel_posix: str) -> Path:
    return _checked_path(root, rel_posix)


def _read_file(path: Path, expected_size: int | None = None) -> bytes:
    try:
        with path.open("rb") as source:
            if expected_size is not None and os.fstat(source.fileno()).st_size != expected_size:
                raise ModelIntegrityError(f"Stored byte length mismatch for {path}")
            data = source.read() if expected_size is None else source.read(expected_size + 1)
    except OSError as exc:
        raise ModelIntegrityError(f"Cannot read {path}: {exc}") from exc
    if expected_size is not None and len(data) != expected_size:
        raise ModelIntegrityError(f"Stored byte length mismatch for {path}")
    return data


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_sha(actual: str, expected: str, source: str) -> None:
    if actual != expected:
        raise ModelIntegrityError(f"SHA-256 mismatch for {source}: actual={actual} != expected={expected}")


def _sums_digest(digests: Mapping[str, str]) -> str:
    lines = "".join(f"{sha}  {rel}\n" for rel, sha in sorted(digests.items()))
    return _sha(lines.encode("utf-8"))


def _file_map_digest(digests: Mapping[str, str]) -> str:
    if len(digests) == 1:
        return next(iter(digests.values()))
    lines = "".join(f"{rel}:{sha}\n" for rel, sha in sorted(digests.items()))
    return _sha(lines.encode("utf-8"))


def _check_files(actual: set[str], expected: set[str], source: str) -> None:
    if actual != expected:
        raise ModelIntegrityError(
            f"File set mismatch in {source}: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )


@dataclass(frozen=True)
class ArtifactLockEntry:
    logical_path: str
    storage_path: str
    codec: str
    compressed_bytes: int
    compressed_sha256: str
    raw_bytes: int
    raw_sha256: str

    def __post_init__(self) -> None:
        logical = _validate_logical_path(self.logical_path)
        storage = _validate_logical_path(self.storage_path)
        if self.codec not in ("raw", "gzip") or storage != logical + (".gz" if self.codec == "gzip" else ""):
            raise ModelIntegrityError(f"Invalid codec or storage path for {logical}")
        for size in (self.compressed_bytes, self.raw_bytes):
            if type(size) is not int or size < 0:
                raise ModelIntegrityError(f"Invalid byte count for {logical}")
        for digest in (self.compressed_sha256, self.raw_sha256):
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                raise ModelIntegrityError(f"Invalid SHA-256 for {logical}")


class FrozenArtifactStore:
    """A snapshot of the lock. File contents are checked afresh on every read."""

    def __init__(
        self,
        models_root: Path | str,
        lock_path: Path | str | None = None,
        *,
        max_decompressed_bytes: int = _MAX_BYTES,
    ) -> None:
        self.models_root = Path(models_root).absolute()
        self.lock_path = Path(lock_path).absolute() if lock_path is not None else None
        if type(max_decompressed_bytes) is not int or max_decompressed_bytes <= 0:
            raise ModelIntegrityError(f"Invalid max_decompressed_bytes: {max_decompressed_bytes!r}")
        self.max_decompressed_bytes = max_decompressed_bytes
        entries: dict[str, ArtifactLockEntry] = {}
        artifacts: dict[str, Mapping[str, Any]] = {}
        if self.lock_path is not None:
            path = _assert_no_symlinks_and_regular_file(self.lock_path.parent, self.lock_path.name)
            lock = load_json_strict(_read_file(path), source_name=str(path))
            if not isinstance(lock, dict) or lock.get("schema_version") != _LOCK_VERSION:
                raise ModelIntegrityError(f"Unsupported artifact lock schema in {path}")
            if not isinstance(lock.get("files"), list) or not isinstance(lock.get("artifacts"), dict):
                raise ModelIntegrityError(f"Invalid files or artifacts in {path}")
            bound = lock.get("max_single_decompressed_bytes", _MAX_BYTES)
            if type(bound) is not int or bound <= 0:
                raise ModelIntegrityError(f"Invalid decompression bound in {path}")
            self.max_decompressed_bytes = min(max_decompressed_bytes, bound)
            storage_paths: set[str] = set()
            keys = {f.name for f in fields(ArtifactLockEntry)}
            for item in lock["files"]:
                if not isinstance(item, dict) or item.keys() != keys:
                    raise ModelIntegrityError(f"Invalid file entry in {path}")
                entry = ArtifactLockEntry(**item)
                if entry.logical_path in entries or entry.storage_path in storage_paths:
                    raise ModelIntegrityError(f"Duplicate locked file: {entry.logical_path}")
                entries[entry.logical_path] = entry
                storage_paths.add(entry.storage_path)
            for artifact_id, spec in lock["artifacts"].items():
                _validate_logical_path(artifact_id)
                if not isinstance(spec, dict) or not isinstance(spec.get("files"), list) or not spec["files"]:
                    raise ModelIntegrityError(f"Invalid artifact: {artifact_id}")
                prefix = _validate_logical_path(spec.get("root_relpath"))
                files = tuple(_validate_logical_path(f) for f in spec["files"])
                if len(set(files)) != len(files) or any(
                    f not in entries or not f.startswith(prefix + "/") for f in files
                ):
                    raise ModelIntegrityError(f"Invalid file list for {artifact_id}")
                for key in ("bundle_sha256", "dir_bundle_sha256"):
                    if key == "dir_bundle_sha256" and key not in spec:
                        continue
                    if not isinstance(spec.get(key), str) or not _SHA256.fullmatch(spec[key]):
                        raise ModelIntegrityError(f"Invalid {key} for {artifact_id}")
                if not isinstance(spec.get("bundle_algorithm"), str):
                    raise ModelIntegrityError(f"Missing bundle algorithm for {artifact_id}")
                artifacts[artifact_id] = MappingProxyType({**spec, "files": files})
        self._entries_by_logical = MappingProxyType(entries)
        self._artifacts = MappingProxyType(artifacts)

    @classmethod
    def from_bundle_dir(cls, bundle_dir: Path | str) -> FrozenArtifactStore:
        base = Path(bundle_dir)
        return cls(base / "models", base / "registry" / "artifact_lock.json")

    @classmethod
    def from_directory(cls, model_dir: Path | str) -> FrozenArtifactStore:
        return cls(model_dir)

    def _check_dual(self, logical_path: str) -> None:
        if logical_path.endswith(".txt.gz"):
            logical_path = logical_path[:-3]
        if logical_path.endswith(".txt") and os.path.lexists(self.models_root / logical_path):
            if os.path.lexists(self.models_root / (logical_path + ".gz")):
                raise ModelIntegrityError(f"Ambiguous dual plaintext and gzip model files exist for {logical_path}")

    def _locate(self, logical_path: str) -> tuple[Path, ArtifactLockEntry | None]:
        _validate_logical_path(logical_path)
        self._check_dual(logical_path)
        entry = self._entries_by_logical.get(logical_path)
        if entry is not None:
            storage = entry.storage_path
        elif self.lock_path is not None:
            raise _MissingArtifact(f"File absent from artifact lock: {logical_path}")
        else:
            storage = logical_path
            if logical_path.endswith(".txt") and os.path.lexists(self.models_root / (logical_path + ".gz")):
                storage += ".gz"
        return _assert_no_symlinks_and_regular_file(self.models_root, storage), entry

    def exists(self, logical_path: str) -> bool:
        try:
            self._locate(logical_path)
        except _MissingArtifact:
            return False
        return True

    def list_logical_files(self, prefix: str = "") -> list[str]:
        """List full logical paths below a directory, including hidden files for extra-file checks."""
        pending = [_checked_path(self.models_root, prefix, directory=True)]
        stored: set[str] = set()
        try:
            while pending:
                with os.scandir(pending.pop()) as children:
                    for child in children:
                        path = Path(child.path)
                        name = _validate_logical_path(path.relative_to(self.models_root).as_posix())
                        self._check_dual(name)
                        if child.is_symlink():
                            raise ModelIntegrityError(f"Symlink forbidden in artifact tree: {path}")
                        if child.is_dir(follow_symlinks=False):
                            pending.append(path)
                        elif child.is_file(follow_symlinks=False):
                            stored.add(name)
                        else:
                            raise ModelIntegrityError(f"Expected regular artifact file: {path}")
        except OSError as exc:
            raise ModelIntegrityError(f"Cannot scan artifact directory: {exc}") from exc
        if self.lock_path is None:
            return sorted(name[:-3] if name.endswith(".txt.gz") else name for name in stored)
        expected = {
            entry.storage_path: name for name, entry in self._entries_by_logical.items()
            if not prefix or name.startswith(prefix + "/")
        }
        _check_files(stored, set(expected), prefix or str(self.models_root))
        return sorted(expected.values())

    def read_verified_bytes(self, logical_path: str) -> bytes:
        path, entry = self._locate(logical_path)
        data = _read_file(path, entry.compressed_bytes if entry else None)
        if entry is not None:
            _check_sha(_sha(data), entry.compressed_sha256, f"stored {entry.storage_path}")
        codec = entry.codec if entry else ("gzip" if path.suffix == ".gz" else "raw")
        if codec == "gzip":
            raw = bounded_gzip_decompress(
                data, expected_raw_bytes=entry.raw_bytes if entry else None,
                max_bytes=self.max_decompressed_bytes, source_name=logical_path,
            )
        elif codec == "raw":
            raw = data
            if entry is not None and len(raw) != entry.raw_bytes:
                raise ModelIntegrityError(f"Raw byte length mismatch for {logical_path}")
        else:
            raise ModelIntegrityError(f"Unknown codec for {logical_path}: {codec}")
        if entry is not None:
            _check_sha(_sha(raw), entry.raw_sha256, f"raw {logical_path}")
        return raw

    def read_verified_sha256(self, logical_path: str) -> str:
        return _sha(self.read_verified_bytes(logical_path))

    def read_verified_json(self, logical_path: str) -> dict[str, Any]:
        result = load_json_strict(self.read_verified_bytes(logical_path), source_name=logical_path)
        if not isinstance(result, dict):
            raise ModelIntegrityError(f"Expected a JSON object in {logical_path}")
        return result

    def load_booster(self, logical_path: str, *, num_threads: int | None = None) -> lgb.Booster:
        raw = self.read_verified_bytes(logical_path)
        try:
            text = raw.decode("utf-8", errors="strict")
            booster = lgb.Booster(model_str=text)
        except (UnicodeDecodeError, lgb.basic.LightGBMError) as exc:
            raise ModelIntegrityError(f"Invalid LightGBM model {logical_path}: {exc}") from exc
        if num_threads is not None:
            booster.params["num_threads"] = num_threads
        return booster

    def load_npz(self, logical_path: str) -> dict[str, np.ndarray]:
        raw = self.read_verified_bytes(logical_path)
        with np.load(io.BytesIO(raw), allow_pickle=False) as wf:
            return {k: wf[k].copy() for k in wf.files}

    def _verified_map(self, prefix: str, expected: Mapping[str, str]) -> dict[str, str]:
        if not isinstance(expected, Mapping) or not expected:
            raise ModelIntegrityError(f"Empty or invalid expected SHA-256 map for {prefix!r}")
        verified: dict[str, str] = {}
        for rel, digest in expected.items():
            path = _under(prefix, rel)
            actual = self.read_verified_sha256(path)
            _check_sha(actual, str(digest).strip().lower(), path)
            verified[rel] = actual
        return verified

    def verify_file_map(self, prefix: str, expected_sha_map: Mapping[str, str]) -> str:
        return _file_map_digest(self._verified_map(prefix, expected_sha_map))

    def _verified_manifest(self, prefix: str) -> dict[str, str]:
        manifest = self.read_verified_json(_under(prefix, "manifest.json"))
        file_map = manifest.get("file_sha256")
        if not isinstance(file_map, dict):
            raise ModelIntegrityError(f"Missing file_sha256 in {prefix!r} manifest")
        self._verified_map(prefix, file_map)
        return file_map

    def compute_manifest_file_sha256(self, prefix: str = "") -> str:
        return _sums_digest(self._verified_manifest(prefix))

    def compute_dir_bundle_sha256(self, prefix: str = "") -> str:
        base = prefix + "/" if prefix else ""
        digests = {
            path.removeprefix(base): self.read_verified_sha256(path)
            for path in self.list_logical_files(prefix)
            if not Path(path).name.startswith(".")
        }
        if not digests:
            raise ModelIntegrityError(f"Empty frozen directory: {prefix!r}")
        return _sums_digest(digests)

    def verify_sha256sums_dir(self, prefix: str = "", *, strict_no_extra_files: bool = True) -> str:
        sums_path = _under(prefix, "SHA256SUMS")
        raw = self.read_verified_bytes(sums_path)
        try:
            lines = raw.decode("utf-8", errors="strict").splitlines()
        except UnicodeDecodeError as exc:
            raise ModelIntegrityError(f"Invalid UTF-8 in {sums_path}") from exc
        expected: dict[str, str] = {}
        for number, line in enumerate(lines, start=1):
            match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
            if not match:
                raise ModelIntegrityError(f"Malformed {sums_path} line {number}")
            digest, rel = match.groups()
            _validate_logical_path(rel)
            if rel in expected or rel == "SHA256SUMS":
                raise ModelIntegrityError(f"Duplicate or self-referencing entry in {sums_path}: {rel}")
            expected[rel] = digest
        if strict_no_extra_files:
            paths = {_under(prefix, rel) for rel in expected}
            _check_files(set(self.list_logical_files(prefix)), paths | {sums_path}, sums_path)
        self._verified_map(prefix, expected)
        return _sha(raw)

    def verify_bundle(self, artifact_id: str) -> str:
        spec = self._artifacts.get(artifact_id)
        if spec is None:
            raise ModelIntegrityError(f"Unknown or unlocked artifact: {artifact_id!r}")
        prefix: str = spec["root_relpath"]
        files: tuple[str, ...] = spec["files"]
        algorithm = spec["bundle_algorithm"]
        listed = set(self.list_logical_files(prefix))
        if algorithm in ("tp07_manifest_file_sha256", "sha256sums_file_sha256"):
            _check_files(listed, set(files), artifact_id)
        else:
            expected_prefix = {
                path
                for other in self._artifacts.values()
                if other["root_relpath"] == prefix or other["root_relpath"].startswith(prefix + "/")
                for path in other["files"]
            }
            _check_files(listed, expected_prefix, artifact_id)

        if algorithm == "tp07_manifest_file_sha256":
            # The manifest covers the model only. The lock also includes the
            # manifest itself, SHA256SUMS and possibly frozen_manifest.json.
            file_map = self._verified_manifest(prefix)
            digest = _sums_digest(file_map)
            for path in files:
                if path.removeprefix(prefix + "/") not in file_map:
                    self.read_verified_bytes(path)
        elif algorithm == "sha256sums_file_sha256":
            digest = self.verify_sha256sums_dir(prefix)
        elif algorithm == "single_file_sha256":
            if len(files) != 1:
                raise ModelIntegrityError(f"Expected a single file for {artifact_id}")
            digest = self.read_verified_sha256(files[0])
        elif algorithm == "tp06_file_map_sha256":
            expected = {
                path.removeprefix(prefix + "/"): self._entries_by_logical[path].raw_sha256
                for path in files
            }
            digest = self.verify_file_map(prefix, expected)
        else:
            raise ModelIntegrityError(f"Unknown bundle algorithm for {artifact_id}: {algorithm}")
        _check_sha(digest, spec["bundle_sha256"], artifact_id)
        if "dir_bundle_sha256" in spec:
            _check_sha(self.compute_dir_bundle_sha256(prefix), spec["dir_bundle_sha256"], prefix)
        return digest

    def verify_all_locked(self) -> dict[str, str]:
        if self.lock_path is None:
            raise ModelIntegrityError("An artifact lock is required to verify all models")
        remaining = set(self.list_logical_files())
        verified: dict[str, str] = {}
        for artifact_id, spec in self._artifacts.items():
            verified[artifact_id] = self.verify_bundle(artifact_id)
            remaining.difference_update(spec["files"])
        for path in sorted(remaining):
            self.read_verified_bytes(path)
        return verified


@dataclass(frozen=True)
class ExternalReleaseAssetLock:
    repository: str
    release_id: int
    release_tag: str
    asset_id: int
    asset_name: str
    compressed_bytes: int
    compressed_sha256: str
    raw_file_map: Mapping[str, str]
    bundle_sha256: str
    approved_registry_version: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_file_map", MappingProxyType(dict(self.raw_file_map)))


def _check_release_ref(ref: str) -> None:
    value = unquote(ref).strip().lower().replace("\\", "/")
    if not value or re.search(
        r"(?:^|[/=?&#])(?:latest|main|master|head|develop|trunk)(?:$|[/?.&#])"
        r"|(?:^|/)(?:refs/heads|heads|branches|tree|blob)/"
        r"|/raw/|raw\.githubusercontent\.com/",
        value,
    ):
        raise ModelIntegrityError(f"Mutable release reference: {ref!r}")


def _check_member_name(name: str) -> None:
    _validate_logical_path(name)
    if name.lower().endswith((".py", ".pyc", ".pyd", ".so", ".sh")):
        raise ModelIntegrityError(f"Executable release member forbidden: {name}")


def _read_release_tar(raw: bytes, expected: Mapping[str, str]) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
            for member in archive:
                name = member.name
                _check_member_name(name)
                if name in members or name not in expected:
                    raise ModelIntegrityError(f"Unexpected or duplicate archive member: {name}")
                if (
                    member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    or member.issparse()
                    or not 0 <= member.size <= len(raw) - member.offset_data
                ):
                    raise ModelIntegrityError(f"Unsafe archive member: {name}")
                source = archive.extractfile(member)
                if source is None:
                    raise ModelIntegrityError(f"Missing archive member data: {name}")
                with source:
                    members[name] = source.read()
            # tarfile stops at the first end marker, even for a concatenated tar.
            if any(memoryview(raw)[archive.offset:]):
                raise ModelIntegrityError("Trailing data after release tar members")
    except (tarfile.TarError, OSError, EOFError, OverflowError) as exc:
        raise ModelIntegrityError(f"Invalid release tar archive: {exc}") from exc
    return members


def _cache_verified_asset(cache_dir: Path, data: bytes, digest: str) -> None:
    """Create only by digest and never overwrite or silently repair a poisoned entry."""
    assert_safe_v2_output_path(cache_dir)
    name = f"{digest}.bin"
    try:
        if cache_dir.is_symlink():
            raise ModelIntegrityError(f"Symlink forbidden in release asset cache: {cache_dir}")
        cache_dir.mkdir(parents=True, exist_ok=True)
        _checked_path(cache_dir, "", directory=True)
        try:
            with (cache_dir / name).open("xb") as target:
                target.write(data)
        except FileExistsError:
            path = _assert_no_symlinks_and_regular_file(cache_dir, name)
            cached = _read_file(path, len(data))
            _check_sha(_sha(cached), digest, f"cached release asset {name}")
    except OSError as exc:
        raise ModelIntegrityError(f"Cannot access release asset cache: {exc}") from exc


def verify_external_release_asset(
    lock: ExternalReleaseAssetLock,
    archive_bytes: bytes,
    *,
    cache_dir: Path | None = None,
    download_url: str | None = None,
    expected_registry_version: str = "path_clite_v22_model_registry_v1",
) -> dict[str, bytes]:
    """Verify supplied release bytes without fetching a URL or extracting files to disk.

    A single payload uses its raw hash. A multi-file bundle uses sorted SHA256SUMS lines.
    """
    if lock.approved_registry_version != expected_registry_version:
        raise ModelIntegrityError("Release asset was not approved for this registry version")
    if not lock.repository or any(type(i) is not int or i <= 0 for i in (lock.release_id, lock.asset_id)):
        raise ModelIntegrityError("An immutable release and asset identity is required")
    _check_release_ref(lock.release_tag)
    if download_url is not None:
        _check_release_ref(download_url)
    _check_member_name(lock.asset_name)
    if not lock.raw_file_map:
        raise ModelIntegrityError("Empty release file map")
    for name in lock.raw_file_map:
        _check_member_name(name)
    if type(lock.compressed_bytes) is not int or len(archive_bytes) != lock.compressed_bytes:
        raise ModelIntegrityError(f"Compressed byte length mismatch for {lock.asset_name}")
    _check_sha(_sha(archive_bytes), lock.compressed_sha256, lock.asset_name)

    raw = bounded_gzip_decompress(archive_bytes, source_name=lock.asset_name)
    if lock.asset_name.lower().endswith((".tar.gz", ".tgz")):
        members = _read_release_tar(raw, lock.raw_file_map)
    elif len(lock.raw_file_map) == 1:
        members = {next(iter(lock.raw_file_map)): raw}
    else:
        raise ModelIntegrityError("Expected exactly one file for a single gzip payload")
    _check_files(set(members), set(lock.raw_file_map), lock.asset_name)
    verified = {name: _sha(data) for name, data in members.items()}
    for name, digest in verified.items():
        _check_sha(digest, lock.raw_file_map[name], name)
    bundle = next(iter(verified.values())) if len(verified) == 1 else _sums_digest(verified)
    _check_sha(bundle, lock.bundle_sha256, f"release bundle {lock.asset_name}")
    if cache_dir is not None:
        _cache_verified_asset(Path(cache_dir), archive_bytes, lock.compressed_sha256)
    return members
