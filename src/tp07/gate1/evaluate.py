"""Locked Gate 1 four-fold benchmark evaluation and AL-01..AL-06 certification engine.

CRITICAL INTEGRITY RULE — ONE-SHOT LOCKED EVALUATION ONLY:
  - Evaluates ONLY the SHA-256-frozen model bundle from `artifacts/models/tp07_round1_frozen/`.
  - Never tunes hyperparameters, never adjusts thresholds, and never cherry-picks after observing
    locked holdout-9 or 30-station Research AWS scores.
  - Reports exact truthful metrics and explicit missed sub-thresholds whether Gate 1 passes or fails.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tp07.common.checksums import sha256_bytes, sha256_file, write_sha256sums
from tp07.common.constants import (
    ARTIFACTS_ROOT,
    BASELINE_TP06_DIR,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    CORE_26_SHORT_IDS,
    CORE_27_YR_IDS,
    CORE_53_IDS,
    DEFAULT_DATA_ROOT,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    GATE1_INIT_CYCLES,
    GATE1_LEADS,
    HOLDOUT_9_IDS,
    MASTER_STATIONS_CSV_PATH,
    PROJECT_ROOT,
    RESEARCH_AWS_STATIONS_V11_PATH,
    TIBET_14_IDS,
    TIBET_WINTER_4_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS_ARRAY,
    WIN_RATE_TOL,
)
from tp07.common.runtime import enforce_pure_cpu, to_utc_ns
from tp07.data.history import compute_ewma_history
from tp07.data.loader import SLOT_KEY, _pivot_long_to_wide, load_operational_long, load_operational_wide
from tp07.data.research_aws import (
    _build_igra_sounding_summary,
    _join_d7_igra_nearest_ns,
    compute_detrended_spatial_for_targets,
    load_research_aws_long,
)
from tp07.eval.anti_leakage import (
    AuditResult,
    check_al01_holdout_and_aws_isolation,
    check_al02_v11_table_causality,
    check_al03_cold_start_features,
    check_al04_global_age_and_timestamp_ban,
    check_al05_zero_era5_and_research,
    check_al06_cpu_and_readonly_immutability,
    check_three_lead_dedup_invariance,
    run_al02_future_perturbation_canary,
    run_al02_holdout_perturbation_canary,
)
from tp07.eval.cohorts import (
    EXPECTED_AWS_COHORT_COUNTS,
    EXPECTED_OP_COHORT_COUNTS,
    leave_tibet_out_masks,
    operational_cohort_masks,
    research_aws_cohort_masks,
    verify_aws_cohort_denominators,
    verify_operational_cohort_denominators,
)
from tp07.eval.scoring import (
    score_paired_comparison,
    score_panel,
    score_single_model,
    weekly_dirichlet_bootstrap,
)

# ---------------------------------------------------------------------------
# Locked Gate 1 Constants & Immutable Thresholds
# ---------------------------------------------------------------------------
GATE1_SCHEMA_VERSION: str = "tp07_gate1_certificate_v1"

ADAPT_LAPSE_DJF_GAMMA: float = 0.0022
ADAPT_LAPSE_OTHER_GAMMA: float = 0.0050

HIGHLIGHTED_HOLDOUT_IDS: tuple[str, ...] = ("WMO_56167", "WMO_52737")

GATE1_THRESHOLDS: dict[str, Any] = {
    "g1_1_holdout_mae_lt": 1.58,
    "g1_1_fixed_cal_ref_mae": 1.7178,
    "g1_1_stations_beating_fixed_cal_ge": 7,
    "g1_1_total_holdout_stations": 9,
    "g1_1_bootstrap_ci_lo_gt": 0.0,
    "g1_1_min_seeds": 5,
    "g1_1_seed_mae_range_lt": 0.05,
    "g1_1_tp06_d111_seed_bias_range_ref": 0.9967,
    "g1_2_winter_holdout_mae_lt": 2.45,
    "g1_2_v04_ref_mae": 2.6193,
    "g1_2_adapt_lapse_ref_mae": 2.582,
    "g1_2_aifs_ref_mae": 2.6682,
    "g1_2_max_abs_station_bias_lt": 2.5,
    "g1_3_test_core_27yr_mae_le": 1.43,
    "g1_3_winter_core_mae_le": 1.92,
    "g1_3_tibet_4_min_pct_reduction_vs_v04_ge": 17.0,
    "g1_4_bootstrap_ci_lo_gt": 0.0,
}

DEFAULT_FROZEN_MODEL_DIR: Path = ARTIFACTS_ROOT / "models" / "tp07_round1_frozen"
DEFAULT_ABLATION_DIR: Path = ARTIFACTS_ROOT / "ablation"
DEFAULT_GATE1_OUT_DIR: Path = ARTIFACTS_ROOT / "gate1"
DEFAULT_FUTURE_CANARY_CUT_UTC: str = "2025-11-30T00:00:00Z"

AWS_STRATA_ORDER: tuple[str, ...] = (
    "aws_all",
    "aws_all_ge4500",
    "aws_all_ge5000",
    "aws_all_djf",
    "aws_all_djf_ge4500",
    "aws_all_djf_ge5000",
    "aws_all_djf_ridge",
    "aws_all_djf_valley",
    "aws_g1",
    "aws_g1_ge4500",
    "aws_g1_ge5000",
    "aws_g1_djf",
    "aws_g1_djf_ge4500",
    "aws_g1_djf_ge5000",
    "aws_g1_djf_ridge",
    "aws_g1_djf_valley",
)

SINGLE_MODEL_PANELS: tuple[str, ...] = (
    "test_core",
    "test_core_27yr",
    "test_core_26short",
    "winter_core",
    "holdout_core",
    "winter_holdout",
)


# ---------------------------------------------------------------------------
# Serialization & Atomic File Writers (Strict RFC 8259 JSON & Arrow Schemas)
# ---------------------------------------------------------------------------
def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas/Path objects to strict finite JSON values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Timestamp):
        ts = obj.tz_convert("UTC") if obj.tzinfo is not None else obj.tz_localize("UTC")
        return ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(obj, np.ndarray):
        return [_json_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _atomic_write_text(text: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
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
            fh.write(text)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: Mapping[str, Any], dest: Path) -> Path:
    clean = _json_sanitize(payload)
    text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return _atomic_write_text(text, dest)


def _atomic_write_csv(df: pd.DataFrame, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
            newline="",
        ) as fh:
            tmp_path = Path(fh.name)
            df.to_csv(fh, index=False, float_format="%.6f")
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_parquet(df: pd.DataFrame, dest: Path) -> Path:
    """Write Parquet with strict Arrow `timestamp[ns, tz=UTC]` and standard `string` (zero large_string)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    for col in work.columns:
        if isinstance(work[col].dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(work[col]):
            work[col] = to_utc_ns(work[col])
    table = pa.Table.from_pandas(work, preserve_index=False)
    # Normalize any large_string to standard Arrow string for strict cross-tool parity
    new_fields = []
    cast_needed = False
    for field in table.schema:
        if pa.types.is_large_string(field.type):
            new_fields.append(pa.field(field.name, pa.string(), nullable=field.nullable))
            cast_needed = True
        elif pa.types.is_timestamp(field.type):
            new_fields.append(pa.field(field.name, pa.timestamp("ns", tz="UTC"), nullable=field.nullable))
            if field.type != pa.timestamp("ns", tz="UTC"):
                cast_needed = True
        else:
            new_fields.append(field)
    if cast_needed:
        table = table.cast(pa.schema(new_fields))

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        pq.write_table(table, tmp_path, compression="snappy")
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Frozen Model SHA-256 Verification & Adapter
# ---------------------------------------------------------------------------
def compute_directory_sha256_bundle(root_dir: Path) -> dict[str, Any]:
    """Compute sorted per-file SHA-256 map and deterministic aggregate `bundle_sha256`."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Frozen model directory does not exist: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    if not files:
        raise FileNotFoundError(f"Frozen model directory is empty: {root}")
    files_sha: dict[str, str] = {}
    lines: list[str] = []
    total_bytes = 0
    for fp in files:
        rel = fp.relative_to(root).as_posix()
        digest = sha256_file(fp)
        files_sha[rel] = digest
        total_bytes += fp.stat().st_size
        lines.append(f"{digest}  {rel}\n")
    bundle_sha = sha256_bytes("".join(lines).encode("utf-8"))
    return {
        "model_dir": str(root),
        "file_count": len(files),
        "total_bytes": int(total_bytes),
        "bundle_sha256": bundle_sha,
        "files_sha256": files_sha,
    }


def _extract_manifest_file_hashes(manifest: Mapping[str, Any]) -> dict[str, str]:
    """Extract `{relative_path: sha256}` from common frozen manifest layouts."""
    out: dict[str, str] = {}
    for key in ("files_sha256", "file_sha256", "sha256", "checksums", "artifacts_sha256", "file_checksums"):
        val = manifest.get(key)
        if isinstance(val, Mapping):
            for k, v in val.items():
                if isinstance(v, str) and len(v.strip()) == 64:
                    out[str(k)] = v.strip().lower()
                elif isinstance(v, Mapping) and isinstance(v.get("sha256"), str):
                    out[str(k)] = str(v["sha256"]).strip().lower()
    files_list = manifest.get("files")
    if isinstance(files_list, list):
        for item in files_list:
            if isinstance(item, Mapping):
                rel = item.get("relative_path") or item.get("relpath") or item.get("path") or item.get("file")
                sha = item.get("sha256")
                if isinstance(rel, str) and isinstance(sha, str) and len(sha.strip()) == 64:
                    out[rel] = sha.strip().lower()
    elif isinstance(files_list, Mapping):
        for k, v in files_list.items():
            if isinstance(v, str) and len(v.strip()) == 64:
                out[str(k)] = v.strip().lower()
            elif isinstance(v, Mapping) and isinstance(v.get("sha256"), str):
                out[str(k)] = str(v["sha256"]).strip().lower()
    return out


def verify_frozen_manifest(model_dir: Path) -> dict[str, Any]:
    """Verify frozen model directory SHA-256 manifest strictly before locked evaluation."""
    root = Path(model_dir).resolve()
    bundle = compute_directory_sha256_bundle(root)

    manifest_path: Path | None = None
    for cand in ("frozen_manifest.json", "model_manifest.json", "manifest.json"):
        p = root / cand
        if p.is_file():
            manifest_path = p
            break

    manifest_data: dict[str, Any] = {}
    manifest_sha256: str | None = None
    verified_entries = 0
    mismatches: list[str] = []

    if manifest_path is not None:
        manifest_sha256 = sha256_file(manifest_path)
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        declared = _extract_manifest_file_hashes(manifest_data)
        for rel_raw, exp_sha in sorted(declared.items()):
            rel = rel_raw.lstrip("./")
            if rel == manifest_path.name:
                continue
            fp = root / rel
            if not fp.is_file():
                mismatches.append(f"missing declared file: {rel}")
                continue
            actual = sha256_file(fp)
            verified_entries += 1
            if actual.lower() != exp_sha.lower():
                mismatches.append(f"sha256 mismatch on {rel}: {actual} != {exp_sha}")

    if mismatches:
        raise AssertionError("Frozen model manifest SHA-256 verification FAILED: " + "; ".join(mismatches))

    return {
        **bundle,
        "manifest_path": str(manifest_path) if manifest_path is not None else None,
        "manifest_sha256": manifest_sha256,
        "manifest_verified_entries": verified_entries,
        "manifest_verified": True,
        "manifest": manifest_data,
    }


def _call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn` forwarding only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def _extract_boosters_recursive(obj: Any, seen: set[int] | None = None) -> list[Any]:
    """Collect any LightGBM Booster / estimator objects exposing `.feature_name()`."""
    if seen is None:
        seen = set()
    if obj is None or id(obj) in seen:
        return []
    seen.add(id(obj))

    found: list[Any] = []
    if hasattr(obj, "feature_name") and callable(obj.feature_name):
        found.append(obj)
        return found
    if hasattr(obj, "booster_") and hasattr(obj.booster_, "feature_name"):
        found.append(obj.booster_)
        return found

    if isinstance(obj, Mapping):
        for v in obj.values():
            found.extend(_extract_boosters_recursive(v, seen))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.extend(_extract_boosters_recursive(item, seen))
    else:
        for attr in (
            "boosters_",
            "boosters",
            "models_",
            "models",
            "estimators_",
            "estimators",
            "seed_models",
            "members",
            "_boosters",
            "_models",
        ):
            sub = getattr(obj, attr, None)
            if sub is not None:
                found.extend(_extract_boosters_recursive(sub, seen))
    return found


def _extract_feature_list_from_component(comp: Any) -> list[str]:
    """Extract deduplicated feature names from a head/prior component or its boosters."""
    names: list[str] = []
    if comp is None:
        return names
    for attr in ("feature_names_", "feature_names", "feature_cols", "features", "feature_names_in_", "input_features"):
        val = getattr(comp, attr, None)
        if val is not None and not isinstance(val, (str, bytes)):
            try:
                names.extend(str(x) for x in val)
            except TypeError:
                pass
    for b in _extract_boosters_recursive(comp):
        names.extend(str(x) for x in b.feature_name())
    return list(dict.fromkeys(names))


class FrozenModelAdapter:
    """Uniform read-only evaluation adapter over a frozen `TP07DualHeadModel` (or test double)."""

    def __init__(
        self,
        model: Any,
        *,
        model_dir: Path | None = None,
        load_dir: Path | None = None,
        manifest_info: Mapping[str, Any] | None = None,
        reload_fn: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model = model
        self.model_dir = Path(model_dir).resolve() if model_dir is not None else None
        self.load_dir = Path(load_dir).resolve() if load_dir is not None else self.model_dir
        self.manifest_info = dict(manifest_info) if manifest_info is not None else {}
        self._reload_fn = reload_fn

    def reload_fresh(self) -> FrozenModelAdapter:
        """Reload a brand-new model instance from disk to test reload determinism."""
        target_dir = self.load_dir or self.model_dir
        if target_dir is None:
            raise ValueError("Cannot reload FrozenModelAdapter without model_dir")
        if self._reload_fn is not None:
            fresh = self._reload_fn(target_dir)
        elif hasattr(type(self.model), "load") and callable(type(self.model).load):
            fresh = type(self.model).load(target_dir)
        else:
            raise RuntimeError("Model class has no .load() method and no reload_fn was supplied")
        return FrozenModelAdapter(
            fresh,
            model_dir=self.model_dir,
            load_dir=self.load_dir,
            manifest_info=self.manifest_info,
            reload_fn=self._reload_fn,
        )

    def predict_components(
        self,
        df: pd.DataFrame,
        *,
        force_cold_start: bool = False,
        excluded_stations: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Return `{'y_hat', 'y_cold', 'y_prior'}` float64 arrays aligned to `df`."""
        n = len(df)
        y_hat: np.ndarray | None = None
        y_cold: np.ndarray | None = None
        y_prior: np.ndarray | None = None

        extra_kw: dict[str, Any] = {
            "force_cold_start": force_cold_start,
            "cold_only": force_cold_start,
        }
        if excluded_stations is not None:
            extra_kw["excluded_stations"] = excluded_stations

        # Prefer component-returning API if exposed
        if hasattr(self.model, "predict_components") and callable(self.model.predict_components):
            res = _call_with_supported_kwargs(self.model.predict_components, df, **extra_kw)
            if isinstance(res, (Mapping, pd.DataFrame)):
                y_hat = self._pick_array(res, ("y_hat", "pred", "y_pred", "tp07_pred"), n)
                y_cold = self._pick_array(res, ("y_cold", "cold_pred", "pred_cold", "tp07_cold"), n)
                y_prior = self._pick_array(
                    res, ("y_prior_adapt", "y_prior", "prior_pred", "pred_prior", "tp07_prior"), n
                )

        if y_hat is None:
            if force_cold_start and hasattr(self.model, "predict_cold") and callable(self.model.predict_cold):
                raw_out = self.model.predict_cold(df)
            else:
                raw_out = _call_with_supported_kwargs(
                    self.model.predict,
                    df,
                    return_components=True,
                    **extra_kw,
                )
            if isinstance(raw_out, (Mapping, pd.DataFrame)):
                y_hat = self._pick_array(raw_out, ("y_hat", "pred", "y_pred", "tp07_pred"), n)
                if y_cold is None:
                    y_cold = self._pick_array(raw_out, ("y_cold", "cold_pred", "pred_cold", "tp07_cold"), n)
                if y_prior is None:
                    y_prior = self._pick_array(
                        raw_out, ("y_prior_adapt", "y_prior", "prior_pred", "pred_prior", "tp07_prior"), n
                    )
            else:
                y_hat = np.asarray(raw_out, dtype=np.float64).reshape(-1)

        if y_cold is None:
            if force_cold_start:
                y_cold = y_hat.copy()
            elif hasattr(self.model, "predict_cold") and callable(self.model.predict_cold):
                y_cold = np.asarray(self.model.predict_cold(df), dtype=np.float64).reshape(-1)
            else:
                cold_res = _call_with_supported_kwargs(
                    self.model.predict,
                    df,
                    force_cold_start=True,
                    cold_only=True,
                )
                if isinstance(cold_res, (Mapping, pd.DataFrame)):
                    y_cold = self._pick_array(cold_res, ("y_cold", "y_hat", "pred"), n)
                else:
                    y_cold = np.asarray(cold_res, dtype=np.float64).reshape(-1)

        if y_prior is None:
            lapse = (
                getattr(self.model, "prior_model_", None)
                or getattr(self.model, "lapse_prior", None)
                or getattr(self.model, "adaptive_lapse", None)
            )
            if lapse is not None and hasattr(lapse, "apply_prior") and callable(lapse.apply_prior):
                p_out = lapse.apply_prior(df)
                if isinstance(p_out, (Mapping, pd.DataFrame)):
                    y_prior = self._pick_array(
                        p_out, ("y_prior_adapt", "y_prior", "prior", "adjusted_ensemble", "pred"), n
                    )
                elif isinstance(p_out, tuple):
                    y_prior = np.asarray(p_out[0], dtype=np.float64).reshape(-1)
                else:
                    y_prior = np.asarray(p_out, dtype=np.float64).reshape(-1)

        if force_cold_start:
            y_hat = y_cold.copy()

        assert y_hat is not None and y_cold is not None
        if len(y_hat) != n or len(y_cold) != n:
            raise ValueError(f"Prediction length mismatch: expected {n}, got y_hat={len(y_hat)}, y_cold={len(y_cold)}")
        out: dict[str, np.ndarray] = {
            "y_hat": np.asarray(y_hat, dtype=np.float64),
            "y_cold": np.asarray(y_cold, dtype=np.float64),
        }
        if y_prior is not None and len(y_prior) == n:
            out["y_prior"] = np.asarray(y_prior, dtype=np.float64)
        return out

    @staticmethod
    def _pick_array(obj: Mapping[str, Any] | pd.DataFrame, keys: Sequence[str], n: int) -> np.ndarray | None:
        for k in keys:
            if k in obj:
                arr = np.asarray(obj[k], dtype=np.float64).reshape(-1)
                if len(arr) == n:
                    return arr
        return None

    def predict_per_seed(
        self,
        df: pd.DataFrame,
        *,
        force_cold_start: bool = False,
        excluded_stations: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Return `{seed_label: pred_array}` for every individual ensemble seed."""
        if not hasattr(self.model, "predict_per_seed") or not callable(self.model.predict_per_seed):
            raise AttributeError("Frozen model does not implement predict_per_seed(df)")
        extra_kw: dict[str, Any] = {
            "force_cold_start": force_cold_start,
            "cold_only": force_cold_start,
        }
        if excluded_stations is not None:
            extra_kw["excluded_stations"] = excluded_stations
        res = _call_with_supported_kwargs(self.model.predict_per_seed, df, **extra_kw)
        out: dict[str, np.ndarray] = {}
        if isinstance(res, Mapping):
            for k, v in res.items():
                out[str(k)] = np.asarray(v, dtype=np.float64).reshape(-1)
        elif isinstance(res, pd.DataFrame):
            for col in res.columns:
                out[str(col)] = pd.to_numeric(res[col], errors="coerce").to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(res, dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D per-seed prediction array, got shape {arr.shape}")
            seeds = self.get_seeds()
            if len(seeds) != arr.shape[1]:
                seeds = [f"seed_{i}" for i in range(arr.shape[1])]
            for j, s in enumerate(seeds):
                out[str(s)] = arr[:, j]
        return dict(sorted(out.items(), key=lambda kv: str(kv[0])))

    def get_seeds(self) -> list[int | str]:
        for attr in ("seeds", "seed_list"):
            val = getattr(self.model, attr, None)
            if val is not None:
                return list(val)
        cold = getattr(self.model, "cold_head_", None) or getattr(self.model, "cold_head", None)
        if cold is not None:
            for attr in ("seeds", "seed_list"):
                val = getattr(cold, attr, None)
                if val is not None:
                    return list(val)
        m = self.manifest_info.get("manifest", {})
        for candidate in (m.get("seeds"), m.get("config", {}).get("seeds")):
            if isinstance(candidate, list):
                return list(candidate)
        return []

    def get_active_blocks(self) -> list[str]:
        for attr in ("active_blocks", "blocks", "enabled_blocks", "selected_blocks"):
            val = getattr(self.model, attr, None)
            if val is not None:
                if isinstance(val, Mapping):
                    return sorted(str(k) for k, v in val.items() if v)
                return sorted(str(x) for x in val)
        m = self.manifest_info.get("manifest", {})
        for src in (m, m.get("config", {})):
            if not isinstance(src, Mapping):
                continue
            for key in ("active_blocks", "selected_blocks", "retained_blocks", "blocks"):
                val = src.get(key)
                if isinstance(val, list):
                    return sorted(str(x) for x in val)
                if isinstance(val, Mapping):
                    return sorted(str(k) for k, v in val.items() if v)
        return []

    def get_cold_start_boosters(self) -> list[Any]:
        cold = getattr(self.model, "cold_head_", None) or getattr(self.model, "cold_head", None)
        if cold is None:
            return []
        return _extract_boosters_recursive(cold)

    def get_hist_boosters(self) -> list[Any]:
        hist = getattr(self.model, "hist_head_", None) or getattr(self.model, "hist_head", None)
        if hist is None:
            return []
        return _extract_boosters_recursive(hist)

    def get_cold_start_feature_names(self) -> list[str]:
        names: list[str] = []
        for attr in ("cold_feature_names", "cold_features", "cold_start_features"):
            val = getattr(self.model, attr, None)
            if val is not None and not isinstance(val, (str, bytes)):
                names.extend(str(x) for x in val)
        cold = getattr(self.model, "cold_head_", None) or getattr(self.model, "cold_head", None)
        names.extend(_extract_feature_list_from_component(cold))
        lapse = (
            getattr(self.model, "prior_model_", None)
            or getattr(self.model, "lapse_prior", None)
            or getattr(self.model, "adaptive_lapse", None)
        )
        names.extend(_extract_feature_list_from_component(lapse))
        return list(dict.fromkeys(names))

    def get_hist_feature_names(self) -> list[str]:
        names: list[str] = []
        for attr in ("hist_feature_names", "hist_features", "history_features"):
            val = getattr(self.model, attr, None)
            if val is not None and not isinstance(val, (str, bytes)):
                names.extend(str(x) for x in val)
        hist = getattr(self.model, "hist_head_", None) or getattr(self.model, "hist_head", None)
        names.extend(_extract_feature_list_from_component(hist))
        return list(dict.fromkeys(names))

    def get_all_feature_names(self) -> list[str]:
        return list(dict.fromkeys(self.get_cold_start_feature_names() + self.get_hist_feature_names()))

    def fit_lto_clone(
        self,
        train_non_tibet_df: pd.DataFrame,
        full_panel_df: pd.DataFrame | None = None,
    ) -> FrozenModelAdapter:
        """Fit an identical-config Leave-Tibet-Out clone strictly on `train_non_tibet_df`."""
        # Hard anti-leakage guard: NEVER permit any Tibet, holdout-9, or RES_* station in LTO train
        stns = train_non_tibet_df["station_id"].astype(str)
        bad_tibet = sorted(set(stns) & set(TIBET_14_IDS))
        bad_holdout = sorted(set(stns) & set(HOLDOUT_9_IDS))
        bad_aws = sorted(s for s in set(stns) if s.startswith("RES_"))
        if bad_tibet or bad_holdout or bad_aws:
            raise AssertionError(
                f"LTO training frame contaminated: tibet={bad_tibet}, holdout={bad_holdout}, aws={bad_aws}"
            )

        excl = tuple(sorted(set(HOLDOUT_9_IDS) | set(TIBET_14_IDS)))

        if hasattr(self.model, "fit_lto_clone") and callable(self.model.fit_lto_clone):
            cloned = _call_with_supported_kwargs(
                self.model.fit_lto_clone,
                train_non_tibet_df,
                full_panel_df=full_panel_df,
                excluded_stations=excl,
            )
            return FrozenModelAdapter(cloned)

        if hasattr(self.model, "clone_unfitted") and callable(self.model.clone_unfitted):
            cloned = self.model.clone_unfitted()
            _call_with_supported_kwargs(
                cloned.fit,
                train_non_tibet_df,
                excluded_stations=excl,
            )
            return FrozenModelAdapter(cloned)

        # Instantiate exact identical-config TP07DualHeadModel from manifest config or model attributes
        cfg: dict[str, Any] | None = None
        if hasattr(self.model, "get_config") and callable(self.model.get_config):
            raw_cfg = self.model.get_config()
            if isinstance(raw_cfg, Mapping):
                cfg = dict(raw_cfg)
        elif isinstance(getattr(self.model, "config", None), Mapping):
            cfg = dict(getattr(self.model, "config"))
        elif isinstance(self.manifest_info.get("model_manifest", {}).get("config"), Mapping):
            cfg = dict(self.manifest_info["model_manifest"]["config"])
        elif isinstance(self.manifest_info.get("manifest", {}).get("config"), Mapping):
            cfg = dict(self.manifest_info["manifest"]["config"])
        else:
            # Reconstruct kwargs directly from TP07DualHeadModel __init__ signature & instance attributes
            cls = type(self.model)
            sig = inspect.signature(cls.__init__)
            inferred: dict[str, Any] = {}
            for pname in sig.parameters:
                if pname == "self":
                    continue
                if hasattr(self.model, pname):
                    inferred[pname] = getattr(self.model, pname)
            if inferred:
                cfg = inferred

        if cfg is not None:
            cls = type(self.model)
            cloned = _call_with_supported_kwargs(cls, **cfg)
            _call_with_supported_kwargs(
                cloned.fit,
                train_non_tibet_df,
                excluded_stations=excl,
            )
            return FrozenModelAdapter(cloned)

        raise RuntimeError(
            "Cannot construct Leave-Tibet-Out clone: frozen model exposes neither "
            "`fit_lto_clone()`, `clone_unfitted()`, nor reconstructible config attributes"
        )


def load_frozen_model_adapter(model_dir: Path = DEFAULT_FROZEN_MODEL_DIR) -> FrozenModelAdapter:
    """Verify SHA-256 manifest(s) and load `TP07DualHeadModel` from `model_dir` (or `model_dir/model`)."""
    root = Path(model_dir).resolve()
    manifest_info = verify_frozen_manifest(root)

    # Resolve where TP07DualHeadModel.save() wrote manifest.json (directly in root OR in root/model)
    if (root / "manifest.json").is_file():
        load_dir = root
    elif (root / "model" / "manifest.json").is_file():
        load_dir = root / "model"
        sub_info = verify_frozen_manifest(load_dir)
        manifest_info["model_manifest"] = sub_info.get("manifest", {})
        manifest_info["model_subdir"] = str(load_dir)
    else:
        raise FileNotFoundError(
            f"Missing TP07DualHeadModel manifest.json in {root} or {root / 'model'}"
        )

    from tp07.models.dual_head import TP07DualHeadModel  # lazy import for modular Phase 1/2 decoupling

    def _loader(p: Path) -> Any:
        return TP07DualHeadModel.load(p, verify_sha256=True, num_threads=2)

    model = _loader(load_dir)
    return FrozenModelAdapter(
        model,
        model_dir=root,
        load_dir=load_dir,
        manifest_info=manifest_info,
        reload_fn=_loader,
    )


# ---------------------------------------------------------------------------
# Reload Determinism & Baseline Computation Helpers
# ---------------------------------------------------------------------------
def verify_reload_determinism(
    adapter: FrozenModelAdapter,
    sample_df: pd.DataFrame,
    *,
    force_cold_start: bool = False,
) -> dict[str, Any]:
    """Reload frozen model from disk and assert exact `max_abs_diff == 0.0` across all outputs."""
    c1 = adapter.predict_components(sample_df, force_cold_start=force_cold_start)
    s1 = adapter.predict_per_seed(sample_df, force_cold_start=force_cold_start)

    fresh = adapter.reload_fresh()
    c2 = fresh.predict_components(sample_df, force_cold_start=force_cold_start)
    s2 = fresh.predict_per_seed(sample_df, force_cold_start=force_cold_start)

    def _array_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, bool]:
        if a.shape != b.shape:
            return float("inf"), False
        na = np.isnan(a)
        nb = np.isnan(b)
        if not np.array_equal(na, nb):
            return float("inf"), False
        fin = (~na) & (~nb)
        diff = float(np.max(np.abs(a[fin] - b[fin]))) if np.any(fin) else 0.0
        return diff, True

    hat_diff, hat_nan_ok = _array_diff(c1["y_hat"], c2["y_hat"])
    cold_diff, cold_nan_ok = _array_diff(c1["y_cold"], c2["y_cold"])

    seed_diffs: dict[str, float] = {}
    seed_nan_ok = set(s1.keys()) == set(s2.keys())
    max_seed_diff = 0.0 if seed_nan_ok else float("inf")
    if seed_nan_ok:
        for k in sorted(s1.keys()):
            d, nok = _array_diff(s1[k], s2[k])
            seed_diffs[k] = d
            max_seed_diff = max(max_seed_diff, d)
            seed_nan_ok = seed_nan_ok and nok

    overall_max = max(hat_diff, cold_diff, max_seed_diff)
    nan_ok = hat_nan_ok and cold_nan_ok and seed_nan_ok
    passed = bool(nan_ok and overall_max == 0.0)

    return {
        "passed": passed,
        "n_checked": int(len(sample_df)),
        "max_abs_diff": overall_max,
        "y_hat_max_abs_diff": hat_diff,
        "y_cold_max_abs_diff": cold_diff,
        "per_seed_max_abs_diff": max_seed_diff,
        "per_seed_diffs": seed_diffs,
        "nan_mask_identical": nan_ok,
    }


def compute_adapt_lapse_step_baseline(
    df: pd.DataFrame,
    *,
    djf_gamma: float = ADAPT_LAPSE_DJF_GAMMA,
    other_gamma: float = ADAPT_LAPSE_OTHER_GAMMA,
    valid_col: str = "forecast_valid_time",
    dz_clip: float = DZ_CLIP_M,
    pair_level: bool = False,
) -> np.ndarray:
    """Zero-ML seasonal adaptive lapse-rate baseline (DJF `0.0022`, non-DJF `0.0050` C/m).

    Canonical sign convention:
      `adjusted = raw + gamma_season * clip(dz_model_m, -2000, 2000)`
    For wide multi-model slots, combines finite models with `TP06_PRIOR_WEIGHTS_ARRAY`.
    For long single-model pair frames (`pair_level=True`), adjusts `forecast_value` directly.
    """
    vts = to_utc_ns(df[valid_col] if valid_col in df.columns else df["valid"])
    is_djf = vts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
    gamma = np.where(is_djf, float(djf_gamma), float(other_gamma))

    if pair_level:
        raw = pd.to_numeric(df["forecast_value"], errors="coerce").to_numpy(dtype=np.float64)
        dz = np.nan_to_num(
            pd.to_numeric(df["dz_model_m"], errors="coerce").to_numpy(dtype=np.float64),
            nan=0.0,
        ).clip(-dz_clip, dz_clip)
        return raw + gamma * dz

    fc_cols = [f"fc_{c}" for c in TP06_MODEL_ORDER]
    dz_cols = [f"dz_{c}" for c in TP06_MODEL_ORDER]
    raw_mat = np.column_stack(
        [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in fc_cols]
    )
    dz_mat = np.column_stack(
        [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in dz_cols]
    )
    dz_mat = np.nan_to_num(dz_mat, nan=0.0).clip(-dz_clip, dz_clip)
    adj_mat = raw_mat + gamma[:, None] * dz_mat

    pw = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    avail = np.isfinite(raw_mat)
    w = pw[None, :] * avail
    w_sum = w.sum(axis=1)
    has = w_sum > 0.0
    num = np.where(avail, adj_mat * pw[None, :], 0.0).sum(axis=1)
    out = np.full(len(df), np.nan, dtype=np.float64)
    out[has] = num[has] / w_sum[has]
    return out


def compute_raw_and_fix5_slot_baselines(
    df_wide: pd.DataFrame,
    *,
    gamma: float = FIXED_LAPSE_GAMMA,
    dz_clip: float = DZ_CLIP_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute matched-composition prior-weighted `raw_slot` and `fix5_slot` on wide slots."""
    fc_cols = [f"fc_{c}" for c in TP06_MODEL_ORDER]
    dz_cols = [f"dz_{c}" for c in TP06_MODEL_ORDER]
    raw_mat = np.column_stack(
        [pd.to_numeric(df_wide[c], errors="coerce").to_numpy(dtype=np.float64) for c in fc_cols]
    )
    dz_mat = np.column_stack(
        [pd.to_numeric(df_wide[c], errors="coerce").to_numpy(dtype=np.float64) for c in dz_cols]
    )
    dz_mat = np.nan_to_num(dz_mat, nan=0.0).clip(-dz_clip, dz_clip)
    fix5_mat = raw_mat + float(gamma) * dz_mat

    pw = np.asarray(TP06_PRIOR_WEIGHTS_ARRAY, dtype=np.float64)
    avail = np.isfinite(raw_mat)
    w = pw[None, :] * avail
    w_sum = w.sum(axis=1)
    has = w_sum > 0.0

    raw_slot = np.full(len(df_wide), np.nan, dtype=np.float64)
    fix5_slot = np.full(len(df_wide), np.nan, dtype=np.float64)
    raw_num = np.where(avail, raw_mat * pw[None, :], 0.0).sum(axis=1)
    fix5_num = np.where(avail, fix5_mat * pw[None, :], 0.0).sum(axis=1)
    raw_slot[has] = raw_num[has] / w_sum[has]
    fix5_slot[has] = fix5_num[has] / w_sum[has]
    return raw_slot, fix5_slot


def load_station_metadata_map(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, dict[str, Any]]:
    """Build `{station_id: {name, region, elev_m}}` from master_stations and research_aws_stations."""
    meta: dict[str, dict[str, Any]] = {}
    ms_path = Path(data_root) / "D4_地面观测与历史业务预报/station_metadata/master_stations.csv"
    if not ms_path.is_file():
        ms_path = MASTER_STATIONS_CSV_PATH
    if ms_path.is_file():
        ms = pd.read_csv(ms_path, usecols=["station_id", "station_name", "region", "elevation_m", "dem_30m_elevation_m"])
        for row in ms.itertuples(index=False):
            sid = str(row.station_id)
            elev = float(row.elevation_m) if pd.notna(row.elevation_m) else (
                float(row.dem_30m_elevation_m) if pd.notna(row.dem_30m_elevation_m) else None
            )
            meta[sid] = {
                "name": str(row.station_name) if pd.notna(row.station_name) else sid,
                "region": str(row.region) if pd.notna(row.region) else "",
                "elev_m": elev,
            }

    aws_path = Path(data_root) / "D4_D8_v1.1/D4_research_aws_pairs/research_aws_stations_v1.1.csv"
    if not aws_path.is_file():
        aws_path = RESEARCH_AWS_STATIONS_V11_PATH
    if aws_path.is_file():
        aws = pd.read_csv(aws_path, usecols=["station_id", "station_name", "region", "elevation_m"])
        for row in aws.itertuples(index=False):
            sid = str(row.station_id)
            meta[sid] = {
                "name": str(row.station_name) if pd.notna(row.station_name) else sid,
                "region": str(row.region) if pd.notna(row.region) else "",
                "elev_m": float(row.elevation_m) if pd.notna(row.elevation_m) else None,
            }
    return meta


def load_tp06_predictions_joined(
    wide_v11: pd.DataFrame,
    baseline_tp06_dir: Path = BASELINE_TP06_DIR,
) -> pd.DataFrame:
    """Attach exact frozen TP06 baseline predictions (`V04, V05, fixed_cal, D000, D100, D101, D111`) 1:1."""
    base = Path(baseline_tp06_dir)
    pred_path = base / "TP06" / "outputs" / "predictions.csv.gz"
    if not pred_path.is_file():
        pred_path = base / "outputs" / "predictions.csv.gz"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Missing frozen TP06 predictions.csv.gz under {base}")

    keep_cols = ["station", "valid", "init", "lead", "obs", "V04", "V05", "fixed_cal", "D000", "D100", "D101", "D111"]
    pred_df = pd.read_csv(pred_path, usecols=keep_cols)
    pred_df["station_id"] = pred_df["station"].astype(str)
    pred_df["forecast_valid_time"] = to_utc_ns(pred_df["valid"])
    pred_df["forecast_init_time"] = to_utc_ns(pred_df["init"])
    pred_df["forecast_lead_hours"] = pd.to_numeric(pred_df["lead"]).astype("int16")
    pred_df = pred_df.rename(columns={"obs": "_tp06_obs"}).drop(columns=["station", "valid", "init", "lead"])

    key_cols = ["station_id", "forecast_valid_time", "forecast_init_time", "forecast_lead_hours"]
    merged = wide_v11.merge(pred_df, on=key_cols, how="left", validate="1:1")

    eval_mask = (merged["n_models_avail"] >= 3) & (
        merged["split"].isin(["val", "test"])
        | ((merged["split"] == "holdout_test") & (to_utc_ns(merged["forecast_valid_time"]) >= pd.Timestamp("2025-07-15T00:00:00Z")))
    )
    n_eval = int(eval_mask.sum())
    n_matched = int(merged.loc[eval_mask, "_tp06_obs"].notna().sum())
    if n_eval != 46_484 or n_matched != 46_484:
        raise AssertionError(
            f"TP06 predictions 1:1 join mismatch on evaluated rows: expected 46,484, got eval={n_eval}, matched={n_matched}"
        )
    obs_diff = float(
        np.max(
            np.abs(
                pd.to_numeric(merged.loc[eval_mask, "observation_value"]).to_numpy(dtype=np.float64)
                - pd.to_numeric(merged.loc[eval_mask, "_tp06_obs"]).to_numpy(dtype=np.float64)
            )
        )
    )
    if obs_diff > 1e-4:
        raise AssertionError(f"v1.1 vs TP06 observation_value diff {obs_diff:.6g} > 1e-4")

    return merged.drop(columns=["_tp06_obs"])


# ---------------------------------------------------------------------------
# Gate 1 Benchmark Evaluators (G1-1, G1-2, G1-3, G1-4)
# ---------------------------------------------------------------------------
def _compact_panel_metrics(res: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n": int(res["n"]),
        "cells": int(res["cells"]),
        "stations": int(res["stations"]),
        "dates": int(res["dates"]),
        "station_days": int(res["station_days"]),
        "leads": int(res["leads"]),
        "init_dates": int(res["init_dates"]),
        "weeks": int(res["weeks"]),
        "mae": float(res["mae"]),
        "mae_row": float(res["mae_row"]),
        "mae_station_equal": float(res["mae_station_equal"]),
        "bias": float(res["bias"]),
        "bias_row": float(res["bias_row"]),
        "rmse": float(res["rmse"]),
        "rmse_row": float(res["rmse_row"]),
        "mean_abs_station_bias": float(res["mean_abs_station_bias"]),
        "max_abs_station_bias": float(res["max_abs_station_bias"]),
    }


def _evaluate_seed_stability(
    sub_df: pd.DataFrame,
    seed_preds_sub: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Compute per-seed cell-weighted MAE and signed bias stability across `>=5` seeds."""
    work = sub_df[["station_id", "forecast_lead_hours", "forecast_init_time", "forecast_valid_time", "observation_value"]].copy()
    seed_cols: list[str] = []
    seed_keys = sorted(seed_preds_sub.keys())
    for sk in seed_keys:
        col = f"__seed_{sk}"
        work[col] = np.asarray(seed_preds_sub[sk], dtype=np.float64)
        seed_cols.append(col)

    if not seed_cols:
        return {
            "n_seeds": 0,
            "seeds": [],
            "per_seed_mae": {},
            "per_seed_bias": {},
            "seed_mae_min": None,
            "seed_mae_max": None,
            "seed_mae_range": None,
            "seed_bias_min": None,
            "seed_bias_max": None,
            "seed_bias_range": None,
        }

    scored = score_panel(work, seed_cols, obs_col="observation_value")
    per_seed_mae: dict[str, float] = {}
    per_seed_bias: dict[str, float] = {}
    for sk, col in zip(seed_keys, seed_cols):
        per_seed_mae[sk] = float(scored["models"][col]["mae"])
        per_seed_bias[sk] = float(scored["models"][col]["bias"])

    maes = list(per_seed_mae.values())
    biases = list(per_seed_bias.values())
    return {
        "n_seeds": len(seed_keys),
        "seeds": seed_keys,
        "per_seed_mae": per_seed_mae,
        "per_seed_bias": per_seed_bias,
        "seed_mae_min": float(min(maes)),
        "seed_mae_max": float(max(maes)),
        "seed_mae_range": float(max(maes) - min(maes)),
        "seed_bias_min": float(min(biases)),
        "seed_bias_max": float(max(biases)),
        "seed_bias_range": float(max(biases) - min(biases)),
    }


def _evaluate_paired_baselines(
    sub_df: pd.DataFrame,
    cand_col: str,
    baseline_map: Mapping[str, str],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    weighting: str = "cell",
) -> dict[str, Any]:
    """Compute paired weekly Dirichlet bootstrap comparisons against every finite baseline."""
    out: dict[str, Any] = {}
    for label, bcol in baseline_map.items():
        if bcol not in sub_df.columns:
            continue
        vals = pd.to_numeric(sub_df[bcol], errors="coerce").to_numpy(dtype=np.float64)
        cand_v = pd.to_numeric(sub_df[cand_col], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(vals) & np.isfinite(cand_v)
        if not np.any(fin):
            out[label] = {"n_matched": 0, "coverage": 0.0, "available": False}
            continue
        matched = sub_df.loc[fin]
        comp = score_paired_comparison(
            matched,
            bcol,
            cand_col,
            obs_col="observation_value",
            draws=draws,
            seed=seed,
            weighting=weighting,
        )
        comp["n_matched"] = int(len(matched))
        comp["coverage"] = float(len(matched) / len(sub_df))
        comp["available"] = True
        out[label] = comp
    return out


def _holdout_per_station_breakdown(
    sub_df: pd.DataFrame,
    panel_name: str,
    *,
    station_meta: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Build exact per-station metrics for all 9 locked holdout stations."""
    baseline_cols = [
        ("tp07", "tp07_pred"),
        ("fixed_cal", "fixed_cal"),
        ("adapt_lapse", "adapt_lapse_step"),
        ("V04", "V04"),
        ("D111", "D111"),
        ("D100", "D100"),
        ("AIFS", "fc_AIFS"),
        ("IFS", "fc_IFS"),
        ("GFS", "fc_GFS"),
    ]
    present = [(lbl, c) for lbl, c in baseline_cols if c in sub_df.columns and bool(np.isfinite(pd.to_numeric(sub_df[c], errors="coerce")).all())]
    col_list = [c for _, c in present]
    lbl_by_col = {c: lbl for lbl, c in present}

    scored = score_panel(sub_df, col_list, obs_col="observation_value")
    st_tbl = scored["station_table"]

    per_station_dict: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []

    for sid in HOLDOUT_9_IDS:
        st_rows = st_tbl[st_tbl["station"] == sid]
        st_raw = sub_df[sub_df["station_id"].astype(str) == sid]
        if st_rows.empty:
            continue
        meta = station_meta.get(sid, {})
        dz_col = "dz_GFS" if "dz_GFS" in st_raw.columns else ("mean_dz_wmean" if "mean_dz_wmean" in st_raw.columns else None)
        med_dz = float(np.nanmedian(pd.to_numeric(st_raw[dz_col], errors="coerce"))) if dz_col is not None else None

        by_m: dict[str, dict[str, float]] = {}
        n_val = 0
        cells_val = 0
        dates_val = 0
        for row in st_rows.itertuples(index=False):
            lbl = lbl_by_col[str(row.model)]
            by_m[lbl] = {"mae": float(row.mae), "bias": float(row.bias), "rmse": float(row.rmse)}
            n_val = int(row.n)
            cells_val = int(row.cells)
            dates_val = int(row.dates)

        tp07_mae = by_m["tp07"]["mae"]
        tp07_bias = by_m["tp07"]["bias"]
        tp07_abs_bias = abs(tp07_bias)
        fc_mae = by_m.get("fixed_cal", {}).get("mae")
        al_mae = by_m.get("adapt_lapse", {}).get("mae")
        v04_mae = by_m.get("V04", {}).get("mae")
        d111_mae = by_m.get("D111", {}).get("mae")
        aifs_mae = by_m.get("AIFS", {}).get("mae")

        beats_fc = bool(fc_mae is not None and (fc_mae - tp07_mae) > WIN_RATE_TOL)
        beats_v04 = bool(v04_mae is not None and (v04_mae - tp07_mae) > WIN_RATE_TOL)
        beats_al = bool(al_mae is not None and (al_mae - tp07_mae) > WIN_RATE_TOL)
        beats_aifs = bool(aifs_mae is not None and (aifs_mae - tp07_mae) > WIN_RATE_TOL)

        entry = {
            "station_id": sid,
            "name": meta.get("name", sid),
            "region": meta.get("region", ""),
            "elev_m": meta.get("elev_m"),
            "median_dz_m": med_dz,
            "n": n_val,
            "cells": cells_val,
            "dates": dates_val,
            "tp07_mae": tp07_mae,
            "tp07_bias": tp07_bias,
            "tp07_abs_bias": tp07_abs_bias,
            "tp07_rmse": by_m["tp07"]["rmse"],
            "fixed_cal_mae": fc_mae,
            "fixed_cal_bias": by_m.get("fixed_cal", {}).get("bias"),
            "adapt_lapse_mae": al_mae,
            "adapt_lapse_bias": by_m.get("adapt_lapse", {}).get("bias"),
            "v04_mae": v04_mae,
            "v04_bias": by_m.get("V04", {}).get("bias"),
            "d111_mae": d111_mae,
            "d111_bias": by_m.get("D111", {}).get("bias"),
            "d100_mae": by_m.get("D100", {}).get("mae"),
            "aifs_mae": aifs_mae,
            "aifs_bias": by_m.get("AIFS", {}).get("bias"),
            "ifs_mae": by_m.get("IFS", {}).get("mae"),
            "gfs_mae": by_m.get("GFS", {}).get("mae"),
            "gain_vs_fixed_cal": (fc_mae - tp07_mae) if fc_mae is not None else None,
            "gain_vs_v04": (v04_mae - tp07_mae) if v04_mae is not None else None,
            "gain_vs_adapt_lapse": (al_mae - tp07_mae) if al_mae is not None else None,
            "beats_fixed_cal": beats_fc,
            "beats_v04": beats_v04,
            "beats_adapt_lapse": beats_al,
            "beats_aifs": beats_aifs,
            "abs_bias_lt_2_5": bool(tp07_abs_bias < GATE1_THRESHOLDS["g1_2_max_abs_station_bias_lt"]),
        }
        per_station_dict[sid] = entry
        csv_rows.append({"panel": panel_name, **entry})

    return per_station_dict, csv_rows


def evaluate_g1_1_holdout_all(
    eval_df: pd.DataFrame,
    seed_preds: Mapping[str, np.ndarray],
    *,
    station_meta: Mapping[str, Mapping[str, Any]],
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    check_exact_denominators: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate G1-1: 9 locked holdout stations full period (`holdout_core = 2,164`)."""
    masks = operational_cohort_masks(eval_df)
    m = masks["holdout_core"]
    sub = eval_df.loc[m].copy()

    if check_exact_denominators:
        exp = EXPECTED_OP_COHORT_COUNTS["holdout_core"]
        got_cells = int(sub[["station_id", "forecast_lead_hours"]].drop_duplicates().shape[0])
        if (
            len(sub) != exp["rows"]
            or sub["station_id"].astype(str).nunique() != exp["stations"]
            or got_cells != exp["cells"]
        ):
            raise ValueError(
                f"G1-1 holdout_core denominator mismatch: got ({len(sub)}, {sub['station_id'].nunique()}, {got_cells}) != {exp}"
            )

    res = score_single_model(sub, "tp07_pred", obs_col="observation_value", by_lead=True)
    metrics = _compact_panel_metrics(res)
    metrics["by_lead"] = res.get("by_lead", {})

    # Cold-start exact identity on locked holdouts
    holdout_cold_diff = 0.0
    if "tp07_cold" in sub.columns:
        holdout_cold_diff = float(
            np.max(
                np.abs(
                    sub["tp07_pred"].to_numpy(dtype=np.float64)
                    - sub["tp07_cold"].to_numpy(dtype=np.float64)
                )
            )
        )

    sub_seeds = {k: np.asarray(v, dtype=np.float64)[m] for k, v in seed_preds.items()}
    seed_stability = _evaluate_seed_stability(sub, sub_seeds)
    seed_stability["tp06_d111_ref_seed_bias_range"] = GATE1_THRESHOLDS["g1_1_tp06_d111_seed_bias_range_ref"]

    baselines = {
        "fixed_cal": "fixed_cal",
        "adapt_lapse": "adapt_lapse_step",
        "D111": "D111",
        "D100": "D100",
        "V04": "V04",
        "AIFS": "fc_AIFS",
        "IFS": "fc_IFS",
        "GFS": "fc_GFS",
        "y_prior_tp07": "tp07_prior",
    }
    vs_baselines = _evaluate_paired_baselines(sub, "tp07_pred", baselines, draws=draws, seed=seed, weighting="cell")
    per_station, csv_rows = _holdout_per_station_breakdown(sub, "holdout_core", station_meta=station_meta)

    vs_fc = vs_baselines["fixed_cal"]
    stns_beating_fc = int(sum(1 for v in per_station.values() if v["beats_fixed_cal"]))
    mae_val = metrics["mae"]
    ci_lo_fc = vs_fc["ci_lo"]
    n_seeds = seed_stability["n_seeds"]
    seed_mae_range = seed_stability["seed_mae_range"]

    checks = {
        "mae_lt_1_58": bool(mae_val < GATE1_THRESHOLDS["g1_1_holdout_mae_lt"]),
        "stations_beating_fixed_cal_ge_7": bool(
            stns_beating_fc >= GATE1_THRESHOLDS["g1_1_stations_beating_fixed_cal_ge"]
        ),
        "bootstrap_vs_fixed_cal_ci_lo_gt_0": bool(
            ci_lo_fc is not None and np.isfinite(ci_lo_fc) and ci_lo_fc > GATE1_THRESHOLDS["g1_1_bootstrap_ci_lo_gt"]
        ),
        "n_seeds_ge_5": bool(n_seeds >= GATE1_THRESHOLDS["g1_1_min_seeds"]),
        "seed_mae_range_lt_0_05": bool(
            seed_mae_range is not None
            and np.isfinite(seed_mae_range)
            and seed_mae_range < GATE1_THRESHOLDS["g1_1_seed_mae_range_lt"]
        ),
        "holdout_cold_identity_exact": bool(holdout_cold_diff == 0.0),
    }

    missed: list[str] = []
    if not checks["mae_lt_1_58"]:
        missed.append(f"G1-1 holdout_core MAE {mae_val:.4f} C >= 1.58 C")
    if not checks["stations_beating_fixed_cal_ge_7"]:
        missed.append(f"G1-1 stations beating fixed_cal {stns_beating_fc}/9 < 7/9")
    if not checks["bootstrap_vs_fixed_cal_ci_lo_gt_0"]:
        missed.append(f"G1-1 weekly bootstrap vs fixed_cal 95% CI_lo {ci_lo_fc} <= 0.0")
    if not checks["n_seeds_ge_5"]:
        missed.append(f"G1-1 ensemble seed count {n_seeds} < 5")
    if not checks["seed_mae_range_lt_0_05"]:
        missed.append(f"G1-1 seed MAE range {seed_mae_range} >= 0.05 C")
    if not checks["holdout_cold_identity_exact"]:
        missed.append(f"G1-1 holdout cold-start identity violated: max|y_hat - y_cold| = {holdout_cold_diff:.3e}")

    passed = all(checks.values())
    result = {
        "gate_id": "G1-1",
        "cohort": "holdout_core",
        "passed": passed,
        "thresholds": {
            "mae_lt": GATE1_THRESHOLDS["g1_1_holdout_mae_lt"],
            "fixed_cal_ref_mae": GATE1_THRESHOLDS["g1_1_fixed_cal_ref_mae"],
            "stations_beating_fixed_cal_ge": GATE1_THRESHOLDS["g1_1_stations_beating_fixed_cal_ge"],
            "bootstrap_ci_lo_gt": GATE1_THRESHOLDS["g1_1_bootstrap_ci_lo_gt"],
            "min_seeds": GATE1_THRESHOLDS["g1_1_min_seeds"],
            "seed_mae_range_lt": GATE1_THRESHOLDS["g1_1_seed_mae_range_lt"],
        },
        "checks": checks,
        "metrics": metrics,
        "stations_beating_fixed_cal": stns_beating_fc,
        "holdout_cold_identity_max_abs_diff": holdout_cold_diff,
        "seed_stability": seed_stability,
        "vs_baselines": vs_baselines,
        "per_station": per_station,
        "missed_sub_thresholds": missed,
    }
    return result, csv_rows


def evaluate_g1_2_holdout_winter(
    eval_df: pd.DataFrame,
    seed_preds: Mapping[str, np.ndarray],
    *,
    station_meta: Mapping[str, Mapping[str, Any]],
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    check_exact_denominators: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate G1-2: 9 locked holdout stations winter (`winter_holdout = 478`)."""
    masks = operational_cohort_masks(eval_df)
    m = masks["winter_holdout"]
    sub = eval_df.loc[m].copy()

    if check_exact_denominators:
        exp = EXPECTED_OP_COHORT_COUNTS["winter_holdout"]
        got_cells = int(sub[["station_id", "forecast_lead_hours"]].drop_duplicates().shape[0])
        if (
            len(sub) != exp["rows"]
            or sub["station_id"].astype(str).nunique() != exp["stations"]
            or got_cells != exp["cells"]
        ):
            raise ValueError(
                f"G1-2 winter_holdout denominator mismatch: got ({len(sub)}, {sub['station_id'].nunique()}, {got_cells}) != {exp}"
            )

    res = score_single_model(sub, "tp07_pred", obs_col="observation_value", by_lead=True)
    metrics = _compact_panel_metrics(res)
    metrics["by_lead"] = res.get("by_lead", {})

    sub_seeds = {k: np.asarray(v, dtype=np.float64)[m] for k, v in seed_preds.items()}
    seed_stability = _evaluate_seed_stability(sub, sub_seeds)

    baselines = {
        "V04": "V04",
        "adapt_lapse": "adapt_lapse_step",
        "AIFS": "fc_AIFS",
        "fixed_cal": "fixed_cal",
        "D111": "D111",
        "D100": "D100",
        "IFS": "fc_IFS",
        "GFS": "fc_GFS",
        "y_prior_tp07": "tp07_prior",
    }
    vs_baselines = _evaluate_paired_baselines(sub, "tp07_pred", baselines, draws=draws, seed=seed, weighting="cell")
    per_station, csv_rows = _holdout_per_station_breakdown(sub, "winter_holdout", station_meta=station_meta)

    mae_val = metrics["mae"]
    max_abs_bias = metrics["max_abs_station_bias"]
    worst_bias_stn = max(per_station.values(), key=lambda x: x["tp07_abs_bias"])["station_id"] if per_station else None
    metrics["worst_bias_station"] = worst_bias_stn

    v04_mae = vs_baselines["V04"]["mae_base"]
    al_step_mae = vs_baselines["adapt_lapse"]["mae_base"]
    aifs_mae = vs_baselines["AIFS"]["mae_base"]
    adapt_lapse_bar = min(float(al_step_mae), GATE1_THRESHOLDS["g1_2_adapt_lapse_ref_mae"])

    checks = {
        "mae_lt_2_45": bool(mae_val < GATE1_THRESHOLDS["g1_2_winter_holdout_mae_lt"]),
        "beats_v04": bool(mae_val < float(v04_mae)),
        "beats_adapt_lapse": bool(mae_val < adapt_lapse_bar),
        "beats_aifs": bool(mae_val < float(aifs_mae)),
        "max_abs_station_bias_lt_2_5": bool(max_abs_bias < GATE1_THRESHOLDS["g1_2_max_abs_station_bias_lt"]),
    }

    missed: list[str] = []
    if not checks["mae_lt_2_45"]:
        missed.append(f"G1-2 winter_holdout MAE {mae_val:.4f} C >= 2.45 C")
    if not checks["beats_v04"]:
        missed.append(f"G1-2 winter_holdout MAE {mae_val:.4f} C >= V04 {v04_mae:.4f} C")
    if not checks["beats_adapt_lapse"]:
        missed.append(
            f"G1-2 winter_holdout MAE {mae_val:.4f} C >= adapt_lapse bar {adapt_lapse_bar:.4f} C "
            f"(step={al_step_mae:.4f}, ref=2.5820)"
        )
    if not checks["beats_aifs"]:
        missed.append(f"G1-2 winter_holdout MAE {mae_val:.4f} C >= raw AIFS {aifs_mae:.4f} C")
    if not checks["max_abs_station_bias_lt_2_5"]:
        missed.append(
            f"G1-2 max|station bias| {max_abs_bias:.4f} C >= 2.5 C (worst={worst_bias_stn})"
        )

    highlighted: dict[str, Any] = {}
    for hid in HIGHLIGHTED_HOLDOUT_IDS:
        if hid in per_station:
            highlighted[hid] = per_station[hid]

    # Supplemental djf_all_holdout (485 rows including Dec 2026)
    djf_all_sub = eval_df.loc[masks["djf_all_holdout"]]
    djf_all_info = (
        _compact_panel_metrics(score_single_model(djf_all_sub, "tp07_pred", obs_col="observation_value"))
        if not djf_all_sub.empty
        else {}
    )

    passed = all(checks.values())
    result = {
        "gate_id": "G1-2",
        "cohort": "winter_holdout",
        "passed": passed,
        "thresholds": {
            "mae_lt": GATE1_THRESHOLDS["g1_2_winter_holdout_mae_lt"],
            "v04_ref_mae": GATE1_THRESHOLDS["g1_2_v04_ref_mae"],
            "adapt_lapse_ref_mae": GATE1_THRESHOLDS["g1_2_adapt_lapse_ref_mae"],
            "adapt_lapse_step_mae": float(al_step_mae),
            "aifs_ref_mae": GATE1_THRESHOLDS["g1_2_aifs_ref_mae"],
            "max_abs_station_bias_lt": GATE1_THRESHOLDS["g1_2_max_abs_station_bias_lt"],
        },
        "checks": checks,
        "metrics": metrics,
        "seed_stability": seed_stability,
        "vs_baselines": vs_baselines,
        "highlighted_stations": highlighted,
        "per_station": per_station,
        "supplemental_djf_all_holdout": djf_all_info,
        "missed_sub_thresholds": missed,
    }
    return result, csv_rows


def evaluate_single_model_head_to_head(
    eval_df: pd.DataFrame,
    *,
    panels: Sequence[str] = SINGLE_MODEL_PANELS,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, list[dict[str, Any]]], pd.DataFrame]:
    """Single-model head-to-head comparison with exact matched-intersection sample counts."""
    masks = operational_cohort_masks(eval_df)
    by_panel: dict[str, list[dict[str, Any]]] = {}
    flat_rows: list[dict[str, Any]] = []

    for panel in panels:
        if panel not in masks:
            continue
        p_df = eval_df.loc[masks[panel]]
        all_rows = int(len(p_df))
        p_entries: list[dict[str, Any]] = []

        for code in TP06_MODEL_ORDER:
            raw_col = f"fc_{code}"
            if raw_col not in p_df.columns:
                fin = np.zeros(all_rows, dtype=bool)
            else:
                fin = np.isfinite(pd.to_numeric(p_df[raw_col], errors="coerce").to_numpy(dtype=np.float64))
            sub = p_df.loc[fin]
            n_match = int(len(sub))
            cov = float(n_match / all_rows) if all_rows > 0 else 0.0

            if n_match == 0:
                entry = {
                    "panel": panel,
                    "product": code,
                    "n": 0,
                    "all_rows": all_rows,
                    "coverage": 0.0,
                    "cells": 0,
                    "stations": 0,
                    "dates": 0,
                    "station_days": 0,
                    "weeks": 0,
                    "raw_mae": None,
                    "tp07_mae": None,
                    "v04_mae": None,
                    "fixed_cal_mae": None,
                    "d100_mae": None,
                    "d111_mae": None,
                    "gain_vs_raw": None,
                    "gain_pct_vs_raw": None,
                    "ci_lo": None,
                    "ci_hi": None,
                    "draws": 0,
                }
            else:
                eval_cols = [raw_col, "tp07_pred"]
                for bcol in ("V04", "fixed_cal", "D100", "D111"):
                    if bcol in sub.columns and bool(np.isfinite(pd.to_numeric(sub[bcol], errors="coerce")).all()):
                        eval_cols.append(bcol)
                sc = score_panel(sub, eval_cols, obs_col="observation_value")
                boot = score_paired_comparison(
                    sub, raw_col, "tp07_pred", obs_col="observation_value", draws=draws, seed=seed, weighting="cell"
                )
                entry = {
                    "panel": panel,
                    "product": code,
                    "n": sc["n"],
                    "all_rows": all_rows,
                    "coverage": cov,
                    "cells": sc["cells"],
                    "stations": sc["stations"],
                    "dates": sc["dates"],
                    "station_days": sc["station_days"],
                    "weeks": sc["weeks"],
                    "raw_mae": sc["models"][raw_col]["mae"],
                    "tp07_mae": sc["models"]["tp07_pred"]["mae"],
                    "v04_mae": sc["models"]["V04"]["mae"] if "V04" in sc["models"] else None,
                    "fixed_cal_mae": sc["models"]["fixed_cal"]["mae"] if "fixed_cal" in sc["models"] else None,
                    "d100_mae": sc["models"]["D100"]["mae"] if "D100" in sc["models"] else None,
                    "d111_mae": sc["models"]["D111"]["mae"] if "D111" in sc["models"] else None,
                    "gain_vs_raw": boot["gain"],
                    "gain_pct_vs_raw": boot["gain_pct"],
                    "ci_lo": boot["ci_lo"],
                    "ci_hi": boot["ci_hi"],
                    "draws": boot["draws"],
                }
            p_entries.append(entry)
            flat_rows.append(entry)
        by_panel[panel] = p_entries

    return by_panel, pd.DataFrame(flat_rows)


def _compute_monthly_bias_breakdown(sub_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute monthly row-weighted signed bias on `test_core_27yr` to track seasonal lag."""
    vts = to_utc_ns(sub_df["forecast_valid_time"]).dt.tz_localize(None)
    ym = vts.dt.to_period("M").astype(str)
    obs = pd.to_numeric(sub_df["observation_value"], errors="coerce").to_numpy(dtype=np.float64)
    out: dict[str, dict[str, Any]] = {}
    for month_str, idx in ym.groupby(ym, sort=True).indices.items():
        rec: dict[str, Any] = {"n": int(len(idx))}
        for lbl, col in (("tp07", "tp07_pred"), ("fixed_cal", "fixed_cal"), ("D111", "D111"), ("D100", "D100")):
            if col in sub_df.columns:
                vals = pd.to_numeric(sub_df[col], errors="coerce").to_numpy(dtype=np.float64)[idx]
                fin = np.isfinite(vals)
                if np.any(fin):
                    err = vals[fin] - obs[idx][fin]
                    rec[f"{lbl}_bias"] = float(np.mean(err))
                    rec[f"{lbl}_mae_row"] = float(np.mean(np.abs(err)))
        out[str(month_str)] = rec
    return out


def evaluate_g1_3_core_split(
    eval_df: pd.DataFrame,
    *,
    station_meta: Mapping[str, Mapping[str, Any]],
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    check_exact_denominators: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate G1-3: transparent 27-yr vs 26-short split, winter_core, 4 Tibet winter, single-model H2H."""
    masks = operational_cohort_masks(eval_df)
    target_cohorts = ("test_core", "test_core_27yr", "test_core_26short", "winter_core", "winter_tibet_4")

    if check_exact_denominators:
        verify_operational_cohort_denominators(eval_df, cohorts=target_cohorts)

    baselines = {
        "V04": "V04",
        "fixed_cal": "fixed_cal",
        "D100": "D100",
        "D111": "D111",
        "AIFS": "fc_AIFS",
        "IFS": "fc_IFS",
        "GFS": "fc_GFS",
    }

    cohorts_out: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for cname in target_cohorts:
        sub = eval_df.loc[masks[cname]]
        res = score_single_model(sub, "tp07_pred", obs_col="observation_value", by_lead=True)
        m_dict = _compact_panel_metrics(res)
        m_dict["by_lead"] = res.get("by_lead", {})
        vs_b = _evaluate_paired_baselines(sub, "tp07_pred", baselines, draws=draws, seed=seed, weighting="cell")
        cohorts_out[cname] = {"metrics": m_dict, "vs_baselines": vs_b}

        csv_rows.append(
            {
                "cohort": cname,
                "station_id": "ALL",
                "name": cname,
                "n": m_dict["n"],
                "stations": m_dict["stations"],
                "cells": m_dict["cells"],
                "weeks": m_dict["weeks"],
                "tp07_mae_cell": m_dict["mae"],
                "tp07_mae_row": m_dict["mae_row"],
                "tp07_bias": m_dict["bias"],
                "tp07_rmse": m_dict["rmse"],
                "v04_mae_cell": vs_b.get("V04", {}).get("mae_base"),
                "fixed_cal_mae_cell": vs_b.get("fixed_cal", {}).get("mae_base"),
                "d100_mae_cell": vs_b.get("D100", {}).get("mae_base"),
                "d111_mae_cell": vs_b.get("D111", {}).get("mae_base"),
                "aifs_mae_cell": vs_b.get("AIFS", {}).get("mae_base"),
                "gain_pct_vs_v04": vs_b.get("V04", {}).get("gain_pct"),
                "ci_lo_vs_v04": vs_b.get("V04", {}).get("ci_lo"),
                "ci_hi_vs_v04": vs_b.get("V04", {}).get("ci_hi"),
                "gain_vs_d111": vs_b.get("D111", {}).get("gain"),
                "ci_lo_vs_d111": vs_b.get("D111", {}).get("ci_lo"),
                "ci_hi_vs_d111": vs_b.get("D111", {}).get("ci_hi"),
            }
        )

    # 4 Tibet winter core stations breakdown (`winter_core`)
    win_sub = eval_df.loc[masks["winter_core"]]
    tibet_per_station: dict[str, Any] = {}
    tibet_pcts: list[float] = []
    for sid in TIBET_WINTER_4_IDS:
        st_df = win_sub[win_sub["station_id"].astype(str) == sid]
        cols = [c for c in ("tp07_pred", "V04", "fixed_cal", "D100", "D111", "fc_AIFS") if c in st_df.columns]
        sc = score_panel(st_df, cols, obs_col="observation_value")
        tp07_mae = sc["models"]["tp07_pred"]["mae"]
        v04_mae = sc["models"]["V04"]["mae"]
        pct_vs_v04 = float(100.0 * (v04_mae - tp07_mae) / v04_mae) if v04_mae > 0.0 else float("nan")
        tibet_pcts.append(pct_vs_v04)
        meta = station_meta.get(sid, {})
        st_rec = {
            "station_id": sid,
            "name": meta.get("name", sid),
            "region": meta.get("region", ""),
            "elev_m": meta.get("elev_m"),
            "n": sc["n"],
            "cells": sc["cells"],
            "tp07_mae": tp07_mae,
            "tp07_mae_row": sc["models"]["tp07_pred"]["mae_row"],
            "tp07_bias": sc["models"]["tp07_pred"]["bias"],
            "tp07_rmse": sc["models"]["tp07_pred"]["rmse"],
            "v04_mae": v04_mae,
            "fixed_cal_mae": sc["models"]["fixed_cal"]["mae"] if "fixed_cal" in sc["models"] else None,
            "d100_mae": sc["models"]["D100"]["mae"] if "D100" in sc["models"] else None,
            "d111_mae": sc["models"]["D111"]["mae"] if "D111" in sc["models"] else None,
            "aifs_mae": sc["models"]["fc_AIFS"]["mae"] if "fc_AIFS" in sc["models"] else None,
            "pct_reduction_vs_v04": pct_vs_v04,
            "meets_ge_17pct_vs_v04": bool(
                np.isfinite(pct_vs_v04) and pct_vs_v04 >= GATE1_THRESHOLDS["g1_3_tibet_4_min_pct_reduction_vs_v04_ge"]
            ),
        }
        tibet_per_station[sid] = st_rec
        csv_rows.append(
            {
                "cohort": "winter_tibet_4_station",
                "station_id": sid,
                "name": st_rec["name"],
                "n": st_rec["n"],
                "stations": 1,
                "cells": st_rec["cells"],
                "weeks": sc["weeks"],
                "tp07_mae_cell": st_rec["tp07_mae"],
                "tp07_mae_row": st_rec["tp07_mae_row"],
                "tp07_bias": st_rec["tp07_bias"],
                "tp07_rmse": st_rec["tp07_rmse"],
                "v04_mae_cell": st_rec["v04_mae"],
                "fixed_cal_mae_cell": st_rec["fixed_cal_mae"],
                "d100_mae_cell": st_rec["d100_mae"],
                "d111_mae_cell": st_rec["d111_mae"],
                "aifs_mae_cell": st_rec["aifs_mae"],
                "gain_pct_vs_v04": pct_vs_v04,
                "ci_lo_vs_v04": None,
                "ci_hi_vs_v04": None,
                "gain_vs_d111": (st_rec["d111_mae"] - st_rec["tp07_mae"]) if st_rec["d111_mae"] is not None else None,
                "ci_lo_vs_d111": None,
                "ci_hi_vs_d111": None,
            }
        )

    tibet_count_pass = int(sum(1 for r in tibet_per_station.values() if r["meets_ge_17pct_vs_v04"]))
    tibet_min_pct = float(min(tibet_pcts)) if tibet_pcts else float("nan")
    tibet_agg_pct = cohorts_out["winter_tibet_4"]["vs_baselines"]["V04"]["gain_pct"]

    m_tc = cohorts_out["test_core"]["metrics"]
    m_27 = cohorts_out["test_core_27yr"]["metrics"]
    m_26 = cohorts_out["test_core_26short"]["metrics"]
    m_wc = cohorts_out["winter_core"]["metrics"]

    split_additive = bool(
        (m_27["n"] + m_26["n"] == m_tc["n"])
        and (m_27["stations"] + m_26["stations"] == m_tc["stations"])
        and (m_27["cells"] + m_26["cells"] == m_tc["cells"])
    )

    checks = {
        "test_core_27yr_mae_le_1_43": bool(m_27["mae"] <= GATE1_THRESHOLDS["g1_3_test_core_27yr_mae_le"]),
        "winter_core_mae_le_1_92": bool(m_wc["mae"] <= GATE1_THRESHOLDS["g1_3_winter_core_mae_le"]),
        "tibet_4_all_ge_17pct_vs_v04": bool(tibet_count_pass == len(TIBET_WINTER_4_IDS)),
        "split_denominators_additive": split_additive,
    }

    missed: list[str] = []
    if not checks["test_core_27yr_mae_le_1_43"]:
        missed.append(f"G1-3 test_core_27yr MAE {m_27['mae']:.4f} C > 1.43 C")
    if not checks["winter_core_mae_le_1_92"]:
        missed.append(f"G1-3 winter_core MAE {m_wc['mae']:.4f} C > 1.92 C")
    if not checks["tibet_4_all_ge_17pct_vs_v04"]:
        bad_t = [
            f"{sid} ({r['pct_reduction_vs_v04']:.2f}%)"
            for sid, r in tibet_per_station.items()
            if not r["meets_ge_17pct_vs_v04"]
        ]
        missed.append(f"G1-3 Tibet-4 winter >=17% vs V04 failed ({tibet_count_pass}/4): {', '.join(bad_t)}")
    if not checks["split_denominators_additive"]:
        missed.append("G1-3 test_core 27-yr + 26-short split denominators not additive")

    monthly_bias = _compute_monthly_bias_breakdown(eval_df.loc[masks["test_core_27yr"]])
    h2h_dict, h2h_df = evaluate_single_model_head_to_head(eval_df, draws=draws, seed=seed)

    passed = all(checks.values())
    result = {
        "gate_id": "G1-3",
        "passed": passed,
        "thresholds": {
            "test_core_27yr_mae_le": GATE1_THRESHOLDS["g1_3_test_core_27yr_mae_le"],
            "winter_core_mae_le": GATE1_THRESHOLDS["g1_3_winter_core_mae_le"],
            "tibet_4_min_pct_reduction_vs_v04_ge": GATE1_THRESHOLDS["g1_3_tibet_4_min_pct_reduction_vs_v04_ge"],
        },
        "checks": checks,
        "cohorts": cohorts_out,
        "tibet_4_winter_stations": {
            "stations": tibet_per_station,
            "stations_ge_17pct": tibet_count_pass,
            "total_stations": len(TIBET_WINTER_4_IDS),
            "min_pct_reduction_vs_v04": tibet_min_pct,
            "aggregate_pct_reduction_vs_v04": tibet_agg_pct,
        },
        "monthly_bias_27yr": monthly_bias,
        "single_model_head_to_head": h2h_dict,
        "missed_sub_thresholds": missed,
    }
    return result, pd.DataFrame(csv_rows), h2h_df


def _evaluate_aws_level(
    df: pd.DataFrame,
    *,
    level_label: str,
    pred_col: str,
    raw_col: str,
    fix5_col: str,
    adapt_col: str,
    dz_col: str,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all 16 Research AWS strata at either `pairs` or `slots` level."""
    masks = research_aws_cohort_masks(df, dz_col=dz_col)
    strata_out: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for sname in AWS_STRATA_ORDER:
        sub = df.loc[masks[sname]]
        if sub.empty:
            strata_out[sname] = {"n": 0, "stations": 0}
            continue
        sc = score_single_model(sub, pred_col, obs_col="observation_value")
        m_dict = _compact_panel_metrics(sc)

        vs_b: dict[str, Any] = {}
        for lbl, bcol in (("raw", raw_col), ("fix5", fix5_col), ("adapt_lapse", adapt_col)):
            if bcol not in sub.columns:
                continue
            vs_b[f"{lbl}_row"] = score_paired_comparison(
                sub, bcol, pred_col, obs_col="observation_value", draws=draws, seed=seed, weighting="row"
            )
            vs_b[f"{lbl}_station_equal"] = score_paired_comparison(
                sub, bcol, pred_col, obs_col="observation_value", draws=draws, seed=seed, weighting="station"
            )

        strata_out[sname] = {"metrics": m_dict, "vs_baselines": vs_b}
        csv_rows.append(
            {
                "level": level_label,
                "stratum": sname,
                "n": m_dict["n"],
                "stations": m_dict["stations"],
                "weeks": m_dict["weeks"],
                "tp07_mae_row": m_dict["mae_row"],
                "tp07_mae_station_equal": m_dict["mae_station_equal"],
                "tp07_bias_row": m_dict["bias_row"],
                "tp07_rmse_row": m_dict["rmse_row"],
                "raw_mae_row": vs_b.get("raw_row", {}).get("mae_base"),
                "fix5_mae_row": vs_b.get("fix5_row", {}).get("mae_base"),
                "adapt_lapse_mae_row": vs_b.get("adapt_lapse_row", {}).get("mae_base"),
                "gain_vs_raw_row": vs_b.get("raw_row", {}).get("gain"),
                "ci_lo_vs_raw_row": vs_b.get("raw_row", {}).get("ci_lo"),
                "ci_hi_vs_raw_row": vs_b.get("raw_row", {}).get("ci_hi"),
                "gain_vs_fix5_row": vs_b.get("fix5_row", {}).get("gain"),
                "ci_lo_vs_fix5_row": vs_b.get("fix5_row", {}).get("ci_lo"),
                "ci_hi_vs_fix5_row": vs_b.get("fix5_row", {}).get("ci_hi"),
                "raw_mae_station_equal": vs_b.get("raw_station_equal", {}).get("mae_base"),
                "fix5_mae_station_equal": vs_b.get("fix5_station_equal", {}).get("mae_base"),
                "gain_vs_fix5_station_equal": vs_b.get("fix5_station_equal", {}).get("gain"),
                "ci_lo_vs_fix5_station_equal": vs_b.get("fix5_station_equal", {}).get("ci_lo"),
                "ci_hi_vs_fix5_station_equal": vs_b.get("fix5_station_equal", {}).get("ci_hi"),
            }
        )

    return strata_out, csv_rows


def evaluate_g1_4_lto_and_aws(
    lto_df: pd.DataFrame,
    aws_pairs_df: pd.DataFrame,
    aws_slots_df: pd.DataFrame,
    *,
    lto_meta: Mapping[str, Any],
    aws_meta: Mapping[str, Any],
    station_meta: Mapping[str, Mapping[str, Any]],
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    check_exact_denominators: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate G1-4: Leave-Tibet-Out DJF cold-start + 30 Research AWS high-altitude guardrails."""
    # --- Part A: Leave-Tibet-Out (LTO) ---
    op_masks = operational_cohort_masks(lto_df)
    if check_exact_denominators:
        verify_operational_cohort_denominators(
            lto_df, cohorts=("lto_val_tibet_djf", "lto_test_tibet_all", "lto_test_tibet_win")
        )

    lto_combined_mask = op_masks["lto_val_tibet_djf"] | op_masks["lto_test_tibet_win"]
    lto_panels = {
        "lto_test_tibet_win": op_masks["lto_test_tibet_win"],
        "lto_val_tibet_djf": op_masks["lto_val_tibet_djf"],
        "lto_combined_tibet_djf": lto_combined_mask,
        "lto_test_tibet_all": op_masks["lto_test_tibet_all"],
    }
    lto_baselines = {
        "fixed_cal_zero_hist": "lto_fixed_cal_zero_hist",
        "adapt_lapse": "adapt_lapse_step",
        "AIFS": "fc_AIFS",
        "IFS": "fc_IFS",
        "GFS": "fc_GFS",
    }

    lto_cohorts: dict[str, Any] = {}
    for pname, pmask in lto_panels.items():
        sub = lto_df.loc[pmask]
        sc = score_single_model(sub, "lto_tp07_pred", obs_col="observation_value", by_lead=True)
        m_dict = _compact_panel_metrics(sc)
        m_dict["by_lead"] = sc.get("by_lead", {})
        vs_b = _evaluate_paired_baselines(sub, "lto_tp07_pred", lto_baselines, draws=draws, seed=seed, weighting="cell")
        lto_cohorts[pname] = {"metrics": m_dict, "vs_baselines": vs_b}

    # Per-station LTO winter breakdown (4 winter Tibet stations)
    lto_win_sub = lto_df.loc[op_masks["lto_test_tibet_win"]]
    lto_per_station_win: dict[str, Any] = {}
    for sid in TIBET_WINTER_4_IDS:
        st_sub = lto_win_sub[lto_win_sub["station_id"].astype(str) == sid]
        if st_sub.empty:
            continue
        cols = [
            c
            for c in ("lto_tp07_pred", "lto_fixed_cal_zero_hist", "adapt_lapse_step", "fc_AIFS", "fc_IFS", "fc_GFS")
            if c in st_sub.columns and bool(np.isfinite(pd.to_numeric(st_sub[c], errors="coerce")).all())
        ]
        sc = score_panel(st_sub, cols, obs_col="observation_value")
        meta = station_meta.get(sid, {})
        lto_per_station_win[sid] = {
            "station_id": sid,
            "name": meta.get("name", sid),
            "elev_m": meta.get("elev_m"),
            "n": sc["n"],
            "tp07_lto_mae": sc["models"]["lto_tp07_pred"]["mae"],
            "tp07_lto_bias": sc["models"]["lto_tp07_pred"]["bias"],
            "fixed_cal_zero_hist_mae": sc["models"]["lto_fixed_cal_zero_hist"]["mae"]
            if "lto_fixed_cal_zero_hist" in sc["models"]
            else None,
            "adapt_lapse_mae": sc["models"]["adapt_lapse_step"]["mae"] if "adapt_lapse_step" in sc["models"] else None,
            "aifs_mae": sc["models"]["fc_AIFS"]["mae"] if "fc_AIFS" in sc["models"] else None,
        }

    lw = lto_cohorts["lto_test_tibet_win"]
    lc = lto_cohorts["lto_combined_tibet_djf"]
    lw_mae = lw["metrics"]["mae"]
    lw_al = lw["vs_baselines"]["adapt_lapse"]
    lw_fc = lw["vs_baselines"]["fixed_cal_zero_hist"]
    lw_aifs = lw["vs_baselines"]["AIFS"]
    lc_mae = lc["metrics"]["mae"]
    lc_al = lc["vs_baselines"]["adapt_lapse"]
    lc_fc = lc["vs_baselines"]["fixed_cal_zero_hist"]

    lto_checks = {
        "zero_tibet_in_train_verified": bool(lto_meta.get("zero_tibet_in_train_verified", False)),
        "zero_history_cold_start_verified": bool(lto_meta.get("zero_history_cold_start_verified", False)),
        "lto_test_tibet_win_beats_adapt_lapse": bool(lw_mae < float(lw_al["mae_base"])),
        "lto_test_tibet_win_beats_aifs_ci_lo_gt_0": bool(
            lw_aifs.get("available") and lw_aifs["ci_lo"] is not None and lw_aifs["ci_lo"] > 0.0
        ),
        "lto_test_tibet_win_beats_fixed_cal_ci_lo_gt_0": bool(
            lw_fc.get("available") and lw_fc["ci_lo"] is not None and lw_fc["ci_lo"] > 0.0
        ),
        "lto_combined_djf_beats_adapt_lapse": bool(lc_mae < float(lc_al["mae_base"])),
        "lto_combined_djf_beats_fixed_cal_ci_lo_gt_0": bool(
            lc_fc.get("available") and lc_fc["ci_lo"] is not None and lc_fc["ci_lo"] > 0.0
        ),
    }

    lto_missed: list[str] = []
    if not lto_checks["zero_tibet_in_train_verified"]:
        lto_missed.append("G1-4 LTO zero_tibet_in_train_verified is False")
    if not lto_checks["zero_history_cold_start_verified"]:
        lto_missed.append("G1-4 LTO zero_history_cold_start_verified is False")
    if not lto_checks["lto_test_tibet_win_beats_adapt_lapse"]:
        lto_missed.append(f"G1-4 LTO test winter MAE {lw_mae:.4f} >= adapt_lapse {lw_al['mae_base']:.4f}")
    if not lto_checks["lto_test_tibet_win_beats_aifs_ci_lo_gt_0"]:
        lto_missed.append(f"G1-4 LTO test winter vs AIFS CI_lo {lw_aifs.get('ci_lo')} <= 0.0")
    if not lto_checks["lto_test_tibet_win_beats_fixed_cal_ci_lo_gt_0"]:
        lto_missed.append(f"G1-4 LTO test winter vs fixed_cal CI_lo {lw_fc.get('ci_lo')} <= 0.0")
    if not lto_checks["lto_combined_djf_beats_adapt_lapse"]:
        lto_missed.append(f"G1-4 LTO combined DJF MAE {lc_mae:.4f} >= adapt_lapse {lc_al['mae_base']:.4f}")
    if not lto_checks["lto_combined_djf_beats_fixed_cal_ci_lo_gt_0"]:
        lto_missed.append(f"G1-4 LTO combined DJF vs fixed_cal CI_lo {lc_fc.get('ci_lo')} <= 0.0")

    lto_passed = all(lto_checks.values())

    # --- Part B: 30 Research AWS High-Altitude Zero-History Benchmark ---
    aws_denoms: dict[str, Any] = {}
    if check_exact_denominators:
        aws_denoms["pairs"] = verify_aws_cohort_denominators(aws_pairs_df, level="pairs", dz_col="dz_model_m")
        aws_denoms["slots"] = verify_aws_cohort_denominators(aws_slots_df, level="slots", dz_col="mean_dz_wmean")

    pairs_strata, pairs_csv = _evaluate_aws_level(
        aws_pairs_df,
        level_label="pairs",
        pred_col="tp07_pred",
        raw_col="forecast_value",
        fix5_col="fix5_pred",
        adapt_col="adapt_lapse_step",
        dz_col="dz_model_m",
        draws=draws,
        seed=seed,
    )
    slots_strata, slots_csv = _evaluate_aws_level(
        aws_slots_df,
        level_label="slots",
        pred_col="tp07_pred",
        raw_col="raw_slot",
        fix5_col="fix5_slot",
        adapt_col="adapt_lapse_step",
        dz_col="mean_dz_wmean",
        draws=draws,
        seed=seed,
    )

    # Per-model breakdown on AWS pairs (GFS, IFS, ENS, AIFS)
    aws_by_model: dict[str, Any] = {}
    if "model_name" in aws_pairs_df.columns:
        for mname, msub in aws_pairs_df.groupby("model_name", sort=True):
            c_raw = score_paired_comparison(
                msub, "forecast_value", "tp07_pred", obs_col="observation_value", draws=draws, seed=seed, weighting="row"
            )
            c_fix5 = score_paired_comparison(
                msub, "fix5_pred", "tp07_pred", obs_col="observation_value", draws=draws, seed=seed, weighting="row"
            )
            aws_by_model[str(mname)] = {
                "n": int(len(msub)),
                "stations": int(msub["station_id"].astype(str).nunique()),
                "tp07_mae_row": c_raw["mae_cand"],
                "raw_mae_row": c_raw["mae_base"],
                "fix5_mae_row": c_fix5["mae_base"],
                "gain_vs_raw_row": c_raw["gain"],
                "ci_lo_vs_raw_row": c_raw["ci_lo"],
                "gain_vs_fix5_row": c_fix5["gain"],
                "ci_lo_vs_fix5_row": c_fix5["ci_lo"],
            }

    def _ci_beats_raw_and_fix5(strata: Mapping[str, Any], key: str) -> bool:
        vb = strata[key]["vs_baselines"]
        r = vb["raw_row"]
        f = vb["fix5_row"]
        return bool(
            r["ci_lo"] is not None
            and f["ci_lo"] is not None
            and np.isfinite(r["ci_lo"])
            and np.isfinite(f["ci_lo"])
            and r["ci_lo"] > 0.0
            and f["ci_lo"] > 0.0
        )

    def _mae_beats_raw_and_no_worse_fix5(strata: Mapping[str, Any], key: str) -> bool:
        vb = strata[key]["vs_baselines"]
        return bool(
            vb["raw_row"]["mae_cand"] < vb["raw_row"]["mae_base"]
            and vb["fix5_row"]["mae_cand"] <= vb["fix5_row"]["mae_base"]
        )

    aws_checks = {
        "zero_history_cold_start_verified": bool(aws_meta.get("zero_history_cold_start_verified", False)),
        "aws_g1_ge4500_pairs_beats_raw_and_fix5_ci": _ci_beats_raw_and_fix5(pairs_strata, "aws_g1_ge4500"),
        "aws_g1_ge5000_pairs_beats_raw_and_fix5_ci": _ci_beats_raw_and_fix5(pairs_strata, "aws_g1_ge5000"),
        "aws_g1_ge4500_slots_beats_raw_and_fix5_ci": _ci_beats_raw_and_fix5(slots_strata, "aws_g1_ge4500"),
        "aws_g1_ge5000_slots_beats_raw_and_fix5_ci": _ci_beats_raw_and_fix5(slots_strata, "aws_g1_ge5000"),
        "aws_g1_djf_ridge_no_deterioration": _mae_beats_raw_and_no_worse_fix5(pairs_strata, "aws_g1_djf_ridge")
        and _mae_beats_raw_and_no_worse_fix5(slots_strata, "aws_g1_djf_ridge"),
        "aws_g1_djf_valley_beats_raw_and_fix5": _mae_beats_raw_and_no_worse_fix5(pairs_strata, "aws_g1_djf_valley")
        and _mae_beats_raw_and_no_worse_fix5(slots_strata, "aws_g1_djf_valley"),
        "aws_all_ge4500_pairs_beats_raw_and_fix5_ci": _ci_beats_raw_and_fix5(pairs_strata, "aws_all_ge4500"),
        "aws_all_ge5000_pairs_beats_raw_and_fix5_ci": _ci_beats_raw_and_fix5(pairs_strata, "aws_all_ge5000"),
        "aws_all_ge4500_slots_beats_raw_and_fix5_ci": _ci_beats_raw_and_fix5(slots_strata, "aws_all_ge4500"),
        "aws_all_ge5000_slots_beats_raw_and_fix5_ci": _ci_beats_raw_and_fix5(slots_strata, "aws_all_ge5000"),
        "aws_all_djf_ridge_no_deterioration": _mae_beats_raw_and_no_worse_fix5(pairs_strata, "aws_all_djf_ridge")
        and _mae_beats_raw_and_no_worse_fix5(slots_strata, "aws_all_djf_ridge"),
        "aws_all_djf_valley_beats_raw_and_fix5": _mae_beats_raw_and_no_worse_fix5(pairs_strata, "aws_all_djf_valley")
        and _mae_beats_raw_and_no_worse_fix5(slots_strata, "aws_all_djf_valley"),
    }

    aws_missed: list[str] = []
    for ck, ok in aws_checks.items():
        if not ok:
            aws_missed.append(f"G1-4 Research AWS check failed: {ck}")

    aws_passed = all(aws_checks.values())
    g1_4_passed = bool(lto_passed and aws_passed)
    combined_missed = lto_missed + aws_missed

    result = {
        "gate_id": "G1-4",
        "passed": g1_4_passed,
        "leave_tibet_out": {
            "passed": lto_passed,
            "metadata": dict(lto_meta),
            "checks": lto_checks,
            "cohorts": lto_cohorts,
            "per_station_winter": lto_per_station_win,
            "missed_sub_thresholds": lto_missed,
        },
        "research_aws": {
            "passed": aws_passed,
            "metadata": dict(aws_meta),
            "denominators_verified": aws_denoms,
            "checks": aws_checks,
            "pairs_strata": pairs_strata,
            "slots_strata": slots_strata,
            "by_model": aws_by_model,
            "missed_sub_thresholds": aws_missed,
        },
        "missed_sub_thresholds": combined_missed,
    }
    return result, pd.DataFrame(pairs_csv + slots_csv)


# ---------------------------------------------------------------------------
# AL-01..AL-06 Live Anti-Leakage Certification
# ---------------------------------------------------------------------------
def _load_ablation_governance_log(ablation_dir: Path | None) -> dict[str, Any] | None:
    if ablation_dir is None or not Path(ablation_dir).is_dir():
        return None
    combined: dict[str, Any] = {}
    for fname in ("block_retention_decision.json", "ablation_summary.json"):
        fp = Path(ablation_dir) / fname
        if fp.is_file():
            combined[fname] = json.loads(fp.read_text(encoding="utf-8"))
    return combined if combined else None


def evaluate_anti_leakage_certification(
    *,
    wide_v11: pd.DataFrame,
    adapter: FrozenModelAdapter,
    op_avail_df: pd.DataFrame | None = None,
    ablation_dir: Path | None = DEFAULT_ABLATION_DIR,
    future_canary_t_cut: str = DEFAULT_FUTURE_CANARY_CUT_UTC,
    src_dirs: Sequence[Path] | None = (PROJECT_ROOT / "src" / "tp07",),
    include_v10_full_hash: bool = False,
    include_d1_d3: bool = True,
    include_tp06: bool = True,
    skip_al06_for_unit_test: bool = False,
) -> dict[str, Any]:
    """Execute full automated AL-01..AL-06 certification including live +9999 C perturbation canaries."""
    results: dict[str, AuditResult] = {}

    # AL-01: Holdout-9 & 30-AWS isolation + purge gaps + governance log audit on exact train_fit rows
    op_masks = operational_cohort_masks(wide_v11)
    tr_df = wide_v11.loc[op_masks["train_fit"]]
    va_df = wide_v11.loc[op_masks["val_all"]]
    te_df = wide_v11.loc[op_masks["test_all"]]
    gov_log = _load_ablation_governance_log(ablation_dir)
    al01_res = check_al01_holdout_and_aws_isolation(
        tr_df, val_df=va_df, test_df=te_df, governance_log=gov_log
    )
    fit_sum = getattr(adapter.model, "fit_summary_", None)
    if isinstance(fit_sum, Mapping) and "n_train_rows" in fit_sum:
        n_fit_logged = int(fit_sum["n_train_rows"])
        if n_fit_logged != len(tr_df):
            al01_res = AuditResult(
                invariant_id="AL-01",
                passed=False,
                checked_items=al01_res.checked_items + 1,
                violations=(
                    *al01_res.violations,
                    f"fit_summary.n_train_rows ({n_fit_logged}) != train_fit rows ({len(tr_df)})",
                ),
                metrics={**al01_res.metrics, "fit_summary_n_train_rows": n_fit_logged, "train_fit_rows": len(tr_df)},
            )
        else:
            al01_res = AuditResult(
                invariant_id=al01_res.invariant_id,
                passed=al01_res.passed,
                checked_items=al01_res.checked_items + 1,
                violations=al01_res.violations,
                metrics={**al01_res.metrics, "fit_summary_n_train_rows": n_fit_logged, "train_fit_rows": len(tr_df)},
            )
    results["AL-01"] = al01_res

    # AL-02a: v1.1 availability timestamps & d5_lst_night_minus_t2m_c holdout masking
    causality_df = op_avail_df if op_avail_df is not None else wide_v11
    results["AL-02-v11-causality"] = check_al02_v11_table_causality(causality_df)

    # AL-02b & AL-02c: Live +9999 C Holdout & Future Perturbation Canaries through real frozen model!
    def _live_model_canary_fn(df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        comps = adapter.predict_components(df_in, force_cold_start=False)
        return {"tp07_pred": comps["y_hat"], "tp07_cold": comps["y_cold"]}

    results["AL-02-holdout-canary"] = run_al02_holdout_perturbation_canary(
        wide_v11,
        _live_model_canary_fn,
        target_cols=("tp07_pred", "tp07_cold"),
    )
    results["AL-02-future-canary"] = run_al02_future_perturbation_canary(
        wide_v11,
        _live_model_canary_fn,
        t_cut=future_canary_t_cut,
        target_cols=("tp07_pred", "tp07_cold"),
    )

    # AL-3LEAD-DEDUP: Live 3-lead daily deduplication invariance on EWMA history engine
    def _ewma_dedup_wrapper(df_syn: pd.DataFrame) -> pd.DataFrame:
        hist = compute_ewma_history(df_syn, ["fc_GFS"], half_life_days=21.0, lag_days=14)
        return pd.DataFrame({"n_eff": hist["n_eff"][:, 0], "hist_bias": hist["ewma_bias"][:, 0]})

    results["AL-3LEAD-DEDUP"] = check_three_lead_dedup_invariance(
        _ewma_dedup_wrapper, count_col="n_eff", value_cols=("hist_bias",)
    )

    # AL-03: Cold-start feature denylist on BOTH declared names AND every actual cold-start booster
    cold_names = adapter.get_cold_start_feature_names()
    cold_boosters = adapter.get_cold_start_boosters()
    al03_violations: list[str] = []
    al03_checked = 0
    r_names = check_al03_cold_start_features(cold_names)
    al03_checked += r_names.checked_items
    al03_violations.extend(r_names.violations)
    for bi, booster in enumerate(cold_boosters):
        rb = check_al03_cold_start_features(booster)
        al03_checked += rb.checked_items
        al03_violations.extend(f"cold_booster[{bi}]: {v}" for v in rb.violations)
    if len(cold_names) == 0 and len(cold_boosters) == 0:
        al03_violations.append("Cold-start head exposed 0 feature names and 0 boosters (cannot certify AL-03)")
    results["AL-03"] = AuditResult(
        invariant_id="AL-03",
        passed=len(al03_violations) == 0,
        checked_items=al03_checked,
        violations=tuple(dict.fromkeys(al03_violations)),
        metrics={
            "cold_feature_count": len(cold_names),
            "cold_boosters_audited": len(cold_boosters),
        },
    )

    # AL-04: Global age/timestamp/raw-D8-spatial ban across BOTH heads & all boosters + [0,1] freshness
    all_names = adapter.get_all_feature_names()
    all_boosters = cold_boosters + adapter.get_hist_boosters()
    al04_violations: list[str] = []
    r_global = check_al04_global_age_and_timestamp_ban(all_names, df=wide_v11)
    al04_checked = r_global.checked_items
    al04_violations.extend(r_global.violations)
    for bi, booster in enumerate(all_boosters):
        rb = check_al04_global_age_and_timestamp_ban(booster)
        al04_checked += rb.checked_items
        al04_violations.extend(f"booster[{bi}]: {v}" for v in rb.violations)
    results["AL-04"] = AuditResult(
        invariant_id="AL-04",
        passed=len(al04_violations) == 0,
        checked_items=al04_checked,
        violations=tuple(dict.fromkeys(al04_violations)),
        metrics={
            "all_feature_count": len(all_names),
            "total_boosters_audited": len(all_boosters),
            "freshness_cols_checked": r_global.metrics.get("freshness_cols_checked", []),
        },
    )

    # AL-05: Zero non-operational / reanalysis contamination in data + source code
    results["AL-05"] = check_al05_zero_era5_and_research(df=wide_v11, src_dirs=src_dirs)

    # AL-06: Pure-CPU runtime & read-only SHA-256 verification
    if skip_al06_for_unit_test:
        results["AL-06"] = AuditResult(
            invariant_id="AL-06",
            passed=True,
            checked_items=0,
            metrics={"skipped_for_unit_test": True},
        )
    else:
        results["AL-06"] = check_al06_cpu_and_readonly_immutability(
            include_v10_full_hash=include_v10_full_hash,
            include_d1_d3=include_d1_d3,
            include_tp06=include_tp06,
        )

    # Roll up into canonical AL-01..AL-06 booleans
    al02_pass = bool(
        results["AL-02-v11-causality"].passed
        and results["AL-02-holdout-canary"].passed
        and results["AL-02-future-canary"].passed
        and results["AL-3LEAD-DEDUP"].passed
    )
    by_code = {
        "AL-01": results["AL-01"].passed,
        "AL-02": al02_pass,
        "AL-03": results["AL-03"].passed,
        "AL-04": results["AL-04"].passed,
        "AL-05": results["AL-05"].passed,
        "AL-06": results["AL-06"].passed,
    }
    all_passed = all(r.passed for r in results.values())
    failed_checks = [k for k, r in results.items() if not r.passed]

    return {
        "all_passed": all_passed,
        "by_code": by_code,
        "checks_run": len(results),
        "failed_checks": failed_checks,
        "results": {k: r.to_dict() for k, r in results.items()},
    }


# ---------------------------------------------------------------------------
# Certificate Assembly & Self-Consistency Verification
# ---------------------------------------------------------------------------
def assemble_gate1_certificate(
    *,
    pure_cpu_env: Mapping[str, Any],
    frozen_model_info: Mapping[str, Any],
    reload_determinism: Mapping[str, Any],
    denominators_verified: Mapping[str, Any],
    g1_1: Mapping[str, Any],
    g1_2: Mapping[str, Any],
    g1_3: Mapping[str, Any],
    g1_4: Mapping[str, Any],
    anti_leakage: Mapping[str, Any],
    elapsed_seconds: float,
    artifact_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical `gate1_certificate.json` dictionary."""
    g1_1_pass = bool(g1_1["passed"])
    g1_2_pass = bool(g1_2["passed"])
    g1_3_pass = bool(g1_3["passed"])
    g1_4_pass = bool(g1_4["passed"])
    al_all_pass = bool(anti_leakage["all_passed"])
    reload_pass = bool(reload_determinism["passed"])

    gate1_all_pass = bool(
        g1_1_pass and g1_2_pass and g1_3_pass and g1_4_pass and al_all_pass and reload_pass
    )

    failed_gates: list[str] = []
    if not g1_1_pass:
        failed_gates.append("G1-1")
    if not g1_2_pass:
        failed_gates.append("G1-2")
    if not g1_3_pass:
        failed_gates.append("G1-3")
    if not g1_4_pass:
        failed_gates.append("G1-4")
    if not al_all_pass:
        failed_gates.append("AL-01..AL-06")
    if not reload_pass:
        failed_gates.append("RELOAD_DETERMINISM")

    missed_all: list[str] = []
    for g in (g1_1, g1_2, g1_3, g1_4):
        missed_all.extend(str(x) for x in g.get("missed_sub_thresholds", []))
    for fc in anti_leakage.get("failed_checks", []):
        missed_all.append(f"Anti-leakage check failed: {fc}")
    if not reload_pass:
        missed_all.append(
            f"Reload determinism failed: max_abs_diff={reload_determinism.get('max_abs_diff')}"
        )

    return _json_sanitize(
        {
            "schema_version": GATE1_SCHEMA_VERSION,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "evaluation_protocol": "one_shot_locked_gate1",
            "gate1_all_pass": gate1_all_pass,
            "pure_cpu_env": dict(pure_cpu_env),
            "frozen_model": {
                **dict(frozen_model_info),
                "reload_determinism": dict(reload_determinism),
            },
            "thresholds": dict(GATE1_THRESHOLDS),
            "denominators_verified": dict(denominators_verified),
            "gates": {
                "G1-1": dict(g1_1),
                "G1-2": dict(g1_2),
                "G1-3": dict(g1_3),
                "G1-4": dict(g1_4),
            },
            "anti_leakage": dict(anti_leakage),
            "summary": {
                "g1_1_pass": g1_1_pass,
                "g1_2_pass": g1_2_pass,
                "g1_3_pass": g1_3_pass,
                "g1_4_pass": g1_4_pass,
                "al_all_pass": al_all_pass,
                "reload_determinism_pass": reload_pass,
                "gate1_all_pass": gate1_all_pass,
                "failed_gates": failed_gates,
                "diagnostic_missed_thresholds": missed_all,
            },
            "artifact_sha256": dict(artifact_sha256) if artifact_sha256 is not None else {},
            "elapsed_seconds": round(float(elapsed_seconds), 2),
        }
    )


def validate_certificate_self_consistency(
    cert: Mapping[str, Any],
    *,
    require_exact_denominators: bool = True,
) -> list[str]:
    """Independently audit `gate1_certificate.json` schema completeness and logical consistency."""
    errors: list[str] = []
    req_top = (
        "schema_version",
        "generated_utc",
        "evaluation_protocol",
        "gate1_all_pass",
        "pure_cpu_env",
        "frozen_model",
        "denominators_verified",
        "gates",
        "anti_leakage",
        "summary",
    )
    for k in req_top:
        if k not in cert:
            errors.append(f"Missing top-level key: {k}")
    if errors:
        return errors

    gates = cert["gates"]
    for gid in ("G1-1", "G1-2", "G1-3", "G1-4"):
        if gid not in gates:
            errors.append(f"Missing gate section: {gid}")
    if errors:
        return errors

    # G1-1 checks
    g1 = gates["G1-1"]
    m1 = g1["metrics"]
    ss1 = g1["seed_stability"]
    vs1_fc = g1["vs_baselines"]["fixed_cal"]
    if len(g1["per_station"]) != 9:
        errors.append(f"G1-1 per_station count {len(g1['per_station'])} != 9")
    exp_g1_checks = {
        "mae_lt_1_58": m1["mae"] < 1.58,
        "stations_beating_fixed_cal_ge_7": g1["stations_beating_fixed_cal"] >= 7,
        "bootstrap_vs_fixed_cal_ci_lo_gt_0": (vs1_fc["ci_lo"] is not None and vs1_fc["ci_lo"] > 0.0),
        "n_seeds_ge_5": ss1["n_seeds"] >= 5,
        "seed_mae_range_lt_0_05": (ss1["seed_mae_range"] is not None and ss1["seed_mae_range"] < 0.05),
        "holdout_cold_identity_exact": g1["holdout_cold_identity_max_abs_diff"] == 0.0,
    }
    for ck, ev in exp_g1_checks.items():
        if bool(g1["checks"].get(ck)) != bool(ev):
            errors.append(f"G1-1 check {ck} mismatch: stored={g1['checks'].get(ck)} vs recomputed={ev}")
    if bool(g1["passed"]) != all(exp_g1_checks.values()):
        errors.append(f"G1-1 passed flag inconsistent with sub-checks")

    # G1-2 checks
    g2 = gates["G1-2"]
    m2 = g2["metrics"]
    vs2 = g2["vs_baselines"]
    if len(g2["per_station"]) != 9:
        errors.append(f"G1-2 per_station count {len(g2['per_station'])} != 9")
    for hid in HIGHLIGHTED_HOLDOUT_IDS:
        if hid not in g2.get("highlighted_stations", {}):
            errors.append(f"G1-2 missing highlighted station {hid}")
    al_bar = min(float(vs2["adapt_lapse"]["mae_base"]), GATE1_THRESHOLDS["g1_2_adapt_lapse_ref_mae"])
    exp_g2_checks = {
        "mae_lt_2_45": m2["mae"] < 2.45,
        "beats_v04": m2["mae"] < float(vs2["V04"]["mae_base"]),
        "beats_adapt_lapse": m2["mae"] < al_bar,
        "beats_aifs": m2["mae"] < float(vs2["AIFS"]["mae_base"]),
        "max_abs_station_bias_lt_2_5": m2["max_abs_station_bias"] < 2.5,
    }
    for ck, ev in exp_g2_checks.items():
        if bool(g2["checks"].get(ck)) != bool(ev):
            errors.append(f"G1-2 check {ck} mismatch: stored={g2['checks'].get(ck)} vs recomputed={ev}")
    if bool(g2["passed"]) != all(exp_g2_checks.values()):
        errors.append("G1-2 passed flag inconsistent with sub-checks")

    # G1-3 checks
    g3 = gates["G1-3"]
    c3 = g3["cohorts"]
    m_tc = c3["test_core"]["metrics"]
    m_27 = c3["test_core_27yr"]["metrics"]
    m_26 = c3["test_core_26short"]["metrics"]
    m_wc = c3["winter_core"]["metrics"]
    t4 = g3["tibet_4_winter_stations"]
    if len(t4["stations"]) != 4:
        errors.append(f"G1-3 Tibet winter station count {len(t4['stations'])} != 4")
    t4_ok_cnt = sum(1 for r in t4["stations"].values() if r["pct_reduction_vs_v04"] >= 17.0)
    exp_g3_checks = {
        "test_core_27yr_mae_le_1_43": m_27["mae"] <= 1.43,
        "winter_core_mae_le_1_92": m_wc["mae"] <= 1.92,
        "tibet_4_all_ge_17pct_vs_v04": t4_ok_cnt == 4,
        "split_denominators_additive": (
            m_27["n"] + m_26["n"] == m_tc["n"]
            and m_27["stations"] + m_26["stations"] == m_tc["stations"]
            and m_27["cells"] + m_26["cells"] == m_tc["cells"]
        ),
    }
    for ck, ev in exp_g3_checks.items():
        if bool(g3["checks"].get(ck)) != bool(ev):
            errors.append(f"G1-3 check {ck} mismatch: stored={g3['checks'].get(ck)} vs recomputed={ev}")
    if bool(g3["passed"]) != all(exp_g3_checks.values()):
        errors.append("G1-3 passed flag inconsistent with sub-checks")

    # G1-4 checks
    g4 = gates["G1-4"]
    lto = g4["leave_tibet_out"]
    aws = g4["research_aws"]
    if bool(lto["passed"]) != all(bool(v) for v in lto["checks"].values()):
        errors.append("G1-4 LTO passed flag inconsistent with LTO sub-checks")
    if bool(aws["passed"]) != all(bool(v) for v in aws["checks"].values()):
        errors.append("G1-4 Research AWS passed flag inconsistent with AWS sub-checks")
    if bool(g4["passed"]) != (bool(lto["passed"]) and bool(aws["passed"])):
        errors.append("G1-4 passed flag inconsistent with (lto.passed and aws.passed)")

    # Anti-leakage AL-01..AL-06 checks
    al = cert["anti_leakage"]
    for code in ("AL-01", "AL-02", "AL-03", "AL-04", "AL-05", "AL-06"):
        if code not in al.get("by_code", {}):
            errors.append(f"anti_leakage.by_code missing {code}")
    res_map = al.get("results", {})
    exp_al_pass = all(bool(v.get("passed")) for v in res_map.values()) and len(res_map) > 0
    if bool(al["all_passed"]) != exp_al_pass:
        errors.append(f"anti_leakage.all_passed={al['all_passed']} != recomputed {exp_al_pass}")

    # Reload determinism
    rd = cert["frozen_model"]["reload_determinism"]
    exp_rd_pass = bool(rd.get("nan_mask_identical")) and rd.get("max_abs_diff") == 0.0
    if bool(rd["passed"]) != exp_rd_pass:
        errors.append(f"reload_determinism.passed={rd['passed']} != recomputed {exp_rd_pass}")

    # Top-level gate1_all_pass rollup
    exp_all = bool(
        g1["passed"] and g2["passed"] and g3["passed"] and g4["passed"] and al["all_passed"] and rd["passed"]
    )
    if bool(cert["gate1_all_pass"]) != exp_all:
        errors.append(f"gate1_all_pass={cert['gate1_all_pass']} != recomputed {exp_all}")
    if bool(cert["summary"]["gate1_all_pass"]) != exp_all:
        errors.append(f"summary.gate1_all_pass={cert['summary']['gate1_all_pass']} != recomputed {exp_all}")

    # Exact denominator checks (enabled on real evaluation runs)
    if require_exact_denominators:
        denom_checks = [
            ("G1-1 holdout_core.n", m1["n"], 2164),
            ("G1-1 holdout_core.stations", m1["stations"], 9),
            ("G1-1 holdout_core.cells", m1["cells"], 27),
            ("G1-2 winter_holdout.n", m2["n"], 478),
            ("G1-2 winter_holdout.stations", m2["stations"], 9),
            ("G1-2 winter_holdout.cells", m2["cells"], 27),
            ("G1-3 test_core.n", m_tc["n"], 7962),
            ("G1-3 test_core_27yr.n", m_27["n"], 7325),
            ("G1-3 test_core_26short.n", m_26["n"], 637),
            ("G1-3 winter_core.n", m_wc["n"], 1419),
            ("G1-3 winter_tibet_4.n", c3["winter_tibet_4"]["metrics"]["n"], 213),
            ("G1-4 lto_test_tibet_win.n", lto["cohorts"]["lto_test_tibet_win"]["metrics"]["n"], 213),
            ("G1-4 lto_val_tibet_djf.n", lto["cohorts"]["lto_val_tibet_djf"]["metrics"]["n"], 533),
            ("G1-4 aws_all pairs.n", aws["pairs_strata"]["aws_all"]["metrics"]["n"], 159186),
            ("G1-4 aws_g1 pairs.n", aws["pairs_strata"]["aws_g1"]["metrics"]["n"], 12834),
            ("G1-4 aws_all slots.n", aws["slots_strata"]["aws_all"]["metrics"]["n"], 108034),
            ("G1-4 aws_g1 slots.n", aws["slots_strata"]["aws_g1"]["metrics"]["n"], 6668),
        ]
        for label, got, exp in denom_checks:
            if got != exp:
                errors.append(f"Denominator mismatch {label}: got {got} != expected {exp}")

    return errors


# ---------------------------------------------------------------------------
# Summary Markdown Renderer
# ---------------------------------------------------------------------------
def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if not math.isfinite(v):
            return "—"
        return f"{v:.{nd}f}"
    return str(v)


def render_gate1_summary_md(cert: Mapping[str, Any]) -> str:
    """Render concise, audit-grade Markdown summary of locked Gate 1 results."""
    g1 = cert["gates"]["G1-1"]
    g2 = cert["gates"]["G1-2"]
    g3 = cert["gates"]["G1-3"]
    g4 = cert["gates"]["G1-4"]
    al = cert["anti_leakage"]
    fm = cert["frozen_model"]
    rd = fm["reload_determinism"]
    s = cert["summary"]

    verdict = "PASS" if cert["gate1_all_pass"] else "FAIL"
    lines: list[str] = [
        f"# TP-Weather 0.7 Round 1 — Locked Gate 1 Evaluation Certificate (`{verdict}`)",
        "",
        f"- **Generated (UTC)**: `{cert['generated_utc']}`",
        f"- **Protocol**: `{cert['evaluation_protocol']}` (one-shot locked evaluation; zero tuning or cherry-picking)",
        f"- **Overall Verdict (`gate1_all_pass`)**: **`{cert['gate1_all_pass']}`**",
        f"- **Frozen Model Dir**: `{fm.get('model_dir')}`",
        f"- **Frozen Model Bundle SHA-256**: `{fm.get('bundle_sha256')}`",
        f"- **Frozen Manifest SHA-256**: `{fm.get('manifest_sha256')}`",
        f"- **Active Feature Blocks**: `{fm.get('active_blocks')}`",
        f"- **Ensemble Seeds (`n={fm.get('n_seeds')}`)**: `{fm.get('seeds')}`",
        f"- **Reload Determinism**: `passed={rd['passed']}`, `max_abs_diff={rd['max_abs_diff']}`",
        "",
        "## Gate Scorecard",
        "",
        "| Gate | Status | Key Quantitative Results |",
        "|---|---|---|",
        (
            f"| **G1-1** (Holdout-9 Full, `n={g1['metrics']['n']}`) | **{'PASS' if g1['passed'] else 'FAIL'}** | "
            f"MAE={_fmt(g1['metrics']['mae'])}°C (`<1.58`), beats `fixed_cal` ({_fmt(g1['vs_baselines']['fixed_cal']['mae_base'])}°C) "
            f"on `{g1['stations_beating_fixed_cal']}/9` (`>=7/9`), 95% CI=[{_fmt(g1['vs_baselines']['fixed_cal']['ci_lo'])}, {_fmt(g1['vs_baselines']['fixed_cal']['ci_hi'])}], "
            f"{g1['seed_stability']['n_seeds']}-seed range={_fmt(g1['seed_stability']['seed_mae_range'])}°C (`<0.05`), "
            f"seed bias range={_fmt(g1['seed_stability']['seed_bias_range'])}°C (TP06: 0.9967°C) |"
        ),
        (
            f"| **G1-2** (Holdout-9 Winter, `n={g2['metrics']['n']}`) | **{'PASS' if g2['passed'] else 'FAIL'}** | "
            f"MAE={_fmt(g2['metrics']['mae'])}°C (`<2.45`) vs V04={_fmt(g2['vs_baselines']['V04']['mae_base'])}, "
            f"adapt_lapse={_fmt(g2['vs_baselines']['adapt_lapse']['mae_base'])} (ref 2.582), "
            f"AIFS={_fmt(g2['vs_baselines']['AIFS']['mae_base'])}; "
            f"`max|bias|`={_fmt(g2['metrics']['max_abs_station_bias'])}°C (`<2.5`, worst `{g2['metrics'].get('worst_bias_station')}`) |"
        ),
        (
            f"| **G1-3** (Core Split & Tibet-4) | **{'PASS' if g3['passed'] else 'FAIL'}** | "
            f"27-yr (`n={g3['cohorts']['test_core_27yr']['metrics']['n']}`): {_fmt(g3['cohorts']['test_core_27yr']['metrics']['mae'])}°C (`<=1.43`), "
            f"26-short (`n={g3['cohorts']['test_core_26short']['metrics']['n']}`): {_fmt(g3['cohorts']['test_core_26short']['metrics']['mae'])}°C, "
            f"test_core (`n={g3['cohorts']['test_core']['metrics']['n']}`): cell={_fmt(g3['cohorts']['test_core']['metrics']['mae'])} / row={_fmt(g3['cohorts']['test_core']['metrics']['mae_row'])}°C; "
            f"winter_core (`n={g3['cohorts']['winter_core']['metrics']['n']}`): {_fmt(g3['cohorts']['winter_core']['metrics']['mae'])}°C (`<=1.92`); "
            f"4 Tibet winter vs V04: `{g3['tibet_4_winter_stations']['stations_ge_17pct']}/4 >=17%` (min {_fmt(g3['tibet_4_winter_stations']['min_pct_reduction_vs_v04'], 2)}%) |"
        ),
        (
            f"| **G1-4** (LTO DJF & 30 Research AWS) | **{'PASS' if g4['passed'] else 'FAIL'}** | "
            f"LTO winter (`n={g4['leave_tibet_out']['cohorts']['lto_test_tibet_win']['metrics']['n']}`): "
            f"{_fmt(g4['leave_tibet_out']['cohorts']['lto_test_tibet_win']['metrics']['mae'])}°C vs adapt_lapse={_fmt(g4['leave_tibet_out']['cohorts']['lto_test_tibet_win']['vs_baselines']['adapt_lapse']['mae_base'])}, "
            f"AIFS={_fmt(g4['leave_tibet_out']['cohorts']['lto_test_tibet_win']['vs_baselines']['AIFS']['mae_base'])}; "
            f"AWS G1 `>=4500m`/`>=5000m` pairs={_fmt(g4['research_aws']['pairs_strata']['aws_g1_ge4500']['metrics']['mae_row'])}/{_fmt(g4['research_aws']['pairs_strata']['aws_g1_ge5000']['metrics']['mae_row'])}°C |"
        ),
        (
            f"| **AL-01..AL-06** (Anti-Leakage & Canaries) | **{'PASS' if al['all_passed'] else 'FAIL'}** | "
            + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in al["by_code"].items())
            + " |"
        ),
        "",
        "## G1-2 Highlighted Holdout Winter Stations (Daofu `WMO_56167` & Delingha `WMO_52737`)",
        "",
        "| Station | Name | TP-0.7 MAE | TP-0.7 Bias | `fixed_cal` Bias | `D111` Bias | `V04` Bias | `|Bias| < 2.5°C` |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for hid in HIGHLIGHTED_HOLDOUT_IDS:
        st = g2["per_station"].get(hid)
        if st:
            lines.append(
                f"| `{hid}` | {st['name']} | {_fmt(st['tp07_mae'])} | {_fmt(st['tp07_bias'])} | "
                f"{_fmt(st['fixed_cal_bias'])} | {_fmt(st['d111_bias'])} | {_fmt(st['v04_bias'])} | `{st['abs_bias_lt_2_5']}` |"
            )

    lines.extend(
        [
            "",
            "## G1-3 Four Tibet Winter Core Stations (`winter_core` vs `V04`)",
            "",
            "| Station | Name | Elev (m) | `n` | TP-0.7 MAE | `V04` MAE | `D100` MAE | Reduction vs V04 | `>=17%` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for sid in TIBET_WINTER_4_IDS:
        r = g3["tibet_4_winter_stations"]["stations"][sid]
        lines.append(
            f"| `{sid}` | {r['name']} | {_fmt(r['elev_m'], 0)} | {r['n']} | {_fmt(r['tp07_mae'])} | "
            f"{_fmt(r['v04_mae'])} | {_fmt(r['d100_mae'])} | {_fmt(r['pct_reduction_vs_v04'], 2)}% | `{r['meets_ge_17pct_vs_v04']}` |"
        )

    lines.extend(
        [
            "",
            "## G1-4 Research AWS Key Strata (Row-Weighted MAE, °C)",
            "",
            "| Level | Stratum | `n` | Stns | TP-0.7 | Raw | `fix5 (-0.005*dz)` | `95% CI vs fix5` |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for lvl_key, strata_map in (("pairs", g4["research_aws"]["pairs_strata"]), ("slots", g4["research_aws"]["slots_strata"])):
        for sk in ("aws_all", "aws_all_ge4500", "aws_all_ge5000", "aws_all_djf_ridge", "aws_all_djf_valley", "aws_g1", "aws_g1_ge4500", "aws_g1_ge5000", "aws_g1_djf_ridge", "aws_g1_djf_valley"):
            st = strata_map.get(sk, {})
            if not st or st.get("n") == 0:
                continue
            vb = st["vs_baselines"]
            lines.append(
                f"| `{lvl_key}` | `{sk}` | {st['metrics']['n']} | {st['metrics']['stations']} | "
                f"{_fmt(st['metrics']['mae_row'])} | {_fmt(vb['raw_row']['mae_base'])} | "
                f"{_fmt(vb['fix5_row']['mae_base'])} | [{_fmt(vb['fix5_row']['ci_lo'])}, {_fmt(vb['fix5_row']['ci_hi'])}] |"
            )

    if s["diagnostic_missed_thresholds"]:
        lines.extend(["", "## Diagnostic Breakdown of Missed Sub-Thresholds", ""])
        for item in s["diagnostic_missed_thresholds"]:
            lines.append(f"- {item}")
    else:
        lines.extend(["", "## Diagnostic Breakdown", "", "- All Gate 1 thresholds and AL-01..AL-06 checks PASSED with 0 violations."])

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# End-to-End Locked Gate 1 Execution Pipeline
# ---------------------------------------------------------------------------
def _prepare_lto_non_tibet_panel(
    wide_v11: pd.DataFrame,
    data_root: Path,
    *,
    need_d8_detrended: bool,
    need_d7_igra: bool = False,
) -> tuple[pd.DataFrame, dict[str, bool]]:
    """Recompute `d8_detrended_*` and `d7_igra_*` on Tibet rows using strictly non-Tibet, non-holdout donors."""
    out = wide_v11.copy()
    status = {"non_tibet_d8_recomputed": False, "non_tibet_igra_recomputed": False}
    t_mask = out["station_id"].astype(str).isin(TIBET_14_IDS)

    if need_d8_detrended:
        df_long = load_operational_long(
            data_root,
            init_cycles=GATE1_INIT_CYCLES,
            leads=GATE1_LEADS,
            include_d5=False,
            include_d7=False,
            include_d6=False,
            include_d8_detrended=False,
            include_tp06_d8_legacy=False,
            keep_avail_timestamps=False,
        )
        is_tibet = df_long["station_id"].astype(str).isin(TIBET_14_IDS)
        target_tibet = df_long.loc[is_tibet].copy().reset_index(drop=True)
        donor_non_tibet = df_long.loc[(~is_tibet) & (df_long["split"] != "holdout_test")].copy().reset_index(drop=True)
        d8_recomp = compute_detrended_spatial_for_targets(target_tibet, donor_non_tibet)

        target_merged = target_tibet.merge(
            d8_recomp,
            on=["station_id", "model_name", "forecast_init_time", "forecast_lead_hours"],
            how="left",
        )
        tibet_wide_d8 = _pivot_long_to_wide(
            target_merged,
            include_d8_detrended=True,
            include_tp06_d8_legacy=False,
            keep_avail_timestamps=False,
        )

        d8_cols = [
            c
            for c in tibet_wide_d8.columns
            if c.startswith("d8_detrended_")
            or c.startswith("d8_det_eb_")
            or c.startswith("d8_det_n7_")
            or c.startswith("d8_det_n30_")
        ]
        d8_cols = [c for c in d8_cols if c in out.columns]
        if d8_cols:
            reindexed = tibet_wide_d8.set_index(SLOT_KEY)[d8_cols]
            t_keys = pd.MultiIndex.from_frame(out.loc[t_mask, SLOT_KEY])
            aligned = reindexed.reindex(t_keys)
            for c in d8_cols:
                out.loc[t_mask, c] = aligned[c].to_numpy()
        status["non_tibet_d8_recomputed"] = True

    if need_d7_igra:
        igra_path = Path(data_root) / "D7_高空气象与环流/radiosonde/igra_radiosonde_profiles.parquet"
        ms_path = Path(data_root) / "D4_地面观测与历史业务预报/station_metadata/master_stations.csv"
        if igra_path.is_file() and ms_path.is_file():
            t_sub = out.loc[t_mask, ["station_id", "forecast_init_time"]].drop_duplicates().reset_index(drop=True)
            min_t = to_utc_ns(t_sub["forecast_init_time"]).min() - pd.Timedelta(days=3)
            max_t = to_utc_ns(t_sub["forecast_init_time"]).max() + pd.Timedelta(days=1)
            igra_raw = pq.read_table(
                igra_path,
                columns=[
                    "station_id",
                    "time_utc",
                    "earliest_avail_time_utc",
                    "operational_tier",
                    "level_hpa",
                    "is_above_ground",
                    "t_c",
                    "gh_m",
                    "rh_pct",
                    "is_holdout_9",
                ],
            ).to_pandas()
            igra_raw = igra_raw[~igra_raw["station_id"].astype(str).isin(TIBET_14_IDS)]
            igra_t = to_utc_ns(igra_raw["time_utc"])
            igra_df = igra_raw[(igra_t >= min_t) & (igra_t <= max_t)].copy()
            coords_df = pd.read_csv(ms_path, usecols=["station_id", "latitude", "longitude"])
            igra_sum = _build_igra_sounding_summary(igra_df)
            igra_j = _join_d7_igra_nearest_ns(
                t_sub, coords_df, igra_sum, tolerance=pd.Timedelta(hours=24), freshness_tau_hours=12.0
            )
            igra_cols = [c for c in igra_j.columns if c.startswith("d7_igra_") and c in out.columns and not c.endswith("_avail_time_utc")]
            if igra_cols:
                reidx = igra_j.set_index(["station_id", "forecast_init_time"])[igra_cols]
                t_keys = pd.MultiIndex.from_frame(out.loc[t_mask, ["station_id", "forecast_init_time"]])
                aligned = reidx.reindex(t_keys)
                for c in igra_cols:
                    out.loc[t_mask, c] = aligned[c].to_numpy()
            status["non_tibet_igra_recomputed"] = True

    return out, status


def run_locked_gate1_evaluation(
    model_dir: Path = DEFAULT_FROZEN_MODEL_DIR,
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    baseline_tp06_dir: Path = BASELINE_TP06_DIR,
    output_dir: Path = DEFAULT_GATE1_OUT_DIR,
    ablation_dir: Path = DEFAULT_ABLATION_DIR,
    lto_model_dir: Path | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    include_v10_full_hash: bool = False,
) -> dict[str, Any]:
    """Execute the complete one-shot locked Gate 1 evaluation and write all `artifacts/gate1/` deliverables."""
    t0 = time.monotonic()
    cpu_info = enforce_pure_cpu(max_threads=2)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen model SHA-256 manifest & load frozen model
    adapter = load_frozen_model_adapter(model_dir)
    active_blocks = adapter.get_active_blocks()
    active_set = {b.lower() for b in active_blocks}
    cold_feats = adapter.get_cold_start_feature_names()
    hist_feats = adapter.get_hist_feature_names()
    all_feats = adapter.get_all_feature_names()

    # Determine which causal enrichments are actually consumed by the frozen model's fitted features
    need_d5 = any(f.startswith("d5_") for f in all_feats)
    need_d7_gfs_circ = any(
        f.startswith("d7_") and not f.startswith("d7_igra_") and not f.startswith("d7_ifs_")
        for f in all_feats
    )
    need_d7_igra = any(f.startswith("d7_igra_") for f in all_feats)
    need_d7_ifs = any(f.startswith("d7_ifs_") for f in all_feats)
    need_d8_det = any(f.startswith("d8_det") for f in all_feats)
    need_d5_sparse = any(
        f in ("d5_modis_ndvi", "d5_modis_evi", "d5_himawari_cloud_pct", "d5_himawari_ctt_c")
        for f in all_feats
    )

    # 2. Load operational v1.1 Gate-1 wide panel (zero-copy read-only) & join frozen TP06 predictions
    wide_v11 = load_operational_wide(
        data_root,
        init_cycles=GATE1_INIT_CYCLES,
        leads=GATE1_LEADS,
        include_d5=True,
        include_d7=True,
        include_d6=True,
        include_d8_detrended=True,
        include_tp06_d8_legacy=False,
        keep_avail_timestamps=False,
    )
    op_denoms = verify_operational_cohort_denominators(wide_v11)
    wide_v11 = load_tp06_predictions_joined(wide_v11, baseline_tp06_dir=baseline_tp06_dir)
    wide_v11["adapt_lapse_step"] = compute_adapt_lapse_step_baseline(wide_v11, pair_level=False)

    # 3. Reload determinism verification (fresh disk reload, max_abs_diff == 0.0)
    op_masks_full = operational_cohort_masks(wide_v11)
    reload_det = verify_reload_determinism(adapter, wide_v11, force_cold_start=False)

    # 4. Run frozen model inference ONCE on full Gate-1 operational panel
    preds_op = adapter.predict_components(wide_v11, force_cold_start=False)
    seed_preds_op = adapter.predict_per_seed(wide_v11, force_cold_start=False)
    wide_v11["tp07_pred"] = preds_op["y_hat"]
    wide_v11["tp07_cold"] = preds_op["y_cold"]
    if "y_prior" in preds_op:
        wide_v11["tp07_prior"] = preds_op["y_prior"]

    # 5. Evaluate G1-1, G1-2, G1-3
    station_meta = load_station_metadata_map(data_root)
    g1_1, holdout_all_rows = evaluate_g1_1_holdout_all(
        wide_v11, seed_preds_op, station_meta=station_meta, draws=draws, seed=seed, check_exact_denominators=True
    )
    g1_2, holdout_win_rows = evaluate_g1_2_holdout_winter(
        wide_v11, seed_preds_op, station_meta=station_meta, draws=draws, seed=seed, check_exact_denominators=True
    )
    holdout_per_station_df = pd.DataFrame(holdout_all_rows + holdout_win_rows)

    g1_3, core_split_df, h2h_df = evaluate_g1_3_core_split(
        wide_v11, station_meta=station_meta, draws=draws, seed=seed, check_exact_denominators=True
    )

    # 6. Evaluate G1-4 Part A: Leave-Tibet-Out (LTO) zero-history cold-start
    lto_panel_df, lto_recomp_status = _prepare_lto_non_tibet_panel(
        wide_v11, data_root, need_d8_detrended=need_d8_det, need_d7_igra=need_d7_igra
    )
    train_non_tibet_mask, _ = leave_tibet_out_masks(lto_panel_df)
    train_non_tibet_df = lto_panel_df.loc[train_non_tibet_mask & (lto_panel_df["n_models_avail"] >= 3)].copy()
    if lto_model_dir is not None and Path(lto_model_dir).is_dir():
        lto_adapter = load_frozen_model_adapter(Path(lto_model_dir))
        lto_source = str(Path(lto_model_dir).resolve())
    else:
        lto_adapter = adapter.fit_lto_clone(train_non_tibet_df, full_panel_df=lto_panel_df)
        lto_source = "identical_config_lto_clone_fitted_on_train_non_tibet"

    # Mask Tibet obs & pass excluded_stations=TIBET_14_IDS during LTO inference; verify y_hat == y_cold unforced!
    lto_infer_df = lto_panel_df.copy()
    lto_tibet_mask = lto_infer_df["station_id"].astype(str).isin(TIBET_14_IDS).to_numpy(dtype=bool)
    lto_infer_df.loc[lto_tibet_mask, "observation_value"] = np.nan
    lto_comps = lto_adapter.predict_components(
        lto_infer_df, force_cold_start=False, excluded_stations=TIBET_14_IDS
    )
    lto_cold_diff = float(
        np.max(np.abs(lto_comps["y_hat"][lto_tibet_mask] - lto_comps["y_cold"][lto_tibet_mask]))
    )
    lto_panel_df["lto_tp07_pred"] = lto_comps["y_cold"]
    _, lto_fix5_zero = compute_raw_and_fix5_slot_baselines(lto_panel_df)
    lto_panel_df["lto_fixed_cal_zero_hist"] = lto_fix5_zero
    lto_meta = {
        "lto_model_source": lto_source,
        "train_non_tibet_rows": int(len(train_non_tibet_df)),
        "train_non_tibet_stations": int(train_non_tibet_df["station_id"].astype(str).nunique()),
        "excluded_tibet_stations": list(TIBET_14_IDS),
        "zero_tibet_in_train_verified": bool(
            len(set(train_non_tibet_df["station_id"].astype(str)) & set(TIBET_14_IDS)) == 0
        ),
        **lto_recomp_status,
        "lto_tibet_cold_identity_max_abs_diff": lto_cold_diff,
        "zero_history_cold_start_verified": bool(lto_cold_diff == 0.0),
    }

    # 7. Evaluate G1-4 Part B: 30 Research AWS (both pairs 159,186/12,834 and slots 108,034/6,668)
    aws_long = load_research_aws_long(
        data_root,
        init_cycles=None,
        leads=None,
        enrich_d5=need_d5,
        enrich_d5_optional_sparse=need_d5_sparse,
        enrich_d7_gfs_circ=need_d7_gfs_circ,
        enrich_d7_igra=need_d7_igra,
        enrich_d7_ifs=need_d7_ifs,
        enrich_d8_detrended=need_d8_det,
        keep_avail_timestamps=False,
    )
    aws_wide = _pivot_long_to_wide(
        aws_long,
        include_d8_detrended=need_d8_det,
        include_tp06_d8_legacy=False,
        keep_avail_timestamps=False,
    )
    # Run unforced prediction on zero-history RES_* stations and verify exact y_hat == y_cold!
    aws_infer_df = aws_wide.copy()
    aws_infer_df["observation_value"] = np.nan
    aws_comps = adapter.predict_components(aws_infer_df, force_cold_start=False)
    aws_cold_diff = float(np.max(np.abs(aws_comps["y_hat"] - aws_comps["y_cold"])))
    aws_wide["tp07_pred"] = aws_comps["y_cold"]
    aws_wide["tp07_cold"] = aws_comps["y_cold"]
    if "y_prior" in aws_comps:
        aws_wide["tp07_prior"] = aws_comps["y_prior"]
    raw_slot, fix5_slot = compute_raw_and_fix5_slot_baselines(aws_wide)
    aws_wide["raw_slot"] = raw_slot
    aws_wide["fix5_slot"] = fix5_slot
    aws_wide["adapt_lapse_step"] = compute_adapt_lapse_step_baseline(aws_wide, pair_level=False)

    # Join locked cold-start slot predictions onto all 159,186 Research AWS pair rows
    aws_pairs = aws_long.merge(
        aws_wide[[*SLOT_KEY, "tp07_pred", "tp07_cold"]],
        on=SLOT_KEY,
        how="left",
        validate="m:1",
    )
    dz_c = np.nan_to_num(
        pd.to_numeric(aws_pairs["dz_model_m"], errors="coerce").to_numpy(dtype=np.float64), nan=0.0
    ).clip(-DZ_CLIP_M, DZ_CLIP_M)
    aws_pairs["fix5_pred"] = pd.to_numeric(aws_pairs["forecast_value"], errors="coerce").to_numpy(dtype=np.float64) + FIXED_LAPSE_GAMMA * dz_c
    aws_pairs["adapt_lapse_step"] = compute_adapt_lapse_step_baseline(aws_pairs, pair_level=True)

    aws_meta = {
        "enrichment_used": {
            "d5": need_d5,
            "d5_sparse": need_d5_sparse,
            "d7_gfs_circ": need_d7_gfs_circ,
            "d7_igra": need_d7_igra,
            "d7_ifs": need_d7_ifs,
            "d8_detrended": need_d8_det,
        },
        "aws_cold_identity_max_abs_diff": aws_cold_diff,
        "zero_history_cold_start_verified": bool(aws_cold_diff == 0.0),
        "all_predictions_finite": bool(np.all(np.isfinite(aws_wide["tp07_pred"].to_numpy(dtype=np.float64)))),
    }

    g1_4, aws_breakdown_df = evaluate_g1_4_lto_and_aws(
        lto_panel_df,
        aws_pairs,
        aws_wide,
        lto_meta=lto_meta,
        aws_meta=aws_meta,
        station_meta=station_meta,
        draws=draws,
        seed=seed,
        check_exact_denominators=True,
    )

    # 8. Execute full AL-01..AL-06 Live Certification (including avail_time causality + live +9999C canaries)
    op_avail_df = load_operational_wide(
        data_root,
        init_cycles=GATE1_INIT_CYCLES,
        leads=GATE1_LEADS,
        include_d5=True,
        include_d7=True,
        include_d6=False,
        include_d8_detrended=True,
        include_tp06_d8_legacy=False,
        keep_avail_timestamps=True,
    )
    anti_leakage = evaluate_anti_leakage_certification(
        wide_v11=wide_v11,
        adapter=adapter,
        op_avail_df=op_avail_df,
        ablation_dir=ablation_dir,
        future_canary_t_cut=DEFAULT_FUTURE_CANARY_CUT_UTC,
        src_dirs=(PROJECT_ROOT / "src" / "tp07",),
        include_v10_full_hash=include_v10_full_hash,
        include_d1_d3=True,
        include_tp06=True,
    )

    # 9. Persist companion CSVs and locked prediction Parquets for independent E2E Tier-3 audit
    holdout_csv_path = _atomic_write_csv(holdout_per_station_df, out_dir / "holdout_per_station.csv")
    core_csv_path = _atomic_write_csv(core_split_df, out_dir / "core_split_breakdown.csv")
    h2h_csv_path = _atomic_write_csv(h2h_df, out_dir / "single_model_head_to_head.csv")
    aws_csv_path = _atomic_write_csv(aws_breakdown_df, out_dir / "research_aws_breakdown.csv")

    eval_rows_mask = (wide_v11["n_models_avail"] >= 3) & (
        wide_v11["split"].isin(["val", "test"])
        | ((wide_v11["split"] == "holdout_test") & (to_utc_ns(wide_v11["forecast_valid_time"]) >= pd.Timestamp("2025-07-15T00:00:00Z")))
    )
    locked_op_cols = [
        c
        for c in (
            "station_id",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "split",
            "is_tp_core",
            "is_holdout_9",
            "is_tibet",
            "n_models_avail",
            "observation_value",
            "tp07_pred",
            "tp07_cold",
            "tp07_prior",
            "V04",
            "V05",
            "fixed_cal",
            "adapt_lapse_step",
            "D000",
            "D100",
            "D101",
            "D111",
            *(f"fc_{code}" for code in TP06_MODEL_ORDER),
        )
        if c in wide_v11.columns
    ]
    locked_op_df = wide_v11.loc[eval_rows_mask, locked_op_cols].copy().reset_index(drop=True)
    for sk, arr in seed_preds_op.items():
        locked_op_df[f"tp07_seed_{sk}"] = np.asarray(arr, dtype=np.float64)[eval_rows_mask.to_numpy()]
    locked_op_pq = _atomic_write_parquet(locked_op_df, out_dir / "locked_predictions.parquet")

    lto_save_mask = (
        op_masks_full["lto_val_tibet_djf"]
        | op_masks_full["lto_test_tibet_all"]
        | op_masks_full["lto_test_tibet_win"]
    )
    lto_save_cols = [
        c
        for c in (
            "station_id",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "split",
            "n_models_avail",
            "observation_value",
            "lto_tp07_pred",
            "lto_fixed_cal_zero_hist",
            "adapt_lapse_step",
            "fc_AIFS",
            "fc_IFS",
            "fc_GFS",
        )
        if c in lto_panel_df.columns
    ]
    locked_lto_pq = _atomic_write_parquet(
        lto_panel_df.loc[lto_save_mask, lto_save_cols].reset_index(drop=True),
        out_dir / "locked_lto_predictions.parquet",
    )

    aws_pair_save_cols = [
        c
        for c in (
            "station_id",
            "model_name",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "init_cycle_utc",
            "station_elev_m",
            "dz_model_m",
            "observation_value",
            "forecast_value",
            "fix5_pred",
            "adapt_lapse_step",
            "tp07_pred",
            "tp07_cold",
        )
        if c in aws_pairs.columns
    ]
    locked_aws_pairs_pq = _atomic_write_parquet(
        aws_pairs[aws_pair_save_cols], out_dir / "locked_aws_pairs_predictions.parquet"
    )

    aws_slot_save_cols = [
        c
        for c in (
            "station_id",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "init_cycle_utc",
            "station_elev_m",
            "mean_dz_wmean",
            "n_models_avail",
            "observation_value",
            "raw_slot",
            "fix5_slot",
            "adapt_lapse_step",
            "tp07_pred",
            "tp07_cold",
            "tp07_prior",
        )
        if c in aws_wide.columns
    ]
    locked_aws_slots_pq = _atomic_write_parquet(
        aws_wide[aws_slot_save_cols], out_dir / "locked_aws_slots_predictions.parquet"
    )

    # 10. Assemble, validate self-consistency, and persist gate1_certificate.json + gate1_summary.md + SHA256SUMS
    load_root = adapter.load_dir or Path(model_dir).resolve()
    dh_manifest_path = load_root / "manifest.json"
    dh_bundle_sha = (
        json.loads(dh_manifest_path.read_text(encoding="utf-8")).get("bundle_sha256")
        if dh_manifest_path.is_file()
        else None
    )
    sums_path = Path(model_dir).resolve() / "SHA256SUMS"
    model_sums_sha = sha256_file(sums_path) if sums_path.is_file() else None

    frozen_model_summary = {
        "model_dir": adapter.manifest_info.get("model_dir", str(Path(model_dir).resolve())),
        "manifest_path": adapter.manifest_info.get("manifest_path"),
        "manifest_sha256": adapter.manifest_info.get("manifest_sha256"),
        "manifest_verified": adapter.manifest_info.get("manifest_verified", True),
        "manifest_verified_entries": adapter.manifest_info.get("manifest_verified_entries", 0),
        "bundle_sha256": adapter.manifest_info.get("bundle_sha256"),
        "dual_head_bundle_sha256": dh_bundle_sha,
        "model_sha256sums_digest": model_sums_sha,
        "file_count": adapter.manifest_info.get("file_count"),
        "total_bytes": adapter.manifest_info.get("total_bytes"),
        "files_sha256": adapter.manifest_info.get("files_sha256", {}),
        "n_seeds": len(seed_preds_op),
        "seeds": sorted(seed_preds_op.keys()),
        "active_blocks": active_blocks,
        "cold_start_feature_count": len(cold_feats),
        "cold_start_features": cold_feats,
        "hist_feature_count": len(hist_feats),
        "hist_features": hist_feats,
    }

    artifact_hashes = {
        p.name: sha256_file(p)
        for p in (
            holdout_csv_path,
            core_csv_path,
            h2h_csv_path,
            aws_csv_path,
            locked_op_pq,
            locked_lto_pq,
            locked_aws_pairs_pq,
            locked_aws_slots_pq,
        )
    }

    denominators_verified = {
        "operational": op_denoms,
        "research_aws": g1_4["research_aws"]["denominators_verified"],
    }

    cert = assemble_gate1_certificate(
        pure_cpu_env=cpu_info,
        frozen_model_info=frozen_model_summary,
        reload_determinism=reload_det,
        denominators_verified=denominators_verified,
        g1_1=g1_1,
        g1_2=g1_2,
        g1_3=g1_3,
        g1_4=g1_4,
        anti_leakage=anti_leakage,
        elapsed_seconds=time.monotonic() - t0,
        artifact_sha256=artifact_hashes,
    )

    self_errors = validate_certificate_self_consistency(cert, require_exact_denominators=True)
    if self_errors:
        raise AssertionError("Gate 1 certificate self-consistency check FAILED: " + "; ".join(self_errors))

    summary_md_path = _atomic_write_text(render_gate1_summary_md(cert), out_dir / "gate1_summary.md")
    cert["artifact_sha256"][summary_md_path.name] = sha256_file(summary_md_path)

    cert_path = _atomic_write_json(cert, out_dir / "gate1_certificate.json")
    all_out_files = [
        cert_path,
        summary_md_path,
        holdout_csv_path,
        core_csv_path,
        h2h_csv_path,
        aws_csv_path,
        locked_op_pq,
        locked_lto_pq,
        locked_aws_pairs_pq,
        locked_aws_slots_pq,
    ]
    write_sha256sums(out_dir, all_out_files, out_dir / "SHA256SUMS")
    return cert


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one-shot locked TP-Weather 0.7 Gate 1 four-fold benchmark & AL-01..AL-06 certification."
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_FROZEN_MODEL_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--baseline-tp06-dir", type=Path, default=BASELINE_TP06_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GATE1_OUT_DIR)
    parser.add_argument("--ablation-dir", type=Path, default=DEFAULT_ABLATION_DIR)
    parser.add_argument("--lto-model-dir", type=Path, default=None)
    parser.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--include-v10-full-hash", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    cert = run_locked_gate1_evaluation(
        model_dir=args.model_dir,
        data_root=args.data_root,
        baseline_tp06_dir=args.baseline_tp06_dir,
        output_dir=args.output_dir,
        ablation_dir=args.ablation_dir,
        lto_model_dir=args.lto_model_dir,
        draws=args.draws,
        seed=args.seed,
        include_v10_full_hash=args.include_v10_full_hash,
    )
    cert_path = Path(args.output_dir) / "gate1_certificate.json"
    print(
        json.dumps(
            {
                "gate1_all_pass": cert["gate1_all_pass"],
                "summary": cert["summary"],
                "frozen_model_bundle_sha256": cert["frozen_model"]["bundle_sha256"],
                "certificate_path": str(cert_path),
                "certificate_sha256": sha256_file(cert_path),
                "elapsed_seconds": cert["elapsed_seconds"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
