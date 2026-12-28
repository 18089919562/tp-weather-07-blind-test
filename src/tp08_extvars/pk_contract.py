"""Unified TP-0.8 <-> TP-0.9 Fair PK Contract (`pk_contract v1`), Fail-Closed SHA-256 & Conformal Quantiles.

Implements `JOINT_DESIGN_AUDIT.md §7` and addresses `#88` P1 fail-closed `SHA256SUMS` enforcement:
- `verify_bundle_sha256sums(root_dir)`: strictly fail-closed (missing, empty, 0-entry, malformed,
  or hash-mismatched `SHA256SUMS` ALWAYS raises `FileNotFoundError` / `ValueError`).
- `compute_pk_slot_set_sha256(df)`: exact §7.2 canonical slot hash sorted by
  `(station_id, forecast_init_time_ns, forecast_valid_time_ns, forecast_lead_hours, init_cycle_utc,
    target_var, rubric, eval_regime, availability_track, history_policy)` with ZERO float `obs_value` in hash.
- `OOFConformalQuantileCalibrator`: strictly `train_fit`-OOF-calibrated `(q10, q50, q90)` intervals
  guaranteeing `q10 <= q50 <= q90` (and `0 <= q10 <= q50 <= q90` for non-negative variables like wind).
- `build_pk_contract_frame(...)`: assembles exact §7.1 column schema with strict UTC-ns Arrow types.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.common.checksums import parse_sha256sums, sha256_file
from tp08_extvars.config import atomic_write_json, atomic_write_parquet, json_sanitize, to_utc_ns

PK_HASH_KEY_COLS: tuple[str, ...] = (
    "station_id",
    "forecast_init_time",
    "forecast_valid_time",
    "forecast_lead_hours",
    "init_cycle_utc",
    "target_var",
    "rubric",
    "eval_regime",
    "availability_track",
    "history_policy",
)

PK_CONTRACT_V1_COLS: tuple[str, ...] = (
    # Core PK & stratification metadata
    "station_id",
    "forecast_init_time",
    "forecast_valid_time",
    "forecast_lead_hours",
    "init_cycle_utc",
    "target_date_utc",
    "forecast_day",
    "target_var",
    "rubric",
    "split",
    "cohort",
    "eval_regime",
    "availability_track",
    "history_policy",
    "fold_id",
    "cutoff_utc",
    "slot_set_sha256",
    # Target & runtime status
    "obs_value",
    "obs_available_time",
    "obs_source",
    "obs_qc_flag",
    "n_eff",
    "n_models_avail",
    "eligible_mask",
    # Unified fair baselines
    "pred_raw_aifs",
    "pred_raw_ifs",
    "pred_raw_gfs",
    "pred_phys_fixed5",
    "pred_phys_adapt_step",
    "pred_tp07",
    "pred_tp07_r27",
    "pred_fair_cal_aifs_lag14",
    "pred_fair_cal_ifs_lag14",
    "pred_fair_cal_gfs_lag14",
    "pred_t4b_lag14",
    "pred_t4c_lag14",
    "pred_t4b_debias6h_lag14",
    "pred_fair_cal_aifs_lag0",
    "pred_fair_cal_ifs_lag0",
    "pred_fair_cal_gfs_lag0",
    "pred_t4b_lag0",
    "pred_t4c_lag0",
    "pred_t4b_debias6h_lag0",
    # Explicit compatible aliases for primary history_policy
    "pred_fair_cal_aifs",
    "pred_fair_cal_ifs",
    "pred_fair_cal_gfs",
    "pred_t4b_zero_ml",
    # Competing model predictions
    "pred_tp08",
    "pred_tp08_lag14",
    "pred_tp08_cold",
    "pred_tp08_q10",
    "pred_tp08_q90",
    "pred_tp08_p_ge6",
)


def verify_bundle_sha256sums(
    root_dir: Path | str,
    *,
    sums_filename: str = "SHA256SUMS",
    require_complete_dir: bool = True,
) -> dict[str, str]:
    """Strictly fail-closed `SHA256SUMS` verifier (addresses #88 P1 & #97 P0-05).

    Rejects:
    - Missing `SHA256SUMS` file
    - Empty or 0-entry `SHA256SUMS` file
    - Malformed lines or invalid hex digests
    - Any missing target file or SHA-256 mismatch
    - Duplicate entries or path traversal outside `root_dir`
    - When `require_complete_dir=True`, any unhashed extra file inside `root_dir`
    """
    root = Path(root_dir).resolve()
    sums_path = root / sums_filename
    if not sums_path.is_file():
        raise FileNotFoundError(f"Fail-closed SHA256 verification failed: missing {sums_path}")
    raw_text = sums_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError(f"Fail-closed SHA256 verification failed: empty {sums_path}")

    entries = parse_sha256sums(sums_path)
    if not entries:
        raise ValueError(f"Fail-closed SHA256 verification failed: 0 valid entries in {sums_path}")

    verified: dict[str, str] = {}
    for expected_sha, rel in entries:
        rel_clean = rel.lstrip("./")
        if not rel_clean or rel_clean in verified:
            raise ValueError(f"Invalid or duplicate SHA256SUMS entry: {rel!r}")
        if len(expected_sha) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in expected_sha):
            raise ValueError(f"Malformed SHA256 digest {expected_sha!r} for {rel_clean}")
        target = (root / rel_clean).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Path traversal blocked in SHA256SUMS: {rel!r}")
        if not target.is_file():
            raise FileNotFoundError(f"Missing hashed file in bundle: {target}")
        actual = sha256_file(target)
        if actual.lower() != expected_sha.lower():
            raise ValueError(f"SHA256 mismatch for {rel_clean}: actual={actual} != expected={expected_sha}")
        verified[rel_clean] = actual.lower()

    if require_complete_dir:
        actual_files = {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and p.resolve() != sums_path.resolve()
        }
        unhashed = sorted(actual_files - set(verified.keys()))
        if unhashed:
            raise ValueError(f"Fail-closed SHA256 directory completeness failed: unhashed files {unhashed[:5]}")
    return verified


def compute_pk_slot_set_sha256(df: pd.DataFrame) -> str:
    """Compute exact §7.2 `slot_set_sha256` (zero floating `obs_value` in hash)."""
    if len(df) == 0:
        return hashlib.sha256(b"").hexdigest()
    for c in PK_HASH_KEY_COLS:
        if c not in df.columns:
            raise KeyError(f"Missing required PK hash key column {c!r}")

    stns = df["station_id"].astype(str).to_numpy()
    init_ns = to_utc_ns(df["forecast_init_time"]).astype("int64").to_numpy()
    valid_ns = to_utc_ns(df["forecast_valid_time"]).astype("int64").to_numpy()
    leads = pd.to_numeric(df["forecast_lead_hours"], errors="raise").astype(np.int64).to_numpy()
    cycs = pd.to_numeric(df["init_cycle_utc"], errors="raise").astype(np.int64).to_numpy()
    tvars = df["target_var"].astype(str).to_numpy()
    rubs = df["rubric"].astype(str).to_numpy()
    regs = df["eval_regime"].astype(str).to_numpy()
    tracks = df["availability_track"].astype(str).to_numpy()
    hpols = df["history_policy"].astype(str).to_numpy()

    keys = list(
        zip(
            stns.tolist(),
            init_ns.tolist(),
            valid_ns.tolist(),
            leads.tolist(),
            cycs.tolist(),
            tvars.tolist(),
            rubs.tolist(),
            regs.tolist(),
            tracks.tolist(),
            hpols.tolist(),
        )
    )
    keys.sort()
    payload = "\n".join("|".join(str(x) for x in k) for k in keys).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass
class OOFConformalQuantileCalibrator:
    """Lightweight train-OOF residual quantile calibrator producing guaranteed `q10 <= q50 <= q90`."""

    non_negative: bool = False
    global_q10_offset: float = -1.5
    global_q90_offset: float = 1.5
    group_offsets: dict[str, tuple[float, float]] | None = None
    min_group_size: int = 80

    def fit(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        *,
        groups: Sequence[str] | np.ndarray | None = None,
    ) -> "OOFConformalQuantileCalibrator":
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        fin = np.isfinite(yt) & np.isfinite(yp)
        if not np.any(fin):
            raise ValueError("No finite OOF pairs for OOFConformalQuantileCalibrator.fit")
        res = yt[fin] - yp[fin]
        self.global_q10_offset = float(min(0.0, np.quantile(res, 0.10)))
        self.global_q90_offset = float(max(0.0, np.quantile(res, 0.90)))
        self.group_offsets = {}
        if groups is not None:
            g_arr = np.asarray(groups, dtype=object)[fin]
            for g_val in sorted(set(g_arr.tolist())):
                gm = g_arr == g_val
                if int(np.sum(gm)) >= self.min_group_size:
                    r_g = res[gm]
                    self.group_offsets[str(g_val)] = (
                        float(min(0.0, np.quantile(r_g, 0.10))),
                        float(max(0.0, np.quantile(r_g, 0.90))),
                    )
        return self

    def predict(
        self,
        y_pred: np.ndarray,
        *,
        groups: Sequence[str] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        yp = np.asarray(y_pred, dtype=np.float64)
        q50 = np.maximum(0.0, yp) if self.non_negative else yp.copy()
        lo_off = np.full(len(q50), float(self.global_q10_offset), dtype=np.float64)
        hi_off = np.full(len(q50), float(self.global_q90_offset), dtype=np.float64)
        if groups is not None and self.group_offsets:
            g_arr = np.asarray(groups, dtype=object)
            for g_val, (d10, d90) in self.group_offsets.items():
                gm = g_arr == g_val
                if np.any(gm):
                    lo_off[gm] = float(d10)
                    hi_off[gm] = float(d90)
        q10 = q50 + np.minimum(0.0, lo_off)
        q90 = q50 + np.maximum(0.0, hi_off)
        if self.non_negative:
            q10 = np.maximum(0.0, q10)
            q50 = np.maximum(0.0, q50)
            q90 = np.maximum(q50, q90)
        q10 = np.minimum(q10, q50)
        q90 = np.maximum(q90, q50)
        # Preserve NaN mask
        na = ~np.isfinite(yp)
        q10[na] = np.nan
        q50[na] = np.nan
        q90[na] = np.nan
        return q10, q50, q90

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize(
            {
                "non_negative": bool(self.non_negative),
                "global_q10_offset": float(self.global_q10_offset),
                "global_q90_offset": float(self.global_q90_offset),
                "group_offsets": {k: [float(v[0]), float(v[1])] for k, v in (self.group_offsets or {}).items()},
                "min_group_size": int(self.min_group_size),
            }
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OOFConformalQuantileCalibrator":
        raw_go = payload.get("group_offsets") or {}
        return cls(
            non_negative=bool(payload.get("non_negative", False)),
            global_q10_offset=float(payload["global_q10_offset"]),
            global_q90_offset=float(payload["global_q90_offset"]),
            group_offsets={str(k): (float(v[0]), float(v[1])) for k, v in raw_go.items()},
            min_group_size=int(payload.get("min_group_size", 80)),
        )


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    fin = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(fin):
        return float("nan")
    err = yt[fin] - yp[fin]
    return float(np.mean(np.maximum(tau * err, (tau - 1.0) * err)))


def interval_coverage_and_width(
    y_true: np.ndarray, q10: np.ndarray, q90: np.ndarray
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(q10, dtype=np.float64)
    hi = np.asarray(q90, dtype=np.float64)
    fin = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(fin):
        return {"picp_80": float("nan"), "mean_width_80": float("nan"), "n_violations": 0}
    return {
        "picp_80": float(np.mean((yt[fin] >= lo[fin]) & (yt[fin] <= hi[fin]))),
        "mean_width_80": float(np.mean(hi[fin] - lo[fin])),
        "n_violations": int(np.sum(lo[fin] > hi[fin])),
    }


def build_pk_contract_frame(
    base_df: pd.DataFrame,
    *,
    target_var: Literal["tmax", "tmin", "wind10m"],
    rubric: Literal["official", "synoptic4", "ext_12_168"],
    cohort: str,
    eval_regime: Literal["cold_loso", "warm_loso_prequential", "frozen_existing", "frozen_cold"],
    availability_track: Literal["archive_research", "operational_verified"] = "operational_verified",
    history_policy: Literal["causal_lag0", "causal_lag14"] = "causal_lag0",
    fold_id: str | None = None,
    cutoff_utc: pd.Timestamp | None = None,
    column_map: Mapping[str, Any],
) -> pd.DataFrame:
    """Build exact §7.1 `pk_contract v1` DataFrame with canonical `slot_set_sha256`."""
    n = len(base_df)
    out = pd.DataFrame(index=base_df.index)

    out["station_id"] = base_df["station_id"].astype(str)
    out["forecast_init_time"] = to_utc_ns(base_df["forecast_init_time"])
    valid_col = "obs_valid_end_utc" if "obs_valid_end_utc" in base_df.columns else "forecast_valid_time"
    out["forecast_valid_time"] = to_utc_ns(base_df[valid_col])
    lead_col = "lead_h_end" if "lead_h_end" in base_df.columns else "forecast_lead_hours"
    out["forecast_lead_hours"] = pd.to_numeric(base_df[lead_col], errors="coerce").astype("int16")
    out["init_cycle_utc"] = pd.to_numeric(base_df["init_cycle_utc"], errors="coerce").astype("int8")

    if "target_date_utc" in base_df.columns:
        out["target_date_utc"] = to_utc_ns(base_df["target_date_utc"]).dt.strftime("%Y-%m-%d")
    else:
        out["target_date_utc"] = pd.Series([None] * n, index=base_df.index, dtype="object")
    if "forecast_day" in base_df.columns:
        out["forecast_day"] = pd.to_numeric(base_df["forecast_day"], errors="coerce").astype("Int8")
    else:
        out["forecast_day"] = pd.Series([pd.NA] * n, index=base_df.index, dtype="Int8")

    out["target_var"] = str(target_var)
    out["rubric"] = str(rubric)
    out["split"] = base_df["split"].astype(str)
    out["cohort"] = str(cohort)
    out["eval_regime"] = str(eval_regime)
    out["availability_track"] = str(availability_track)
    out["history_policy"] = str(history_policy)
    out["fold_id"] = pd.Series([fold_id] * n, index=base_df.index, dtype="object")
    out["cutoff_utc"] = to_utc_ns(pd.Series([cutoff_utc] * n, index=base_df.index)) if cutoff_utc is not None else out["forecast_init_time"]

    # Populate mapped numeric/metadata fields with clean NaN defaults
    for col in PK_CONTRACT_V1_COLS:
        if col in out.columns or col == "slot_set_sha256":
            continue
        if col in column_map and column_map[col] is not None:
            val = column_map[col]
            if col in ("obs_available_time",):
                out[col] = to_utc_ns(pd.Series(val, index=base_df.index))
            elif col in ("obs_source", "obs_qc_flag"):
                out[col] = pd.Series(val, index=base_df.index).astype(str)
            elif col == "eligible_mask":
                out[col] = np.asarray(val, dtype=bool)
            else:
                out[col] = np.asarray(val, dtype=np.float64)
        else:
            if col == "obs_available_time":
                out[col] = out["forecast_valid_time"]
            elif col in ("obs_source", "obs_qc_flag"):
                out[col] = pd.Series([""] * n, index=base_df.index, dtype="object")
            elif col == "eligible_mask":
                out[col] = np.ones(n, dtype=bool)
            else:
                out[col] = np.full(n, np.nan, dtype=np.float64)

    # Populate compatible primary aliases automatically if omitted
    sfx = "lag0" if history_policy == "causal_lag0" else "lag14"
    for alias, src in (
        ("pred_fair_cal_aifs", f"pred_fair_cal_aifs_{sfx}"),
        ("pred_fair_cal_ifs", f"pred_fair_cal_ifs_{sfx}"),
        ("pred_fair_cal_gfs", f"pred_fair_cal_gfs_{sfx}"),
        ("pred_t4b_zero_ml", f"pred_t4b_debias6h_{sfx}" if (rubric == "official" and np.isfinite(out[f"pred_t4b_debias6h_{sfx}"]).any()) else f"pred_t4b_{sfx}"),
    ):
        if np.all(np.isnan(out[alias].to_numpy(dtype=np.float64))) and np.any(np.isfinite(out[src].to_numpy(dtype=np.float64))):
            out[alias] = out[src]

    out["slot_set_sha256"] = compute_pk_slot_set_sha256(out)
    return out[list(PK_CONTRACT_V1_COLS)].reset_index(drop=True)


__all__ = [
    "OOFConformalQuantileCalibrator",
    "PK_CONTRACT_V1_COLS",
    "PK_HASH_KEY_COLS",
    "build_pk_contract_frame",
    "compute_pk_slot_set_sha256",
    "interval_coverage_and_width",
    "pinball_loss",
    "verify_bundle_sha256sums",
]
