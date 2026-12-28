"""Automated Anti-Leakage & Contract Guard Suite (AL-01..AL-11 + pk_contract v1 slot_set_sha256).

Enforces:
- Explicit `forecast_valid_time < 2024-06-28T00:00:00Z` cutoff (`TRAIN_END_EXCLUSIVE`)
- `GLOBAL_GEO_PROXY_DENYLIST` (3 UTC sunrise/sunset longitude proxies)
- Non-vacuous anti-all-NaN guard on live `+9999 C` holdout & future perturbation canaries (fixes #88!)
- Fail-closed `SHA256SUMS` verification (missing/empty/incomplete manifest raises AssertionError!)
- Deterministic `pk_contract v1` `slot_set_sha256` computation (`JOINT_DESIGN_AUDIT.md` §7.2).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from tp08_t2m.constants import (
    COLD_START_HISTORY_REGEX,
    D8_OWN_HISTORY_21,
    D8_RAW_SPATIAL_3,
    FORBIDDEN_AGE_TS_REGEX,
    FORBIDDEN_COLD_START_FEATURES,
    FORBIDDEN_GLOBAL_FEATURES,
    FORBIDDEN_INIT_CYCLE_FEATURES,
    FORBIDDEN_NON_OP_REGEX,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    OPERATIONAL_STRICT,
    PURGE_MIN_HOURS_FULL,
    RESEARCH_AWS_30_IDS,
    UTC_LONGITUDE_PROXY_3,
)
from tp08_t2m.runtime import parse_sha256sums, sha256_file, to_utc_ns

TRAIN_END_EXCLUSIVE_UTC: pd.Timestamp = pd.Timestamp("2024-06-28T00:00:00Z")
GLOBAL_GEO_PROXY_DENYLIST: frozenset[str] = frozenset(UTC_LONGITUDE_PROXY_3)


class AntiLeakageError(AssertionError):
    """Raised when any AL-01..AL-11 invariant or live canary fails."""


@dataclass(frozen=True)
class AuditResult:
    invariant_id: str
    passed: bool
    checked_items: int
    violations: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise AntiLeakageError(
                f"[{self.invariant_id}] FAILED ({len(self.violations)} violations): "
                + "; ".join(self.violations[:6])
            )


def _extract_feature_names(features_or_booster: Iterable[str] | Any) -> list[str]:
    if hasattr(features_or_booster, "feature_name") and callable(features_or_booster.feature_name):
        return [str(f) for f in features_or_booster.feature_name()]
    if hasattr(features_or_booster, "booster_") and hasattr(features_or_booster.booster_, "feature_name"):
        return [str(f) for f in features_or_booster.booster_.feature_name()]
    if isinstance(features_or_booster, (str, bytes)):
        raise TypeError("Expected iterable of feature names or Booster, not single str")
    return [str(f) for f in features_or_booster]


def assert_no_holdout_or_aws_or_test(
    df: pd.DataFrame,
    *,
    label: str = "df",
    forbid_test_split: bool = False,
    max_valid_exclusive_utc: pd.Timestamp | str | None = None,
) -> None:
    if df.empty:
        raise ValueError(f"{label} is empty")
    scol = "station_id" if "station_id" in df.columns else "station"
    s = df[scol].astype(str)
    h9 = sorted(set(s.unique()) & set(HOLDOUT_9_IDS))
    if h9:
        raise AntiLeakageError(f"{label} contains HOLDOUT_9_IDS: {h9}")
    wmo5 = s.str.extract(r"(\d{5})")[0]
    h9_wmo = sorted(set(wmo5.dropna()) & set(HOLDOUT_9_WMOS))
    if h9_wmo:
        raise AntiLeakageError(f"{label} contains HOLDOUT_9_WMOS: {h9_wmo}")
    aws = sorted(set(s[s.isin(RESEARCH_AWS_30_IDS) | s.str.startswith("RES_")].unique()))
    if aws:
        raise AntiLeakageError(f"{label} contains Research AWS stations: {aws[:5]}")
    if "split" in df.columns:
        bad_set = {"holdout_test", "research_aws"}
        if forbid_test_split:
            bad_set.add("test")
        bad_sp = sorted(set(df["split"].astype(str).unique()) & bad_set)
        if bad_sp:
            raise AntiLeakageError(f"{label} contains forbidden splits: {bad_sp}")
    if max_valid_exclusive_utc is not None and "forecast_valid_time" in df.columns:
        lim = pd.Timestamp(max_valid_exclusive_utc)
        if lim.tzinfo is None:
            lim = lim.tz_localize("UTC")
        vmax = to_utc_ns(df["forecast_valid_time"]).max()
        if vmax >= lim:
            raise AntiLeakageError(f"{label} max valid {vmax} >= exclusive cutoff {lim}")


def check_al01_isolation(
    train_df: pd.DataFrame,
    *,
    val_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    train_end_exclusive: pd.Timestamp = TRAIN_END_EXCLUSIVE_UTC,
    min_train_to_val_purge_hours: float = 336.0,
    min_val_to_test_purge_hours: float = 288.0,
) -> AuditResult:
    violations: list[str] = []
    metrics: dict[str, Any] = {}
    checked = 0
    for name, frame in (("train_df", train_df), ("val_df", val_df)):
        if frame is None or frame.empty:
            continue
        checked += len(frame)
        try:
            assert_no_holdout_or_aws_or_test(frame, label=name, forbid_test_split=True)
        except AntiLeakageError as exc:
            violations.append(str(exc))

    if not train_df.empty and "forecast_valid_time" in train_df.columns:
        tr_max = to_utc_ns(train_df["forecast_valid_time"]).max()
        metrics["train_valid_max_utc"] = str(tr_max)
        if tr_max >= train_end_exclusive:
            violations.append(f"train max valid {tr_max} >= {train_end_exclusive}")
        if val_df is not None and not val_df.empty and "forecast_init_time" in val_df.columns:
            va_init_min = to_utc_ns(val_df["forecast_init_time"]).min()
            gap_h = float((va_init_min - tr_max).total_seconds() / 3600.0)
            metrics["gap_train_to_val_hours"] = round(gap_h, 3)
            if gap_h < float(min_train_to_val_purge_hours):
                violations.append(f"train->val purge gap {gap_h:.2f}h < {min_train_to_val_purge_hours:.2f}h")
        if (
            val_df is not None
            and not val_df.empty
            and test_df is not None
            and not test_df.empty
            and "forecast_valid_time" in val_df.columns
            and "forecast_init_time" in test_df.columns
        ):
            va_max = to_utc_ns(val_df["forecast_valid_time"]).max()
            te_min = to_utc_ns(test_df["forecast_init_time"]).min()
            gap_vt = float((te_min - va_max).total_seconds() / 3600.0)
            metrics["gap_val_to_test_hours"] = round(gap_vt, 3)
            if gap_vt < float(min_val_to_test_purge_hours):
                violations.append(f"val->test purge gap {gap_vt:.2f}h < {min_val_to_test_purge_hours:.2f}h")

    return AuditResult("AL-01", len(violations) == 0, checked, tuple(violations), metrics)


def _to_arrays(
    res: pd.DataFrame | np.ndarray | Mapping[str, np.ndarray],
    target_cols: Sequence[str] | None,
) -> dict[str, np.ndarray]:
    if isinstance(res, np.ndarray):
        return {"output": np.asarray(res, dtype=np.float64)}
    if isinstance(res, pd.DataFrame):
        cols = list(target_cols) if target_cols else [c for c in res.columns if pd.api.types.is_numeric_dtype(res[c])]
        return {c: pd.to_numeric(res[c], errors="coerce").to_numpy(dtype=np.float64) for c in cols}
    if isinstance(res, Mapping):
        cols = list(target_cols) if target_cols else list(res.keys())
        return {c: np.asarray(res[c], dtype=np.float64) for c in cols}
    raise TypeError(f"Unsupported output type {type(res)!r}")


def run_al02_holdout_canary(
    df: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], pd.DataFrame | np.ndarray | Mapping[str, np.ndarray]],
    *,
    target_cols: Sequence[str] | None = None,
    obs_col: str = "observation_value",
    delta_c: float = 9999.0,
) -> AuditResult:
    """AL-02a: Mutate `obs += +9999 C` on holdout-9 / RES_* rows; fail if any diff > 0 OR all-NaN vacuous."""
    stations = df["station_id"].astype(str)
    wmo5 = stations.str.extract(r"(\d{5})")[0]
    mut = (
        stations.isin(HOLDOUT_9_IDS)
        | wmo5.isin(HOLDOUT_9_WMOS)
        | stations.isin(RESEARCH_AWS_30_IDS)
        | stations.str.startswith("RES_")
    )
    if "split" in df.columns:
        mut = mut | df["split"].astype(str).isin(["holdout_test", "research_aws"])
    mut_arr = mut.to_numpy(dtype=bool)
    n_mut = int(mut_arr.sum())
    if n_mut == 0:
        return AuditResult("AL-02-holdout", False, 0, ("Canary vacuous: 0 holdout/AWS rows to mutate",))

    df_mut = df.copy(deep=True)
    df_mut.loc[mut_arr, obs_col] = pd.to_numeric(df_mut.loc[mut_arr, obs_col], errors="coerce") + float(delta_c)
    base_out = _to_arrays(compute_fn(df.copy(deep=True)), target_cols)
    mut_out = _to_arrays(compute_fn(df_mut), target_cols)

    violations: list[str] = []
    max_diffs: dict[str, float] = {}
    for col, a in sorted(base_out.items()):
        b = mut_out[col]
        fin = np.isfinite(a)
        if not np.any(fin):
            violations.append(f"{col}: vacuous all-NaN canary output rejected (fail-closed)")
            continue
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            violations.append(f"{col}: NaN mask diverged after holdout +9999C")
            continue
        d = float(np.max(np.abs(a[fin] - b[fin])))
        max_diffs[col] = d
        if d > 0.0:
            violations.append(f"{col}: holdout +9999C leaked max_abs_diff={d:.6g}")

    return AuditResult("AL-02-holdout", len(violations) == 0, n_mut, tuple(violations), {"max_abs_diff": max_diffs})


def run_al02_future_canary(
    df: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], pd.DataFrame | np.ndarray | Mapping[str, np.ndarray]],
    *,
    t_cut: str | pd.Timestamp,
    target_cols: Sequence[str] | None = None,
    obs_col: str = "observation_value",
    delta_c: float = 9999.0,
) -> AuditResult:
    """AL-02b: Mutate `obs += +9999 C` on `valid_time > t_cut`; fail if diff > 0 on `init <= t_cut` OR all-NaN."""
    cut = pd.Timestamp(t_cut)
    if cut.tzinfo is None:
        cut = cut.tz_localize("UTC")
    valid_ts = to_utc_ns(df["forecast_valid_time"])
    init_ts = to_utc_ns(df["forecast_init_time"])
    fut_mask = (valid_ts > cut).to_numpy(dtype=bool)
    eval_mask = (init_ts <= cut).to_numpy(dtype=bool)
    n_fut, n_eval = int(fut_mask.sum()), int(eval_mask.sum())
    if n_fut == 0 or n_eval == 0:
        return AuditResult("AL-02-future", False, 0, (f"Vacuous future canary at {cut}: fut={n_fut}, eval={n_eval}",))

    df_mut = df.copy(deep=True)
    df_mut.loc[fut_mask, obs_col] = pd.to_numeric(df_mut.loc[fut_mask, obs_col], errors="coerce") + float(delta_c)
    base_out = _to_arrays(compute_fn(df.copy(deep=True)), target_cols)
    mut_out = _to_arrays(compute_fn(df_mut), target_cols)

    violations: list[str] = []
    max_diffs: dict[str, float] = {}
    for col, a in sorted(base_out.items()):
        b = mut_out[col]
        a_sub = a[eval_mask] if a.shape[0] == len(eval_mask) else a
        b_sub = b[eval_mask] if b.shape[0] == len(eval_mask) else b
        fin = np.isfinite(a_sub)
        if not np.any(fin):
            violations.append(f"{col}: vacuous all-NaN future canary output rejected (fail-closed)")
            continue
        if not np.array_equal(np.isnan(a_sub), np.isnan(b_sub)):
            violations.append(f"{col}: NaN mask diverged after future +9999C")
            continue
        d = float(np.max(np.abs(a_sub[fin] - b_sub[fin])))
        max_diffs[col] = d
        if d > 0.0:
            violations.append(f"{col}: future +9999C leaked max_abs_diff={d:.6g}")

    return AuditResult(
        "AL-02-future",
        len(violations) == 0,
        n_eval,
        tuple(violations),
        {"t_cut_utc": str(cut), "future_rows": n_fut, "eval_rows": n_eval, "max_abs_diff": max_diffs},
    )


def check_al03_al04_features(
    features_or_booster: Iterable[str] | Any,
    *,
    head: str = "cold",
    forbid_utc_lon_proxies: bool = True,
    forbid_init_cycle: bool = True,
) -> AuditResult:
    feats = _extract_feature_names(features_or_booster)
    is_cold = head.strip().lower() in ("cold", "cold_start")
    violations: list[str] = []
    for f in feats:
        fl = f.lower()
        if f in FORBIDDEN_GLOBAL_FEATURES or fl in FORBIDDEN_GLOBAL_FEATURES:
            violations.append(f"Globally forbidden feature: {f!r}")
        if FORBIDDEN_AGE_TS_REGEX.search(f):
            violations.append(f"Forbidden age/timestamp feature: {f!r}")
        if FORBIDDEN_NON_OP_REGEX.search(f):
            violations.append(f"Forbidden non-operational feature: {f!r}")
        if f in D8_RAW_SPATIAL_3:
            violations.append(f"Forbidden raw spatial D8 feature: {f!r}")
        if forbid_utc_lon_proxies and (f in GLOBAL_GEO_PROXY_DENYLIST or fl in GLOBAL_GEO_PROXY_DENYLIST):
            violations.append(f"Forbidden GLOBAL_GEO_PROXY_DENYLIST feature: {f!r}")
        if forbid_init_cycle and (f in FORBIDDEN_INIT_CYCLE_FEATURES or fl in FORBIDDEN_INIT_CYCLE_FEATURES):
            violations.append(f"Forbidden init-cycle feature: {f!r}")
        if is_cold:
            if f in FORBIDDEN_COLD_START_FEATURES or fl in FORBIDDEN_COLD_START_FEATURES:
                violations.append(f"Forbidden cold-start feature: {f!r}")
            if f in D8_OWN_HISTORY_21:
                violations.append(f"Forbidden own-history D8 feature in cold head: {f!r}")
            if COLD_START_HISTORY_REGEX.search(f):
                violations.append(f"Forbidden history-derived feature in cold head: {f!r}")

    uniq = tuple(dict.fromkeys(violations))
    return AuditResult(f"AL-03/04-{head}", len(uniq) == 0, len(feats), uniq, {"n_features": len(feats)})


def check_al05_operational_frame(df: pd.DataFrame) -> AuditResult:
    violations: list[str] = []
    if "operational_tier" in df.columns:
        bad = df["operational_tier"].astype(str) != OPERATIONAL_STRICT
        if bool(bad.any()):
            violations.append(f"Non-op tier: {df.loc[bad, 'operational_tier'].unique().tolist()}")
    if "provenance_class" in df.columns:
        bad = pd.to_numeric(df["provenance_class"], errors="coerce") != 1
        if bool(bad.any()):
            violations.append("Non-Class-1 provenance_class detected")
    if "elevation_adjusted" in df.columns:
        if bool(df["elevation_adjusted"].fillna(False).astype(bool).any()):
            violations.append("elevation_adjusted=True detected")
    bad_cols = [c for c in df.columns if FORBIDDEN_NON_OP_REGEX.search(str(c))]
    if bad_cols:
        violations.append(f"Forbidden non-op columns: {bad_cols}")
    return AuditResult("AL-05", len(violations) == 0, len(df), tuple(violations))


def verify_sha256sums_fail_closed(root_dir: Path, required_files: Iterable[str]) -> AuditResult:
    """Fail-closed SHA256SUMS verifier: rejects missing, empty, incomplete, extra unhashed, or mismatched files."""
    root = Path(root_dir)
    sums_p = root / "SHA256SUMS"
    if not sums_p.is_file():
        return AuditResult("AL-11-SHA256", False, 0, (f"Missing SHA256SUMS in {root}",))
    entries = parse_sha256sums(sums_p)
    if not entries:
        return AuditResult("AL-11-SHA256", False, 0, (f"Empty SHA256SUMS in {root} (fail-closed)",))
    listed: dict[str, str] = {}
    violations: list[str] = []
    for exp, rel in entries:
        if rel in listed:
            violations.append(f"Duplicate SHA256SUMS entry for {rel!r} (fail-closed)")
        else:
            listed[rel] = exp
    for req in sorted(set(required_files)):
        if req not in listed:
            violations.append(f"Required artifact {req!r} missing from SHA256SUMS")
    # Reject any unhashed extra files on disk inside root_dir
    on_disk = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.relative_to(root).as_posix() != "SHA256SUMS"
    }
    extra = sorted(on_disk - set(listed.keys()))
    if extra:
        violations.append(f"Unhashed extra files on disk: {extra[:5]}")
    for rel, exp in sorted(listed.items()):
        fp = root / rel
        if not fp.is_file():
            violations.append(f"Listed file {rel!r} missing on disk")
            continue
        act = sha256_file(fp)
        if act != exp:
            violations.append(f"SHA256 mismatch on {rel!r}: {act} != {exp}")
    return AuditResult("AL-11-SHA256", len(violations) == 0, len(listed), tuple(violations))


def compute_pk_slot_set_sha256(df: pd.DataFrame) -> str:
    """Compute exact `pk_contract v1` `slot_set_sha256` per JOINT_DESIGN_AUDIT.md §7.2 (byte-exact with TP-0.9)."""
    if df.empty:
        return hashlib.sha256(b"").hexdigest()
    req = (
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
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise KeyError(f"Missing pk_contract v1 key columns for slot_set_sha256: {missing}")

    work = pd.DataFrame(
        {
            "station_id": df["station_id"].astype(str).to_numpy(),
            "forecast_init_time": to_utc_ns(df["forecast_init_time"]).astype("int64").to_numpy(),
            "forecast_valid_time": to_utc_ns(df["forecast_valid_time"]).astype("int64").to_numpy(),
            "forecast_lead_hours": pd.to_numeric(df["forecast_lead_hours"]).astype("int64").to_numpy(),
            "init_cycle_utc": pd.to_numeric(df["init_cycle_utc"]).astype("int64").to_numpy(),
            "target_var": df["target_var"].astype(str).to_numpy(),
            "rubric": df["rubric"].astype(str).to_numpy(),
            "eval_regime": df["eval_regime"].astype(str).to_numpy(),
            "availability_track": df["availability_track"].astype(str).to_numpy(),
            "history_policy": df["history_policy"].astype(str).to_numpy(),
        }
    )
    for col in ("history_policy", "availability_track"):
        if work[col].nunique() != 1:
            raise ValueError(f"Mixed {col} values in single slot_set_sha256 group")
    work = work.sort_values(list(req), kind="mergesort").reset_index(drop=True)
    payload = "\n".join("|".join(str(x) for x in row) for row in work.itertuples(index=False, name=None))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
