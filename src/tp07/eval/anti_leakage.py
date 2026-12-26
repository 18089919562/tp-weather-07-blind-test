"""Automated Anti-Leakage, Live Perturbation Canary & Governance Verification Suite (AL-01..AL-06)."""

from __future__ import annotations

import re
import tokenize
from dataclasses import asdict, dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.common.checksums import verify_all_readonly_inputs
from tp07.common.constants import (
    DEFAULT_D1_D3_ROOT,
    DEFAULT_STAGING_ROOT,
    DEFAULT_TP06_ROOT,
    DEFAULT_V11_ROOT,
    FORBIDDEN_AGE_TS_REGEX,
    FORBIDDEN_COLD_START_FEATURES,
    FORBIDDEN_GLOBAL_FEATURES,
    FORBIDDEN_NON_OP_REGEX,
    HOLDOUT_9_IDS,
    HOLDOUT_9_WMOS,
    OP_FRESHNESS_W_10,
    OP_STRICT_TOLERANCES_HOURS,
    OPERATIONAL_STRICT,
    PURGE_MIN_HOURS_FULL,
    RESEARCH_AWS_30_IDS,
    TRAIN_VALID_MAX_UTC,
    WORKSPACE_PARENT,
)
from tp07.common.runtime import assert_cpu_only_env, to_utc_ns
from tp07.data.research_aws import verify_all_avail_columns

_GOVERNANCE_ONLY_FILES: frozenset[str] = frozenset(
    {"constants.py", "checksums.py", "anti_leakage.py"}
)
_SRC_FORBIDDEN_RE = re.compile(r"(?i)(?:research_candidate_dataset|arco[-_]?era5|\bera[-_]?5\b)")
_SRC_LOAD_FORBIDDEN_RE = re.compile(
    r"(?i)(?:read_parquet|read_table|ParquetFile|read_csv|open)\s*\([^)]*(?:research_candidate_dataset|era5)"
)
_FORBIDDEN_GOVERNANCE_COHORTS: frozenset[str] = frozenset(
    {"holdout_core", "winter_holdout", "holdout_test", "research_aws", "aws_all", "aws_g1"}
)


class AntiLeakageError(AssertionError):
    """Raised when any AL-01..AL-06 anti-leakage invariant or live canary fails."""


@dataclass(frozen=True)
class AuditResult:
    """Structured result for a single AL-01..AL-06 anti-leakage check."""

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
                + "; ".join(self.violations[:5])
            )


def _extract_feature_names(features_or_booster: Iterable[str] | Any) -> list[str]:
    """Extract feature names from an iterable of strings, LightGBM Booster, or sklearn estimator."""
    if hasattr(features_or_booster, "feature_name") and callable(features_or_booster.feature_name):
        return [str(f) for f in features_or_booster.feature_name()]
    if hasattr(features_or_booster, "booster_") and hasattr(features_or_booster.booster_, "feature_name"):
        return [str(f) for f in features_or_booster.booster_.feature_name()]
    if hasattr(features_or_booster, "feature_names_in_"):
        return [str(f) for f in features_or_booster.feature_names_in_]
    if isinstance(features_or_booster, (str, bytes)):
        raise TypeError("Pass an iterable of feature names or a LightGBM Booster, not a single str")
    return [str(f) for f in features_or_booster]


def _extract_output_arrays(
    res: pd.DataFrame | np.ndarray | Mapping[str, np.ndarray],
    target_cols: Sequence[str] | None,
) -> dict[str, np.ndarray]:
    if isinstance(res, np.ndarray):
        return {"output": np.asarray(res, dtype=np.float64)}
    if isinstance(res, pd.DataFrame):
        cols = (
            list(target_cols)
            if target_cols is not None
            else [c for c in res.columns if pd.api.types.is_numeric_dtype(res[c])]
        )
        return {c: pd.to_numeric(res[c], errors="coerce").to_numpy(dtype=np.float64) for c in cols}
    if isinstance(res, Mapping):
        cols = list(target_cols) if target_cols is not None else list(res.keys())
        return {c: np.asarray(res[c], dtype=np.float64) for c in cols}
    raise TypeError(f"Unsupported compute_fn return type: {type(res)!r}")


# ---------------------------------------------------------------------------
# AL-01: Holdout-9 & 30 Research AWS Isolation + Temporal Purge & Governance
# ---------------------------------------------------------------------------
def check_al01_holdout_and_aws_isolation(
    train_df: pd.DataFrame,
    *,
    val_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    station_col: str = "station_id",
    valid_col: str = "forecast_valid_time",
    init_col: str = "forecast_init_time",
    max_train_valid_utc: str = TRAIN_VALID_MAX_UTC,
    min_purge_hours: float = PURGE_MIN_HOURS_FULL,
    governance_log: Mapping[str, Any] | None = None,
) -> AuditResult:
    """Verify zero holdout-9 / Research AWS leakage into train/val, purge gaps, and group atomicity."""
    violations: list[str] = []
    checked = 0
    metrics: dict[str, Any] = {}

    def _check_no_locked_stations(df: pd.DataFrame, label: str) -> None:
        nonlocal checked
        if df.empty:
            return
        checked += len(df)
        s = df[station_col].astype(str)
        h9_exact = s[s.isin(HOLDOUT_9_IDS)].unique().tolist()
        if h9_exact:
            violations.append(f"{label} contains HOLDOUT_9_IDS: {h9_exact}")
        wmo5 = s.str.extract(r"(\d{5})")[0]
        h9_wmo = sorted(set(wmo5.dropna()) & set(HOLDOUT_9_WMOS))
        if h9_wmo:
            violations.append(f"{label} contains HOLDOUT_9_WMOS: {h9_wmo}")
        aws_exact = s[s.isin(RESEARCH_AWS_30_IDS) | s.str.startswith("RES_")].unique().tolist()
        if aws_exact:
            violations.append(f"{label} contains Research AWS stations: {aws_exact[:5]}")
        if "split" in df.columns:
            bad_sp = df["split"].astype(str).isin(["holdout_test", "research_aws"])
            if bool(bad_sp.any()):
                violations.append(
                    f"{label} contains forbidden split values: {df.loc[bad_sp, 'split'].unique().tolist()}"
                )

    _check_no_locked_stations(train_df, "train_df")
    if val_df is not None:
        _check_no_locked_stations(val_df, "val_df")

    if not train_df.empty and valid_col in train_df.columns:
        tr_valid = to_utc_ns(train_df[valid_col])
        tr_max = tr_valid.max()
        metrics["train_valid_max_utc"] = str(tr_max)
        if tr_max > pd.Timestamp(max_train_valid_utc):
            violations.append(
                f"train_df max valid {tr_max} exceeds max_train_valid_utc {max_train_valid_utc}"
            )
        if val_df is not None and not val_df.empty and init_col in val_df.columns:
            va_init_min = to_utc_ns(val_df[init_col]).min()
            gap_tv_h = float((va_init_min - tr_max).total_seconds() / 3600.0)
            metrics["gap_train_to_val_hours"] = round(gap_tv_h, 3)
            if gap_tv_h < float(min_purge_hours):
                violations.append(
                    f"train->val purge gap {gap_tv_h:.2f}h < {min_purge_hours:.2f}h"
                )
        if (
            val_df is not None
            and not val_df.empty
            and test_df is not None
            and not test_df.empty
            and valid_col in val_df.columns
            and init_col in test_df.columns
        ):
            va_valid_max = to_utc_ns(val_df[valid_col]).max()
            te_init_min = to_utc_ns(test_df[init_col]).min()
            gap_vt_h = float((te_init_min - va_valid_max).total_seconds() / 3600.0)
            metrics["gap_val_to_test_hours"] = round(gap_vt_h, 3)
            if gap_vt_h < float(min_purge_hours):
                violations.append(
                    f"val->test purge gap {gap_vt_h:.2f}h < {min_purge_hours:.2f}h"
                )

    # target_group_id split atomicity across provided frames
    frames = [f for f in (train_df, val_df, test_df) if f is not None and not f.empty]
    if frames and all("target_group_id" in f.columns and "split" in f.columns for f in frames):
        comb = pd.concat([f[["target_group_id", "split"]] for f in frames], ignore_index=True)
        max_sp = int(comb.groupby("target_group_id")["split"].nunique().max())
        metrics["max_splits_per_target_group"] = max_sp
        if max_sp > 1:
            violations.append(f"target_group_id split atomicity broken (max splits={max_sp})")

    # Governance log check: selection / ablation cohorts must NEVER reference holdout or AWS
    if governance_log is not None:
        checked += 1

        def _walk(obj: Any, path: str = "") -> None:
            if isinstance(obj, Mapping):
                for k, v in obj.items():
                    ks = str(k).lower()
                    if ks in _FORBIDDEN_GOVERNANCE_COHORTS:
                        violations.append(f"governance_log references forbidden cohort key {path}.{k}")
                    _walk(v, f"{path}.{k}")
            elif isinstance(obj, (list, tuple, set)):
                for i, item in enumerate(obj):
                    _walk(item, f"{path}[{i}]")
            elif isinstance(obj, str):
                if obj.strip().lower() in _FORBIDDEN_GOVERNANCE_COHORTS:
                    violations.append(f"governance_log references forbidden cohort value {obj!r} at {path}")

        _walk(governance_log, "governance_log")

    return AuditResult(
        invariant_id="AL-01",
        passed=len(violations) == 0,
        checked_items=checked,
        violations=tuple(violations),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# AL-02: Live +9999 C Holdout & Future Perturbation Canaries + v1.1 Causality
# ---------------------------------------------------------------------------
def run_al02_holdout_perturbation_canary(
    df: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], pd.DataFrame | np.ndarray | Mapping[str, np.ndarray]],
    *,
    target_cols: Sequence[str] | None = None,
    obs_col: str = "observation_value",
    station_col: str = "station_id",
    delta_c: float = 9999.0,
    evaluate_mask: np.ndarray | None = None,
) -> AuditResult:
    """Mutate `obs_col += +9999 C` on all holdout-9 (and RES_*) rows and assert `max_abs_diff == 0.0`."""
    stations = df[station_col].astype(str)
    wmo5 = stations.str.extract(r"(\d{5})")[0]
    mut_mask = (
        stations.isin(HOLDOUT_9_IDS)
        | wmo5.isin(HOLDOUT_9_WMOS)
        | stations.isin(RESEARCH_AWS_30_IDS)
        | stations.str.startswith("RES_")
    )
    if "split" in df.columns:
        mut_mask = mut_mask | df["split"].astype(str).isin(["holdout_test", "research_aws"])
    mut_arr = mut_mask.to_numpy(dtype=bool)
    n_mut = int(mut_arr.sum())
    if n_mut == 0:
        return AuditResult(
            invariant_id="AL-02-holdout-canary",
            passed=False,
            checked_items=0,
            violations=("Canary vacuous: 0 holdout-9 or RES_* rows found to mutate!",),
        )

    df_base = df.copy(deep=True)
    df_mut = df.copy(deep=True)
    df_mut.loc[mut_arr, obs_col] = pd.to_numeric(df_mut.loc[mut_arr, obs_col], errors="coerce") + float(delta_c)

    out_base = _extract_output_arrays(compute_fn(df_base), target_cols)
    out_mut = _extract_output_arrays(compute_fn(df_mut), target_cols)

    violations: list[str] = []
    max_diffs: dict[str, float] = {}
    eval_m = np.ones(len(df), dtype=bool) if evaluate_mask is None else np.asarray(evaluate_mask, dtype=bool)

    for col in sorted(out_base.keys()):
        if col not in out_mut:
            violations.append(f"Output column {col!r} missing after perturbation")
            continue
        a = out_base[col]
        b = out_mut[col]
        if a.shape != b.shape:
            violations.append(f"Shape mismatch on {col}: {a.shape} != {b.shape}")
            continue
        if a.shape[0] == len(eval_m):
            a_sub = a[eval_m]
            b_sub = b[eval_m]
        else:
            a_sub = a
            b_sub = b
        nan_a = np.isnan(a_sub)
        nan_b = np.isnan(b_sub)
        if not np.array_equal(nan_a, nan_b):
            n_nan_diff = int((nan_a != nan_b).sum())
            violations.append(f"{col}: NaN mask diverged on {n_nan_diff} entries after holdout +9999C")
        both_fin = (~nan_a) & (~nan_b)
        diff = float(np.max(np.abs(a_sub[both_fin] - b_sub[both_fin]))) if np.any(both_fin) else 0.0
        max_diffs[col] = diff
        if diff > 0.0:
            violations.append(f"{col}: holdout +9999C canary leaked max_abs_diff={diff:.6g} > 0.0")

    return AuditResult(
        invariant_id="AL-02-holdout-canary",
        passed=len(violations) == 0,
        checked_items=n_mut,
        violations=tuple(violations),
        metrics={"mutated_rows": n_mut, "max_abs_diff_by_col": max_diffs},
    )


def run_al02_future_perturbation_canary(
    df: pd.DataFrame,
    compute_fn: Callable[[pd.DataFrame], pd.DataFrame | np.ndarray | Mapping[str, np.ndarray]],
    *,
    t_cut: str | pd.Timestamp,
    target_cols: Sequence[str] | None = None,
    obs_col: str = "observation_value",
    init_col: str = "forecast_init_time",
    valid_col: str = "forecast_valid_time",
    delta_c: float = 9999.0,
) -> AuditResult:
    """Mutate `obs_col += +9999 C` on all `valid_time > t_cut` and assert `max_abs_diff == 0.0` on `init <= t_cut`."""
    cut_ts = pd.Timestamp(t_cut)
    if cut_ts.tzinfo is None:
        cut_ts = cut_ts.tz_localize("UTC")

    valid_ts = to_utc_ns(df[valid_col])
    init_ts = to_utc_ns(df[init_col])
    future_mask = (valid_ts > cut_ts).to_numpy(dtype=bool)
    eval_mask = (init_ts <= cut_ts).to_numpy(dtype=bool)

    n_fut = int(future_mask.sum())
    n_eval = int(eval_mask.sum())
    if n_fut == 0 or n_eval == 0:
        return AuditResult(
            invariant_id="AL-02-future-canary",
            passed=False,
            checked_items=0,
            violations=(
                f"Canary vacuous at t_cut={cut_ts}: future_rows={n_fut}, eval_rows(init<=t_cut)={n_eval}",
            ),
        )

    df_base = df.copy(deep=True)
    df_mut = df.copy(deep=True)
    df_mut.loc[future_mask, obs_col] = (
        pd.to_numeric(df_mut.loc[future_mask, obs_col], errors="coerce") + float(delta_c)
    )

    out_base = _extract_output_arrays(compute_fn(df_base), target_cols)
    out_mut = _extract_output_arrays(compute_fn(df_mut), target_cols)

    violations: list[str] = []
    max_diffs: dict[str, float] = {}
    for col in sorted(out_base.keys()):
        if col not in out_mut:
            violations.append(f"Output column {col!r} missing after future perturbation")
            continue
        a = out_base[col]
        b = out_mut[col]
        if a.shape != b.shape:
            violations.append(f"Shape mismatch on {col}: {a.shape} != {b.shape}")
            continue
        a_sub = a[eval_mask] if a.shape[0] == len(eval_mask) else a
        b_sub = b[eval_mask] if b.shape[0] == len(eval_mask) else b
        nan_a = np.isnan(a_sub)
        nan_b = np.isnan(b_sub)
        if not np.array_equal(nan_a, nan_b):
            n_nan_diff = int((nan_a != nan_b).sum())
            violations.append(f"{col}: NaN mask diverged on {n_nan_diff} entries after future +9999C")
        both_fin = (~nan_a) & (~nan_b)
        diff = float(np.max(np.abs(a_sub[both_fin] - b_sub[both_fin]))) if np.any(both_fin) else 0.0
        max_diffs[col] = diff
        if diff > 0.0:
            violations.append(f"{col}: future +9999C canary leaked max_abs_diff={diff:.6g} > 0.0")

    return AuditResult(
        invariant_id="AL-02-future-canary",
        passed=len(violations) == 0,
        checked_items=n_eval,
        violations=tuple(violations),
        metrics={"t_cut_utc": str(cut_ts), "future_rows": n_fut, "eval_rows": n_eval, "max_abs_diff_by_col": max_diffs},
    )


def check_al02_v11_table_causality(op_df: pd.DataFrame) -> AuditResult:
    """Verify `d5_lst_night_minus_t2m_c` is 100% NaN on holdout_test and all `*_avail_time_utc` obey bounds."""
    violations: list[str] = []
    metrics: dict[str, Any] = {}
    checked = 0

    if "d5_lst_night_minus_t2m_c" in op_df.columns and "split" in op_df.columns:
        h_mask = op_df["split"].astype(str) == "holdout_test"
        checked += int(h_mask.sum())
        n_non_null = int(op_df.loc[h_mask, "d5_lst_night_minus_t2m_c"].notna().sum())
        metrics["holdout_d5_lst_night_minus_t2m_non_null"] = n_non_null
        if n_non_null > 0:
            violations.append(
                f"d5_lst_night_minus_t2m_c has {n_non_null} non-null rows on holdout_test!"
            )

    avail_present = [c for c in OP_STRICT_TOLERANCES_HOURS if c in op_df.columns]
    if avail_present:
        checked += len(avail_present) * len(op_df)
        try:
            avail_stats = verify_all_avail_columns(op_df, OP_STRICT_TOLERANCES_HOURS)
            metrics["avail_columns_verified"] = len(avail_stats)
        except AssertionError as exc:
            violations.append(str(exc))

    return AuditResult(
        invariant_id="AL-02-v11-causality",
        passed=len(violations) == 0,
        checked_items=checked,
        violations=tuple(violations),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# AL-03 & AL-04: Cold-Start Feature Denylist & Global Age / Timestamp Ban
# ---------------------------------------------------------------------------
def check_al03_cold_start_features(features_or_booster: Iterable[str] | Any) -> AuditResult:
    """Validate Cold-Start Head feature list or LightGBM Booster against hard denylist & regexes."""
    feats = _extract_feature_names(features_or_booster)
    violations: list[str] = []
    for f in feats:
        fl = f.lower()
        if f in FORBIDDEN_COLD_START_FEATURES or fl in FORBIDDEN_COLD_START_FEATURES:
            violations.append(f"Forbidden cold-start feature: {f!r}")
        if FORBIDDEN_AGE_TS_REGEX.search(f):
            violations.append(f"Forbidden age/timestamp feature in cold-start head: {f!r}")
        if FORBIDDEN_NON_OP_REGEX.search(f):
            violations.append(f"Forbidden non-operational feature in cold-start head: {f!r}")

    return AuditResult(
        invariant_id="AL-03",
        passed=len(violations) == 0,
        checked_items=len(feats),
        violations=tuple(violations),
        metrics={"n_features": len(feats)},
    )


def check_al04_global_age_and_timestamp_ban(
    features_or_booster: Iterable[str] | Any,
    *,
    df: pd.DataFrame | None = None,
) -> AuditResult:
    """Validate global feature ban (age, timestamps, 3 raw spatial D8 cols) and `[0, 1]` freshness weights."""
    feats = _extract_feature_names(features_or_booster)
    violations: list[str] = []
    checked = len(feats)

    for f in feats:
        fl = f.lower()
        if f in FORBIDDEN_GLOBAL_FEATURES or fl in FORBIDDEN_GLOBAL_FEATURES:
            violations.append(f"Globally forbidden feature: {f!r}")
        if FORBIDDEN_AGE_TS_REGEX.search(f):
            violations.append(f"Forbidden age/timestamp pattern matched: {f!r}")

    freshness_checked: list[str] = []
    if df is not None:
        f_cols = [c for c in df.columns if c in OP_FRESHNESS_W_10 or c.endswith("_freshness_w")]
        for col in sorted(set(f_cols)):
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            checked += len(arr)
            freshness_checked.append(col)
            n_bad = int((~np.isfinite(arr)).sum())
            if n_bad > 0:
                violations.append(f"{col}: {n_bad} NaN/Inf values (must be finite in [0, 1])")
            else:
                if len(arr) > 0:
                    vmin = float(np.min(arr))
                    vmax = float(np.max(arr))
                    if vmin < -1e-6 or vmax > 1.0 + 1e-6:
                        violations.append(
                            f"{col}: values out of [0, 1] range (min={vmin:.6g}, max={vmax:.6g})"
                        )

    return AuditResult(
        invariant_id="AL-04",
        passed=len(violations) == 0,
        checked_items=checked,
        violations=tuple(violations),
        metrics={"n_features": len(feats), "freshness_cols_checked": freshness_checked},
    )


# ---------------------------------------------------------------------------
# AL-05: Zero ERA5 / Research Candidate Contamination (DataFrame + Code Scan)
# ---------------------------------------------------------------------------
def _strip_comments_and_docstrings(source: str) -> str:
    """Strip Python comments and standalone docstrings to scan executable code cleanly."""
    out_tokens: list[str] = []
    prev_toktype = tokenize.INDENT
    try:
        toks = tokenize.generate_tokens(StringIO(source).readline)
        for tok_type, tok_str, _, _, _ in toks:
            if tok_type == tokenize.COMMENT:
                continue
            if tok_type == tokenize.STRING and prev_toktype in (
                tokenize.INDENT,
                tokenize.NEWLINE,
                tokenize.NL,
                tokenize.ENCODING,
            ):
                # Module/class/function docstring literal
                continue
            out_tokens.append(tok_str)
            if tok_type not in (tokenize.NL, tokenize.NEWLINE):
                prev_toktype = tok_type
    except tokenize.TokenError:
        return source
    return " ".join(out_tokens)


def check_al05_zero_era5_and_research(
    df: pd.DataFrame | None = None,
    *,
    src_dirs: Sequence[Path] | None = None,
) -> AuditResult:
    """Verify zero ERA5 / research_candidate / Class-2 contamination in DataFrames and source code."""
    violations: list[str] = []
    checked = 0
    metrics: dict[str, Any] = {}

    if df is not None:
        checked += len(df)
        if "operational_tier" in df.columns:
            bad = df["operational_tier"].astype(str) != OPERATIONAL_STRICT
            if bool(bad.any()):
                violations.append(
                    f"Non-operational tier values: {df.loc[bad, 'operational_tier'].unique().tolist()}"
                )
        if "provenance_class" in df.columns:
            bad = pd.to_numeric(df["provenance_class"], errors="coerce") != 1
            if bool(bad.any()):
                violations.append(
                    f"Non-Class-1 provenance_class values: {df.loc[bad, 'provenance_class'].unique().tolist()}"
                )
        if "elevation_adjusted" in df.columns:
            bad = df["elevation_adjusted"].fillna(False).astype(bool)
            if bool(bad.any()):
                violations.append(f"Found {int(bad.sum())} elevation_adjusted=True rows")

        bad_cols = [c for c in df.columns if FORBIDDEN_NON_OP_REGEX.search(str(c))]
        if bad_cols:
            violations.append(f"Forbidden non-operational columns: {bad_cols}")

        for vcol in ("source", "model_name", "model_version"):
            if vcol in df.columns:
                uniq = df[vcol].dropna().astype(str).unique().tolist()
                bad_v = [v for v in uniq if FORBIDDEN_NON_OP_REGEX.search(v)]
                if bad_v:
                    violations.append(f"Forbidden non-operational {vcol} values: {bad_v}")

    files_scanned = 0
    if src_dirs is not None:
        for sdir in src_dirs:
            dpath = Path(sdir)
            if not dpath.is_dir():
                continue
            for py_file in sorted(dpath.rglob("*.py")):
                files_scanned += 1
                checked += 1
                text = py_file.read_text(encoding="utf-8")
                code_only = _strip_comments_and_docstrings(text)
                if py_file.name in _GOVERNANCE_ONLY_FILES:
                    # Governance/manifest modules define regex patterns & verify checksums;
                    # forbid only actual dataset loading of research_candidate / ERA5.
                    if _SRC_LOAD_FORBIDDEN_RE.search(code_only):
                        violations.append(
                            f"Governance file {py_file} attempts to load forbidden research/ERA5 dataset"
                        )
                else:
                    m = _SRC_FORBIDDEN_RE.search(code_only)
                    if m:
                        violations.append(
                            f"Source file {py_file} contains forbidden non-operational reference {m.group(0)!r}"
                        )
    metrics["py_files_scanned"] = files_scanned

    return AuditResult(
        invariant_id="AL-05",
        passed=len(violations) == 0,
        checked_items=checked,
        violations=tuple(violations),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# AL-06: Pure-CPU Runtime & Read-Only SHA-256 Immutability
# ---------------------------------------------------------------------------
def check_al06_cpu_and_readonly_immutability(
    *,
    include_v10_full_hash: bool = False,
    include_d1_d3: bool = True,
    include_tp06: bool = True,
    v11_root: Path = DEFAULT_V11_ROOT,
    staging_root: Path = DEFAULT_STAGING_ROOT,
    d13_root: Path = DEFAULT_D1_D3_ROOT,
    tp06_root: Path = DEFAULT_TP06_ROOT,
    workspace_parent: Path = WORKSPACE_PARENT,
) -> AuditResult:
    """Verify pure-CPU runtime environment AND exact SHA-256 + read-only permissions on all frozen inputs."""
    violations: list[str] = []
    metrics: dict[str, Any] = {}
    checked = 1

    try:
        cpu_info = assert_cpu_only_env()
        metrics["cpu_env"] = cpu_info
    except RuntimeError as exc:
        violations.append(str(exc))

    reports = verify_all_readonly_inputs(
        include_v10_full_hash=include_v10_full_hash,
        include_d1_d3=include_d1_d3,
        include_tp06=include_tp06,
        v11_root=v11_root,
        staging_root=staging_root,
        d13_root=d13_root,
        tp06_root=tp06_root,
        workspace_parent=workspace_parent,
    )
    rep_summary: dict[str, Any] = {}
    for name, rep in reports.items():
        checked += rep.checked_count
        rep_summary[name] = {
            "passed": rep.passed,
            "checked_count": rep.checked_count,
            "total_bytes": rep.total_bytes,
        }
        if not rep.passed:
            violations.append(
                f"Read-only check {name} failed: missing={len(rep.missing)}, "
                f"size_mismatches={len(rep.size_mismatches)}, "
                f"hash_mismatches={len(rep.hash_mismatches)}, "
                f"writable_violations={len(rep.writable_violations)}, "
                f"extra_files={len(rep.extra_files)}"
            )
    metrics["checksum_reports"] = rep_summary

    return AuditResult(
        invariant_id="AL-06",
        passed=len(violations) == 0,
        checked_items=checked,
        violations=tuple(violations),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# 3-Lead Daily Deduplication Invariance Verifier (TP06/src/model06.py:18 Guard)
# ---------------------------------------------------------------------------
def check_three_lead_dedup_invariance(
    history_fn: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    n_days: int = 35,
    lag_days: int = 14,
    window_days: int = 21,
    count_col: str = "n_eff",
    value_cols: Sequence[str] = ("hist_bias",),
) -> AuditResult:
    """Verify daily 3-lead panel does NOT crash, never triple-counts, matches 1-lead, and passes +9999C canary."""
    violations: list[str] = []
    dates = pd.date_range("2025-01-01T00:00:00Z", periods=n_days, freq="D", tz="UTC")
    rng = np.random.default_rng(12345)

    obs_existing = -5.0 + 4.0 * np.sin(np.linspace(0.0, 2.0, n_days)) + rng.normal(0.0, 0.5, n_days)
    fc_existing = obs_existing + 1.25 + rng.normal(0.0, 0.3, n_days)
    obs_holdout = -8.0 + rng.normal(0.0, 0.5, n_days)
    fc_holdout = obs_holdout + 2.0

    rows_1l: list[dict[str, Any]] = []
    rows_3l: list[dict[str, Any]] = []
    for di, vts in enumerate(dates):
        for sid, sp, obs_v, fc_v in (
            ("WMO_55591", "train", float(obs_existing[di]), float(fc_existing[di])),
            (HOLDOUT_9_IDS[0], "holdout_test", float(obs_holdout[di]), float(fc_holdout[di])),
        ):
            rec_24 = {
                "station_id": sid,
                "split": sp,
                "forecast_valid_time": vts,
                "forecast_init_time": vts - pd.Timedelta(hours=24),
                "forecast_lead_hours": 24,
                "observation_value": obs_v,
                "fc_GFS": fc_v,
            }
            rows_1l.append(rec_24)
            for lead_h in (24, 48, 72):
                rows_3l.append(
                    {
                        "station_id": sid,
                        "split": sp,
                        "forecast_valid_time": vts,
                        "forecast_init_time": vts - pd.Timedelta(hours=lead_h),
                        "forecast_lead_hours": lead_h,
                        "observation_value": obs_v,
                        "fc_GFS": fc_v,
                    }
                )

    df_1l = pd.DataFrame(rows_1l)
    df_3l = pd.DataFrame(rows_3l)

    try:
        out_1l = history_fn(df_1l)
        out_3l = history_fn(df_3l)
    except Exception as exc:
        return AuditResult(
            invariant_id="AL-3LEAD-DEDUP",
            passed=False,
            checked_items=len(df_3l),
            violations=(f"history_fn raised {type(exc).__name__} on daily 3-lead panel: {exc}",),
        )

    # Check max count never exceeds causal ceiling (no 3x inflation)
    max_causal_days = max(0, n_days - lag_days)
    count_cap = min(window_days, max_causal_days)
    max_cnt = float(np.nanmax(pd.to_numeric(out_3l[count_col], errors="coerce").to_numpy()))
    if max_cnt > float(count_cap) + 1e-9:
        violations.append(
            f"3-lead count inflation detected: max({count_col})={max_cnt:.4f} > cap {count_cap}"
        )

    # Compare 24h rows of 3-lead output against 1-lead output (must match within < 1e-12)
    mask_24 = df_3l["forecast_lead_hours"].to_numpy() == 24
    max_invariance_diff = 0.0
    for col in (count_col, *value_cols):
        a = pd.to_numeric(out_1l[col], errors="coerce").to_numpy(dtype=np.float64)
        b = pd.to_numeric(out_3l.loc[mask_24, col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            violations.append(f"1-lead vs 3-lead NaN mask mismatch on {col}")
            continue
        fin = np.isfinite(a)
        if np.any(fin):
            diff = float(np.max(np.abs(a[fin] - b[fin])))
            max_invariance_diff = max(max_invariance_diff, diff)
            if diff >= 1e-12:
                violations.append(f"1-lead vs 3-lead diff on {col} = {diff:.3e} >= 1e-12")

    # Embedded +9999C future perturbation canary on the 3-lead panel
    t_cut = dates[n_days // 2]
    fut_res = run_al02_future_perturbation_canary(
        df_3l,
        history_fn,
        t_cut=t_cut,
        target_cols=[count_col, *value_cols],
    )
    if not fut_res.passed:
        violations.extend(fut_res.violations)

    return AuditResult(
        invariant_id="AL-3LEAD-DEDUP",
        passed=len(violations) == 0,
        checked_items=len(df_3l),
        violations=tuple(violations),
        metrics={
            "max_count": max_cnt,
            "count_cap": count_cap,
            "max_1lead_vs_3lead_diff": max_invariance_diff,
            "future_canary_passed": fut_res.passed,
        },
    )


# ---------------------------------------------------------------------------
# Unified AL-01..AL-06 Runner
# ---------------------------------------------------------------------------
def run_full_anti_leakage_suite(
    *,
    train_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    op_df: pd.DataFrame | None = None,
    cold_start_features: Iterable[str] | Any | None = None,
    all_features: Iterable[str] | Any | None = None,
    canary_df: pd.DataFrame | None = None,
    canary_fn: Callable[[pd.DataFrame], pd.DataFrame | np.ndarray | Mapping[str, np.ndarray]] | None = None,
    canary_target_cols: Sequence[str] | None = None,
    canary_t_cut: str | pd.Timestamp | None = None,
    history_dedup_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    src_dirs: Sequence[Path] | None = None,
    governance_log: Mapping[str, Any] | None = None,
    include_v10_full_hash: bool = False,
    include_d1_d3: bool = True,
    include_tp06: bool = True,
) -> dict[str, Any]:
    """Run all applicable AL-01..AL-06 checks and return JSON-serializable audit report."""
    results: dict[str, AuditResult] = {}

    if train_df is not None:
        results["AL-01"] = check_al01_holdout_and_aws_isolation(
            train_df, val_df=val_df, test_df=test_df, governance_log=governance_log
        )
    if op_df is not None:
        results["AL-02-v11-causality"] = check_al02_v11_table_causality(op_df)
    if canary_df is not None and canary_fn is not None:
        results["AL-02-holdout-canary"] = run_al02_holdout_perturbation_canary(
            canary_df, canary_fn, target_cols=canary_target_cols
        )
        if canary_t_cut is not None:
            results["AL-02-future-canary"] = run_al02_future_perturbation_canary(
                canary_df, canary_fn, t_cut=canary_t_cut, target_cols=canary_target_cols
            )
    if cold_start_features is not None:
        results["AL-03"] = check_al03_cold_start_features(cold_start_features)
    if all_features is not None:
        results["AL-04"] = check_al04_global_age_and_timestamp_ban(all_features, df=op_df)
    if op_df is not None or src_dirs is not None:
        results["AL-05"] = check_al05_zero_era5_and_research(op_df, src_dirs=src_dirs)
    if history_dedup_fn is not None:
        results["AL-3LEAD-DEDUP"] = check_three_lead_dedup_invariance(history_dedup_fn)

    results["AL-06"] = check_al06_cpu_and_readonly_immutability(
        include_v10_full_hash=include_v10_full_hash,
        include_d1_d3=include_d1_d3,
        include_tp06=include_tp06,
    )

    all_passed = all(r.passed for r in results.values())
    return {
        "all_passed": all_passed,
        "checks_run": len(results),
        "failed_checks": [k for k, r in results.items() if not r.passed],
        "results": {k: r.to_dict() for k, r in results.items()},
    }
