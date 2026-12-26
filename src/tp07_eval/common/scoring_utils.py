"""Exact `tp07.eval.scoring` parity wrappers, common-intersection verification, and safe bootstrap CIs.

Guarantees:
- 100% mathematical parity with `tp07.eval.scoring.score_panel` and `weekly_dirichlet_bootstrap`
  (`DRAWS=2000`, `SEED=60624`, ISO-week `W-SUN` on `init`, `MAE(baseline) - MAE(candidate) > 0`).
- Strict zero-duplicate and 100%-finite common-intersection verification before scoring.
- Safe `n_weeks < 2` handling (`ci_defined=False`, JSON-safe `None` after `json_sanitize`).
- `pandas 3.1.2` timestamp normalization via `to_utc_ns` (`datetime64[ns, UTC]`).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from tp07.eval.scoring import (
    score_paired_comparison,
    score_panel,
    score_single_model,
    weekly_dirichlet_bootstrap,
)

from tp07_eval.common.config import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    BOOTSTRAP_WEEK_FREQ,
    json_sanitize,
    to_utc_ns,
)

STATION_COL_CANDIDATES: tuple[str, ...] = ("station_id", "station")
INIT_COL_CANDIDATES: tuple[str, ...] = ("forecast_init_time", "forecast_init_time_utc", "init_time_utc", "init")
VALID_COL_CANDIDATES: tuple[str, ...] = ("forecast_valid_time", "forecast_valid_time_utc", "valid_time_utc", "valid")
LEAD_COL_CANDIDATES: tuple[str, ...] = ("forecast_lead_hours", "lead_h", "lead")
OBS_COL_CANDIDATES: tuple[str, ...] = ("observation_value", "obs", "obs_t2m_c")
MODEL_COL_CANDIDATES: tuple[str, ...] = ("model_name", "model", "product")


def _resolve_column(
    df: pd.DataFrame,
    preferred: str | None,
    candidates: Sequence[str],
    *,
    required: bool = True,
) -> str | None:
    if preferred is not None:
        if preferred in df.columns:
            return preferred
        if required:
            raise KeyError(f"Preferred column {preferred!r} not found in DataFrame columns")
        return None
    for cand in candidates:
        if cand in df.columns:
            return cand
    if required:
        raise KeyError(f"None of candidate columns {list(candidates)} found in DataFrame")
    return None


def resolve_eval_columns(
    df: pd.DataFrame,
    *,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    valid_col: str | None = None,
    model_col: str | None = None,
    require_obs: bool = True,
    require_valid: bool = True,
    require_model: bool = False,
) -> dict[str, str | None]:
    """Resolve flexible v1.1 / TP06 / PROJECT.md column names from a DataFrame."""
    return {
        "station": _resolve_column(df, station_col, STATION_COL_CANDIDATES, required=True),
        "init": _resolve_column(df, init_col, INIT_COL_CANDIDATES, required=True),
        "valid": _resolve_column(df, valid_col, VALID_COL_CANDIDATES, required=require_valid),
        "lead": _resolve_column(df, lead_col, LEAD_COL_CANDIDATES, required=True),
        "obs": _resolve_column(df, obs_col, OBS_COL_CANDIDATES, required=require_obs),
        "model": _resolve_column(df, model_col, MODEL_COL_CANDIDATES, required=require_model),
    }


def _canonical_slot_keys(
    df: pd.DataFrame,
    *,
    station_col: str,
    init_col: str,
    lead_col: str,
    model_col: str | None = None,
    pair_level: bool = False,
) -> list[tuple[Any, ...]]:
    """Build canonical immutable slot (or pair) key tuples with nanosecond-normalized UTC init timestamps."""
    if df[station_col].isna().any():
        n_na = int(df[station_col].isna().sum())
        raise ValueError(f"Missing values in station_col {station_col!r} are not allowed (n_na={n_na})")
    stns = df[station_col].astype(str).to_numpy()

    init_ts = to_utc_ns(df[init_col])
    if init_ts.isna().any():
        n_nat = int(init_ts.isna().sum())
        raise ValueError(f"NaT values in init_col {init_col!r} are not allowed in canonical slot keys (n_nat={n_nat})")
    init_ns = init_ts.astype("int64").to_numpy()

    leads_f = pd.to_numeric(df[lead_col], errors="coerce").to_numpy(dtype=np.float64)
    if (
        not np.all(np.isfinite(leads_f))
        or np.any(np.abs(leads_f) > 2**53)
        or np.any(leads_f != np.floor(leads_f))
    ):
        raise ValueError(
            f"lead_col {lead_col!r} must contain finite integer lead hours within int64-safe bounds (|lead| <= 2**53)"
        )
    leads = leads_f.astype(np.int64)

    if pair_level:
        if model_col is None:
            raise ValueError("model_col is required when pair_level=True")
        if df[model_col].isna().any():
            n_na = int(df[model_col].isna().sum())
            raise ValueError(f"Missing values in model_col {model_col!r} are not allowed (n_na={n_na})")
        models = df[model_col].astype(str).to_numpy()
        return list(zip(stns.tolist(), init_ns.tolist(), leads.tolist(), models.tolist()))
    return list(zip(stns.tolist(), init_ns.tolist(), leads.tolist()))


def slot_set_sha256(
    df: pd.DataFrame,
    *,
    station_col: str | None = None,
    init_col: str | None = None,
    lead_col: str | None = None,
    model_col: str | None = None,
    pair_level: bool = False,
) -> str:
    """Compute deterministic SHA-256 over sorted canonical slot (or pair) keys."""
    if len(df) == 0:
        return hashlib.sha256(b"").hexdigest()
    cols = resolve_eval_columns(
        df,
        station_col=station_col,
        init_col=init_col,
        lead_col=lead_col,
        model_col=model_col,
        require_obs=False,
        require_valid=False,
        require_model=pair_level,
    )
    assert cols["station"] and cols["init"] and cols["lead"]
    keys = _canonical_slot_keys(
        df,
        station_col=cols["station"],
        init_col=cols["init"],
        lead_col=cols["lead"],
        model_col=cols["model"],
        pair_level=pair_level,
    )
    keys.sort()
    payload = "\n".join("|".join(str(x) for x in k) for k in keys).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class CommonIntersectionInfo:
    intersection_id: str
    n_rows: int
    n_stations: int
    n_cells: int
    n_weeks: int
    n_dates: int
    n_station_days: int
    slot_set_sha256: str
    compared_methods: tuple[str, ...]
    pair_level: bool = False

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize(asdict(self))


def _summarize_keys_and_counts(
    df: pd.DataFrame,
    cols: Mapping[str, str | None],
    *,
    intersection_id: str,
    compared_methods: tuple[str, ...],
    pair_level: bool,
    week_freq: str = BOOTSTRAP_WEEK_FREQ,
) -> CommonIntersectionInfo:
    n_rows = len(df)
    if n_rows == 0:
        return CommonIntersectionInfo(
            intersection_id=intersection_id,
            n_rows=0,
            n_stations=0,
            n_cells=0,
            n_weeks=0,
            n_dates=0,
            n_station_days=0,
            slot_set_sha256=hashlib.sha256(b"").hexdigest(),
            compared_methods=compared_methods,
            pair_level=pair_level,
        )
    stn_c = cols["station"]
    init_c = cols["init"]
    valid_c = cols["valid"]
    lead_c = cols["lead"]
    assert stn_c and init_c and lead_c

    stns = df[stn_c].astype(str)
    leads = pd.to_numeric(df[lead_c])
    init_ts = to_utc_ns(df[init_c])
    valid_ts = to_utc_ns(df[valid_c]) if valid_c is not None else init_ts

    n_stations = int(stns.nunique())
    n_cells = int(pd.MultiIndex.from_arrays([stns.to_numpy(), leads.to_numpy()]).nunique())
    weeks = init_ts.dt.tz_localize(None).dt.to_period(week_freq)
    n_weeks = int(weeks.nunique())
    valid_days = valid_ts.dt.floor("D")
    n_dates = int(valid_days.nunique())
    n_station_days = int(pd.MultiIndex.from_arrays([stns.to_numpy(), valid_days.to_numpy()]).nunique())
    digest = slot_set_sha256(
        df,
        station_col=stn_c,
        init_col=init_c,
        lead_col=lead_c,
        model_col=cols["model"],
        pair_level=pair_level,
    )
    return CommonIntersectionInfo(
        intersection_id=intersection_id,
        n_rows=int(n_rows),
        n_stations=n_stations,
        n_cells=n_cells,
        n_weeks=n_weeks,
        n_dates=n_dates,
        n_station_days=n_station_days,
        slot_set_sha256=digest,
        compared_methods=compared_methods,
        pair_level=pair_level,
    )


def assert_common_intersection(
    frames_or_df: pd.DataFrame | Mapping[str, pd.DataFrame],
    method_cols: Sequence[str] | None = None,
    *,
    intersection_id: str,
    obs_col: str | None = None,
    station_col: str | None = None,
    init_col: str | None = None,
    valid_col: str | None = None,
    lead_col: str | None = None,
    model_col: str | None = None,
    pair_level: bool = False,
    allow_empty: bool = False,
    week_freq: str = BOOTSTRAP_WEEK_FREQ,
) -> CommonIntersectionInfo:
    """Assert 0 duplicate slots, 100% finite obs & predictions, and exact slot-index equality across methods."""
    # Case A: single wide DataFrame + method_cols
    if isinstance(frames_or_df, pd.DataFrame):
        df = frames_or_df
        methods = tuple(method_cols) if method_cols is not None else ()
        if len(df) == 0:
            if allow_empty:
                return _summarize_keys_and_counts(
                    df,
                    {"station": None, "init": None, "valid": None, "lead": None, "obs": None, "model": None},
                    intersection_id=intersection_id,
                    compared_methods=methods,
                    pair_level=pair_level,
                    week_freq=week_freq,
                )
            raise ValueError(f"Common intersection {intersection_id!r} is empty (n_rows=0)")

        cols = resolve_eval_columns(
            df,
            obs_col=obs_col,
            station_col=station_col,
            lead_col=lead_col,
            init_col=init_col,
            valid_col=valid_col,
            model_col=model_col,
            require_obs=True,
            require_valid=False,
            require_model=pair_level,
        )
        assert cols["station"] and cols["init"] and cols["lead"] and cols["obs"]

        keys = _canonical_slot_keys(
            df,
            station_col=cols["station"],
            init_col=cols["init"],
            lead_col=cols["lead"],
            model_col=cols["model"],
            pair_level=pair_level,
        )
        if len(set(keys)) != len(keys):
            n_dups = len(keys) - len(set(keys))
            raise ValueError(
                f"Common intersection {intersection_id!r} has {n_dups} duplicate "
                f"{'pair' if pair_level else 'slot'} keys"
            )

        obs_vals = pd.to_numeric(df[cols["obs"]], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(obs_vals)):
            n_bad = int(np.sum(~np.isfinite(obs_vals)))
            raise ValueError(
                f"Common intersection {intersection_id!r} has {n_bad} non-finite values in obs column {cols['obs']!r}"
            )

        for m in methods:
            if m not in df.columns:
                raise KeyError(f"Common intersection {intersection_id!r} missing method column {m!r}")
            vals = pd.to_numeric(df[m], errors="coerce").to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                n_bad = int(np.sum(~np.isfinite(vals)))
                raise ValueError(
                    f"Common intersection {intersection_id!r} has {n_bad} non-finite values in method column {m!r}"
                )

        return _summarize_keys_and_counts(
            df,
            cols,
            intersection_id=intersection_id,
            compared_methods=methods,
            pair_level=pair_level,
            week_freq=week_freq,
        )

    # Case B: Mapping[str, pd.DataFrame] (separate DataFrames per method)
    if not frames_or_df:
        raise ValueError(f"Common intersection {intersection_id!r} received empty frames mapping")

    methods_to_check = tuple(method_cols) if method_cols is not None else ()

    def _validate_method_cols_in_frame(frame_name: str, frame: pd.DataFrame) -> None:
        for m in methods_to_check:
            if m not in frame.columns:
                raise KeyError(
                    f"Common intersection {intersection_id!r} missing method column {m!r} in frame {frame_name!r}"
                )
            vals = pd.to_numeric(frame[m], errors="coerce").to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                n_bad = int(np.sum(~np.isfinite(vals)))
                raise ValueError(
                    f"Common intersection {intersection_id!r} has {n_bad} non-finite values "
                    f"in method column {m!r} of frame {frame_name!r}"
                )

    method_names = tuple(frames_or_df.keys())
    ref_name = method_names[0]
    ref_df = frames_or_df[ref_name]
    if len(ref_df) == 0:
        if allow_empty and all(len(v) == 0 for v in frames_or_df.values()):
            return _summarize_keys_and_counts(
                ref_df,
                {"station": None, "init": None, "valid": None, "lead": None, "obs": None, "model": None},
                intersection_id=intersection_id,
                compared_methods=method_names,
                pair_level=pair_level,
                week_freq=week_freq,
            )
        raise ValueError(f"Common intersection {intersection_id!r} has empty DataFrame for {ref_name!r}")

    ref_cols = resolve_eval_columns(
        ref_df,
        obs_col=obs_col,
        station_col=station_col,
        lead_col=lead_col,
        init_col=init_col,
        valid_col=valid_col,
        model_col=model_col,
        require_obs=True,
        require_valid=False,
        require_model=pair_level,
    )
    assert ref_cols["station"] and ref_cols["init"] and ref_cols["lead"] and ref_cols["obs"]

    ref_keys = _canonical_slot_keys(
        ref_df,
        station_col=ref_cols["station"],
        init_col=ref_cols["init"],
        lead_col=ref_cols["lead"],
        model_col=ref_cols["model"],
        pair_level=pair_level,
    )
    if len(set(ref_keys)) != len(ref_keys):
        raise ValueError(f"Common intersection {intersection_id!r}: duplicate keys in frame {ref_name!r}")
    ref_obs = pd.to_numeric(ref_df[ref_cols["obs"]], errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(ref_obs)):
        raise ValueError(f"Common intersection {intersection_id!r}: non-finite obs in frame {ref_name!r}")
    _validate_method_cols_in_frame(ref_name, ref_df)
    ref_obs_map = dict(zip(ref_keys, ref_obs.tolist()))
    ref_key_set = set(ref_keys)
    valid_by_slot: dict[tuple[Any, ...], int] = {}

    def check_valid_times(frame: pd.DataFrame, column: str | None, keys: list[tuple[Any, ...]]) -> None:
        if column is None:
            return
        valid = to_utc_ns(frame[column])
        if valid.isna().any():
            raise ValueError(f"Common intersection {intersection_id!r}: missing valid time")
        for key, stamp in zip(keys, valid.astype("int64").to_numpy()):
            slot = key[:3]
            if valid_by_slot.setdefault(slot, stamp) != stamp:
                raise ValueError(f"Common intersection {intersection_id!r}: valid time mismatch on {slot}")

    check_valid_times(ref_df, ref_cols["valid"], ref_keys)

    for mname, mdf in frames_or_df.items():
        if mname == ref_name:
            continue
        mcols = resolve_eval_columns(
            mdf,
            obs_col=obs_col,
            station_col=station_col,
            lead_col=lead_col,
            init_col=init_col,
            valid_col=valid_col,
            model_col=model_col,
            require_obs=True,
            require_valid=False,
            require_model=pair_level,
        )
        assert mcols["station"] and mcols["init"] and mcols["lead"] and mcols["obs"]
        mkeys = _canonical_slot_keys(
            mdf,
            station_col=mcols["station"],
            init_col=mcols["init"],
            lead_col=mcols["lead"],
            model_col=mcols["model"],
            pair_level=pair_level,
        )
        if len(set(mkeys)) != len(mkeys):
            raise ValueError(f"Common intersection {intersection_id!r}: duplicate keys in frame {mname!r}")
        mkey_set = set(mkeys)
        if mkey_set != ref_key_set:
            missing_in_m = sorted(ref_key_set - mkey_set)[:3]
            extra_in_m = sorted(mkey_set - ref_key_set)[:3]
            raise ValueError(
                f"Common intersection {intersection_id!r} slot mismatch between {ref_name!r} and {mname!r}: "
                f"missing={len(ref_key_set - mkey_set)} (e.g. {missing_in_m}), "
                f"extra={len(mkey_set - ref_key_set)} (e.g. {extra_in_m})"
            )
        check_valid_times(mdf, mcols["valid"], mkeys)
        mobs = pd.to_numeric(mdf[mcols["obs"]], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(mobs)):
            raise ValueError(f"Common intersection {intersection_id!r}: non-finite obs in frame {mname!r}")
        for k, v in zip(mkeys, mobs.tolist()):
            if abs(v - ref_obs_map[k]) > 1e-12:
                raise ValueError(
                    f"Common intersection {intersection_id!r}: observation mismatch on key {k} "
                    f"between {ref_name!r} ({ref_obs_map[k]}) and {mname!r} ({v})"
                )
        _validate_method_cols_in_frame(mname, mdf)

    return _summarize_keys_and_counts(
        ref_df,
        ref_cols,
        intersection_id=intersection_id,
        compared_methods=method_names,
        pair_level=pair_level,
        week_freq=week_freq,
    )


# Alias matching Explorer 3 spec wording
assert_matched_intersection = assert_common_intersection


def extract_common_intersection(
    df: pd.DataFrame,
    method_cols: Sequence[str],
    *,
    intersection_id: str,
    obs_col: str | None = None,
    station_col: str | None = None,
    init_col: str | None = None,
    valid_col: str | None = None,
    lead_col: str | None = None,
    model_col: str | None = None,
    pair_level: bool = False,
    allow_empty: bool = False,
) -> tuple[pd.DataFrame, CommonIntersectionInfo]:
    """Slice `df` to the exact rows where `obs_col` and ALL `method_cols` are finite, then assert integrity."""
    cols = resolve_eval_columns(
        df,
        obs_col=obs_col,
        station_col=station_col,
        lead_col=lead_col,
        init_col=init_col,
        valid_col=valid_col,
        model_col=model_col,
        require_obs=True,
        require_valid=False,
        require_model=pair_level,
    )
    assert cols["obs"]
    mask = np.isfinite(pd.to_numeric(df[cols["obs"]], errors="coerce").to_numpy(dtype=np.float64))
    for m in method_cols:
        if m not in df.columns:
            raise KeyError(f"extract_common_intersection({intersection_id!r}): missing column {m!r}")
        mask &= np.isfinite(pd.to_numeric(df[m], errors="coerce").to_numpy(dtype=np.float64))
    sub = df.loc[mask].copy()
    info = assert_common_intersection(
        sub,
        method_cols,
        intersection_id=intersection_id,
        obs_col=cols["obs"],
        station_col=cols["station"],
        init_col=cols["init"],
        valid_col=cols["valid"],
        lead_col=cols["lead"],
        model_col=cols["model"],
        pair_level=pair_level,
        allow_empty=allow_empty,
    )
    return sub, info


def _normalize_frame_for_tp07_scoring(
    df: pd.DataFrame,
    cols: Mapping[str, str | None],
) -> tuple[pd.DataFrame, str, str, str, str, str]:
    """Create a shallow view with UTC-ns normalized timestamps for exact `tp07.eval.scoring` delegation."""
    stn_c = cols["station"]
    init_c = cols["init"]
    valid_c = cols["valid"] or cols["init"]
    lead_c = cols["lead"]
    obs_c = cols["obs"]
    assert stn_c and init_c and valid_c and lead_c and obs_c

    work = df.copy(deep=False)
    work[init_c] = to_utc_ns(df[init_c])
    if valid_c != init_c:
        work[valid_c] = to_utc_ns(df[valid_c])
    return work, obs_c, stn_c, lead_c, init_c, valid_c


def cell_weighted_metrics(
    df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    valid_col: str | None = None,
    model_col: str | None = None,
    by_lead: bool = False,
    verify_unique_slots: bool = True,
    pair_level: bool = False,
) -> dict[str, Any]:
    """Compute exact `tp07.eval.scoring.score_panel` metrics with column/timestamp normalization."""
    cols = resolve_eval_columns(
        df,
        obs_col=obs_col,
        station_col=station_col,
        lead_col=lead_col,
        init_col=init_col,
        valid_col=valid_col,
        model_col=model_col,
        require_obs=True,
        require_valid=False,
        require_model=pair_level,
    )
    if verify_unique_slots and len(df) > 0:
        assert_common_intersection(
            df,
            model_cols,
            intersection_id="cell_weighted_metrics",
            obs_col=cols["obs"],
            station_col=cols["station"],
            init_col=cols["init"],
            valid_col=cols["valid"],
            lead_col=cols["lead"],
            model_col=cols["model"],
            pair_level=pair_level,
        )
    work, obs_c, stn_c, lead_c, init_c, valid_c = _normalize_frame_for_tp07_scoring(df, cols)
    return score_panel(
        work,
        list(model_cols),
        obs_col=obs_c,
        station_col=stn_c,
        lead_col=lead_c,
        init_col=init_c,
        valid_col=valid_c,
        by_lead=by_lead,
    )


def paired_bootstrap_ci(
    df: pd.DataFrame,
    baseline_col: str,
    candidate_cols: Sequence[str],
    *,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    week_freq: str = BOOTSTRAP_WEEK_FREQ,
    weighting: str = "cell",
) -> dict[str, dict[str, Any]]:
    """Compute ISO-week `Exp(1)` Dirichlet bootstrap CIs with exact `tp07.eval.scoring` parity and safe `n_weeks < 2`."""
    cols = resolve_eval_columns(
        df,
        obs_col=obs_col,
        station_col=station_col,
        lead_col=lead_col,
        init_col=init_col,
        require_obs=True,
        require_valid=False,
    )
    work, obs_c, stn_c, lead_c, init_c, _ = _normalize_frame_for_tp07_scoring(df, cols)
    raw = weekly_dirichlet_bootstrap(
        work,
        baseline_col,
        list(candidate_cols),
        obs_col=obs_c,
        station_col=stn_c,
        lead_col=lead_c,
        init_col=init_c,
        draws=int(draws),
        seed=int(seed),
        week_freq=week_freq,
        weighting=weighting,
    )
    enriched: dict[str, dict[str, Any]] = {}
    for cand, entry in raw.items():
        e = dict(entry)
        ci_lo = e.get("ci_lo", np.nan)
        ci_hi = e.get("ci_hi", np.nan)
        wks = int(e.get("weeks", 0))
        drw = int(e.get("draws", 0))
        ci_def = bool(
            wks >= 2
            and drw > 0
            and ci_lo is not None
            and ci_hi is not None
            and np.isfinite(ci_lo)
            and np.isfinite(ci_hi)
        )
        if ci_def:
            reason: str | None = None
        elif wks < 2:
            reason = f"n_weeks < 2 (weeks={wks})"
        else:
            reason = "bootstrap_disabled"
        e["sign_convention"] = "MAE(baseline) - MAE(candidate) (>0 means candidate improves)"
        e["ci_defined"] = ci_def
        e["ci_undefined_reason"] = reason
        e["significant_improvement"] = bool(ci_def and float(ci_lo) > 0.0)
        e["significant_degradation"] = bool(ci_def and float(ci_hi) < 0.0)
        enriched[cand] = e
    return enriched


def evaluate_matched_cohort(
    df: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    baseline_col: str,
    intersection_id: str,
    cohort_name: str,
    obs_col: str | None = None,
    station_col: str | None = None,
    lead_col: str | None = None,
    init_col: str | None = None,
    valid_col: str | None = None,
    model_col: str | None = None,
    weighting: str = "cell",
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    week_freq: str = BOOTSTRAP_WEEK_FREQ,
    by_lead: bool = False,
    pair_level: bool = False,
) -> dict[str, Any]:
    """Atomically verify 100% common intersection, score all models, and run paired bootstrap CIs."""
    all_cols = list(dict.fromkeys([baseline_col, *model_cols]))
    info = assert_common_intersection(
        df,
        all_cols,
        intersection_id=intersection_id,
        obs_col=obs_col,
        station_col=station_col,
        init_col=init_col,
        valid_col=valid_col,
        lead_col=lead_col,
        model_col=model_col,
        pair_level=pair_level,
        week_freq=week_freq,
    )
    scored = cell_weighted_metrics(
        df,
        all_cols,
        obs_col=obs_col,
        station_col=station_col,
        lead_col=lead_col,
        init_col=init_col,
        valid_col=valid_col,
        model_col=model_col,
        by_lead=by_lead,
        verify_unique_slots=False,
        pair_level=pair_level,
    )
    cand_cols = [c for c in all_cols if c != baseline_col]
    boot = (
        paired_bootstrap_ci(
            df,
            baseline_col,
            cand_cols,
            obs_col=obs_col,
            station_col=station_col,
            lead_col=lead_col,
            init_col=init_col,
            draws=draws,
            seed=seed,
            week_freq=week_freq,
            weighting=weighting,
        )
        if cand_cols
        else {}
    )
    return {
        "cohort_name": cohort_name,
        "intersection": info.to_dict(),
        "baseline_col": baseline_col,
        "weighting": weighting,
        "panel_metrics": scored,
        "bootstrap_vs_baseline": boot,
    }


__all__ = [
    "CommonIntersectionInfo",
    "assert_common_intersection",
    "assert_matched_intersection",
    "cell_weighted_metrics",
    "evaluate_matched_cohort",
    "extract_common_intersection",
    "paired_bootstrap_ci",
    "resolve_eval_columns",
    "score_paired_comparison",
    "score_panel",
    "score_single_model",
    "slot_set_sha256",
    "weekly_dirichlet_bootstrap",
]
