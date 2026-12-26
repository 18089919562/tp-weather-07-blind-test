"""Fair single-model calibration engine (Tiers T0–T5), LTO refits, and Frozen TP-0.7 live parity.

CRITICAL INVARIANTS:
1. Always compute `AdaptiveLapsePrior`, `T3a–T3d`, `T4a–T4c`, and `TP07DualHeadModel.predict_components`
   on the FULL unfiltered `108,858`-row `wide` panel (`00Z × {24,48,72}h`) before slicing any cohort.
   Filtering out `train` or `n_models_avail < 3` rows before EWMA breaks parity by `0.48–4.60°C`.
2. `T1 AdaptStep` DJF membership `{12, 1, 2}` MUST be evaluated on `forecast_valid_time` (NOT `init`).
3. Zero holdout-9 (`HOLDOUT_9_IDS`) and zero Research AWS (`RES_*`) labels may ever enter fitting or history.
4. LTO non-Tibet priors and histories MUST have zero `TIBET_14_IDS` observations (`excluded_stations=TIBET_14_IDS`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tp07.common.checksums import sha256_file
from tp07.data.history import compute_ewma_history, compute_tp06_equal_weight_history
from tp07.data.loader import SLOT_KEY, load_operational_wide
from tp07.eval.cohorts import leave_tibet_out_masks, operational_cohort_masks
from tp07.models.adaptive_lapse import AdaptiveLapsePrior
from tp07.models.dual_head import TP07DualHeadModel
from tp07.models.features import extract_model_matrices

from tp07_eval.common.config import (
    ADAPT_LAPSE_DJF_GAMMA,
    ADAPT_LAPSE_OTHER_GAMMA,
    BIG3_MODELS,
    DEFAULT_DATA_ROOT,
    DEFAULT_MAX_THREADS,
    DZ_CLIP_M,
    FIXED_LAPSE_GAMMA,
    FROZEN_MODEL_DIR,
    FROZEN_PRIOR_PATH,
    GATE1_INIT_CYCLES,
    GATE1_LEADS,
    HOLDOUT_9_IDS,
    LEGACY_LOCKED_LTO_PATH,
    LEGACY_LOCKED_PREDICTIONS_PATH,
    TIBET_14_IDS,
    TP06_MODEL_ORDER,
    TP06_PRIOR_WEIGHTS,
    TP06_PRIOR_WEIGHTS_ARRAY,
    enforce_pure_cpu,
    to_utc_ns,
)
from tp07_eval.common.readonly_guard import (
    FROZEN_MODEL_DIR_BUNDLE_SHA256,
    FROZEN_PRIOR_DIGEST,
    GATE1_KEY_FILE_DIGESTS,
)

EWMA_HALF_LIFE_DAYS: float = 21.0
EWMA_LAG_DAYS: int = 14
EWMA_ERR_CLIP: float = 17.0
EWMA_ALPHA_K: float = 3.0
EWMA_CONF_K: float = 8.0
BOXCAR_WINDOW_DAYS: int = 21
BOXCAR_LAG_DAYS: int = 14

LEGACY_REF_COLS: tuple[str, ...] = (
    "fixed_cal",
    "adapt_lapse_step",
    "V04",
    "V05",
    "D000",
    "D100",
    "D101",
    "D111",
)


def _prior_weights_for_order(model_order: Sequence[str]) -> np.ndarray:
    return np.asarray([float(TP06_PRIOR_WEIGHTS[m]) for m in model_order], dtype=np.float64)


def load_operational_gate1_wide(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> pd.DataFrame:
    """Load the full unfiltered `108,858`-row `00Z × {24,48,72}h` operational wide panel (pure CPU)."""
    enforce_pure_cpu(max_threads=max_threads)
    wide = load_operational_wide(
        data_root,
        init_cycles=GATE1_INIT_CYCLES,
        leads=GATE1_LEADS,
        include_d5=False,
        include_d7=False,
        include_d6=True,
        include_d8_detrended=True,
        include_tp06_d8_legacy=False,
        keep_avail_timestamps=False,
    )
    if len(wide) != 108_858:
        raise AssertionError(f"Expected 108,858 operational Gate-1 wide rows, got {len(wide)}")
    return wide


def load_frozen_adaptive_lapse_prior(
    prior_path: Path = FROZEN_PRIOR_PATH,
    *,
    verify_sha256: bool = True,
) -> AdaptiveLapsePrior:
    """Load frozen TP-0.7 model-agnostic `AdaptiveLapsePrior` read-only with SHA-256 check."""
    p = Path(prior_path)
    if verify_sha256:
        actual = sha256_file(p)
        if actual != FROZEN_PRIOR_DIGEST:
            raise AssertionError(f"Frozen prior SHA-256 mismatch: {actual} != {FROZEN_PRIOR_DIGEST}")
    return AdaptiveLapsePrior.load(p)


def compute_tier_t0_t1(
    wide: pd.DataFrame,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
) -> dict[str, np.ndarray]:
    """Compute Tier T0 (Raw) and Tier T1 (`+Fix5`, `+AdaptStep` on `forecast_valid_time`) matrices."""
    fc_mat, dz_mat = extract_model_matrices(wide, model_order=model_order)
    dz_clip_mat = np.clip(np.nan_to_num(dz_mat, nan=0.0), -DZ_CLIP_M, DZ_CLIP_M)

    t0_mat = fc_mat.copy()
    fin = np.isfinite(fc_mat)
    t1_fix5_mat = np.where(fin, fc_mat + FIXED_LAPSE_GAMMA * dz_clip_mat, np.nan)

    # CRITICAL: DJF membership MUST use forecast_valid_time (matches gate1/evaluate.py:891-893 to 0.0)
    valid_ts = to_utc_ns(wide["forecast_valid_time"])
    is_djf = valid_ts.dt.month.isin([12, 1, 2]).to_numpy(dtype=bool)
    gamma_step = np.where(is_djf, ADAPT_LAPSE_DJF_GAMMA, ADAPT_LAPSE_OTHER_GAMMA).astype(np.float64)
    t1_adapt_step_mat = np.where(fin, fc_mat + gamma_step[:, None] * dz_clip_mat, np.nan)

    # Prior-weighted all-available composites matching gate1/evaluate.py:914-922 bit-for-bit (0.0 diff)
    pw = _prior_weights_for_order(model_order)
    w_avail = pw[None, :] * fin
    w_sum = w_avail.sum(axis=1)
    has_any = w_sum > 0.0
    t1_fix5_all_avail = np.full(len(wide), np.nan, dtype=np.float64)
    t1_adapt_step_all_avail = np.full(len(wide), np.nan, dtype=np.float64)
    num_fix5 = np.where(fin, t1_fix5_mat * pw[None, :], 0.0).sum(axis=1)
    num_step = np.where(fin, t1_adapt_step_mat * pw[None, :], 0.0).sum(axis=1)
    t1_fix5_all_avail[has_any] = num_fix5[has_any] / w_sum[has_any]
    t1_adapt_step_all_avail[has_any] = num_step[has_any] / w_sum[has_any]

    return {
        "fc_mat": fc_mat,
        "dz_mat": dz_mat,
        "dz_clip_mat": dz_clip_mat,
        "gamma_step": gamma_step,
        "t0_mat": t0_mat,
        "t1_fix5_mat": t1_fix5_mat,
        "t1_adapt_step_mat": t1_adapt_step_mat,
        "t1_fix5_all_avail": t1_fix5_all_avail,
        "t1_adapt_step_all_avail": t1_adapt_step_all_avail,
    }


def apply_adaptive_lapse_tier_t2(
    wide: pd.DataFrame,
    prior: AdaptiveLapsePrior,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
    use_weather_aux: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply an `AdaptiveLapsePrior` per-model to each model's native `dz_m` (`T2`)."""
    fc_mat, dz_mat = extract_model_matrices(wide, model_order=model_order)
    pw = _prior_weights_for_order(model_order)
    y_prior_adapt, adj_mat, gamma_mat = prior.apply_prior_arrays(
        wide,
        fc_mat,
        dz_mat,
        prior_weights=pw,
        use_weather_aux=use_weather_aux,
    )
    return (
        np.asarray(y_prior_adapt, dtype=np.float64),
        np.asarray(adj_mat, dtype=np.float64),
        np.asarray(gamma_mat, dtype=np.float64),
    )


def _assert_clean_fit_frame(fit_df: pd.DataFrame, *, forbid_tibet: bool = False) -> None:
    stns = set(fit_df["station_id"].astype(str).unique())
    bad_holdout = stns & set(HOLDOUT_9_IDS)
    bad_aws = {s for s in stns if s.startswith("RES_")}
    if bad_holdout or bad_aws:
        raise AssertionError(
            f"Leakage guard triggered: holdout/AWS stations present in fit frame: {sorted(bad_holdout | bad_aws)}"
        )
    if forbid_tibet:
        bad_tibet = stns & set(TIBET_14_IDS)
        if bad_tibet:
            raise AssertionError(
                f"LTO leakage guard triggered: Tibet stations present in non-Tibet fit frame: {sorted(bad_tibet)}"
            )


def fit_lto_adaptive_lapse_prior(
    wide: pd.DataFrame,
    *,
    use_weather_aux: bool = True,
) -> tuple[AdaptiveLapsePrior, dict[str, Any]]:
    """Fit exact Gate-1 LTO non-Tibet `AdaptiveLapsePrior` strictly on `train_fit & non_tibet` (`24,491` rows, `113` stns)."""
    masks = operational_cohort_masks(wide)
    tr_non_tibet, _ = leave_tibet_out_masks(wide)
    lto_fit_mask = masks["train_fit"] & tr_non_tibet
    lto_train_df = wide.loc[lto_fit_mask].copy()
    _assert_clean_fit_frame(lto_train_df, forbid_tibet=True)

    prior_lto = AdaptiveLapsePrior(use_weather_aux=use_weather_aux).fit(lto_train_df, check_leakage=True)
    meta = {
        "n_rows": int(len(lto_train_df)),
        "n_stations": int(lto_train_df["station_id"].astype(str).nunique()),
        "zero_tibet_verified": True,
        "zero_holdout_aws_verified": True,
    }
    return prior_lto, meta


def fit_single_model_sensitivity_priors(
    wide: pd.DataFrame,
    models: Sequence[str] = ("IFS", "GFS"),
    *,
    lto: bool = False,
    use_weather_aux: bool = True,
) -> dict[str, AdaptiveLapsePrior]:
    """Fit single-model sensitivity `AdaptiveLapsePrior` strictly on `train_fit` (or `train_non_tibet` for LTO)."""
    masks = operational_cohort_masks(wide)
    fit_mask = masks["train_fit"]
    if lto:
        tr_non_tibet, _ = leave_tibet_out_masks(wide)
        fit_mask = fit_mask & tr_non_tibet
    tr_df = wide.loc[fit_mask].copy()
    _assert_clean_fit_frame(tr_df, forbid_tibet=lto)

    out: dict[str, AdaptiveLapsePrior] = {}
    for code in models:
        fc_col = f"fc_{code}"
        dz_col = f"dz_{code}"
        if fc_col not in tr_df.columns or dz_col not in tr_df.columns:
            raise KeyError(f"Missing {fc_col}/{dz_col} for single-model sensitivity fit")
        out[code] = AdaptiveLapsePrior(use_weather_aux=use_weather_aux).fit(
            tr_df,
            forecast_col=fc_col,
            dz_col=dz_col,
            check_leakage=True,
        )
    return out


def apply_single_model_sensitivity_prior(
    wide: pd.DataFrame,
    prior: AdaptiveLapsePrior,
    model_code: str,
    *,
    use_weather_aux: bool = True,
) -> np.ndarray:
    """Apply a single-model sensitivity `AdaptiveLapsePrior` to `wide` for `model_code`."""
    fc_col = f"fc_{model_code}"
    dz_col = f"dz_{model_code}"
    res = prior.apply_prior(
        wide,
        forecast_col=fc_col,
        dz_col=dz_col,
        use_weather_aux=use_weather_aux,
    )
    arr = res["y_prior_adapt"].to_numpy(dtype=np.float64)
    fc_vals = pd.to_numeric(wide[fc_col], errors="coerce").to_numpy(dtype=np.float64)
    return np.where(np.isfinite(fc_vals), arr, np.nan)


def _build_history_work_frame(
    wide: pd.DataFrame,
    fc_mat: np.ndarray,
    adj_mat: np.ndarray,
    *,
    model_order: Sequence[str],
    extra_cols: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    base_cols = [
        c
        for c in (
            "station_id",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "observation_value",
            "split",
        )
        if c in wide.columns
    ]
    work = wide[base_cols].copy()
    for j, code in enumerate(model_order):
        work[f"fc_{code}"] = fc_mat[:, j]
        work[f"adj_{code}"] = adj_mat[:, j]
    if extra_cols:
        for k, arr in extra_cols.items():
            work[k] = np.asarray(arr, dtype=np.float64)
    return work


def compute_rolling_bias_tiers_t3(
    wide: pd.DataFrame,
    fc_mat: np.ndarray,
    adj_mat: np.ndarray,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
    excluded_stations: Sequence[str] | None = None,
    include_sensitivities: bool = True,
    sens_adj_cols: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute exact 21-day causal daily-dedup rolling bias tiers `T3a`, `T3b`, `T3c` (shrunk & unshrunk), `T3d` (lag=0)."""
    extra_map: dict[str, np.ndarray] = {}
    sens_keys: list[str] = []
    if sens_adj_cols:
        for code, arr in sens_adj_cols.items():
            col_name = f"sens_adj_{code}"
            extra_map[col_name] = np.asarray(arr, dtype=np.float64)
            sens_keys.append(code)

    work = _build_history_work_frame(
        wide,
        fc_mat,
        adj_mat,
        model_order=model_order,
        extra_cols=extra_map if extra_map else None,
    )
    fc_cols = [f"fc_{c}" for c in model_order]
    adj_cols = [f"adj_{c}" for c in model_order]

    # 1. T3a (Primary): Residual 21d causal EWMA (hl=21.0, lag=14, max_window=None, alpha_k=3.0)
    ewma_resid_cols = [*adj_cols, *[f"sens_adj_{c}" for c in sens_keys]]
    ewma_resid_all = compute_ewma_history(
        work,
        ewma_resid_cols,
        half_life_days=EWMA_HALF_LIFE_DAYS,
        lag_days=EWMA_LAG_DAYS,
        max_window_days=None,
        err_clip=EWMA_ERR_CLIP,
        alpha_k=EWMA_ALPHA_K,
        conf_k=EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        excluded_stations=excluded_stations,
        auto_lock_holdout_and_aws=True,
    )
    m_cnt = len(model_order)
    ewma_resid = {k: v[:, :m_cnt] for k, v in ewma_resid_all.items()}

    has_h_resid = (ewma_resid["n_eff"] > 0.0) & np.isfinite(ewma_resid["ewma_bias"])
    resid_bias_safe = np.where(has_h_resid, ewma_resid["ewma_bias"], 0.0)
    corr_t3a = np.where(has_h_resid, ewma_resid["alpha"] * resid_bias_safe, 0.0)
    t3a_mat = np.where(np.isfinite(adj_mat), adj_mat - corr_t3a, np.nan)

    # T3a_k2 (alpha_k = 2.0 matching TP07DualHeadModel.gate_k=2.0 — zero extra EWMA pass)
    neff_r = ewma_resid["n_eff"]
    alpha_k2 = np.where(has_h_resid, neff_r / (neff_r + 2.0), 0.0)
    t3a_k2_mat = np.where(np.isfinite(adj_mat), adj_mat - np.where(has_h_resid, alpha_k2 * resid_bias_safe, 0.0), np.nan)

    # Model-specific own-fit sensitivity T3a (e.g., IFS, GFS fitted on train_fit)
    t3a_sens_ownfit: dict[str, np.ndarray] = {}
    t3a_sens_ownfit_neff: dict[str, np.ndarray] = {}
    for idx_s, code in enumerate(sens_keys):
        col_i = m_cnt + idx_s
        s_adj = extra_map[f"sens_adj_{code}"]
        s_neff = ewma_resid_all["n_eff"][:, col_i]
        s_bias = ewma_resid_all["ewma_bias"][:, col_i]
        s_alpha = ewma_resid_all["alpha"][:, col_i]
        s_has = (s_neff > 0.0) & np.isfinite(s_bias)
        s_corr = np.where(s_has, s_alpha * np.where(s_has, s_bias, 0.0), 0.0)
        t3a_sens_ownfit[code] = np.where(np.isfinite(s_adj), s_adj - s_corr, np.nan)
        t3a_sens_ownfit_neff[code] = s_neff

    # T3a_win21 (finite 21d EWMA truncation on BIG3 models)
    t3a_win21: dict[str, np.ndarray] = {}
    t3a_win21_neff: dict[str, np.ndarray] = {}
    if include_sensitivities:
        big3_present = [c for c in BIG3_MODELS if c in model_order]
        if big3_present:
            ewma_w21 = compute_ewma_history(
                work,
                [f"adj_{c}" for c in big3_present],
                half_life_days=EWMA_HALF_LIFE_DAYS,
                lag_days=EWMA_LAG_DAYS,
                max_window_days=BOXCAR_WINDOW_DAYS,
                err_clip=EWMA_ERR_CLIP,
                alpha_k=EWMA_ALPHA_K,
                conf_k=EWMA_CONF_K,
                dedup_policy="mean",
                separate_valid_hours=False,
                excluded_stations=excluded_stations,
                auto_lock_holdout_and_aws=True,
            )
            for idx_b, code in enumerate(big3_present):
                j_m = list(model_order).index(code)
                b_neff = ewma_w21["n_eff"][:, idx_b]
                b_bias = ewma_w21["ewma_bias"][:, idx_b]
                b_alpha = ewma_w21["alpha"][:, idx_b]
                b_has = (b_neff > 0.0) & np.isfinite(b_bias)
                b_corr = np.where(b_has, b_alpha * np.where(b_has, b_bias, 0.0), 0.0)
                t3a_win21[code] = np.where(np.isfinite(adj_mat[:, j_m]), adj_mat[:, j_m] - b_corr, np.nan)
                t3a_win21_neff[code] = b_neff

    # 2. T3b: Literal TP-0.7 Shrinkage-Blend Formula (features.py:917-920 + exact cold-start 0.0 guard)
    ewma_raw = compute_ewma_history(
        work,
        fc_cols,
        half_life_days=EWMA_HALF_LIFE_DAYS,
        lag_days=EWMA_LAG_DAYS,
        max_window_days=None,
        err_clip=EWMA_ERR_CLIP,
        alpha_k=EWMA_ALPHA_K,
        conf_k=EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        excluded_stations=excluded_stations,
        auto_lock_holdout_and_aws=True,
    )
    phys_err_adapt = fc_mat - adj_mat
    has_h_raw = (ewma_raw["n_eff"] > 0.0) & np.isfinite(ewma_raw["ewma_bias"])
    bias_filled = np.where(has_h_raw, ewma_raw["ewma_bias"], 0.0)
    alpha_raw = np.where(has_h_raw, ewma_raw["alpha"], 0.0)
    corr_ewma = alpha_raw * bias_filled + (1.0 - alpha_raw) * np.where(
        np.isfinite(phys_err_adapt), phys_err_adapt, 0.0
    )
    t3b_mat = np.where(has_h_raw, fc_mat - corr_ewma, adj_mat)

    # 3. T3c: Literal 21-Day Equal-Weight Boxcar [init-34, init-14] (shrunk & unshrunk, exact T2 fallback on n==0)
    box21 = compute_tp06_equal_weight_history(
        work,
        adj_cols,
        window_days=BOXCAR_WINDOW_DAYS,
        lag_days=BOXCAR_LAG_DAYS,
        err_clip=EWMA_ERR_CLIP,
        alpha_k=EWMA_ALPHA_K,
        conf_k=EWMA_CONF_K,
        dedup_policy="mean",
        zero_fill_empty=False,
        separate_valid_hours=False,
        excluded_stations=excluded_stations,
        auto_lock_holdout_and_aws=True,
    )
    has_box = (box21["n_days"] > 0.0) & np.isfinite(box21["bias"])
    b_val = np.where(has_box, box21["bias"], 0.0)
    t3c_shrunk_mat = np.where(
        np.isfinite(adj_mat),
        adj_mat - np.where(has_box, box21["alpha"] * b_val, 0.0),
        np.nan,
    )
    t3c_unshrunk_mat = np.where(
        np.isfinite(adj_mat),
        adj_mat - np.where(has_box, b_val, 0.0),
        np.nan,
    )

    # 4. T3d (Diag): Real-Time lag=0 Residual EWMA (strictly causal: valid_time <= init_time)
    ewma_lag0 = compute_ewma_history(
        work,
        adj_cols,
        half_life_days=EWMA_HALF_LIFE_DAYS,
        lag_days=0,
        max_window_days=None,
        err_clip=EWMA_ERR_CLIP,
        alpha_k=EWMA_ALPHA_K,
        conf_k=EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        excluded_stations=excluded_stations,
        auto_lock_holdout_and_aws=True,
    )
    has_h_lag0 = (ewma_lag0["n_eff"] > 0.0) & np.isfinite(ewma_lag0["ewma_bias"])
    corr_lag0 = np.where(has_h_lag0, ewma_lag0["alpha"] * np.where(has_h_lag0, ewma_lag0["ewma_bias"], 0.0), 0.0)
    t3d_lag0_mat = np.where(np.isfinite(adj_mat), adj_mat - corr_lag0, np.nan)

    return {
        "t3a_mat": t3a_mat,
        "t3a_k2_mat": t3a_k2_mat,
        "t3a_win21": t3a_win21,
        "t3a_win21_neff": t3a_win21_neff,
        "t3a_sens_ownfit": t3a_sens_ownfit,
        "t3a_sens_ownfit_neff": t3a_sens_ownfit_neff,
        "t3b_mat": t3b_mat,
        "t3c_shrunk_mat": t3c_shrunk_mat,
        "t3c_unshrunk_mat": t3c_unshrunk_mat,
        "t3d_lag0_mat": t3d_lag0_mat,
        "ewma_resid": ewma_resid,
        "ewma_raw": ewma_raw,
        "box21": box21,
        "ewma_lag0": ewma_lag0,
    }


def compute_multimodel_bridge_tier_t4(
    fc_mat: np.ndarray,
    adj_mat: np.ndarray,
    y_prior_adapt: np.ndarray,
    t3a_mat: np.ndarray,
    t3b_mat: np.ndarray,
    ewma_resid: Mapping[str, np.ndarray],
    ewma_raw: Mapping[str, np.ndarray],
    wide: pd.DataFrame,
    *,
    model_order: Sequence[str] = TP06_MODEL_ORDER,
    excluded_stations: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute Zero-ML Multi-Model Fusion Bridges `T4a–T4c` (with exact `0.0` cold-start degeneration)."""
    idx_map = {code: j for j, code in enumerate(model_order)}
    j_aifs = idx_map["AIFS"]
    j_ifs = idx_map["IFS"]
    j_gfs = idx_map["GFS"]

    # Big-3 require_all=True (NaN unless all 3 are finite)
    all3_fin = (
        np.isfinite(adj_mat[:, j_aifs])
        & np.isfinite(adj_mat[:, j_ifs])
        & np.isfinite(adj_mat[:, j_gfs])
    )
    t4a_prior = np.where(
        all3_fin,
        (adj_mat[:, j_aifs] + adj_mat[:, j_ifs] + adj_mat[:, j_gfs]) / 3.0,
        np.nan,
    )
    t4a_eqw_big3 = np.where(
        all3_fin,
        (t3a_mat[:, j_aifs] + t3a_mat[:, j_ifs] + t3a_mat[:, j_gfs]) / 3.0,
        np.nan,
    )

    w_aifs = float(TP06_PRIOR_WEIGHTS["AIFS"])  # 26.0
    w_ifs = float(TP06_PRIOR_WEIGHTS["IFS"])    # 20.0
    w_gfs = float(TP06_PRIOR_WEIGHTS["GFS"])    # 6.0
    w_big3_sum = w_aifs + w_ifs + w_gfs          # 52.0
    t4b_prior = np.where(
        all3_fin,
        (w_aifs * adj_mat[:, j_aifs] + w_ifs * adj_mat[:, j_ifs] + w_gfs * adj_mat[:, j_gfs]) / w_big3_sum,
        np.nan,
    )
    t4b_priorw_big3 = np.where(
        all3_fin,
        (w_aifs * t3a_mat[:, j_aifs] + w_ifs * t3a_mat[:, j_ifs] + w_gfs * t3a_mat[:, j_gfs]) / w_big3_sum,
        np.nan,
    )

    # 2-model IFS ∩ GFS bridge (for lto_val_tibet_djf__ifs_gfs)
    ig_fin = np.isfinite(adj_mat[:, j_ifs]) & np.isfinite(adj_mat[:, j_gfs])
    t4a_eqw_ifs_gfs = np.where(ig_fin, 0.5 * (t3a_mat[:, j_ifs] + t3a_mat[:, j_gfs]), np.nan)
    t4b_priorw_ifs_gfs = np.where(
        ig_fin,
        (w_ifs * t3a_mat[:, j_ifs] + w_gfs * t3a_mat[:, j_gfs]) / (w_ifs + w_gfs),
        np.nan,
    )

    # All-available weights matching features.py:909-930
    avail = np.isfinite(fc_mat) & np.isfinite(adj_mat)
    pw = _prior_weights_for_order(model_order)
    w_avail = pw[None, :] * avail
    w_sum = w_avail.sum(axis=1, keepdims=True)
    has_any = w_sum[:, 0] > 0.0
    w_norm = np.where(w_sum > 0.0, w_avail / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)

    has_any_hist_resid = (ewma_resid["n_eff"] > 0.0).any(axis=1)
    has_any_hist_raw = (ewma_raw["n_eff"] > 0.0).any(axis=1)

    # Primary T4c: PriorW(AllAvail) over T3a residual-EWMA single models (exact y_prior_adapt on cold-start)
    t4c_t3a_raw = np.where(has_any, np.nansum(t3a_mat * w_norm, axis=1), np.nan)
    t4c_priorw_all_t3a = np.where(has_any_hist_resid, t4c_t3a_raw, y_prior_adapt)

    # Literal features.py:921 (PriorW over T3b)
    t4c_cal_raw = np.where(has_any, np.nansum(t3b_mat * w_norm, axis=1), np.nan)
    t4c_priorw_all_cal = np.where(has_any_hist_raw, t4c_cal_raw, y_prior_adapt)

    # Literal features.py:924-930 (Skill-weighted dynamic EWMA blend + exact cold-start 0.0 guard)
    conf_m = ewma_raw["conf"]
    stdev_m = ewma_raw["ewma_stdev"]
    stdev_filled = np.where(np.isfinite(stdev_m), stdev_m, 3.0)
    noise_m = conf_m * stdev_filled + (1.0 - conf_m) * 3.0
    skill_m = np.power(1.2 + noise_m, -1.65)
    dyn_raw = skill_m * w_norm
    dyn_sum = dyn_raw.sum(axis=1, keepdims=True)
    w_dyn = np.where(dyn_sum > 0.0, dyn_raw / np.where(dyn_sum > 0.0, dyn_sum, 1.0), w_norm)
    t4c_dyn_raw = np.where(has_any, np.nansum(t3b_mat * w_dyn, axis=1), np.nan)
    t4c_priorw_all_dyn = np.where(has_any_hist_raw, t4c_dyn_raw, y_prior_adapt)

    # Composite-EWMA sensitivities (T4a_comp, T4b_comp, T4c_comp): single EWMA pass on composite priors
    base_cols = [
        c
        for c in (
            "station_id",
            "forecast_init_time",
            "forecast_valid_time",
            "forecast_lead_hours",
            "observation_value",
            "split",
        )
        if c in wide.columns
    ]
    comp_work = wide[base_cols].copy()
    comp_work["_t4a_prior"] = t4a_prior
    comp_work["_t4b_prior"] = t4b_prior
    comp_work["_t4c_prior"] = y_prior_adapt
    ewma_comp = compute_ewma_history(
        comp_work,
        ["_t4a_prior", "_t4b_prior", "_t4c_prior"],
        half_life_days=EWMA_HALF_LIFE_DAYS,
        lag_days=EWMA_LAG_DAYS,
        max_window_days=None,
        err_clip=EWMA_ERR_CLIP,
        alpha_k=EWMA_ALPHA_K,
        conf_k=EWMA_CONF_K,
        dedup_policy="mean",
        separate_valid_hours=False,
        excluded_stations=excluded_stations,
        auto_lock_holdout_and_aws=True,
    )
    comp_priors = (t4a_prior, t4b_prior, y_prior_adapt)
    comp_preds: list[np.ndarray] = []
    comp_neffs: list[np.ndarray] = []
    for k, pr_arr in enumerate(comp_priors):
        c_neff = ewma_comp["n_eff"][:, k]
        c_bias = ewma_comp["ewma_bias"][:, k]
        c_alpha = ewma_comp["alpha"][:, k]
        c_has = (c_neff > 0.0) & np.isfinite(c_bias)
        c_corr = np.where(c_has, c_alpha * np.where(c_has, c_bias, 0.0), 0.0)
        comp_preds.append(np.where(np.isfinite(pr_arr), pr_arr - c_corr, np.nan))
        comp_neffs.append(c_neff)

    # Effective history summaries for T4 methods
    neff_big3_mean = (
        ewma_resid["n_eff"][:, j_aifs] + ewma_resid["n_eff"][:, j_ifs] + ewma_resid["n_eff"][:, j_gfs]
    ) / 3.0
    neff_all_wmean = np.where(has_any, (ewma_resid["n_eff"] * w_norm).sum(axis=1), 0.0)
    neff_raw_wmean = np.where(has_any, (ewma_raw["n_eff"] * w_norm).sum(axis=1), 0.0)

    return {
        "t4a_prior": t4a_prior,
        "t4a_eqw_big3": t4a_eqw_big3,
        "t4a_comp": comp_preds[0],
        "t4a_comp_neff": comp_neffs[0],
        "t4b_prior": t4b_prior,
        "t4b_priorw_big3": t4b_priorw_big3,
        "t4b_comp": comp_preds[1],
        "t4b_comp_neff": comp_neffs[1],
        "t4c_priorw_all_t3a": t4c_priorw_all_t3a,
        "t4c_priorw_all_comp": comp_preds[2],
        "t4c_priorw_all_comp_neff": comp_neffs[2],
        "t4c_priorw_all_cal": t4c_priorw_all_cal,
        "t4c_priorw_all_dyn": t4c_priorw_all_dyn,
        "t4a_eqw_ifs_gfs": t4a_eqw_ifs_gfs,
        "t4b_priorw_ifs_gfs": t4b_priorw_ifs_gfs,
        "t4_big3_neff": neff_big3_mean,
        "t4_all_neff": neff_all_wmean,
        "t4_raw_neff": neff_raw_wmean,
    }


def _normalize_slot_keys_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["station_id"] = out["station_id"].astype(str)
    out["forecast_init_time"] = to_utc_ns(out["forecast_init_time"])
    out["forecast_lead_hours"] = pd.to_numeric(out["forecast_lead_hours"]).astype("int16")
    return out


def run_frozen_tp07_with_parity(
    wide: pd.DataFrame,
    *,
    t1_adapt_step_all_avail: np.ndarray | None = None,
    frozen_model_dir: Path = FROZEN_MODEL_DIR,
    locked_predictions_path: Path = LEGACY_LOCKED_PREDICTIONS_PATH,
    locked_lto_path: Path = LEGACY_LOCKED_LTO_PATH,
    max_threads: int = DEFAULT_MAX_THREADS,
) -> tuple[pd.DataFrame, dict[str, Any], TP07DualHeadModel]:
    """Run fresh live pure-CPU frozen TP-0.7 inference on full `108,858`-row `wide` and verify `0.0` parity."""
    enforce_pure_cpu(max_threads=max_threads)
    tp07_model = TP07DualHeadModel.load(frozen_model_dir, verify_sha256=True, num_threads=max_threads)

    # Full unfiltered 108,858-row panel inference (NEVER pass a subset!)
    comps = tp07_model.predict_components(wide, force_cold_start=False)

    # Verify locked_predictions.parquet SHA-256 and exact 46,484-row 1:1 parity
    locked_pred_sha = sha256_file(locked_predictions_path)
    if locked_pred_sha != GATE1_KEY_FILE_DIGESTS["locked_predictions.parquet"]:
        raise AssertionError(
            f"locked_predictions.parquet SHA-256 mismatch: {locked_pred_sha} != "
            f"{GATE1_KEY_FILE_DIGESTS['locked_predictions.parquet']}"
        )
    locked_op = _normalize_slot_keys_frame(pq.read_table(locked_predictions_path).to_pandas())

    eval_mask = (
        (wide["n_models_avail"] >= 3)
        & (
            wide["split"].isin(["val", "test"])
            | (
                (wide["split"] == "holdout_test")
                & (to_utc_ns(wide["forecast_valid_time"]) >= pd.Timestamp("2025-07-15T00:00:00Z"))
            )
        )
    ).to_numpy(dtype=bool)
    n_eval = int(np.sum(eval_mask))
    if n_eval != len(locked_op) or n_eval != 46_484:
        raise AssertionError(f"Expected 46,484 eval rows, got eval_mask={n_eval}, locked_op={len(locked_op)}")

    fresh_eval = _normalize_slot_keys_frame(wide.loc[eval_mask, list(SLOT_KEY)].copy())
    fresh_eval["y_hat"] = comps["y_hat"].to_numpy(dtype=np.float64)[eval_mask]
    fresh_eval["y_cold"] = comps["y_cold"].to_numpy(dtype=np.float64)[eval_mask]
    fresh_eval["y_prior_adapt"] = comps["y_prior_adapt"].to_numpy(dtype=np.float64)[eval_mask]
    for s in (7001, 7002, 7003, 7004, 7005):
        fresh_eval[f"seed_{s}"] = comps[f"seed_{s}"].to_numpy(dtype=np.float64)[eval_mask]
    if t1_adapt_step_all_avail is not None:
        fresh_eval["_fresh_adapt_step"] = np.asarray(t1_adapt_step_all_avail, dtype=np.float64)[eval_mask]

    parity_df = fresh_eval.merge(locked_op, on=list(SLOT_KEY), how="inner", validate="1:1")
    if len(parity_df) != 46_484:
        raise AssertionError(f"1:1 SLOT_KEY merge with locked_predictions gave {len(parity_df)} != 46,484")

    parity_map = [
        ("y_hat", "tp07_pred"),
        ("y_cold", "tp07_cold"),
        ("y_prior_adapt", "tp07_prior"),
        ("seed_7001", "tp07_seed_seed_7001"),
        ("seed_7002", "tp07_seed_seed_7002"),
        ("seed_7003", "tp07_seed_seed_7003"),
        ("seed_7004", "tp07_seed_seed_7004"),
        ("seed_7005", "tp07_seed_seed_7005"),
    ]
    diffs: dict[str, float] = {}
    for col_fresh, col_locked in parity_map:
        d = float(np.max(np.abs(parity_df[col_fresh].to_numpy() - parity_df[col_locked].to_numpy())))
        diffs[col_locked] = d
        if d != 0.0:
            raise AssertionError(f"Frozen TP-0.7 parity broken on {col_fresh} vs {col_locked}: max_abs_diff={d}")

    adapt_step_diff: float | None = None
    if t1_adapt_step_all_avail is not None:
        adapt_step_diff = float(
            np.max(np.abs(parity_df["_fresh_adapt_step"].to_numpy() - parity_df["adapt_lapse_step"].to_numpy()))
        )
        if adapt_step_diff != 0.0:
            raise AssertionError(f"T1 AdaptStep parity broken vs locked adapt_lapse_step: {adapt_step_diff}")

    # Build aligned full-panel frame with TP-0.7 outputs + 1:1 joined legacy & LTO references
    tp07_full = _normalize_slot_keys_frame(wide[list(SLOT_KEY)].copy())
    tp07_full["tp07_pred"] = comps["y_hat"].to_numpy(dtype=np.float64)
    tp07_full["tp07_cold"] = comps["y_cold"].to_numpy(dtype=np.float64)
    tp07_full["tp07_prior"] = comps["y_prior_adapt"].to_numpy(dtype=np.float64)
    tp07_full["tp07_neff"] = comps["n_eff"].to_numpy(dtype=np.float64)
    tp07_full["tp07_gate"] = comps["gate"].to_numpy(dtype=np.float64)

    legacy_keep = [c for c in LEGACY_REF_COLS if c in locked_op.columns]
    tp07_full = tp07_full.merge(
        locked_op[[*SLOT_KEY, *legacy_keep]],
        on=list(SLOT_KEY),
        how="left",
        validate="1:1",
    )

    # Verify locked_lto_predictions.parquet SHA-256 and join 1,832 LTO reference rows 1:1
    locked_lto_sha = sha256_file(locked_lto_path)
    lto_sha_ok = locked_lto_sha == GATE1_KEY_FILE_DIGESTS["locked_lto_predictions.parquet"]
    if not lto_sha_ok:
        raise AssertionError(
            f"locked_lto_predictions.parquet SHA-256 mismatch: {locked_lto_sha} != "
            f"{GATE1_KEY_FILE_DIGESTS['locked_lto_predictions.parquet']}"
        )
    locked_lto = _normalize_slot_keys_frame(pq.read_table(locked_lto_path).to_pandas())
    if len(locked_lto) != 1_832:
        raise AssertionError(f"Expected 1,832 rows in locked_lto_predictions.parquet, got {len(locked_lto)}")
    lto_rename = {
        "lto_tp07_pred": "lto_tp07_pred",
        "lto_fixed_cal_zero_hist": "lto_fixed_cal_zero_hist",
        "adapt_lapse_step": "lto_adapt_lapse_step",
    }
    lto_join = locked_lto[[*SLOT_KEY, *lto_rename.keys()]].rename(columns=lto_rename)
    tp07_full = tp07_full.merge(lto_join, on=list(SLOT_KEY), how="left", validate="1:1")

    n_lto_joined = int(tp07_full["lto_tp07_pred"].notna().sum())
    if n_lto_joined != 1_832:
        raise AssertionError(f"Expected 1,832 joined LTO rows on wide, got {n_lto_joined}")

    # Also verify fresh AdaptStep vs locked LTO adapt_lapse_step
    lto_adapt_step_diff: float | None = None
    if t1_adapt_step_all_avail is not None:
        lto_mask = tp07_full["lto_adapt_lapse_step"].notna().to_numpy(dtype=bool)
        lto_adapt_step_diff = float(
            np.max(
                np.abs(
                    np.asarray(t1_adapt_step_all_avail, dtype=np.float64)[lto_mask]
                    - tp07_full.loc[lto_mask, "lto_adapt_lapse_step"].to_numpy(dtype=np.float64)
                )
            )
        )
        if lto_adapt_step_diff != 0.0:
            raise AssertionError(f"LTO AdaptStep parity broken: {lto_adapt_step_diff}")

    parity_report: dict[str, Any] = {
        "passed": True,
        "frozen_model_bundle_sha256": FROZEN_MODEL_DIR_BUNDLE_SHA256,
        "prior_sha256": FROZEN_PRIOR_DIGEST,
        "operational_locked_rows_checked": 46_484,
        "operational_tp07_pred_max_abs_diff": diffs["tp07_pred"],
        "operational_tp07_cold_max_abs_diff": diffs["tp07_cold"],
        "operational_tp07_prior_max_abs_diff": diffs["tp07_prior"],
        "operational_seeds_max_abs_diff": {
            f"tp07_seed_seed_{s}": diffs[f"tp07_seed_seed_{s}"] for s in (7001, 7002, 7003, 7004, 7005)
        },
        "operational_adapt_lapse_step_max_abs_diff": adapt_step_diff,
        "lto_locked_rows_joined": n_lto_joined,
        "lto_locked_sha256": locked_lto_sha,
        "lto_locked_sha256_verified": lto_sha_ok,
        "lto_adapt_lapse_step_max_abs_diff": lto_adapt_step_diff,
    }
    return tp07_full, parity_report, tp07_model


__all__ = [
    "BOXCAR_LAG_DAYS",
    "BOXCAR_WINDOW_DAYS",
    "EWMA_ALPHA_K",
    "EWMA_CONF_K",
    "EWMA_ERR_CLIP",
    "EWMA_HALF_LIFE_DAYS",
    "EWMA_LAG_DAYS",
    "LEGACY_REF_COLS",
    "apply_adaptive_lapse_tier_t2",
    "apply_single_model_sensitivity_prior",
    "compute_multimodel_bridge_tier_t4",
    "compute_rolling_bias_tiers_t3",
    "compute_tier_t0_t1",
    "fit_lto_adaptive_lapse_prior",
    "fit_single_model_sensitivity_priors",
    "load_frozen_adaptive_lapse_prior",
    "load_operational_gate1_wide",
    "run_frozen_tp07_with_parity",
]
