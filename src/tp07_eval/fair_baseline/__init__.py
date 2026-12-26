"""Item 1 Fair Single-Model Baselines package (Tiers T0–T5, Attribution, 30 Research AWS & Canaries).

Uses lazy `__getattr__` for `run_fair_baseline` symbols so `python -m tp07_eval.fair_baseline.run_fair_baseline`
executes with zero `runpy` RuntimeWarning.
"""

from __future__ import annotations

from typing import Any

from tp07_eval.fair_baseline.aws_eval import (
    AWS_BREAKDOWN_COLUMNS,
    detect_cross_model_dz_sign_flips,
    evaluate_research_aws_fair_baselines,
)
from tp07_eval.fair_baseline.calibration import (
    BOXCAR_LAG_DAYS,
    BOXCAR_WINDOW_DAYS,
    EWMA_ALPHA_K,
    EWMA_ERR_CLIP,
    EWMA_HALF_LIFE_DAYS,
    EWMA_LAG_DAYS,
    apply_adaptive_lapse_tier_t2,
    apply_single_model_sensitivity_prior,
    compute_multimodel_bridge_tier_t4,
    compute_rolling_bias_tiers_t3,
    compute_tier_t0_t1,
    fit_lto_adaptive_lapse_prior,
    fit_single_model_sensitivity_priors,
    load_frozen_adaptive_lapse_prior,
    load_operational_gate1_wide,
    run_frozen_tp07_with_parity,
)

_LAZY_RUN_EXPORTS: frozenset[str] = frozenset(
    {
        "ATTRIBUTION_COLUMNS",
        "H2H_COLUMNS",
        "PER_LEAD_MONTHLY_COLUMNS",
        "PER_STATION_COLUMNS",
        "run_fair_baseline_pipeline",
        "run_fb_al01_holdout_aws_canary",
        "run_fb_al02_future_canary",
        "run_fb_al03_three_lead_dedup_canary",
        "run_fb_al04_lto_zero_tibet_canary",
        "run_fb_al05_readonly_guard_canary",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_RUN_EXPORTS:
        from tp07_eval.fair_baseline import run_fair_baseline as _rfb

        return getattr(_rfb, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ATTRIBUTION_COLUMNS",
    "AWS_BREAKDOWN_COLUMNS",
    "BOXCAR_LAG_DAYS",
    "BOXCAR_WINDOW_DAYS",
    "EWMA_ALPHA_K",
    "EWMA_ERR_CLIP",
    "EWMA_HALF_LIFE_DAYS",
    "EWMA_LAG_DAYS",
    "H2H_COLUMNS",
    "PER_LEAD_MONTHLY_COLUMNS",
    "PER_STATION_COLUMNS",
    "apply_adaptive_lapse_tier_t2",
    "apply_single_model_sensitivity_prior",
    "compute_multimodel_bridge_tier_t4",
    "compute_rolling_bias_tiers_t3",
    "compute_tier_t0_t1",
    "detect_cross_model_dz_sign_flips",
    "evaluate_research_aws_fair_baselines",
    "fit_lto_adaptive_lapse_prior",
    "fit_single_model_sensitivity_priors",
    "load_frozen_adaptive_lapse_prior",
    "load_operational_gate1_wide",
    "run_fair_baseline_pipeline",
    "run_fb_al01_holdout_aws_canary",
    "run_fb_al02_future_canary",
    "run_fb_al03_three_lead_dedup_canary",
    "run_fb_al04_lto_zero_tibet_canary",
    "run_fb_al05_readonly_guard_canary",
    "run_frozen_tp07_with_parity",
]
