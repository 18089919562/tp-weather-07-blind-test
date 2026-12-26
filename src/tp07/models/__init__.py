"""TP-Weather 0.7 Round 1 Modeling Backbone (`tp07.models`).

Exports Upgrade ① (`AdaptiveLapsePrior`, `AdaptiveLapseConfig`, `SimpleWinterLapsePrior`,
`apply_static_lapse_prior`, `LAPSE_ALLOWED_INPUT_FEATURES`) cleanly without introducing
import-order coupling with Upgrade ② submodules (`features`, `cold_head`, `hist_head`, `dual_head`).
"""

from tp07.models.adaptive_lapse import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_DIAGNOSTICS_FILENAME,
    DEFAULT_MODEL_FILENAME,
    LAPSE_ALLOWED_INPUT_FEATURES,
    LAPSE_TOPO_INPUT_FEATURES,
    LAPSE_WX_INPUT_FEATURES,
    AdaptiveLapseConfig,
    AdaptiveLapsePrior,
    SimpleWinterLapsePrior,
    apply_static_lapse_prior,
    run_adaptive_lapse_fit_and_cv,
)

__all__ = [
    "AdaptiveLapseConfig",
    "AdaptiveLapsePrior",
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_DIAGNOSTICS_FILENAME",
    "DEFAULT_MODEL_FILENAME",
    "LAPSE_ALLOWED_INPUT_FEATURES",
    "LAPSE_TOPO_INPUT_FEATURES",
    "LAPSE_WX_INPUT_FEATURES",
    "SimpleWinterLapsePrior",
    "apply_static_lapse_prior",
    "run_adaptive_lapse_fit_and_cv",
]
