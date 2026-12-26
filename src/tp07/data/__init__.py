"""Data loading, daily-deduplicated causal history, and Research AWS parity bridge."""

from __future__ import annotations

from tp07.data.history import (
    compute_ewma_history,
    compute_tp06_equal_weight_history,
    compute_tp06_fixed_cal,
)
from tp07.data.loader import (
    SLOT_KEY,
    _pivot_long_to_wide,
    compute_multimodel_spread,
    enforce_operational_invariants,
    load_operational_long,
    load_operational_wide,
)
from tp07.data.research_aws import (
    causal_asof_by_station_ns,
    causal_asof_global_ns,
    collapse_max_avail_ns,
    compute_detrended_spatial_for_targets,
    compute_freshness_weight,
    enrich_aws_d5_from_frames,
    enrich_aws_d7_from_frames,
    haversine_matrix_km,
    load_research_aws_long,
    load_research_aws_wide,
    verify_all_avail_columns,
    verify_single_avail_column,
)

__all__ = [
    "SLOT_KEY",
    "_pivot_long_to_wide",
    "causal_asof_by_station_ns",
    "causal_asof_global_ns",
    "collapse_max_avail_ns",
    "compute_detrended_spatial_for_targets",
    "compute_ewma_history",
    "compute_freshness_weight",
    "compute_multimodel_spread",
    "compute_tp06_equal_weight_history",
    "compute_tp06_fixed_cal",
    "enforce_operational_invariants",
    "enrich_aws_d5_from_frames",
    "enrich_aws_d7_from_frames",
    "haversine_matrix_km",
    "load_operational_long",
    "load_operational_wide",
    "load_research_aws_long",
    "load_research_aws_wide",
    "verify_all_avail_columns",
    "verify_single_avail_column",
]
