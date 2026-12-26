"""Milestone M3 (`ext_vars`): F7 Lightweight Official Backfill, F8 10m Wind Speed, F9 Day 1–3 Tmax/Tmin.

All modules enforce pure CPU (`max_threads=2`), zero holdout/AWS tuning, strict provenance,
and zero mutations to read-only legacy assets.
"""

from __future__ import annotations

__all__ = [
    "backfill_common",
    "backfill_ecmwf",
    "backfill_gfs",
    "backfill_ogimet",
    "run_backfill",
    "wind_prior",
    "wind_data",
    "wind_model",
    "run_wind10m",
    "tmax_tmin_prior",
    "tmax_tmin_data",
    "tmax_tmin_model",
    "run_tmax_tmin",
]
