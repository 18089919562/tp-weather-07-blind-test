"""TP06-parity scoring, exact cohort evaluators, anti-leakage verification, and reproduction audit."""

from __future__ import annotations

from tp07.eval.anti_leakage import (
    AntiLeakageError,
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
    run_full_anti_leakage_suite,
)
from tp07.eval.cohorts import (
    EXPECTED_AWS_COHORT_COUNTS,
    EXPECTED_OP_COHORT_COUNTS,
    evaluate_operational_cohorts,
    evaluate_research_aws_cohorts,
    leave_tibet_out_masks,
    operational_cohort_masks,
    research_aws_cohort_masks,
    verify_aws_cohort_denominators,
    verify_operational_cohort_denominators,
)
from tp07.eval.scoring import (
    score_paired_comparison,
    score_panel,
    score_panel_tp06_tables,
    score_single_model,
    weekly_dirichlet_bootstrap,
)


def __getattr__(name: str):
    if name == "run_tp06_repro_audit":
        from tp07.eval.repro_audit import run_tp06_repro_audit

        return run_tp06_repro_audit
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AntiLeakageError",
    "AuditResult",
    "EXPECTED_AWS_COHORT_COUNTS",
    "EXPECTED_OP_COHORT_COUNTS",
    "check_al01_holdout_and_aws_isolation",
    "check_al02_v11_table_causality",
    "check_al03_cold_start_features",
    "check_al04_global_age_and_timestamp_ban",
    "check_al05_zero_era5_and_research",
    "check_al06_cpu_and_readonly_immutability",
    "check_three_lead_dedup_invariance",
    "evaluate_operational_cohorts",
    "evaluate_research_aws_cohorts",
    "leave_tibet_out_masks",
    "operational_cohort_masks",
    "research_aws_cohort_masks",
    "run_al02_future_perturbation_canary",
    "run_al02_holdout_perturbation_canary",
    "run_full_anti_leakage_suite",
    "run_tp06_repro_audit",
    "score_paired_comparison",
    "score_panel",
    "score_panel_tp06_tables",
    "score_single_model",
    "verify_aws_cohort_denominators",
    "verify_operational_cohort_denominators",
    "weekly_dirichlet_bootstrap",
]
