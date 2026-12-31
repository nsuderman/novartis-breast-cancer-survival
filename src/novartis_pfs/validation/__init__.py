"""Anti-overfit validation harness: Lock-Box CV, Shift Cohorts, Placebo Gate, Shared-Error Audit."""
from novartis_pfs.validation.harness import (
    SEEDS_DEV,
    SEED_LOCKBOX,
    PlaceboGateResult,
    build_dense_trial_proxy_mask,
    build_shift_cohorts,
    evaluate_oof,
    run_placebo_gate,
    shared_error_pair_accuracy,
)

__all__ = [
    "SEEDS_DEV",
    "SEED_LOCKBOX",
    "PlaceboGateResult",
    "build_dense_trial_proxy_mask",
    "build_shift_cohorts",
    "evaluate_oof",
    "run_placebo_gate",
    "shared_error_pair_accuracy",
]
