"""
IJCAI-26 SCS Final Experiment Infrastructure.

Clean, reproducible test harness with Phase 2L validated parameters.
Tau values are computed from problem structure, not hardcoded.

Usage:
    from final import create_schedule_fn, run_single_test, run_test_matrix
    from final import get_tau, compute_tau
    from final.constants import N_SWEEPS, N_PARTICLES, BETA_MAX_PRIMARY

Example:
    # Compute tau for N-Queens n=15
    tau = get_tau("nqueens", 15)

    # Create schedule
    schedule_fn = create_schedule_fn(tau=tau, beta_max=10.0)

    # Run test
    violations, checks, time_sec, time_constraint_sec = run_single_test(
        domain="nqueens", n=15, tau=tau, beta_max=10.0,
        schedule_fn=schedule_fn, device="cpu", seed=0
    )
"""

# Constants (source of truth)
from .constants import (
    # Schedule parameters
    C,
    E,
    B,
    CAP_MIN,
    FLOOR,
    BETA_CLIP_FACTOR,
    # Annealing parameters
    BETA_START,
    N_SWEEPS,
    N_PARTICLES,
    # Test matrix
    TEST_DOMAINS,
    BETA_MAX_PRIMARY,
    BETA_MAX_EXTENDED,
    N_SEEDS,
    # Instance generation
    INSTANCE_SEED,
    # Performance
    USE_TORCH_COMPILE,
    PENALTY_STRENGTH,
    QUALITY_THRESHOLD,
)

# Schedule
from .schedule import ScheduleParams, create_schedule_fn, get_schedule_info

# Domains (including tau computation)
from .domains import (
    create_model_and_state,
    get_tau,
    compute_tau,
    clear_tau_cache,
    TauResult,
)

# Test harness
from .test_harness import (
    TestResult,
    ConfigResult,
    run_single_test,
    run_test_matrix,
    compute_exact_baselines,
    print_results_table,
    save_results,
    load_results,
)

# Diagnostics
from .diagnostics import (
    InstanceDiagnostics,
    compute_diagnostics,
    compute_alpha_bar,
    compute_alpha_bar_curve,
    format_diagnostics,
    format_diagnostics_csv,
)

__all__ = [
    # Constants
    "C",
    "E",
    "B",
    "CAP_MIN",
    "FLOOR",
    "BETA_CLIP_FACTOR",
    "BETA_START",
    "N_SWEEPS",
    "N_PARTICLES",
    "TEST_DOMAINS",
    "BETA_MAX_PRIMARY",
    "BETA_MAX_EXTENDED",
    "N_SEEDS",
    "INSTANCE_SEED",
    "USE_TORCH_COMPILE",
    "PENALTY_STRENGTH",
    "QUALITY_THRESHOLD",
    # Schedule
    "ScheduleParams",
    "create_schedule_fn",
    "get_schedule_info",
    # Domains
    "create_model_and_state",
    "get_tau",
    "compute_tau",
    "clear_tau_cache",
    "TauResult",
    # Test harness
    "TestResult",
    "ConfigResult",
    "run_single_test",
    "run_test_matrix",
    "compute_exact_baselines",
    "print_results_table",
    "save_results",
    "load_results",
    # Diagnostics
    "InstanceDiagnostics",
    "compute_diagnostics",
    "compute_alpha_bar",
    "compute_alpha_bar_curve",
    "format_diagnostics",
    "format_diagnostics_csv",
]
