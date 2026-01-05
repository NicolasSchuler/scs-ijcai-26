"""
Evaluation module for IJCAI-26 experiments.

Provides tools for:
1. Annealing experiments comparing exact vs SCS schedules
2. Epsilon_loc experiments for H1/H2 hypothesis validation
"""
from .annealing_config import (
    ANNEALING_INSTANCES,
    DEFAULT_BETA_MAX_VALUES,
    DEFAULT_N_SEEDS,
    AnnealingRunResult,
    InstanceConfig,
)
from .annealing_runner import (
    load_results_jsonl,
    print_summary,
    run_annealing_comparison,
)
from .eps_loc_config import (
    DEFAULT_N_CONTEXTS,
    DEFAULT_N_MINIBATCHES,
    DEFAULT_N_VARS_PER_CONTEXT,
    EPSLOC_INSTANCES,
    EpsLocInstanceConfig,
    EpsLocRunResult,
    H1_BETAS,
    H2_BETA,
    K_FRACTIONS,
)
from .eps_loc_runner import (
    load_eps_loc_results,
    print_eps_loc_summary,
    run_eps_loc_experiments,
)

__all__ = [
    # Annealing Config
    "InstanceConfig",
    "AnnealingRunResult",
    "ANNEALING_INSTANCES",
    "DEFAULT_BETA_MAX_VALUES",
    "DEFAULT_N_SEEDS",
    # Annealing Runner
    "run_annealing_comparison",
    "load_results_jsonl",
    "print_summary",
    # Epsilon_loc Config
    "EpsLocInstanceConfig",
    "EpsLocRunResult",
    "EPSLOC_INSTANCES",
    "H1_BETAS",
    "H2_BETA",
    "K_FRACTIONS",
    "DEFAULT_N_MINIBATCHES",
    "DEFAULT_N_CONTEXTS",
    "DEFAULT_N_VARS_PER_CONTEXT",
    # Epsilon_loc Runner
    "run_eps_loc_experiments",
    "load_eps_loc_results",
    "print_eps_loc_summary",
]
