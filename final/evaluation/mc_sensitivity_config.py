"""Configuration for MC integration sensitivity experiments.

This module defines:
- MCSensitivityRunResult: Results from MC sensitivity experiments
- Constants for experiment parameters (R values, k fractions, MC settings)

The goal is to quantify how sensitive epsilon_loc is to the Monte Carlo sample
size R (n_minibatches), addressing the reviewer question: "Is R=100 enough?"

Note: mc_sensitivity mode uses ANNEALING_INSTANCES from annealing_config.py
for instance configuration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class MCSensitivityRunResult:
    """Results from a single MC sensitivity experiment configuration.

    Each result corresponds to one (instance, beta, k_fraction, n_minibatches, seed)
    combination using CACHED contexts. The key insight is that the same contexts
    are reused for all R values to isolate MC error from context selection variance.

    The key metric is eps_loc = ||P_tilde_i - P_i||_TV where:
    - P_i is the exact conditional distribution
    - P_tilde_i = E_S[P_tilde_{i,S}] is the integrated stochastic conditional
    - R = n_minibatches is the number of MC samples used to estimate P_tilde_i
    """

    # Identification
    instance_label: str
    domain: str
    n: int
    beta: float
    k_fraction: float  # k/Delta ratio used
    n_minibatches: int  # R value being tested
    seed: int  # Context cache seed (same contexts for all R values)
    eps_loc_seed: int  # Seed for variable selection within contexts

    # Core epsilon_loc metrics (aggregated over contexts/variables)
    eps_loc_mean: float
    eps_loc_std: float
    eps_loc_p95: float
    eps_loc_max: float

    # Redundancy proxy sigma_i^2 statistics
    sigma_i2_mean: float
    sigma_i2_max: float

    # Instance diagnostics
    delta_max: int  # Maximum variable degree Delta_max
    alpha_bar: float  # Dobrushin proxy alpha_bar(beta) for this beta
    tau: float  # Signal density proxy tau

    # Experiment metadata
    n_contexts: int  # Number of reference contexts (cached)
    n_variables_per_context: int  # Variables evaluated per context
    context_cache_hash: str  # Identifies which cached contexts were used

    # Instance generation seed (optional; enables multi-instance experiments)
    instance_seed: int | None = None

    # Timestamp (field with default must come last)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "instance_label": self.instance_label,
            "domain": self.domain,
            "n": self.n,
            "instance_seed": self.instance_seed,
            "beta": self.beta,
            "k_fraction": self.k_fraction,
            "n_minibatches": self.n_minibatches,
            "seed": self.seed,
            "eps_loc_seed": self.eps_loc_seed,
            "eps_loc_mean": self.eps_loc_mean,
            "eps_loc_std": self.eps_loc_std,
            "eps_loc_p95": self.eps_loc_p95,
            "eps_loc_max": self.eps_loc_max,
            "sigma_i2_mean": self.sigma_i2_mean,
            "sigma_i2_max": self.sigma_i2_max,
            "delta_max": self.delta_max,
            "alpha_bar": self.alpha_bar,
            "tau": self.tau,
            "n_contexts": self.n_contexts,
            "n_variables_per_context": self.n_variables_per_context,
            "context_cache_hash": self.context_cache_hash,
            "timestamp": self.timestamp,
        }


# =============================================================================
# Experiment Parameters
# =============================================================================

# R values (n_minibatches) to test for MC sensitivity
# These span from potentially insufficient (25) to likely sufficient (200)
DEFAULT_R_VALUES: list[int] = [25, 50, 100, 200]

# k/Delta fractions (subset of full eps_loc sweep for efficiency)
# Focus on low-to-moderate stochastic regimes where MC error matters
DEFAULT_MC_SENS_K_FRACTIONS: list[float] = [0.02, 0.05, 0.1, 0.2]

# Chain sampling parameters (smaller than full eps_loc for efficiency)
# These determine how many (context, variable) pairs we evaluate
DEFAULT_MC_SENS_N_CONTEXTS: int = 20  # States from reference chain
DEFAULT_MC_SENS_N_VARS_PER_CONTEXT: int = 5  # Variables per context
DEFAULT_MC_SENS_EPS_LOC_SEEDS: int = 3  # Variable selection seeds

# Gibbs chain parameters for context collection
DEFAULT_MC_SENS_N_BURNIN_SWEEPS: int = 100  # Burn-in before collecting
DEFAULT_MC_SENS_N_SPACING_SWEEPS: int = 10  # Spacing between contexts
