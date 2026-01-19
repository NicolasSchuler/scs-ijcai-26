"""Configuration for epsilon_loc (H1/H2 validation) experiments.

This module defines:
- EpsLocInstanceConfig: Small instance configurations for H1/H2 validation
- EpsLocRunResult: Results from epsilon_loc experiments
- Constants for experiment parameters (betas, k fractions, MC settings)
- Functions for computing critical beta and regime I betas
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Mapping, get_args

from final._types import DomainType

# Type for regime I spacing schemes
RegimeISpacing = Literal["linear_alpha", "geometric_beta", "dense_critical"]

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class EpsLocInstanceConfig:
    """Configuration for a small instance used in H1/H2 validation.

    Small instances are used to enable thorough epsilon_loc evaluation
    with reasonable computation time.
    """

    domain: DomainType
    n: int
    label: str
    params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        # Convert mutable dict to immutable MappingProxyType
        if isinstance(self.params, dict):
            object.__setattr__(self, "params", MappingProxyType(self.params))


@dataclass
class EpsLocRunResult:
    """Results from a single epsilon_loc experiment configuration.

    Each result corresponds to one (instance, beta, k_fraction) combination
    and aggregates statistics over multiple (context, variable) samples.

    The key metric is eps_loc = ||P̃_i - P_i||_TV where:
    - P_i is the exact conditional distribution
    - P̃_i = E_S[P̃_{i,S}] is the integrated stochastic conditional
    """

    # Identification
    instance_label: str
    domain: str
    n: int
    beta: float
    k_fraction: float  # k/Δ ratio used
    seed: int  # Random seed for this run

    # Core epsilon_loc metrics (aggregated over contexts/variables)
    eps_loc_mean: float
    eps_loc_std: float
    eps_loc_p95: float
    eps_loc_max: float

    # Redundancy proxy σ_i² statistics
    sigma_i2_mean: float
    sigma_i2_max: float

    # Instance diagnostics
    delta_max: int  # Maximum variable degree Δ_max
    alpha_bar: float  # Dobrushin proxy ᾱ(β) for this beta
    tau: float  # Signal density proxy τ

    # Experiment metadata
    n_contexts: int  # Number of reference contexts sampled
    n_variables_per_context: int  # Variables evaluated per context
    n_minibatches: int  # R - Monte Carlo samples for P̃_i

    # Theoretical throughput metrics (from SCS constraint savings)
    # These are computed analytically, not measured empirically
    # Fields with defaults must come after required fields
    replica_multiplier: float = 1.0  # Σ Δ_i / Σ k_i: theoretical speedup factor
    constraint_savings_ratio: float = 0.0  # 1 - Σ k_i / Σ Δ_i: fraction saved
    throughput_gain_percent: float = 0.0  # 100 × (multiplier - 1)

    # Ablation mode tracking (optional, for ablation experiments)
    # These defaults match current behavior for backward compatibility
    replacement_mode: str = "wor"  # "wr" (with replacement) or "wor" (without replacement)
    minibatch_mode: str = "shared"  # "shared" or "per_candidate"

    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "instance_label": self.instance_label,
            "domain": self.domain,
            "n": self.n,
            "beta": self.beta,
            "k_fraction": self.k_fraction,
            "seed": self.seed,
            "eps_loc_mean": self.eps_loc_mean,
            "eps_loc_std": self.eps_loc_std,
            "eps_loc_p95": self.eps_loc_p95,
            "eps_loc_max": self.eps_loc_max,
            "sigma_i2_mean": self.sigma_i2_mean,
            "sigma_i2_max": self.sigma_i2_max,
            "delta_max": self.delta_max,
            "alpha_bar": self.alpha_bar,
            "tau": self.tau,
            "replica_multiplier": self.replica_multiplier,
            "constraint_savings_ratio": self.constraint_savings_ratio,
            "throughput_gain_percent": self.throughput_gain_percent,
            "n_contexts": self.n_contexts,
            "n_variables_per_context": self.n_variables_per_context,
            "n_minibatches": self.n_minibatches,
            "replacement_mode": self.replacement_mode,
            "minibatch_mode": self.minibatch_mode,
            "timestamp": self.timestamp,
        }


# =============================================================================
# Instance Registry
# =============================================================================

EPSLOC_INSTANCES: dict[str, EpsLocInstanceConfig] = {
    # Graph coloring - small Erdos-Renyi graph
    "gc-50": EpsLocInstanceConfig(
        domain="gc",
        n=50,
        label="GC-50",
        params={"q": 3, "p": 0.15},
    ),
    # 3-SAT - small random instance
    "sat-40": EpsLocInstanceConfig(
        domain="sat",
        n=40,
        label="SAT-40",
        params={"alpha": 3.0},
    ),
    # N-Queens - small board
    "nq-20": EpsLocInstanceConfig(
        domain="nqueens",
        n=20,
        label="NQ-20",
        params={},
    ),
    # Sudoku - 4x4 grid (n=2 -> grid_size=4)
    "sudoku-4": EpsLocInstanceConfig(
        domain="sudoku",
        n=2,
        label="SDK-4x4",
        params={},
    ),
    # Sudoku - 9x9 grid (n=3 -> grid_size=9)
    "sudoku-9": EpsLocInstanceConfig(
        domain="sudoku",
        n=3,
        label="SDK-9x9",
        params={},
    ),
}


# =============================================================================
# Experiment Parameters
# =============================================================================

# H1 (Regime II): Stability prediction in NON-CONTRACTIVE regime (ᾱ(β) ≥ 1)
# These beta values produce ᾱ >> 1 for all instances, testing behavior
# when contraction-based guarantees do NOT apply.
H1_BETAS: list[float] = [1.0, 2.0, 10.0]

# H1 (Regime I): Stability prediction in CONTRACTIVE regime (ᾱ(β) < 1)
# Target alpha_bar values for contractive regime testing.
# Beta values are computed per-instance to achieve these ᾱ targets.
#
# Three spacing schemes are available:
# 1. "linear_alpha" (default): Linear in ᾱ space - uniform coverage of contractive regime
# 2. "geometric_beta": Geometric in β space - more samples at low β
# 3. "dense_critical": Dense near ᾱ=1 - focus on near-critical behavior

# Linear spacing in alpha (default) - uniform coverage from weak to near-critical
REGIME_I_ALPHA_TARGETS: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

# Dense near critical point (α → 1) - for studying phase transition behavior
REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL: list[float] = [
    0.5, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94, 0.96, 0.98, 0.99
]

# Number of points for geometric beta spacing
REGIME_I_N_GEOMETRIC_POINTS: int = 10

# H2: Redundancy correlation - fixed beta, sweep k/Δ
H2_BETA: float = 5.0

# k/Δ fractions to sweep (25 values)
# 0.01 = very stochastic, 1.0 = exact evaluation
# Extended coverage with fine-grained sampling throughout
K_FRACTIONS: list[float] = [
    # Low end (stochastic regime, 13 values)
    0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    # High end (fine-grained, 12 values from 0.5 to 1.0)
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 1.0,
]

# Monte Carlo parameters
DEFAULT_N_MINIBATCHES: int = 100  # R - samples for P̃_i = E_S[P̃_{i,S}]
DEFAULT_N_CONTEXTS: int = 50  # States from reference chain
DEFAULT_N_VARS_PER_CONTEXT: int = 10  # Variables to sample per context
DEFAULT_N_SEEDS: int = 25  # Seeds for statistical significance

# Gibbs chain parameters for context collection
DEFAULT_N_BURNIN_SWEEPS: int = 100  # Burn-in before collecting
DEFAULT_N_SPACING_SWEEPS: int = 10  # Spacing between contexts


# =============================================================================
# HIGH-BETA STRESS TEST (Asymptotic Behavior)
# =============================================================================
# Extreme beta values for testing schedule behavior when exact_frac saturates.
# At these betas, α_bar >> 1 (deeply non-contractive), testing if the schedule
# adapts by using large exact_frac (small t_switch).
#
# The bang-bang schedule computes: exact_frac = min(cap, B × (β / β_safe)²)
# At β=500 with typical τ=0.25: β_safe=1.25, ratio=400, raw_frac=7200 → cap
# So the schedule saturates at cap (~0.8-0.9) for all high-beta values.

HIGH_BETA_VALUES: list[float] = [50.0, 100.0, 200.0, 500.0, 1000.0]

# Full k_fraction sweep to identify quality degradation threshold
# Need the complete range to find k_min where eps_loc becomes acceptable
HIGH_BETA_K_FRACTIONS: list[float] = [
    0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40,
    0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0,
]

# Fewer seeds since quality degradation patterns should be clear, not noisy
HIGH_BETA_N_SEEDS: int = 10


# =============================================================================
# Critical Beta Computation Functions
# =============================================================================


def _get_instance_B_matrix(instance_key: str, device: str = "cpu") -> "torch.Tensor":
    """Get constraint overlap matrix B for an instance.

    This is a helper function that creates the model and computes B.

    Args:
        instance_key: Key from EPSLOC_INSTANCES
        device: PyTorch device

    Returns:
        Constraint overlap matrix B of shape (n_vars, n_vars)

    Raises:
        ValueError: If instance_key is not in EPSLOC_INSTANCES
    """
    from final.domains import create_model_and_state

    if instance_key not in EPSLOC_INSTANCES:
        raise ValueError(
            f"Unknown instance key: {instance_key}. "
            f"Available: {list(EPSLOC_INSTANCES.keys())}"
        )

    inst = EPSLOC_INSTANCES[instance_key]
    model, _, _, _, _, _ = create_model_and_state(
        domain=inst.domain,
        n=inst.n,
        n_particles=1,
        device=device,
        **inst.params,
    )
    return model.compute_constraint_overlap_matrix()


@lru_cache(maxsize=16)
def compute_critical_beta_for_instance(instance_key: str, device: str = "cpu") -> float:
    """Compute β* where ᾱ(β*) = 1 for a given instance.

    Uses Brent's root-finding on f(β) = ᾱ(β) - 1.

    The critical beta β* is the threshold between:
    - Regime I (β < β*): Contractive, ᾱ(β) < 1, stationary guarantees apply
    - Regime II (β > β*): Non-contractive, ᾱ(β) ≥ 1, no stationary guarantees

    Args:
        instance_key: Key from EPSLOC_INSTANCES (e.g., "gc-50", "nq-20")
        device: PyTorch device for computation

    Returns:
        Critical β* such that ᾱ(β*) = 1.0

    Raises:
        ValueError: If instance_key is not found or root-finding fails
    """
    from scipy.optimize import brentq

    from shared.theory_metrics import compute_dobrushin_proxy

    B = _get_instance_B_matrix(instance_key, device)

    def f(beta: float) -> float:
        return compute_dobrushin_proxy(B, beta) - 1.0

    # Check boundary values
    alpha_low = compute_dobrushin_proxy(B, 1e-6)
    alpha_high = compute_dobrushin_proxy(B, 100.0)

    if alpha_low >= 1.0:
        # Always non-contractive even at very low beta
        return 1e-6

    if alpha_high < 1.0:
        # Always contractive even at high beta (unusual for CSPs)
        raise ValueError(
            f"Instance {instance_key} has ᾱ(100.0) = {alpha_high:.4f} < 1. "
            "No critical beta exists in [0, 100]."
        )

    # Find root using Brent's method
    beta_star = brentq(f, 1e-6, 100.0, xtol=1e-8)
    return float(beta_star)  # type: ignore[arg-type]  # scipy stubs issue


def _find_beta_for_alpha_target(
    B: "torch.Tensor",
    target_alpha: float,
    beta_critical: float,
) -> float:
    """Find β such that ᾱ(β) ≈ target_alpha using bisection.

    Since ᾱ(β) is monotonically increasing in β (tanh is monotonic),
    we can use binary search in [0, β_critical].

    Args:
        B: Constraint overlap matrix
        target_alpha: Target value for ᾱ(β), must be in (0, 1)
        beta_critical: Critical β* where ᾱ(β*) = 1

    Returns:
        β value such that ᾱ(β) ≈ target_alpha
    """
    from scipy.optimize import brentq

    from shared.theory_metrics import compute_dobrushin_proxy

    def f(beta: float) -> float:
        return compute_dobrushin_proxy(B, beta) - target_alpha

    # Search in [epsilon, beta_critical]
    beta_lo = 1e-8
    beta_hi = beta_critical

    # Verify bracketing
    alpha_lo = compute_dobrushin_proxy(B, beta_lo)
    alpha_hi = compute_dobrushin_proxy(B, beta_hi)

    if alpha_lo > target_alpha:
        # Target is too low, return minimum beta
        return beta_lo
    if alpha_hi < target_alpha:
        # Target is too high, return critical beta
        return beta_hi

    return float(brentq(f, beta_lo, beta_hi, xtol=1e-10))  # type: ignore[arg-type]  # scipy stubs issue


def _compute_geometric_betas(
    beta_critical: float,
    n_points: int = REGIME_I_N_GEOMETRIC_POINTS,
) -> list[float]:
    """Generate geometrically-spaced betas from β_min to β*.

    Uses geometric spacing: β_i = β_min * r^i where r is chosen so that
    β_{n-1} = 0.99 * β* (stay slightly below critical).

    This gives more samples at low β, useful for studying the weak-coupling regime.

    Args:
        beta_critical: Critical β* where ᾱ(β*) = 1
        n_points: Number of beta values to generate

    Returns:
        List of geometrically-spaced beta values
    """
    import numpy as np

    # Start at 1% of critical, end at 99% of critical
    beta_min = 0.01 * beta_critical
    beta_max = 0.99 * beta_critical

    # Generate geometric sequence
    betas = np.geomspace(beta_min, beta_max, n_points)
    return [float(b) for b in betas]


@lru_cache(maxsize=64)
def compute_regime_i_betas_for_instance(
    instance_key: str,
    device: str = "cpu",
    spacing: RegimeISpacing = "linear_alpha",
) -> tuple[float, ...]:
    """Generate beta values in the contractive regime (ᾱ < 1).

    Three spacing schemes are available:
    - "linear_alpha": Betas produce linearly-spaced ᾱ values [0.1, 0.2, ..., 0.95]
    - "geometric_beta": Geometrically-spaced betas (more samples at low β)
    - "dense_critical": Betas produce ᾱ values dense near 1 [0.5, 0.7, ..., 0.99]

    Args:
        instance_key: Key from EPSLOC_INSTANCES (e.g., "gc-50", "nq-20")
        device: PyTorch device for computation
        spacing: Spacing scheme to use

    Returns:
        Tuple of beta values (hashable for caching)

    Example:
        >>> betas = compute_regime_i_betas_for_instance("gc-50", spacing="linear_alpha")
        >>> print(betas)  # 10 beta values with ᾱ ∈ {0.1, 0.2, ..., 0.95}

        >>> betas = compute_regime_i_betas_for_instance("gc-50", spacing="geometric_beta")
        >>> print(betas)  # 10 geometrically-spaced betas

        >>> betas = compute_regime_i_betas_for_instance("gc-50", spacing="dense_critical")
        >>> print(betas)  # 10 betas with ᾱ dense near 1
    """
    # Validate spacing
    valid_spacings = get_args(RegimeISpacing)
    if spacing not in valid_spacings:
        raise ValueError(f"Invalid spacing '{spacing}'. Valid: {valid_spacings}")

    B = _get_instance_B_matrix(instance_key, device)
    beta_critical = compute_critical_beta_for_instance(instance_key, device)

    if spacing == "geometric_beta":
        # Geometric spacing in beta
        betas = _compute_geometric_betas(beta_critical, REGIME_I_N_GEOMETRIC_POINTS)
    elif spacing == "dense_critical":
        # Dense near alpha = 1
        betas = []
        for target_alpha in REGIME_I_ALPHA_TARGETS_DENSE_CRITICAL:
            beta = _find_beta_for_alpha_target(B, target_alpha, beta_critical)
            betas.append(beta)
    else:  # linear_alpha (default)
        # Linear spacing in alpha
        betas = []
        for target_alpha in REGIME_I_ALPHA_TARGETS:
            beta = _find_beta_for_alpha_target(B, target_alpha, beta_critical)
            betas.append(beta)

    return tuple(betas)


def get_all_regime_i_betas(
    device: str = "cpu",
    spacing: RegimeISpacing = "linear_alpha",
) -> dict[str, list[float]]:
    """Compute regime I betas for all instances in EPSLOC_INSTANCES.

    This is the main entry point for getting per-instance contractive
    regime beta values.

    Args:
        device: PyTorch device for computation
        spacing: Spacing scheme ("linear_alpha", "geometric_beta", or "dense_critical")

    Returns:
        Dict mapping instance_key -> list of beta values for Regime I testing

    Example:
        >>> betas = get_all_regime_i_betas(spacing="linear_alpha")
        >>> print(betas["gc-50"])  # 10 beta values with ᾱ ∈ {0.1, ..., 0.95}

        >>> betas = get_all_regime_i_betas(spacing="geometric_beta")
        >>> print(betas["gc-50"])  # 10 geometrically-spaced betas
    """
    result = {}
    for instance_key in EPSLOC_INSTANCES:
        result[instance_key] = list(
            compute_regime_i_betas_for_instance(instance_key, device, spacing)
        )
    return result
