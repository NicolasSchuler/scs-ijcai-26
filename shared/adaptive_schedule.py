"""
Adaptive k(t) Schedule for Stochastic Constraint Sampling.

This module provides the empirically-derived adaptive schedule for choosing
the minibatch size k during simulated annealing with SCS.

Final formula validated through Phase 2L experiments (Tests 1-8):
- Bang-bang schedule: k=1 (exploration) then k=Δ (refinement)
- exact_frac = max(floor, min(cap, B × (β_max / (C × τ))^E))
- β-clipping during stochastic phase to prevent overconfident moves

See docs/adaptive_schedule_formula.md for detailed documentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


# =============================================================================
# FINAL VALIDATED PARAMETERS (Phase 2L)
# =============================================================================

# Formula parameters
C = 5.0       # Coefficient for beta_safe = C × τ
E = 2         # Exponent for ratio^E
B = 0.045     # Base coefficient
CAP_MIN = 0.28  # Minimum cap value
FLOOR = 0.20    # Minimum exact_frac (helps high-τ domains like N-Queens)

# β-clipping factor (applied during stochastic phase)
BETA_CLIP_FACTOR = 0.8

# Pre-defined τ values for common domains
# τ = s / Δ_max where s = max violations a single variable can cause
TAU_NQUEENS = 1.0          # High redundancy, each constraint is informative
TAU_GRAPH_COLORING = 0.26  # Moderate redundancy (tuned from 0.33)
TAU_SAT = 0.19             # Lower redundancy, sparse constraints
TAU_SUDOKU = 0.11          # Low redundancy but Regime II (stability-limited)

# Domain lookup
DOMAIN_TAU = {
    "nqueens": TAU_NQUEENS,
    "gc": TAU_GRAPH_COLORING,
    "graph_coloring": TAU_GRAPH_COLORING,
    "sat": TAU_SAT,
    "sat3": TAU_SAT,
    "sudoku": TAU_SUDOKU,
}


# =============================================================================
# SCHEDULE IMPLEMENTATION
# =============================================================================

@dataclass
class ScheduleParams:
    """Parameters for the adaptive schedule.

    Attributes:
        tau: Signal density proxy (τ = s / Δ_max)
        beta_max: Maximum inverse temperature for annealing
        beta_safe: Threshold below which cheap updates are safe (C × τ)
        exact_frac: Fraction of sweeps in exact phase
        cap: Maximum exact_frac for this τ
        beta_clip: β value to clip to during stochastic phase
    """

    tau: float
    beta_max: float
    beta_safe: float = field(init=False)
    exact_frac: float = field(init=False)
    cap: float = field(init=False)
    beta_clip: float = field(init=False)

    def __post_init__(self):
        # beta_safe = C × τ
        self.beta_safe = C * self.tau

        # cap = cap_min + (1 - cap_min) × (1 - τ)
        # High τ → low cap (can't save much), Low τ → high cap (can save more)
        self.cap = CAP_MIN + (1 - CAP_MIN) * (1 - self.tau)
        self.cap = max(0.10, min(0.95, self.cap))

        # exact_frac = B × (β_max / beta_safe)^E
        ratio = self.beta_max / self.beta_safe if self.beta_safe > 0 else float('inf')
        raw_frac = B * (ratio ** E)

        # Clamp to [floor, cap]
        self.exact_frac = max(FLOOR, min(self.cap, raw_frac))

        # β-clipping for stochastic phase
        self.beta_clip = BETA_CLIP_FACTOR * C * self.tau

    @property
    def t_switch(self) -> float:
        """Time at which to switch from exploration (k=1) to refinement (k=Δ)."""
        return 1.0 - self.exact_frac

    @property
    def cost_ratio(self) -> float:
        """Expected cost ratio vs always-exact.

        Approximate: exploration phase has negligible cost (k=1),
        refinement phase costs exact_frac of total.
        """
        return self.exact_frac

    @property
    def savings(self) -> float:
        """Expected cost savings as percentage."""
        return (1.0 - self.cost_ratio) * 100


def adaptive_schedule(
    t: float,
    delta: int,
    params: ScheduleParams,
    return_beta_clip: bool = False,
) -> int | tuple[int, float | None]:
    """
    Compute k for the adaptive two-phase (bang-bang) schedule.

    Parameters:
    -----------
    t : float
        Normalized time in [0, 1], where t = sweep / n_sweeps
    delta : int
        Degree of current variable (number of incident constraints)
    params : ScheduleParams
        Schedule parameters (tau, beta_max)
    return_beta_clip : bool
        If True, also return the β-clip value (None if in exact phase)

    Returns:
    --------
    k : int
        Number of constraints to sample (1 or delta)
    beta_clip : float | None (only if return_beta_clip=True)
        β value to clip to during stochastic phase, None if exact
    """
    if delta <= 1:
        k = delta
        beta_clip = None
    elif t < params.t_switch:
        k = 1  # Exploration phase (stochastic)
        beta_clip = params.beta_clip
    else:
        k = delta  # Refinement phase (exact)
        beta_clip = None

    if return_beta_clip:
        return k, beta_clip
    return k


def create_schedule_fn(
    tau: float,
    beta_max: float,
    with_beta_clip: bool = False,
) -> Callable:
    """
    Create a schedule function with fixed parameters.

    Parameters:
    -----------
    tau : float
        Signal density proxy for the problem instance
    beta_max : float
        Maximum inverse temperature for annealing
    with_beta_clip : bool
        If True, returned function also returns beta_clip value

    Returns:
    --------
    schedule_fn : Callable
        Function that takes (t, delta) and returns k (and optionally beta_clip)
    """
    params = ScheduleParams(tau=tau, beta_max=beta_max)

    if with_beta_clip:
        def schedule_fn(t: float, delta: int) -> tuple[int, float | None]:
            return adaptive_schedule(t, delta, params, return_beta_clip=True)
    else:
        def schedule_fn(t: float, delta: int) -> int:
            return adaptive_schedule(t, delta, params)

    return schedule_fn


def get_tau_for_domain(domain: str) -> float:
    """Get the τ value for a domain.

    Parameters:
    -----------
    domain : str
        Domain name (e.g., "nqueens", "gc", "sat", "sudoku")

    Returns:
    --------
    tau : float
        Signal density proxy for the domain

    Raises:
    -------
    ValueError
        If domain is not recognized
    """
    domain_lower = domain.lower().replace("-", "_").replace(" ", "_")

    if domain_lower in DOMAIN_TAU:
        return DOMAIN_TAU[domain_lower]

    # Try partial matches
    for key, tau in DOMAIN_TAU.items():
        if key in domain_lower or domain_lower in key:
            return tau

    raise ValueError(
        f"Unknown domain: {domain}. "
        f"Known domains: {list(DOMAIN_TAU.keys())}"
    )


# =============================================================================
# UTILITIES
# =============================================================================

def compute_exact_frac(tau: float, beta_max: float) -> float:
    """Compute exact_frac without creating full ScheduleParams object."""
    beta_safe = C * tau
    cap = CAP_MIN + (1 - CAP_MIN) * (1 - tau)
    cap = max(0.10, min(0.95, cap))
    ratio = beta_max / beta_safe if beta_safe > 0 else float('inf')
    raw_frac = B * (ratio ** E)
    return max(FLOOR, min(cap, raw_frac))


def print_schedule_info(params: ScheduleParams) -> None:
    """Print information about the schedule parameters."""
    print(f"Adaptive Schedule Parameters:")
    print(f"  τ (signal density):      {params.tau:.3f}")
    print(f"  β_max:                   {params.beta_max:.1f}")
    print(f"  β_safe (C × τ):          {params.beta_safe:.2f}")
    print(f"  β_max / β_safe:          {params.beta_max / params.beta_safe:.2f}")
    print(f"  cap:                     {params.cap * 100:.1f}%")
    print(f"  exact_frac:              {params.exact_frac * 100:.1f}%")
    print(f"  t_switch:                {params.t_switch:.3f}")
    print(f"  β_clip (stochastic):     {params.beta_clip:.2f}")
    print(f"  expected savings:        {params.savings:.1f}%")


def print_formula_summary() -> None:
    """Print the formula and parameter summary."""
    print("=" * 70)
    print("ADAPTIVE k(t) SCHEDULE - FINAL FORMULA")
    print("=" * 70)
    print()
    print("Formula:")
    print("  exact_frac = max(floor, min(cap, B × (β_max / (C × τ))^E))")
    print("  cap = cap_min + (1 - cap_min) × (1 - τ)")
    print("  k(t) = 1 if t < (1 - exact_frac) else Δ")
    print("  β_eff = min(β, β_clip) when k < Δ")
    print()
    print("Parameters:")
    print(f"  C = {C}  (coefficient for β_safe = C × τ)")
    print(f"  E = {E}  (exponent)")
    print(f"  B = {B}  (base coefficient)")
    print(f"  cap_min = {CAP_MIN}  (minimum cap)")
    print(f"  floor = {FLOOR}  (minimum exact_frac)")
    print(f"  β_clip_factor = {BETA_CLIP_FACTOR}  (β_clip = factor × C × τ)")
    print()
    print("Domain τ values:")
    for name, tau in DOMAIN_TAU.items():
        print(f"  {name}: τ = {tau}")
    print()


if __name__ == "__main__":
    print_formula_summary()

    # Demo: print schedule info for each domain at various beta_max
    domains = [
        ("N-Queens", TAU_NQUEENS),
        ("Graph Coloring", TAU_GRAPH_COLORING),
        ("3-SAT", TAU_SAT),
        ("Sudoku", TAU_SUDOKU),
    ]

    for domain_name, tau in domains:
        print(f"\n{'=' * 70}")
        print(f"{domain_name} (τ = {tau})")
        print(f"{'=' * 70}")

        for beta_max in [2.0, 5.0, 10.0]:
            print(f"\nβ_max = {beta_max}")
            print("-" * 50)
            params = ScheduleParams(tau=tau, beta_max=beta_max)
            print_schedule_info(params)
