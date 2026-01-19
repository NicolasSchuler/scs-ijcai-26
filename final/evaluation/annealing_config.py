"""
Annealing Experiment Configuration for IJCAI-26.

Data structures and configuration for comparing exact vs SCS annealing schedules.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Mapping

from final._types import BaselineScheduleType, DomainType


@dataclass(frozen=True)
class InstanceConfig:
    """Configuration for a single problem instance.

    Note: params is stored as a MappingProxyType for true immutability.
    You can pass a regular dict when creating an instance; it will be
    converted automatically.

    instance_seed: Seed for instance generation (enables multi-instance experiments).
                   If None, uses global INSTANCE_SEED from constants.
    """

    domain: DomainType
    n: int
    label: str  # Human-readable label, e.g., "GC-100"
    params: Mapping = field(default_factory=lambda: MappingProxyType({}))
    key: str | None = None  # Registry key if sourced from ANNEALING_INSTANCES
    instance_seed: int | None = None  # None = use global INSTANCE_SEED

    def __post_init__(self) -> None:
        """Convert params dict to MappingProxyType for immutability."""
        if isinstance(self.params, dict):
            object.__setattr__(self, "params", MappingProxyType(self.params))


@dataclass
class AnnealingRunResult:
    """Result of a single annealing run.

    Extended to capture per-particle violations for statistical analysis
    (bootstrap CI, ROPE, Wilcoxon, etc).
    """

    # Identification
    instance_label: str
    domain: DomainType
    n: int
    beta_max: float
    seed: int
    schedule_type: BaselineScheduleType

    # Core metrics
    final_violations: float  # Mean across particles (backward compat)
    total_constraint_checks: int
    time_sec: float
    time_constraint_checks_sec: float

    # Schedule info
    tau: float
    instance_key: str | None = None  # Registry key (if available)
    instance_seed: int | None = None  # Instance generation seed (for multi-instance experiments)
    # Phase transition point: t_switch for "scs" (k=1→delta), exact_frac for "scs-front" (k=delta→1)
    t_switch: float | None = None

    # NEW: Per-particle data for statistical analysis
    final_violations_std: float = 0.0  # Std across particles
    final_violations_per_particle: list[float] | None = None  # Raw data [n_particles]

    # NEW: Trajectory data (optional, for diagnostics) - legacy format
    trajectory_means: list[float] | None = None  # [n_checkpoints]
    trajectory_stds: list[float] | None = None  # [n_checkpoints]

    # NEW: Compute-aware checkpoint data (preferred over trajectory_*)
    # Each dict contains: sweep, t, checks_so_far, time_so_far_sec,
    # violations_mean, violations_std, violations_min, violations_per_particle
    checkpoints: list[dict] | None = None

    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        return asdict(self)


@dataclass
class SensitivityRunResult:
    """Result of a sensitivity analysis run."""

    # Identification
    instance_label: str
    domain: DomainType
    n: int
    beta_max: float
    seed: int
    schedule_type: BaselineScheduleType  # Typically "scs" for sensitivity analysis

    # Core metrics
    final_violations: float
    total_constraint_checks: int
    time_sec: float
    time_constraint_checks_sec: float

    # Schedule info
    tau: float

    # Sensitivity parameter being varied (required fields before defaults)
    param_name: str  # "B" or "f_min"
    param_value: float
    instance_seed: int | None = None  # Instance generation seed (for multi-instance experiments)

    # Optional/default fields last
    t_switch: float | None = None

    # Per-particle data for statistical analysis (matching AnnealingRunResult)
    final_violations_std: float = 0.0
    final_violations_per_particle: list[float] | None = None

    # Compute-aware checkpoint data for TTT/TTS/AUC metrics
    checkpoints: list[dict] | None = None

    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        return asdict(self)


# =============================================================================
# INSTANCE REGISTRY
# =============================================================================
# Default instances for annealing experiments

ANNEALING_INSTANCES: dict[str, InstanceConfig] = {
    "gc-100": InstanceConfig(
        domain="gc",
        n=100,
        label="GC-100",
        params={"q": 3, "p": 0.15},
    ),
    "sat-100": InstanceConfig(
        domain="sat",
        n=100,
        label="SAT-100",
        params={"alpha": 3.0},
    ),
    "sudoku-9": InstanceConfig(
        domain="sudoku",
        n=3,  # n=3 -> 9x9 grid
        label="Sudoku-9x9",
        params={},
    ),
    "nq-50": InstanceConfig(
        domain="nqueens",
        n=50,
        label="NQ-50",
        params={},
    ),
    # =========================================================================
    # HARD INSTANCES - Phase Transition / Planted Coloring
    # =========================================================================
    # SAT at/near phase transition (α ≈ 4.26)
    # At α=4.26, ~50% of instances are satisfiable and maximally hard.
    # At α=4.0-4.1, instances are challenging but mostly satisfiable.
    "sat-100-hard-4.0": InstanceConfig(
        domain="sat",
        n=100,
        label="SAT-100-α4.0",
        params={"alpha": 4.0},
    ),
    "sat-100-hard-4.1": InstanceConfig(
        domain="sat",
        n=100,
        label="SAT-100-α4.1",
        params={"alpha": 4.1},
    ),
    "sat-100-hard-4.26": InstanceConfig(
        domain="sat",
        n=100,
        label="SAT-100-α4.26",
        params={"alpha": 4.26},
    ),
    "sat-150-hard-4.0": InstanceConfig(
        domain="sat",
        n=150,
        label="SAT-150-α4.0",
        params={"alpha": 4.0},
    ),
    "sat-150-hard-4.1": InstanceConfig(
        domain="sat",
        n=150,
        label="SAT-150-α4.1",
        params={"alpha": 4.1},
    ),
    "sat-150-hard-4.26": InstanceConfig(
        domain="sat",
        n=150,
        label="SAT-150-α4.26",
        params={"alpha": 4.26},
    ),
    # Graph Coloring at 3-colorability phase transition
    # The phase transition occurs at average degree c ≈ 4.03.
    # For G(n,p): c = p(n-1), so p = c/(n-1).
    # At c=4.03: ~50% of instances are 3-colorable (like SAT at α=4.26).
    # At c=4.5: deeper into the transition, more instances become 4-chromatic.
    #
    # n=100, c=4.03: p = 4.03/99 ≈ 0.0407
    # n=100, c=4.5:  p = 4.5/99 ≈ 0.0455
    # n=150, c=4.03: p = 4.03/149 ≈ 0.0270
    "gc-100-hard-4.03": InstanceConfig(
        domain="gc",
        n=100,
        label="GC-100-c4.03",
        params={"q": 3, "p": 0.0407},
    ),
    "gc-100-hard-4.5": InstanceConfig(
        domain="gc",
        n=100,
        label="GC-100-c4.5",
        params={"q": 3, "p": 0.0455},
    ),
    "gc-150-hard-4.03": InstanceConfig(
        domain="gc",
        n=150,
        label="GC-150-c4.03",
        params={"q": 3, "p": 0.0270},
    ),
    # =========================================================================
    # PILOT-CALIBRATED INSTANCES (Post-Pilot Experiments)
    # =========================================================================
    # These instances have been calibrated via pilot studies to have
    # p_success ∈ [0.2, 0.8], making TTT/TTS metrics informative.
    # See: final/docs/pilot-study-findings.md
    #
    # Planted Graph Coloring (Pilot Study 2)
    # - Planted instances are GUARANTEED 3-colorable by construction
    # - Sparse (edge_density=0.01) to create non-trivial search
    # - Sweet spot: beta_max=5.0, n_sweeps=200
    "gc-planted-500": InstanceConfig(
        domain="gc",
        n=500,
        label="GC-planted-500",
        params={"q": 3, "planted": True, "edge_density": 0.01},
    ),
    # Sudoku with Givens (Pilot Study 3)
    # - givens_ratio=0.20 → ~16 given cells in 9x9 grid
    # - Requires givens-aware sampling (fixed init + skip given cells)
    # - Sweet spot: beta_max=4.0, n_sweeps=50
    "sudoku-9-g0.20": InstanceConfig(
        domain="sudoku",
        n=3,  # n=3 -> 9x9 grid
        label="Sudoku-9x9-g0.20",
        params={"givens_ratio": 0.20},
    ),
    # Alternative Sudoku with fewer givens (harder)
    "sudoku-9-g0.15": InstanceConfig(
        domain="sudoku",
        n=3,
        label="Sudoku-9x9-g0.15",
        params={"givens_ratio": 0.15},
    ),
}

# Convenience list of all hard instance keys
HARD_INSTANCE_KEYS: list[str] = [
    "sat-100-hard-4.0",
    "sat-100-hard-4.1",
    "sat-100-hard-4.26",
    "sat-150-hard-4.0",
    "sat-150-hard-4.1",
    "sat-150-hard-4.26",
    "gc-100-hard-4.03",
    "gc-100-hard-4.5",
    "gc-150-hard-4.03",
]

# Pilot-calibrated instances for post-pilot experiments (TTT/TTS sweet spots)
PILOT_CALIBRATED_INSTANCE_KEYS: list[str] = [
    "sat-150-hard-4.26",  # Pilot Study 1: beta_max=20, n_sweeps=1000
    "gc-planted-500",  # Pilot Study 2: beta_max=5, n_sweeps=200
    "sudoku-9-g0.20",  # Pilot Study 3: beta_max=4, n_sweeps=50
]

# =============================================================================
# DEFAULT EXPERIMENT PARAMETERS
# =============================================================================

DEFAULT_BETA_MAX_VALUES = [1.0, 2.0, 5.0, 10.0]
DEFAULT_N_SEEDS = 25

# =============================================================================
# HIGH-BETA STRESS TEST (Asymptotic Behavior)
# =============================================================================
# Extreme beta_max values for testing schedule behavior when exact_frac
# saturates at cap. At these betas, ᾱ >> 1 (deeply non-contractive).
#
# The bang-bang schedule computes: exact_frac = min(cap, B × (β / β_safe)²)
# At high β, the schedule saturates at cap (~0.8-0.9), so this tests whether
# the saturated schedule still produces quality comparable to exact annealing.

HIGH_BETA_BETA_MAX_VALUES: list[float] = [50.0, 100.0, 200.0, 500.0, 1000.0]

# Same seed count as default for consistent statistical power
HIGH_BETA_N_SEEDS: int = 20
