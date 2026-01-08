"""
Annealing Experiment Configuration for IJCAI-26.

Data structures and configuration for comparing exact vs SCS annealing schedules.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Literal, Mapping


@dataclass(frozen=True)
class InstanceConfig:
    """Configuration for a single problem instance.

    Note: params is stored as a MappingProxyType for true immutability.
    You can pass a regular dict when creating an instance; it will be
    converted automatically.
    """

    domain: Literal["nqueens", "sat", "gc", "sudoku"]
    n: int
    label: str  # Human-readable label, e.g., "GC-100"
    params: Mapping = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        """Convert params dict to MappingProxyType for immutability."""
        if isinstance(self.params, dict):
            object.__setattr__(self, "params", MappingProxyType(self.params))


@dataclass
class AnnealingRunResult:
    """Result of a single annealing run."""

    # Identification
    instance_label: str
    domain: str
    n: int
    beta_max: float
    seed: int
    schedule_type: str  # "exact", "scs", "scs-front", "const-avgk", "always-k1", "const-5%", "const-10%", "beta-squared"

    # Core metrics
    final_violations: float
    total_constraint_checks: int
    time_sec: float
    time_constraint_checks_sec: float

    # Schedule info
    tau: float
    # Phase transition point: t_switch for "scs" (k=1→delta), exact_frac for "scs-front" (k=delta→1)
    t_switch: float | None = None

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
    domain: str
    n: int
    beta_max: float
    seed: int
    schedule_type: str  # Always "scs" for sensitivity analysis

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

    # Optional/default fields last
    t_switch: float | None = None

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
}

# =============================================================================
# DEFAULT EXPERIMENT PARAMETERS
# =============================================================================

DEFAULT_BETA_MAX_VALUES = [1.0, 2.0, 5.0, 10.0]
DEFAULT_N_SEEDS = 20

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
