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
    schedule_type: Literal["exact", "scs"]

    # Core metrics
    final_violations: float
    total_constraint_checks: int
    time_sec: float
    time_constraint_checks_sec: float

    # Schedule info
    tau: float
    t_switch: float | None = None  # Only for SCS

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
