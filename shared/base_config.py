"""Base configuration dataclass for experiment scripts.

Provides shared configuration fields across all domain experiments.
Domain-specific configs should inherit from BaseExperimentConfig.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BaseExperimentConfig:
    """Base configuration for all experiments.

    Contains fields shared across N-Queens, Graph Coloring, 3-SAT, and Sudoku.
    Domain-specific configs should inherit from this class and add their own fields.

    Example:
        @dataclass
        class NQP1Config(BaseExperimentConfig):
            n_values: list[int] = field(default_factory=lambda: [8, 12, 16])

            def __post_init__(self):
                super().__post_init__()  # Call base class post_init
    """

    # Sampling strategies
    strategies: list[str] = field(
        default_factory=lambda: ["full", "sqrt", "log_linear", "linear"]
    )

    # Strategy scaling (linear/log-linear heuristics)
    strategy_scale_mode: str = "theory"  # "theory" or "density"
    strategy_beta_ref: float | None = None  # Optional beta reference for theory scaling
    strategy_eps: float = 0.1  # Target per-step distortion for theory scaling
    strategy_sigma_sq_max: float = 0.25  # Variance proxy for theory scaling
    strategy_alpha_margin: float = 0.1  # Require alpha_bar(beta) <= 1 - margin
    strategy_min_bound: int = 1  # Minimum k for non-full strategies

    # Core optimization parameters
    n_particles: int = 500
    n_steps: int = 2000
    t_start: float = 2.0
    t_end: float = 0.1

    # Statistical parameters
    n_runs: int = 5

    # Convergence tracking (P1 quality experiments)
    checkpoint_interval: int = 100

    # System configuration
    device: str | None = None  # Auto-detect if None
    seed: int = 42

    # Skip full evaluation threshold
    skip_full_above: int = 5000

    # Sampler selection
    sampler: str = "gibbs"  # "gibbs", "pt", or "pem"

    # Parallel Tempering parameters
    pt_chains: int = 7
    pt_swap_interval: int = 10

    # PEM parameters
    pem_lr: float = 0.1
    pem_resample_every: int = 1
    pem_noise_std: float = 0.01
    pem_project_interval: int = 1

    def __post_init__(self):
        """Initialize device if not specified."""
        if self.device is None:
            # Import here to avoid circular imports
            from shared.device_manager import get_default_device
            self.device = str(get_default_device())

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary for JSON serialization."""
        return asdict(self)

    def get_sampler_info(self) -> str:
        """Get human-readable sampler configuration info."""
        if self.sampler == "pt":
            return f"PT (chains={self.pt_chains}, swap_interval={self.pt_swap_interval})"
        elif self.sampler == "pem":
            return f"PEM (lr={self.pem_lr}, resample_every={self.pem_resample_every}, noise_std={self.pem_noise_std})"
        else:
            return f"Gibbs (annealed, T: {self.t_start} -> {self.t_end})"


@dataclass
class BaseQualityConfig(BaseExperimentConfig):
    """Base configuration for P1 quality experiments.

    Inherits from BaseExperimentConfig and adds quality-specific defaults.
    """

    # Convergence tracking is enabled for quality experiments
    checkpoint_interval: int = 100


@dataclass
class BaseScalingConfig(BaseExperimentConfig):
    """Base configuration for P2 scaling experiments.

    Inherits from BaseExperimentConfig with scaling-specific defaults.
    """

    # Lower skip threshold for scaling experiments
    skip_full_above: int = 24

    # Convergence tracking is typically disabled for scaling (speed)
    checkpoint_interval: int = 0  # Disabled
