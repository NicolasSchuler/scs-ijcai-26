"""
Adaptive k(t) Schedule for SCS (Phase 2L Validated).

Bang-bang schedule: k=1 (exploration) -> k=delta (refinement)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .constants import C, E, B, CAP_MIN, FLOOR, BETA_CLIP_FACTOR


@dataclass
class ScheduleParams:
    """
    Computed schedule parameters.

    Attributes:
        tau: Signal density proxy (tau = s / delta_max)
        beta_max: Maximum inverse temperature for annealing
        beta_safe: Threshold below which cheap updates are safe (C * tau)
        exact_frac: Fraction of sweeps in exact phase
        cap: Maximum exact_frac for this tau
        beta_clip: beta value to clip to during stochastic phase
    """
    tau: float
    beta_max: float
    beta_safe: float = field(init=False)
    exact_frac: float = field(init=False)
    cap: float = field(init=False)
    beta_clip: float = field(init=False)

    def __post_init__(self):
        # beta_safe = C * tau
        self.beta_safe = C * self.tau

        # cap = cap_min + (1 - cap_min) * (1 - tau)
        # High tau -> low cap (can't save much), Low tau -> high cap (can save more)
        self.cap = CAP_MIN + (1 - CAP_MIN) * (1 - self.tau)
        self.cap = max(0.10, min(0.95, self.cap))

        # exact_frac = B * (beta_max / beta_safe)^E
        ratio = self.beta_max / self.beta_safe if self.beta_safe > 0 else float('inf')
        raw_frac = B * (ratio ** E)

        # Clamp to [floor, cap]
        self.exact_frac = max(FLOOR, min(self.cap, raw_frac))

        # beta-clipping for stochastic phase
        self.beta_clip = BETA_CLIP_FACTOR * C * self.tau

    @property
    def t_switch(self) -> float:
        """Time at which to switch from exploration (k=1) to refinement (k=delta)."""
        return 1.0 - self.exact_frac

    @property
    def cost_ratio(self) -> float:
        """Expected cost ratio vs always-exact."""
        return self.exact_frac

    @property
    def savings(self) -> float:
        """Expected cost savings as percentage."""
        return (1.0 - self.cost_ratio) * 100


def create_schedule_fn(tau: float, beta_max: float) -> Callable[[float, int], int]:
    """
    Create bang-bang schedule function.

    Parameters:
        tau: Signal density proxy for the problem instance
        beta_max: Maximum inverse temperature for annealing

    Returns:
        schedule_fn: Function that takes (t, delta) and returns k
    """
    params = ScheduleParams(tau=tau, beta_max=beta_max)

    def schedule_fn(t: float, delta: int) -> int:
        if delta <= 1:
            return delta
        return 1 if t < params.t_switch else delta

    return schedule_fn


def get_schedule_info(tau: float, beta_max: float) -> dict:
    """
    Get schedule information for given parameters.

    Useful for debugging and logging.
    """
    params = ScheduleParams(tau=tau, beta_max=beta_max)
    return {
        "tau": params.tau,
        "beta_max": params.beta_max,
        "beta_safe": params.beta_safe,
        "cap": params.cap,
        "exact_frac": params.exact_frac,
        "t_switch": params.t_switch,
        "beta_clip": params.beta_clip,
        "expected_savings": params.savings,
    }
