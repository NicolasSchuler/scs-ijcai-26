"""
Adaptive k(t) Schedule for SCS (Phase 2L Validated).

Bang-bang schedule: k=1 (exploration) -> k=delta (refinement)

Also provides baseline schedule factories for comparison experiments.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .constants import C, E, B, CAP_MIN, FLOOR, BETA_CLIP_FACTOR, BETA_START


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


def create_front_loaded_schedule_fn(tau: float, beta_max: float) -> Callable[[float, int], int]:
    """
    Front-loaded SCS control: allocate the same exact fraction early.

    Uses the same exact_frac as the paper's SCS schedule, but flips phase ordering:
      exact first -> stochastic last.
    This is a compute-matched control to test the value of allocating exact updates late.
    """
    params = ScheduleParams(tau=tau, beta_max=beta_max)

    def schedule_fn(t: float, delta: int) -> int:
        if delta <= 1:
            return delta
        return delta if t < params.exact_frac else 1

    return schedule_fn


def create_cost_matched_constant_schedule_fn(
    tau: float,
    beta_max: float,
) -> Callable[[float, int], int]:
    """
    Constant-in-time control matched to SCS's average per-update k.

    The paper's bang-bang schedule uses k=1 for (1-exact_frac) of sweeps and k=delta
    for exact_frac of sweeps, so its time-average k is:

        k_avg(delta) = (1-exact_frac)*1 + exact_frac*delta = 1 + exact_frac*(delta - 1)

    This schedule uses k = round(k_avg(delta)) at all times t.
    """
    params = ScheduleParams(tau=tau, beta_max=beta_max)

    def schedule_fn(t: float, delta: int) -> int:
        if delta <= 1:
            return delta
        k_float = 1.0 + params.exact_frac * (delta - 1)
        k_rounded = int(math.floor(k_float + 0.5))
        return max(1, min(delta, k_rounded))

    return schedule_fn


def create_beta_squared_calibrated_schedule_fn(
    beta_max: float,
    beta_start: float = BETA_START,
) -> Callable[[float, int], int]:
    """
    Smooth beta-squared ramp with per-variable calibration.

    Implements k_t = ceil(delta * (beta_t / beta_max)^2), clipped to [1, delta].
    This reaches exact updates at the end of annealing (t=1) for every variable.
    """

    def schedule_fn(t: float, delta: int) -> int:
        if delta <= 1:
            return delta
        beta_t = beta_start + t * (beta_max - beta_start)
        frac = (beta_t / beta_max) ** 2 if beta_max > 0 else 1.0
        k = int(math.ceil(delta * frac))
        return max(1, min(delta, k))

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


# =============================================================================
# BASELINE SCHEDULE FACTORIES
# =============================================================================
# These factories create schedule functions for baseline comparison experiments.
# All schedules follow the signature: (t: float, delta: int) -> int
# where t is normalized annealing time [0, 1] and delta is max degree.


def create_exact_schedule() -> Callable[[float, int], int]:
    """
    Exact baseline: always evaluate all incident constraints.

    This is the "gold standard" baseline - no stochastic approximation.
    Cost: O(delta) per update. Quality: optimal.
    """
    def schedule_fn(t: float, delta: int) -> int:
        return delta
    return schedule_fn


def create_always_k1_schedule() -> Callable[[float, int], int]:
    """
    Always-stochastic baseline: k=1 for all updates.

    Maximally cheap but potentially high distortion at large beta.
    Cost: O(1) per update. Quality: depends on tau.
    """
    def schedule_fn(t: float, delta: int) -> int:
        return 1 if delta > 0 else 0
    return schedule_fn


def create_constant_fraction_schedule(fraction: float) -> Callable[[float, int], int]:
    """
    Constant fraction baseline: k = fraction * delta.

    Simple fixed-cost schedule that doesn't adapt to annealing progress.
    Useful for understanding the value of adaptive scheduling.

    Parameters:
        fraction: Fraction of constraints to sample (e.g., 0.05, 0.10)
    """
    def schedule_fn(t: float, delta: int) -> int:
        if delta <= 1:
            return delta
        return max(1, int(fraction * delta))
    return schedule_fn


def create_beta_squared_schedule(
    c: float,
    beta_max: float,
    beta_start: float = BETA_START,
) -> Callable[[float, int], int]:
    """
    Theory-motivated smooth ramp: k = min(delta, ceil(c * beta_t^2)).

    Based on Corollary 1's suggestion that k should scale as O(beta^2)
    to maintain fixed distortion. This is a smooth continuous schedule
    as opposed to the bang-bang schedule used in the paper.

    Parameters:
        c: Scaling coefficient (calibrate so k reaches delta near beta_max)
        beta_max: Maximum inverse temperature
        beta_start: Starting inverse temperature (default: BETA_START=0.1)
    """
    def schedule_fn(t: float, delta: int) -> int:
        if delta <= 1:
            return delta
        beta_t = beta_start + t * (beta_max - beta_start)
        k = min(delta, max(1, int(math.ceil(c * beta_t * beta_t))))
        return k
    return schedule_fn


# Registry of baseline schedule types for CLI/runner use
BASELINE_SCHEDULE_TYPES = [
    "exact",
    "scs",
    "scs-front",
    "const-avgk",
    "always-k1",
    "const-5%",
    "const-10%",
    "beta-squared",
]


def create_baseline_schedule(
    schedule_type: str,
    tau: float,
    beta_max: float,
    beta_start: float = BETA_START,
) -> tuple[Callable[[float, int], int], float | None]:
    """
    Factory function to create any baseline schedule by name.

    Parameters:
        schedule_type: One of BASELINE_SCHEDULE_TYPES
        tau: Signal density proxy (needed for "scs")
        beta_max: Maximum inverse temperature
        beta_start: Starting inverse temperature

    Returns:
        Tuple of (schedule_fn, phase_transition_point) where phase_transition_point is:
        - For "scs": t_switch (time when schedule switches from k=1 to k=delta)
        - For "scs-front": exact_frac (time when schedule switches from k=delta to k=1)
        - For all other schedules: None

    Raises:
        ValueError: If schedule_type is unknown.
    """
    if schedule_type == "exact":
        return create_exact_schedule(), None

    if schedule_type == "scs":
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        return create_schedule_fn(tau, beta_max), params.t_switch

    if schedule_type == "scs-front":
        params = ScheduleParams(tau=tau, beta_max=beta_max)
        return create_front_loaded_schedule_fn(tau, beta_max), params.exact_frac

    if schedule_type == "const-avgk":
        return create_cost_matched_constant_schedule_fn(tau, beta_max), None

    if schedule_type == "always-k1":
        return create_always_k1_schedule(), None

    if schedule_type == "const-5%":
        return create_constant_fraction_schedule(0.05), None

    if schedule_type == "const-10%":
        return create_constant_fraction_schedule(0.10), None

    if schedule_type == "beta-squared":
        return create_beta_squared_calibrated_schedule_fn(beta_max, beta_start), None

    raise ValueError(
        f"Unknown schedule type: {schedule_type}. "
        f"Must be one of: {BASELINE_SCHEDULE_TYPES}"
    )
