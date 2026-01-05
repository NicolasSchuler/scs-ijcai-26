"""Efficiency metrics for SCS experiments.

Provides metrics for measuring computational efficiency:
- ESPS (Effective Samples Per Second)
- Time-to-target
- Wall-clock energy tracking
- Updates per second
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import torch


@dataclass
class EfficiencyTracker:
    """Track efficiency metrics during sampling.

    Usage:
        tracker = EfficiencyTracker()
        tracker.start()
        for step in range(n_steps):
            # ... do sampling ...
            tracker.record_update(energy, constraint_checks, n_samples)
        tracker.stop()
        metrics = tracker.get_metrics()
    """

    # Timing
    start_time: float = 0.0
    end_time: float = 0.0

    # Counters
    total_updates: int = 0
    total_constraint_checks: int = 0
    total_samples: int = 0

    # Energy tracking (for convergence analysis)
    energy_history: list[float] = field(default_factory=list)
    time_history: list[float] = field(default_factory=list)

    # Target tracking
    target_energy: float | None = None
    time_to_target: float | None = None
    target_reached: bool = False

    def start(self) -> None:
        """Start tracking."""
        self.start_time = time.perf_counter()
        self.total_updates = 0
        self.total_constraint_checks = 0
        self.total_samples = 0
        self.energy_history = []
        self.time_history = []
        self.time_to_target = None
        self.target_reached = False

    def stop(self) -> None:
        """Stop tracking."""
        self.end_time = time.perf_counter()

    def record_update(
        self,
        energy: float | None = None,
        constraint_checks: int = 0,
        n_samples: int = 1,
    ) -> None:
        """Record a sampling update.

        Args:
            energy: Current energy value (optional, for tracking)
            constraint_checks: Number of constraint checks in this update
            n_samples: Number of samples generated (usually 1 per update)
        """
        self.total_updates += 1
        self.total_constraint_checks += constraint_checks
        self.total_samples += n_samples

        if energy is not None:
            current_time = time.perf_counter() - self.start_time
            self.energy_history.append(energy)
            self.time_history.append(current_time)

            # Check target
            if (
                self.target_energy is not None
                and not self.target_reached
                and energy <= self.target_energy
            ):
                self.time_to_target = current_time
                self.target_reached = True

    def set_target(self, target_energy: float) -> None:
        """Set target energy for time-to-target metric."""
        self.target_energy = target_energy
        self.time_to_target = None
        self.target_reached = False

    def elapsed_time(self) -> float:
        """Get elapsed time in seconds."""
        if self.end_time > 0:
            return self.end_time - self.start_time
        return time.perf_counter() - self.start_time

    def get_metrics(self) -> dict:
        """Get all efficiency metrics.

        Returns:
            Dictionary with:
            - elapsed_time: Total time in seconds
            - updates_per_second: Update rate
            - constraint_checks_per_second: Constraint check rate
            - constraint_checks_per_update: Average checks per update
            - samples_per_second: Raw sample rate
            - time_to_target: Time to reach target (if set and reached)
            - target_reached: Whether target was reached
            - energy_history: List of energies
            - time_history: List of timestamps
        """
        elapsed = self.elapsed_time()

        return {
            "elapsed_time": elapsed,
            "total_updates": self.total_updates,
            "total_constraint_checks": self.total_constraint_checks,
            "total_samples": self.total_samples,
            "updates_per_second": self.total_updates / elapsed if elapsed > 0 else 0,
            "constraint_checks_per_second": self.total_constraint_checks / elapsed if elapsed > 0 else 0,
            "constraint_checks_per_update": self.total_constraint_checks / self.total_updates if self.total_updates > 0 else 0,
            "samples_per_second": self.total_samples / elapsed if elapsed > 0 else 0,
            "time_to_target": self.time_to_target,
            "target_reached": self.target_reached,
            "target_energy": self.target_energy,
            "energy_history": self.energy_history,
            "time_history": self.time_history,
        }


@dataclass
class ESPSResult:
    """Result from ESPS computation."""

    esps: float  # Effective samples per second
    raw_samples_per_second: float
    effective_sample_size: float
    total_samples: int
    elapsed_time: float
    autocorrelation_time: float  # Integrated autocorrelation time


def compute_autocorrelation(samples: torch.Tensor, max_lag: int = 100) -> torch.Tensor:
    """Compute autocorrelation function for a 1D sample series.

    Args:
        samples: 1D tensor of scalar samples (e.g., energies)
        max_lag: Maximum lag to compute

    Returns:
        Autocorrelation values for lags 0 to max_lag
    """
    n = len(samples)
    if n < 2:
        return torch.ones(1)

    max_lag = min(max_lag, n - 1)
    samples = samples.float()
    mean = samples.mean()
    var = samples.var()

    if var < 1e-10:
        return torch.ones(max_lag + 1)

    acf = torch.zeros(max_lag + 1)
    centered = samples - mean

    for lag in range(max_lag + 1):
        if lag == 0:
            acf[lag] = 1.0
        else:
            acf[lag] = (centered[:-lag] * centered[lag:]).mean() / var

    return acf


def compute_integrated_autocorrelation_time(
    samples: torch.Tensor,
    max_lag: int = 100,
    cutoff: float = 0.05,
) -> float:
    """Compute integrated autocorrelation time (IAT).

    IAT = 1 + 2 * sum_{k=1}^{K} rho(k)

    where K is chosen adaptively based on when autocorrelation drops below cutoff.

    Args:
        samples: 1D tensor of scalar samples
        max_lag: Maximum lag to consider
        cutoff: Autocorrelation cutoff for truncation

    Returns:
        Integrated autocorrelation time
    """
    acf = compute_autocorrelation(samples, max_lag)

    # Find truncation point (where acf drops below cutoff)
    truncation = len(acf)
    for i in range(1, len(acf)):
        if abs(acf[i]) < cutoff:
            truncation = i
            break

    # Compute IAT: 1 + 2 * sum of positive autocorrelations
    iat = 1.0 + 2.0 * acf[1:truncation].sum().item()

    # IAT should be at least 1
    return max(1.0, iat)


def compute_effective_sample_size(
    samples: torch.Tensor,
    max_lag: int = 100,
) -> float:
    """Compute effective sample size (ESS).

    ESS = N / IAT

    where N is the number of samples and IAT is the integrated autocorrelation time.

    Args:
        samples: 1D tensor of scalar samples
        max_lag: Maximum lag for autocorrelation computation

    Returns:
        Effective sample size
    """
    n = len(samples)
    if n < 2:
        return float(n)

    iat = compute_integrated_autocorrelation_time(samples, max_lag)
    return n / iat


def compute_esps(
    samples: torch.Tensor,
    elapsed_time: float,
    max_lag: int = 100,
) -> ESPSResult:
    """Compute Effective Samples Per Second (ESPS).

    ESPS = ESS / elapsed_time

    Args:
        samples: 1D tensor of scalar samples (e.g., energies)
        elapsed_time: Total sampling time in seconds
        max_lag: Maximum lag for autocorrelation

    Returns:
        ESPSResult with all metrics
    """
    n = len(samples)
    iat = compute_integrated_autocorrelation_time(samples, max_lag)
    ess = n / iat

    raw_sps = n / elapsed_time if elapsed_time > 0 else 0
    esps = ess / elapsed_time if elapsed_time > 0 else 0

    return ESPSResult(
        esps=esps,
        raw_samples_per_second=raw_sps,
        effective_sample_size=ess,
        total_samples=n,
        elapsed_time=elapsed_time,
        autocorrelation_time=iat,
    )


@dataclass
class ConvergenceProfile:
    """Energy convergence profile over time."""

    times: list[float]
    energies: list[float]
    valid_rates: list[float]  # For CSP: fraction of valid solutions
    n_steps: list[int]

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "times": self.times,
            "energies": self.energies,
            "valid_rates": self.valid_rates,
            "n_steps": self.n_steps,
        }


def create_convergence_tracker(
    check_interval: int = 100,
) -> tuple[ConvergenceProfile, Callable]:
    """Create a convergence profile tracker.

    Returns:
        Tuple of (profile, record_fn) where record_fn(step, time, energy, valid_rate)
        adds a checkpoint to the profile.
    """
    profile = ConvergenceProfile(
        times=[],
        energies=[],
        valid_rates=[],
        n_steps=[],
    )

    def record(step: int, elapsed_time: float, energy: float, valid_rate: float = 0.0):
        if step % check_interval == 0 or step == 0:
            profile.times.append(elapsed_time)
            profile.energies.append(energy)
            profile.valid_rates.append(valid_rate)
            profile.n_steps.append(step)

    return profile, record
