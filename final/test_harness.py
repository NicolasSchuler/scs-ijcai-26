"""
Test Harness for IJCAI-26 SCS Experiments.

Core test runner without diagnostics.
All parameters are imported from constants.py for reproducibility.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch


from shared.experiment_utils import set_seed

from .constants import (
    BETA_MAX_PRIMARY,
    BETA_START,
    N_PARTICLES,
    N_SEEDS,
    N_SWEEPS,
    QUALITY_THRESHOLD,
    TEST_DOMAINS,
)
from .domains import create_model_and_state, get_tau


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class TestResult:
    """Result of a single test run."""

    domain: str
    beta_max: float
    tau: float
    quality_ratio: float  # violations / exact_violations
    cost_ratio: float  # checks / exact_checks
    violations: float  # raw violations
    checks: int  # constraint checks
    time_sec: float
    passed: bool  # quality_ratio <= QUALITY_THRESHOLD


@dataclass
class ConfigResult:
    """Result of evaluating a full configuration."""

    config_name: str
    results: list[TestResult]
    all_passed: bool
    avg_cost: float

    def to_dict(self) -> dict:
        return {
            "config_name": self.config_name,
            "results": [asdict(r) for r in self.results],
            "all_passed": self.all_passed,
            "avg_cost": self.avg_cost,
        }


# =============================================================================
# GIBBS SAMPLING FUNCTIONS
# =============================================================================

# NOTE: These functions are intentionally NOT compiled with torch.compile.
# 1. In-place tensor mutations (state[...] = ...) are incompatible with CUDA graphs,
#    causing repeated "skipping cudagraphs" warnings.
# 2. The var_idx/start parameters change every call, causing dynamo to specialize
#    and recompile for each unique value.
# 3. softmax and multinomial are already CUDA-optimized; compilation adds overhead.


def _gibbs_sample_onehot(
    local_e: torch.Tensor,
    beta: float,
    state: torch.Tensor,
    start: int,
    n_colors: int,
    particle_idx: torch.Tensor,
) -> torch.Tensor:
    """Gibbs sampling step for one-hot encoded domains."""
    probs = torch.softmax(-beta * local_e, dim=1)
    sampled = torch.multinomial(probs, 1).squeeze(1)
    state[:, start : start + n_colors] = 0
    state[particle_idx, start + sampled] = 1.0
    return sampled


def _gibbs_sample_binary(
    local_e: torch.Tensor,
    beta: float,
    state: torch.Tensor,
    var_idx: int,
) -> torch.Tensor:
    """Gibbs sampling step for binary domains."""
    probs = torch.softmax(-beta * local_e, dim=1)
    sampled = torch.multinomial(probs, 1).squeeze(1)
    state[:, var_idx] = sampled.float()
    return sampled


# =============================================================================
# CORE TEST RUNNER
# =============================================================================


@torch.no_grad()
def run_single_test(
    domain: str,
    n: int,
    tau: float,
    beta_max: float,
    schedule_fn: Callable,
    n_sweeps: int = N_SWEEPS,
    n_particles: int = N_PARTICLES,
    device: str = "cpu",
    seed: int = 0,
    **extra_params,
) -> tuple[float, int, float, float]:
    """
    Run single annealing test.

    Parameters:
        domain: One of "nqueens", "sat", "gc", "sudoku"
        n: Problem size parameter
        tau: Signal density proxy (for reference/logging only - schedule_fn
             has tau baked in via closure from create_schedule_fn)
        beta_max: Maximum inverse temperature
        schedule_fn: Function (t, delta) -> k created by create_schedule_fn
        n_sweeps: Number of Gibbs sweeps
        n_particles: Number of parallel chains
        device: PyTorch device
        seed: Random seed
        **extra_params: Domain-specific parameters

    Returns:
        tuple: (violations, constraint_checks, time_sec, time_constraint_sec)
            - violations: Best violations found during run
            - constraint_checks: Total constraint evaluations
            - time_sec: Total wall-clock time
            - time_constraint_sec: Time spent in constraint evaluation

    Raises:
        ValueError: If n_particles <= 0 or n_sweeps <= 0
    """
    if n_particles <= 0:
        raise ValueError(f"n_particles must be positive, got {n_particles}")
    if n_sweeps <= 0:
        raise ValueError(f"n_sweeps must be positive, got {n_sweeps}")

    set_seed(seed)

    model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
        domain, n, n_particles, device, **extra_params
    )

    # Performance optimizations: move to CPU to avoid GPU sync overhead
    degrees_cpu = degrees.cpu().tolist()
    incident_cache = [model.get_incident_constraints(i) for i in range(n_vars)]
    particle_idx = torch.arange(n_particles, device=device)

    best_violations = float("inf")
    time_constraint_sec = 0.0  # Accumulator for constraint check time

    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()

    for sweep in range(n_sweeps):
        # Handle edge case: when n_sweeps=1, run at t=1.0 (final temperature)
        t = 1.0 if n_sweeps <= 1 else sweep / (n_sweeps - 1)
        beta = BETA_START + t * (beta_max - BETA_START)
        perm = torch.randperm(n_vars).tolist()

        for var_idx in perm:
            delta_i = degrees_cpu[var_idx]
            k = schedule_fn(t, delta_i)

            if k is None or delta_i == 0 or k >= delta_i:
                # Exact computation
                model.reset_sampling()
                if hasattr(model, "set_incident_sampled_indices"):
                    model.set_incident_sampled_indices(None)
            else:
                # Stochastic sampling
                k_actual = max(1, min(k, delta_i))
                incident = incident_cache[var_idx]
                if incident.numel() > 0 and k_actual < delta_i:
                    perm_k = torch.randperm(delta_i, device=device)[:k_actual]
                    sampled = incident[perm_k]
                    model.sampled_indices = sampled
                    model.scale_factor = float(delta_i) / float(k_actual)
                    if hasattr(model, "set_incident_sampled_indices"):
                        model.set_incident_sampled_indices(sampled)
                else:
                    model.reset_sampling()
                    if hasattr(model, "set_incident_sampled_indices"):
                        model.set_incident_sampled_indices(None)

            # Time constraint evaluation
            t_check_start = time.perf_counter()
            local_e = model.compute_local_energy(state, var_idx)
            time_constraint_sec += time.perf_counter() - t_check_start

            if one_hot:
                start = var_idx * n_colors
                _gibbs_sample_onehot(local_e, beta, state, start, n_colors, particle_idx)
            else:
                _gibbs_sample_binary(local_e, beta, state, var_idx)

        # Periodic evaluation
        if (sweep + 1) % 50 == 0 or sweep == n_sweeps - 1:
            model.reset_sampling()
            if hasattr(model, "set_incident_sampled_indices"):
                model.set_incident_sampled_indices(None)
            # Time constraint evaluation during periodic check
            t_check_start = time.perf_counter()
            e = model.free_energy(state) / model.penalty_strength
            time_constraint_sec += time.perf_counter() - t_check_start
            best_violations = min(best_violations, float(e.mean().item()))

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0
    return best_violations, model.get_constraint_checks(), elapsed, time_constraint_sec


# =============================================================================
# TEST MATRIX RUNNERS
# =============================================================================


def run_test_matrix(
    schedule_fn: Callable,
    beta_max_values: list[float] | None = None,
    n_seeds: int = N_SEEDS,
    device: str = "cpu",
    exact_baselines: dict | None = None,
) -> list[TestResult]:
    """
    Run full test matrix across all domains and beta_max values.

    Parameters:
        schedule_fn: Function (t, delta) -> k
        beta_max_values: List of beta_max values to test
        n_seeds: Number of random seeds per configuration
        device: PyTorch device
        exact_baselines: Optional dict of (domain, beta_max) -> (violations, checks)

    Returns:
        list: TestResult for each domain/beta_max combination
    """
    if beta_max_values is None:
        beta_max_values = BETA_MAX_PRIMARY

    results = []

    for domain, config in TEST_DOMAINS.items():
        n = config["n"]
        extra = config["params"]

        # Compute tau from problem structure (cached after first computation)
        tau = get_tau(domain, n, **extra)

        for beta_max in beta_max_values:
            viols, checks_list, times = [], [], []

            for seed in range(n_seeds):
                v, c, t, _tc = run_single_test(
                    domain,
                    n,
                    tau,
                    beta_max,
                    schedule_fn,
                    N_SWEEPS,
                    N_PARTICLES,
                    device,
                    seed,
                    **extra,
                )
                viols.append(v)
                checks_list.append(c)
                times.append(t)

            avg_viol = sum(viols) / len(viols)
            avg_checks = sum(checks_list) / len(checks_list)
            avg_time = sum(times) / len(times)

            # Compute ratios vs exact baseline
            if exact_baselines and (domain, beta_max) in exact_baselines:
                exact_viol, exact_checks = exact_baselines[(domain, beta_max)]
            else:
                exact_viol, exact_checks = avg_viol, avg_checks

            q_ratio = avg_viol / exact_viol if exact_viol > 0 else 1.0
            c_ratio = avg_checks / exact_checks if exact_checks > 0 else 1.0

            results.append(
                TestResult(
                    domain=domain,
                    beta_max=beta_max,
                    tau=tau,
                    quality_ratio=q_ratio,
                    cost_ratio=c_ratio,
                    violations=avg_viol,
                    checks=int(avg_checks),
                    time_sec=avg_time,
                    passed=q_ratio <= QUALITY_THRESHOLD,
                )
            )

    return results


def compute_exact_baselines(
    beta_max_values: list[float] | None = None,
    n_seeds: int = N_SEEDS,
    device: str = "cpu",
) -> dict[tuple[str, float], tuple[float, float]]:
    """
    Compute exact baselines (k=delta always) for all configurations.

    Returns:
        dict: (domain, beta_max) -> (violations, checks)
    """
    if beta_max_values is None:
        beta_max_values = BETA_MAX_PRIMARY

    exact_fn = lambda t, delta: delta
    baselines = {}

    for domain, config in TEST_DOMAINS.items():
        n = config["n"]
        extra = config["params"]

        # Compute tau from problem structure (cached after first computation)
        tau = get_tau(domain, n, **extra)

        for beta_max in beta_max_values:
            viols, checks_list = [], []

            for seed in range(n_seeds):
                v, c, _t, _tc = run_single_test(
                    domain,
                    n,
                    tau,
                    beta_max,
                    exact_fn,
                    N_SWEEPS,
                    N_PARTICLES,
                    device,
                    seed,
                    **extra,
                )
                viols.append(v)
                checks_list.append(c)

            baselines[(domain, beta_max)] = (
                sum(viols) / len(viols),
                sum(checks_list) / len(checks_list),
            )

    return baselines


# =============================================================================
# I/O UTILITIES
# =============================================================================


def print_results_table(results: list[TestResult], title: str = "Results") -> None:
    """Print formatted results table."""
    print(f"\n{title}")
    print("=" * 90)
    print(
        f"{'Domain':<10s} {'beta_max':>8s} {'tau':>6s} {'Viol':>10s} "
        f"{'Quality':>10s} {'Cost':>10s} {'Pass':>6s}"
    )
    print("-" * 90)

    for r in results:
        passed = "Y" if r.passed else "N"
        print(
            f"{r.domain:<10s} {r.beta_max:>8.1f} {r.tau:>6.2f} {r.violations:>10.2f} "
            f"{r.quality_ratio:>9.2f}x {r.cost_ratio:>9.2f}x {passed:>6s}"
        )


def save_results(results: ConfigResult, filepath: Path) -> None:
    """Save results to JSON."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(results.to_dict(), f, indent=2)


def load_results(filepath: Path) -> ConfigResult:
    """Load results from JSON."""
    with open(filepath, "r") as f:
        data = json.load(f)
    return ConfigResult(
        config_name=data["config_name"],
        results=[TestResult(**r) for r in data["results"]],
        all_passed=data["all_passed"],
        avg_cost=data["avg_cost"],
    )


# =============================================================================
# SMOKE TEST
# =============================================================================

if __name__ == "__main__":
    from .schedule import create_schedule_fn

    print("Running smoke test...")

    # Compute tau for N-Queens n=8 (will be cached)
    n = 8
    tau = get_tau("nqueens", n)
    print(f"Computed tau for N-Queens n={n}: {tau:.4f}")

    # Create schedule for N-Queens at beta_max=2
    beta_max = 2.0
    schedule_fn = create_schedule_fn(tau=tau, beta_max=beta_max)

    # Run single test with smaller parameters for speed
    v, c, t, tc = run_single_test(
        domain="nqueens",
        n=n,
        tau=tau,
        beta_max=beta_max,
        schedule_fn=schedule_fn,
        n_sweeps=50,
        n_particles=8,
        device="cpu",
        seed=0,
    )

    print(f"Violations: {v:.2f}, Checks: {c}, Time: {t:.2f}s, Constraint Time: {tc:.2f}s")
    print("Smoke test passed!")
