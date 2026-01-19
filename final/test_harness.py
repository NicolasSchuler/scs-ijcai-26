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
    SIGMA_MULTIPLIER,
    TEST_DOMAINS,
)
from .domains import create_model_and_state, get_tau


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class CheckpointRecord:
    """Record of a single checkpoint during annealing.

    Captures both compute axis (checks, time) and quality axis (violations)
    to enable compute-aware metrics like time-to-target in constraint checks.
    """

    sweep: int  # Sweep number (0-indexed)
    t: float  # Normalized time [0, 1]
    checks_so_far: int  # Cumulative constraint checks up to this checkpoint
    time_so_far_sec: float  # Cumulative wall-clock time up to this checkpoint
    violations_mean: float  # Mean violations across particles
    violations_std: float  # Std violations across particles
    violations_min: float  # Best (min) violations across particles

    # Optional: full per-particle data for detailed analysis (success rate, etc.)
    # Set to None by default to save memory; enable via parameter
    violations_per_particle: list[float] | None = None


@dataclass
class SingleRunResult:
    """Result of a single annealing run with full per-particle data.

    This dataclass captures per-particle violations to enable proper
    statistical comparisons using bootstrap CI, ROPE, Wilcoxon, etc.
    """

    # Core metrics
    final_violations_mean: float  # Mean across particles at final checkpoint
    final_violations_std: float  # Std across particles at final checkpoint
    final_violations_per_particle: list[float]  # Raw per-particle data [n_particles]
    total_constraint_checks: int
    time_sec: float
    time_constraint_sec: float

    # Optional trajectory data (for diagnostics) - legacy format
    trajectory_means: list[float] | None = None  # [n_checkpoints]
    trajectory_stds: list[float] | None = None  # [n_checkpoints]

    # NEW: Compute-aware checkpoint records (preferred over trajectory_*)
    # Contains full checkpoint data including compute axis (checks, time)
    checkpoints: list[CheckpointRecord] | None = None

    @property
    def violations(self) -> float:
        """Backward-compatible alias for final_violations_mean."""
        return self.final_violations_mean


@dataclass
class TestResult:
    """Result of a single test run.

    Uses variance-based quality parity: passed = |quality_margin| <= 2 * exact_std
    This checks if SCS is within the noise band of exact Gibbs sampling.
    """

    domain: str
    beta_max: float
    tau: float
    quality_margin: float  # violations - exact_violations (absolute difference)
    exact_std: float  # Per-particle std from exact baseline (for 2σ threshold)
    threshold_2sigma: float  # 2 * exact_std (the pass/fail threshold)
    cost_ratio: float  # checks / exact_checks
    violations: float  # raw violations (SCS mean)
    exact_violations: float  # raw violations (exact mean)
    checks: int  # constraint checks
    time_sec: float
    passed: bool  # |quality_margin| <= threshold_2sigma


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


@torch.inference_mode()
def run_single_test(
    domain: str,
    n: int,
    tau: float,
    beta_max: float,
    schedule_fn: Callable,
    n_sweeps: int = N_SWEEPS,
    n_particles: int = N_PARTICLES,
    checkpoint_interval_sweeps: int = 50,
    store_checkpoint_violations_per_particle: bool = False,
    device: str = "cpu",
    seed: int = 0,
    instance_seed: int | None = None,
    **extra_params,
) -> SingleRunResult:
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
        seed: Random seed (for sampling/MCMC)
        instance_seed: Seed for instance generation. If None, uses INSTANCE_SEED.
                       This enables multi-instance experiments (E5).
        **extra_params: Domain-specific parameters

    Returns:
        SingleRunResult with per-particle violations data for statistical analysis.
        Key fields:
            - final_violations_mean: Mean violations across particles
            - final_violations_std: Std across particles
            - final_violations_per_particle: Raw per-particle data [n_particles]
            - total_constraint_checks: Total constraint evaluations
            - time_sec: Total wall-clock time
            - time_constraint_sec: Time spent in constraint evaluation

    Raises:
        ValueError: If n_particles <= 0 or n_sweeps <= 0
    """
    if n_particles <= 0:
        raise ValueError(f"n_particles must be positive, got {n_particles}")
    if n_sweeps <= 0:
        raise ValueError(f"n_sweeps must be positive, got {n_sweeps}")
    if checkpoint_interval_sweeps <= 0:
        raise ValueError(
            f"checkpoint_interval_sweeps must be positive, got {checkpoint_interval_sweeps}"
        )

    set_seed(seed)

    model, state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
        domain, n, n_particles, device, instance_seed=instance_seed, **extra_params
    )

    # Performance optimizations: move to CPU to avoid GPU sync overhead
    degrees_cpu = degrees.cpu().tolist()
    incident_cache = [model.get_incident_constraints(i) for i in range(n_vars)]
    particle_idx = torch.arange(n_particles, device=device)

    # For Sudoku: only update non-given cells (givens are fixed)
    # For other domains: update all variables
    if domain == "sudoku" and hasattr(model, "instance"):
        instance = model.instance
        givens_mask_flat = instance.givens_mask.flatten()
        allowed_vars = [i for i in range(n_vars) if not givens_mask_flat[i]]
    else:
        allowed_vars = list(range(n_vars))

    # Track per-particle violations at each checkpoint for statistical analysis
    checkpoint_violations: list[torch.Tensor] = []
    time_constraint_sec = 0.0  # Accumulator for constraint check time

    # NEW: Track compute-aware checkpoint data
    checkpoint_records: list[CheckpointRecord] = []

    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()

    for sweep in range(n_sweeps):
        # Handle edge case: when n_sweeps=1, run at t=1.0 (final temperature)
        t = 1.0 if n_sweeps <= 1 else sweep / (n_sweeps - 1)
        beta = BETA_START + t * (beta_max - BETA_START)

        # Create random permutation of allowed variables
        # For Sudoku, this excludes given cells; for other domains, this is all vars
        n_allowed = len(allowed_vars)
        perm_indices = torch.randperm(n_allowed, device="cpu").tolist()
        perm = [allowed_vars[i] for i in perm_indices]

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
                    if k_actual == 1:
                        # k=1: randint is O(1), randperm would be O(delta)
                        idx = torch.randint(0, delta_i, (1,), device=device)
                        sampled = incident[idx]
                    else:
                        # 1 < k < delta: need proper permutation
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

        # Periodic evaluation - store per-particle violations for statistical analysis
        if (sweep + 1) % checkpoint_interval_sweeps == 0 or sweep == n_sweeps - 1:
            model.reset_sampling()
            if hasattr(model, "set_incident_sampled_indices"):
                model.set_incident_sampled_indices(None)
            # Time constraint evaluation during periodic check
            t_check_start = time.perf_counter()
            e = model.free_energy(state) / model.penalty_strength
            time_constraint_sec += time.perf_counter() - t_check_start
            # Store per-particle violations (clone to avoid reference issues)
            e_cpu = e.cpu().clone()
            checkpoint_violations.append(e_cpu)

            # NEW: Create compute-aware checkpoint record
            t_normalized = 1.0 if n_sweeps <= 1 else sweep / (n_sweeps - 1)
            checkpoint_records.append(
                CheckpointRecord(
                    sweep=sweep,
                    t=t_normalized,
                    checks_so_far=model.get_constraint_checks(),
                    time_so_far_sec=time.perf_counter() - t0,
                    violations_mean=float(e_cpu.mean().item()),
                    violations_std=float(e_cpu.std(unbiased=False).item()),
                    violations_min=float(e_cpu.min().item()),
                    violations_per_particle=(
                        e_cpu.tolist() if store_checkpoint_violations_per_particle else None
                    ),
                )
            )

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0

    # Extract final checkpoint data for statistical analysis
    final_e = checkpoint_violations[-1]  # [n_particles]
    final_violations_per_particle = final_e.tolist()
    final_violations_mean = float(final_e.mean().item())
    final_violations_std = float(final_e.std(unbiased=False).item())

    # Compute trajectory summary for diagnostics
    trajectory_means = [float(cp.mean().item()) for cp in checkpoint_violations]
    trajectory_stds = [float(cp.std(unbiased=False).item()) for cp in checkpoint_violations]

    return SingleRunResult(
        final_violations_mean=final_violations_mean,
        final_violations_std=final_violations_std,
        final_violations_per_particle=final_violations_per_particle,
        total_constraint_checks=model.get_constraint_checks(),
        time_sec=elapsed,
        time_constraint_sec=time_constraint_sec,
        trajectory_means=trajectory_means,
        trajectory_stds=trajectory_stds,
        checkpoints=checkpoint_records,
    )


# =============================================================================
# TEST MATRIX RUNNERS
# =============================================================================


def run_test_matrix(
    schedule_fn: Callable,
    beta_max_values: list[float] | None = None,
    n_seeds: int = N_SEEDS,
    device: str = "cpu",
    exact_baselines: dict[tuple[str, float], ExactBaseline] | None = None,
) -> list[TestResult]:
    """
    Run full test matrix across all domains and beta_max values.

    Uses variance-based quality parity: passed = |quality_margin| <= 2 * exact_std

    Parameters:
        schedule_fn: Function (t, delta) -> k
        beta_max_values: List of beta_max values to test
        n_seeds: Number of random seeds per configuration
        device: PyTorch device
        exact_baselines: Optional dict of (domain, beta_max) -> ExactBaseline

    Returns:
        list: TestResult for each domain/beta_max combination
    """
    if beta_max_values is None:
        beta_max_values = BETA_MAX_PRIMARY
    assert beta_max_values is not None  # Guaranteed by assignment above

    results = []

    for domain, config in TEST_DOMAINS.items():
        n = config["n"]
        extra = config["params"]

        # Compute tau from problem structure (cached after first computation)
        tau = get_tau(domain, n, **extra)

        for beta_max in beta_max_values:
            viols, checks_list, times = [], [], []

            for seed in range(n_seeds):
                result = run_single_test(
                    domain=domain,
                    n=n,
                    tau=tau,
                    beta_max=beta_max,
                    schedule_fn=schedule_fn,
                    n_sweeps=N_SWEEPS,
                    n_particles=N_PARTICLES,
                    device=device,
                    seed=seed,
                    **extra,
                )
                viols.append(result.final_violations_mean)
                checks_list.append(result.total_constraint_checks)
                times.append(result.time_sec)

            avg_viol = sum(viols) / len(viols)
            avg_checks = sum(checks_list) / len(checks_list)
            avg_time = sum(times) / len(times)

            # Get exact baseline for variance-based quality parity
            if exact_baselines and (domain, beta_max) in exact_baselines:
                baseline = exact_baselines[(domain, beta_max)]
                exact_viol = baseline.mean_violations
                exact_checks = baseline.mean_checks
                exact_std = baseline.pooled_std
            else:
                # No baseline: compare to self (margin=0, std=0, always passes)
                exact_viol = avg_viol
                exact_checks = avg_checks
                exact_std = 0.0

            # Variance-based quality parity
            quality_margin = avg_viol - exact_viol
            threshold_2sigma = SIGMA_MULTIPLIER * exact_std
            passed = abs(quality_margin) <= threshold_2sigma

            # Cost ratio (unchanged)
            c_ratio = avg_checks / exact_checks if exact_checks > 0 else 1.0

            results.append(
                TestResult(
                    domain=domain,
                    beta_max=beta_max,
                    tau=tau,
                    quality_margin=quality_margin,
                    exact_std=exact_std,
                    threshold_2sigma=threshold_2sigma,
                    cost_ratio=c_ratio,
                    violations=avg_viol,
                    exact_violations=exact_viol,
                    checks=int(avg_checks),
                    time_sec=avg_time,
                    passed=passed,
                )
            )

    return results


@dataclass
class ExactBaseline:
    """Baseline data from exact (k=delta) runs for variance-based quality parity."""

    mean_violations: float
    mean_checks: float
    per_particle_by_seed: list[list[float]]  # [n_seeds][n_particles] for variance

    @property
    def pooled_std(self) -> float:
        """Compute pooled std across all particles and seeds."""
        import numpy as np

        all_values = [v for seed in self.per_particle_by_seed for v in seed]
        if len(all_values) < 2:
            return 0.0
        return float(np.std(all_values, ddof=1))


def compute_exact_baselines(
    beta_max_values: list[float] | None = None,
    n_seeds: int = N_SEEDS,
    device: str = "cpu",
) -> dict[tuple[str, float], ExactBaseline]:
    """
    Compute exact baselines (k=delta always) for all configurations.

    Returns per-particle data for variance-based quality parity computation.

    Returns:
        dict: (domain, beta_max) -> ExactBaseline with violations, checks, and per-particle data
    """
    if beta_max_values is None:
        beta_max_values = BETA_MAX_PRIMARY
    assert beta_max_values is not None  # Guaranteed by assignment above

    exact_fn = lambda t, delta: delta
    baselines = {}

    for domain, config in TEST_DOMAINS.items():
        n = config["n"]
        extra = config["params"]

        # Compute tau from problem structure (cached after first computation)
        tau = get_tau(domain, n, **extra)

        for beta_max in beta_max_values:
            viols, checks_list = [], []
            per_particle_by_seed: list[list[float]] = []

            for seed in range(n_seeds):
                result = run_single_test(
                    domain=domain,
                    n=n,
                    tau=tau,
                    beta_max=beta_max,
                    schedule_fn=exact_fn,
                    n_sweeps=N_SWEEPS,
                    n_particles=N_PARTICLES,
                    device=device,
                    seed=seed,
                    **extra,
                )
                viols.append(result.final_violations_mean)
                checks_list.append(result.total_constraint_checks)
                per_particle_by_seed.append(result.final_violations_per_particle)

            baselines[(domain, beta_max)] = ExactBaseline(
                mean_violations=sum(viols) / len(viols),
                mean_checks=sum(checks_list) / len(checks_list),
                per_particle_by_seed=per_particle_by_seed,
            )

    return baselines


# =============================================================================
# I/O UTILITIES
# =============================================================================


def print_results_table(results: list[TestResult], title: str = "Results") -> None:
    """Print formatted results table with variance-based quality parity.

    Quality parity criterion: |Δ| <= 2σ (SCS within noise band of exact).
    """
    print(f"\n{title}")
    print("=" * 100)
    print(
        f"{'Domain':<10s} {'beta_max':>8s} {'tau':>6s} {'Viol':>8s} "
        f"{'Δ (margin)':>10s} {'2σ (thresh)':>11s} {'Cost':>8s} {'Pass':>6s}"
    )
    print("-" * 100)

    for r in results:
        passed = "Y" if r.passed else "N"
        # Format margin with sign to show direction
        margin_str = f"{r.quality_margin:+.2f}"
        threshold_str = f"±{r.threshold_2sigma:.2f}"
        print(
            f"{r.domain:<10s} {r.beta_max:>8.1f} {r.tau:>6.2f} {r.violations:>8.2f} "
            f"{margin_str:>10s} {threshold_str:>11s} {r.cost_ratio:>7.2f}x {passed:>6s}"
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
    result = run_single_test(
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

    print(f"Violations: {result.final_violations_mean:.2f} ± {result.final_violations_std:.2f}")
    print(f"Per-particle: {[f'{v:.2f}' for v in result.final_violations_per_particle[:4]]}...")
    print(f"Checks: {result.total_constraint_checks}, Time: {result.time_sec:.2f}s")
    print("Smoke test passed!")
