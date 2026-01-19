"""Benchmark: Stochastic Constraint Sampling for 3-SAT.

Tests whether stochastic sampling finds satisfying assignments.
Unlike N-Queens and Graph Coloring, 3-SAT uses bit-flip Gibbs (no structural constraint).

Supports multiple sampling methods:
- gibbs: Temperature-annealed Gibbs sampling (default)
- pt: Parallel Tempering with replica exchange
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from shared.gibbs_utils import (
    compute_annealing_temperature,
    compute_final_energy_stats,
    create_convergence_record,
    update_best_solutions,
)
from shared.samplers import (
    parallel_energy_minimization_sample,
    parallel_tempering_sample,
)
from shared.sampling_utils import (
    compute_diversity as _compute_diversity_generic,
    compute_sample_size,
    restore_sampling,
    set_incident_sampling,
)
from sat3.constraint_model import (
    DirectSATModel,
    count_unsat_clauses,
    is_satisfying,
)
from sat3.instance_generator import SATInstance


@dataclass
class SATGenerativeResult:
    """Results from generative quality benchmark."""

    n_vars: int
    n_clauses: int
    alpha: float
    total_constraints: int
    sample_size: int | None  # None = full
    strategy: str
    n_particles: int
    n_steps: int

    # Quality metrics
    satisfying_rate: float  # % of samples with 0 unsat
    satisfying_count: int  # Number of satisfying assignments
    mean_unsat: float
    min_unsat: int
    std_unsat: float
    median_unsat: float

    # Energy stats
    final_energy_mean: float
    final_energy_std: float
    final_energy_min: float

    # Timing
    time_seconds: float
    time_per_step_ms: float

    # Convergence (if tracked)
    steps_to_first_satisfying: int | None = None
    convergence_history: list[dict] = field(default_factory=list)


def init_random_assignment(
    n_particles: int,
    n_vars: int,
    device: str = "cpu",
) -> torch.Tensor:
    """Initialize random binary assignments.

    Args:
        n_particles: Number of assignments
        n_vars: Number of variables
        device: Computation device

    Returns:
        Tensor of shape (n_particles, n_vars), values in {0, 1}
    """
    device_obj = torch.device(device)
    return (torch.rand(n_particles, n_vars, device=device_obj) > 0.5).float()


def bit_flip_gibbs_step(
    assignment: torch.Tensor,
    model: DirectSATModel,
    n_vars: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Bit-flip Gibbs step for 3-SAT.

    For each variable, compute energy for val=0 and val=1, then sample.
    No structural constraint - each variable can be flipped independently.

    Args:
        assignment: Current assignments (batch, n_vars)
        model: Energy model
        n_vars: Number of variables
        temperature: Sampling temperature

    Returns:
        New assignment (batch, n_vars)
    """
    batch_size = assignment.shape[0]
    device = assignment.device
    new_assignment = assignment.clone()

    for var in range(n_vars):
        # Compute energy with var=0 and var=1
        energies = torch.zeros(batch_size, 2, device=device)

        for val in [0, 1]:
            # Use new_assignment (with already-updated vars) for proper sequential Gibbs
            trial = new_assignment.clone()
            trial[:, var] = val
            energy = model.free_energy(trial)
            energies[:, val] = energy

        # Normalize by penalty_strength to get violation counts
        # This ensures consistency with exact distribution computation
        energies = energies / model.penalty_strength

        # Convert to probabilities using sigmoid (faster than softmax for binary)
        # P(val=1) = σ((E[0] - E[1]) / T) = 1 / (1 + exp((E[1] - E[0]) / T))
        delta_E = (energies[:, 0] - energies[:, 1]) / temperature
        probs_one = torch.sigmoid(delta_E)

        # Sample value
        vals = (torch.rand(batch_size, device=device) < probs_one).float()
        new_assignment[:, var] = vals

    return new_assignment


@torch.inference_mode()
def gibbs_sample(
    model: DirectSATModel,
    instance: SATInstance,
    n_particles: int,
    n_steps: int,
    stochastic_sample_size: int | None = None,
    temperature: float = 1.0,
    track_convergence: bool = False,
    use_annealing: bool = True,
    t_start: float = 2.0,
    t_end: float = 0.1,
    convergence_interval: int = 100,
    return_best: bool = True,
    _burn_in_fraction: float = 0.5,  # Reserved for future use
    with_replacement: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Run random-scan Gibbs sampling on the 3-SAT energy model.

    Args:
        model: Energy model
        instance: SAT instance
        n_particles: Number of parallel samples
        n_steps: Number of Gibbs steps
        stochastic_sample_size: k for stochastic sampling (None = full)
        temperature: Sampling temperature (ignored if use_annealing=True)
        track_convergence: Whether to track satisfying rate over time
        use_annealing: If True, use temperature annealing from t_start to t_end
        t_start: Starting temperature for annealing
        t_end: Ending temperature for annealing
        convergence_interval: Steps between convergence tracking
        return_best: If True, return best solutions found (for optimization).
                     If False, return equilibrium samples after burn-in (for validation).
        _burn_in_fraction: Reserved for future use (burn-in fraction)
        with_replacement: Sample incident constraints with replacement

    Returns:
        (samples, info) where samples is (n_particles, n_vars)
    """
    device = model.device
    n_vars = instance.n_vars

    # Initialize with random assignment
    v = init_random_assignment(n_particles, n_vars, str(device))
    allowed_vars = list(range(n_vars))
    batch_size = int(v.shape[0])

    convergence_history = []
    steps_to_first_satisfying = None

    # Track best solutions found
    best_v = v.clone()
    best_unsat = count_unsat_clauses(v, instance)
    energy_eval_constraint_checks = 0
    if hasattr(model, "reset_constraint_counter"):
        model.reset_constraint_counter()

    for step in range(n_steps):
        # Compute current temperature
        if use_annealing:
            current_temp = compute_annealing_temperature(step, n_steps, t_start, t_end)
        else:
            current_temp = temperature

        beta = 1.0 / current_temp
        for _ in range(len(allowed_vars)):
            var_idx = int(allowed_vars[torch.randint(0, len(allowed_vars), (1,)).item()])

            if stochastic_sample_size is None:
                model.reset_sampling()
            else:
                saved_indices, saved_scale = set_incident_sampling(
                    model, var_idx, int(stochastic_sample_size), with_replacement=with_replacement
                )

            local_energies = model.compute_local_energy(v, var_idx)
            # Binary sigmoid sampling: P(val=1) = σ(β * (E[0] - E[1]))
            delta_E = beta * (local_energies[:, 0] - local_energies[:, 1])
            probs_one = torch.sigmoid(delta_E)
            sampled_vals = (torch.rand(batch_size, device=device) < probs_one).float()
            v[:, var_idx] = sampled_vals

            if stochastic_sample_size is not None:
                restore_sampling(model, saved_indices, saved_scale)

        # Update best solutions
        current_unsat = count_unsat_clauses(v, instance)
        update_best_solutions(v, current_unsat, best_v, best_unsat)

        # Track convergence
        if track_convergence and (step + 1) % convergence_interval == 0:
            satisfying = is_satisfying(v, instance)
            satisfying_rate = satisfying.float().mean().item()

            avg_unsat = current_unsat.float().mean().item()

            # Track energy (use full evaluation for consistent comparison)
            checks_before = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
            model.reset_sampling()
            energy = model.free_energy(v)
            checks_after = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
            energy_eval_constraint_checks += max(0, checks_after - checks_before)
            avg_energy = energy.mean().item()

            convergence_history.append(create_convergence_record(
                step=step + 1,
                mean_cost=avg_unsat,
                cost_key="mean_unsat",
                mean_energy=avg_energy,
                valid_rate=satisfying_rate,
            ))

            if steps_to_first_satisfying is None and satisfying.any():
                steps_to_first_satisfying = step + 1

    # Compute final energy stats (using full evaluation)
    checks_before = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
    model.reset_sampling()

    # Choose what to return based on return_best flag
    if return_best:
        # Return best solutions found (for optimization tasks)
        output_samples = best_v
    else:
        # Return equilibrium samples (for validation/theory testing)
        # The current v represents samples from the equilibrium distribution
        # (assuming sufficient burn-in has occurred)
        output_samples = v

    final_energy = model.free_energy(output_samples)
    checks_after = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
    energy_eval_constraint_checks += max(0, checks_after - checks_before)

    total_checks = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0

    info = {
        "convergence_history": convergence_history,
        "steps_to_first_satisfying": steps_to_first_satisfying,
        "best_unsat_mean": best_unsat.float().mean().item(),
        "best_min_unsat": int(best_unsat.min().item()),
        **compute_final_energy_stats(final_energy),
        "return_best": return_best,
        "constraint_checks_total": total_checks,
        "constraint_checks_energy_eval": int(energy_eval_constraint_checks),
        "constraint_checks_updates": max(0, int(total_checks - energy_eval_constraint_checks)),
    }

    return output_samples, info


def compute_diversity(
    assignments: torch.Tensor,
    max_pairs: int = 1000,
) -> dict:
    """Compute diversity metrics for a batch of assignments (direct binary, no decode)."""
    return _compute_diversity_generic(assignments, decode_fn=None, max_pairs=max_pairs)


def sample(
    model: DirectSATModel,
    instance: SATInstance,
    n_particles: int,
    n_steps: int,
    sampler: str = "gibbs",
    stochastic_sample_size: int | None = None,
    # Gibbs params
    use_annealing: bool = True,
    t_start: float = 2.0,
    t_end: float = 0.1,
    # PT params
    num_chains: int = 7,
    swap_interval: int = 10,
    # PEM params
    pem_lr: float = 0.1,
    pem_resample_every: int = 1,
    pem_noise_std: float = 0.01,
    pem_project_interval: int = 1,
    # Common
    track_convergence: bool = False,
    convergence_interval: int = 100,
    with_replacement: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Unified sampling interface supporting multiple methods.

    Args:
        model: Energy model
        instance: SAT instance
        n_particles: Number of parallel samples
        n_steps: Number of sampling steps
        sampler: Sampling method - "gibbs", "pt", or "pem"
        stochastic_sample_size: k for stochastic constraint sampling
        use_annealing: Use temperature annealing for Gibbs (default True)
        t_start: Starting temperature for annealing
        t_end: Ending temperature for annealing
        num_chains: Number of PT temperature chains
        swap_interval: Steps between PT replica exchanges
        pem_lr: PEM learning rate (default: 0.1)
        pem_resample_every: PEM resample interval (default: 1)
        pem_noise_std: PEM noise std for exploration (default: 0.01)
        pem_project_interval: Steps between discrete projection (default: 1)
        track_convergence: Whether to track convergence metrics
        convergence_interval: Steps between convergence tracking
        with_replacement: Sample incident constraints with replacement

    Returns:
        Tuple of (samples, info)
    """
    if sampler == "gibbs":
        return gibbs_sample(
            model=model,
            instance=instance,
            n_particles=n_particles,
            n_steps=n_steps,
            stochastic_sample_size=stochastic_sample_size,
            use_annealing=use_annealing,
            t_start=t_start,
            t_end=t_end,
            track_convergence=track_convergence,
            convergence_interval=convergence_interval,
            with_replacement=with_replacement,
        )
    elif sampler == "pt":
        # Initialize random state
        device = model.device
        n_vars = instance.n_vars
        initial_state = init_random_assignment(n_particles, n_vars, str(device))

        # Create wrapper for Gibbs step with n_vars bound
        def gibbs_step_wrapper(
            assignment: torch.Tensor,
            model: DirectSATModel,
            temperature: float = 1.0,
        ) -> torch.Tensor:
            return bit_flip_gibbs_step(assignment, model, n_vars, temperature)

        # Validation functions for convergence tracking
        def validate_fn(v: torch.Tensor) -> torch.Tensor:
            return is_satisfying(v, instance)

        def count_violations_fn(v: torch.Tensor) -> torch.Tensor:
            return count_unsat_clauses(v, instance)

        samples, info = parallel_tempering_sample(
            gibbs_step_fn=gibbs_step_wrapper,
            model=model,
            initial_state=initial_state,
            n_steps=n_steps,
            num_chains=num_chains,
            t_min=t_end,  # Use t_end as min (coldest)
            t_max=t_start,  # Use t_start as max (hottest)
            swap_interval=swap_interval,
            stochastic_sample_size=stochastic_sample_size,
            track_convergence=track_convergence,
            convergence_interval=convergence_interval,
            validate_fn=validate_fn if track_convergence else None,
            count_violations_fn=count_violations_fn if track_convergence else None,
        )

        # Add unsat stats to match gibbs_sample output format
        unsat_counts = count_unsat_clauses(samples, instance)
        info["best_unsat_mean"] = unsat_counts.float().mean().item()
        info["best_min_unsat"] = int(unsat_counts.min().item())

        return samples, info
    elif sampler == "pem":
        # Initialize random state
        device = model.device
        n_vars = instance.n_vars
        initial_state = init_random_assignment(n_particles, n_vars, str(device))

        # Validation functions for convergence tracking
        def validate_fn(v: torch.Tensor) -> torch.Tensor:
            return is_satisfying(v, instance)

        def count_violations_fn(v: torch.Tensor) -> torch.Tensor:
            return count_unsat_clauses(v, instance)

        # 3-SAT uses binary variables (not one-hot groups)
        samples, info = parallel_energy_minimization_sample(
            model=model,
            initial_state=initial_state,
            n_steps=n_steps,
            lr=pem_lr,
            resample_every=pem_resample_every,
            noise_std=pem_noise_std,
            project_interval=pem_project_interval,
            n_groups=None,  # Not used for binary
            group_size=None,  # Not used for binary
            is_binary=True,  # Use binary projection
            clamped_visible=None,
            stochastic_sample_size=stochastic_sample_size,
            track_convergence=track_convergence,
            convergence_interval=convergence_interval,
            validate_fn=validate_fn if track_convergence else None,
            count_violations_fn=count_violations_fn if track_convergence else None,
        )

        # Add unsat stats to match gibbs_sample output format
        unsat_counts = count_unsat_clauses(samples, instance)
        info["best_unsat_mean"] = unsat_counts.float().mean().item()
        info["best_min_unsat"] = int(unsat_counts.min().item())

        return samples, info
    else:
        raise ValueError(f"Unknown sampler: {sampler}. Use 'gibbs', 'pt', or 'pem'.")
