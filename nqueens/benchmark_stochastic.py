"""Benchmark: Stochastic Constraint Sampling for N-Queens.

Tests whether stochastic sampling finds valid N-Queens solutions.
Validates the "police patrol" intuition:
- Valid configurations should be stable under any sampling
- Invalid configurations should converge to valid over time

Supports multiple sampling methods:
- gibbs: Temperature-annealed Gibbs sampling (default)
- pt: Parallel Tempering with replica exchange
- pem: Parallel Energy Minimization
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
    compute_sample_size as _compute_sample_size_generic,
    restore_sampling,
    set_incident_sampling,
)
from nqueens.constraint_model import (
    DirectNQueensModel,
    count_violations,
    is_valid_solution,
)
from nqueens.row_constraint_model import (
    DirectNQueensRowModel,
    count_row_violations,
    init_random_row_one_hot,
    is_valid_solution_row,
)


@dataclass
class NQGenerativeResult:
    """Results from generative quality benchmark."""

    n: int
    total_constraints: int
    sample_size: int | None  # None = full
    strategy: str
    n_particles: int
    n_steps: int

    # Quality metrics
    valid_rate: float  # % of samples that are valid N-Queens
    valid_count: int  # Number of valid solutions
    mean_violations: float
    min_violations: int
    std_violations: float
    median_violations: float

    # Energy stats
    final_energy_mean: float
    final_energy_std: float
    final_energy_min: float

    # Timing
    time_seconds: float
    time_per_step_ms: float

    # Convergence (if tracked)
    steps_to_first_valid: int | None = None
    convergence_history: list[dict] = field(default_factory=list)


def init_one_queen_per_row(
    n_particles: int,
    n: int,
    device: str = "cpu",
) -> torch.Tensor:
    """Initialize boards with exactly one queen per row (random column).

    This ensures we start with N queens, satisfying the "exactly N queens"
    constraint. The sampling then needs to find valid column/diagonal placements.

    Args:
        n_particles: Number of boards
        n: Board size
        device: Computation device

    Returns:
        Tensor of shape (n_particles, n*n) with exactly one queen per row
    """
    device_obj = torch.device(device)
    board = torch.zeros(n_particles, n * n, device=device_obj)

    for row in range(n):
        # Random column for each particle in this row
        cols = torch.randint(0, n, (n_particles,), device=device_obj)
        indices = row * n + cols
        board[torch.arange(n_particles, device=device_obj), indices] = 1.0

    return board


def row_constrained_gibbs_step(
    board: torch.Tensor,
    model: DirectNQueensModel,
    n: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Gibbs step that maintains exactly one queen per row.

    For each row, compute energy for each possible column position and sample.

    Args:
        board: Current boards (batch, n*n)
        model: Energy model
        n: Board size
        temperature: Sampling temperature

    Returns:
        New board with exactly one queen per row
    """
    batch_size = board.shape[0]
    device = board.device
    new_board = torch.zeros_like(board)

    for row in range(n):
        # Compute energy for placing queen in each column of this row
        energies = torch.zeros(batch_size, n, device=device)

        for col in range(n):
            # Create trial board with queen at (row, col)
            # Use new_board (with already-updated rows) for proper sequential Gibbs
            trial = new_board.clone()
            # Remove any queen in this row
            trial[:, row * n:(row + 1) * n] = 0
            # Place queen at (row, col)
            trial[:, row * n + col] = 1

            # Compute energy
            energy = model.free_energy(trial)
            energies[:, col] = energy

        # Convert to probabilities (lower energy = higher probability)
        probs = torch.softmax(-energies / temperature, dim=1)

        # Sample column
        cols = torch.multinomial(probs, 1).squeeze(1)

        # Place queens
        indices = row * n + cols
        new_board[torch.arange(batch_size, device=device), indices] = 1.0

    return new_board


@torch.inference_mode()
def gibbs_sample(
    model: DirectNQueensModel,
    n: int,
    n_particles: int,
    n_steps: int,
    stochastic_sample_size: int | None = None,
    temperature: float = 1.0,
    track_convergence: bool = False,
    use_annealing: bool = True,
    t_start: float = 2.0,
    t_end: float = 0.1,
    convergence_interval: int = 100,
    with_replacement: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Run Gibbs sampling on the N-Queens energy model.

    Args:
        model: Energy model
        n: Board size
        n_particles: Number of parallel samples
        n_steps: Number of Gibbs steps
        stochastic_sample_size: k for stochastic sampling (None = full)
        temperature: Sampling temperature (ignored if use_annealing=True)
        track_convergence: Whether to track valid rate over time
        use_annealing: If True, use temperature annealing from t_start to t_end
        t_start: Starting temperature for annealing
        t_end: Ending temperature for annealing
        convergence_interval: Steps between convergence tracking
        with_replacement: Sample constraints with replacement

    Returns:
        (samples, info) where samples is (n_particles, n_visible)
    """
    device = model.device

    # Initialize with one queen per row (ensures N queens total)
    v = init_one_queen_per_row(n_particles, n, str(device))

    convergence_history = []
    steps_to_first_valid = None

    # Track best solutions found
    best_v = v.clone()
    best_violations = count_violations(v, n)
    energy_eval_constraint_checks = 0
    if hasattr(model, "reset_constraint_counter"):
        model.reset_constraint_counter()

    for step in range(n_steps):
        # Compute current temperature
        if use_annealing:
            current_temp = compute_annealing_temperature(step, n_steps, t_start, t_end)
        else:
            current_temp = temperature

        # Resample constraints if stochastic
        if stochastic_sample_size is not None:
            model.resample_instances(k=stochastic_sample_size, with_replacement=with_replacement)
        else:
            model.reset_sampling()

        # Row-constrained Gibbs step
        v = row_constrained_gibbs_step(v, model, n, current_temp)

        # Update best solutions
        current_violations = count_violations(v, n)
        update_best_solutions(v, current_violations, best_v, best_violations)

        # Track convergence
        if track_convergence and (step + 1) % convergence_interval == 0:
            valid = is_valid_solution(v, n)
            valid_rate = valid.float().mean().item()

            avg_violations = current_violations.float().mean().item()

            # Track energy (use full evaluation for consistent comparison)
            checks_before = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
            model.reset_sampling()
            energy = model.free_energy(v)
            checks_after = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
            energy_eval_constraint_checks += max(0, checks_after - checks_before)
            avg_energy = energy.mean().item()

            convergence_history.append(create_convergence_record(
                step=step + 1,
                mean_cost=avg_violations,
                cost_key="mean_violations",
                mean_energy=avg_energy,
                valid_rate=valid_rate,
            ))

            if steps_to_first_valid is None and valid.any():
                steps_to_first_valid = step + 1

    # Compute final energy stats (using full evaluation)
    checks_before = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
    model.reset_sampling()
    final_energy = model.free_energy(best_v)
    checks_after = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
    energy_eval_constraint_checks += max(0, checks_after - checks_before)

    total_checks = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0

    info = {
        "convergence_history": convergence_history,
        "steps_to_first_valid": steps_to_first_valid,
        "best_violations_mean": best_violations.float().mean().item(),
        "best_min_violations": int(best_violations.min().item()),
        **compute_final_energy_stats(final_energy),
        "constraint_checks_total": total_checks,
        "constraint_checks_energy_eval": int(energy_eval_constraint_checks),
        "constraint_checks_updates": max(0, int(total_checks - energy_eval_constraint_checks)),
    }

    return best_v, info


@torch.inference_mode()
def gibbs_sample_row(
    model: DirectNQueensRowModel,
    n: int,
    n_particles: int,
    n_steps: int,
    stochastic_sample_size: int | None = None,
    temperature: float = 1.0,
    track_convergence: bool = False,
    use_annealing: bool = True,
    t_start: float = 2.0,
    t_end: float = 0.1,
    convergence_interval: int = 100,
    with_replacement: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Run random-scan Gibbs sampling using the row-variable model."""
    device = model.device

    v = init_random_row_one_hot(n_particles, n, str(device))
    allowed_rows = list(range(n))
    batch_size = int(v.shape[0])

    convergence_history = []
    steps_to_first_valid = None

    best_v = v.clone()
    best_violations = count_row_violations(v, n)
    energy_eval_constraint_checks = 0
    if hasattr(model, "reset_constraint_counter"):
        model.reset_constraint_counter()

    for step in range(n_steps):
        if use_annealing:
            current_temp = compute_annealing_temperature(step, n_steps, t_start, t_end)
        else:
            current_temp = temperature

        beta = 1.0 / current_temp
        for _ in range(len(allowed_rows)):
            row_idx = int(allowed_rows[torch.randint(0, len(allowed_rows), (1,)).item()])

            if stochastic_sample_size is None:
                model.reset_sampling()
            else:
                saved_indices, saved_scale = set_incident_sampling(
                    model, row_idx, int(stochastic_sample_size), with_replacement=with_replacement
                )

            local_energies = model.compute_local_energy(v, row_idx)
            probs = torch.softmax(-beta * local_energies, dim=1)
            sampled_vals = torch.multinomial(probs, 1).squeeze(1)

            start = row_idx * n
            v[:, start : start + n] = 0
            v[torch.arange(batch_size, device=device), start + sampled_vals] = 1.0

            if stochastic_sample_size is not None:
                restore_sampling(model, saved_indices, saved_scale)

        current_violations = count_row_violations(v, n)
        update_best_solutions(v, current_violations, best_v, best_violations)

        if track_convergence and (step + 1) % convergence_interval == 0:
            valid = is_valid_solution_row(v, n)
            valid_rate = valid.float().mean().item()

            avg_violations = current_violations.float().mean().item()

            checks_before = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
            model.reset_sampling()
            energy = model.free_energy(v)
            checks_after = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
            energy_eval_constraint_checks += max(0, checks_after - checks_before)
            avg_energy = energy.mean().item()

            convergence_history.append(create_convergence_record(
                step=step + 1,
                mean_cost=avg_violations,
                cost_key="mean_violations",
                mean_energy=avg_energy,
                valid_rate=valid_rate,
            ))

            if steps_to_first_valid is None and valid.any():
                steps_to_first_valid = step + 1

    checks_before = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
    model.reset_sampling()
    final_energy = model.free_energy(best_v)
    checks_after = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
    energy_eval_constraint_checks += max(0, checks_after - checks_before)

    total_checks = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0

    info = {
        "convergence_history": convergence_history,
        "steps_to_first_valid": steps_to_first_valid,
        "best_violations_mean": best_violations.float().mean().item(),
        "best_min_violations": int(best_violations.min().item()),
        **compute_final_energy_stats(final_energy),
        "constraint_checks_total": total_checks,
        "constraint_checks_energy_eval": int(energy_eval_constraint_checks),
        "constraint_checks_updates": max(0, int(total_checks - energy_eval_constraint_checks)),
    }

    return best_v, info


def compute_sample_size(
    total_constraints: int,
    strategy: str,
    n: int = 0,
    min_bound: int = 1,
    *,
    scale_mode: str = "density",
    delta_max: int | None = None,
    alpha_bar: float | None = None,
    beta_ref: float | None = None,
    q_max: int | None = None,
    eps: float = 0.1,
    sigma_sq_max: float = 0.25,
    alpha_margin: float = 0.1,
) -> int | None:
    """Compute sample size for a given strategy (N-Queens-specific wrapper)."""
    return _compute_sample_size_generic(
        total_constraints,
        strategy,
        n,
        min_bound,
        scale_mode=scale_mode,
        delta_max=delta_max,
        alpha_bar=alpha_bar,
        beta_ref=beta_ref,
        q_max=q_max,
        eps=eps,
        sigma_sq_max=sigma_sq_max,
        alpha_margin=alpha_margin,
    )


def compute_diversity(
    boards: torch.Tensor,
    n: int,
    max_pairs: int = 1000,
) -> dict:
    """Compute diversity metrics for a batch of boards."""
    def decode_board(b: torch.Tensor) -> torch.Tensor:
        return b.view(b.shape[0], n, n).argmax(dim=2)

    return _compute_diversity_generic(boards, decode_fn=decode_board, max_pairs=max_pairs)


def sample(
    model: DirectNQueensModel | DirectNQueensRowModel,
    n: int,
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
        n: Board size
        n_particles: Number of parallel samples
        n_steps: Number of sampling steps
        sampler: Sampling method - "gibbs", "pt", or "pem"
        stochastic_sample_size: k for stochastic constraint sampling
        use_annealing: Use temperature annealing for Gibbs (default True)
        t_start: Starting temperature for annealing
        t_end: Ending temperature for annealing
        num_chains: Number of PT temperature chains
        swap_interval: Steps between PT replica exchanges
        pem_lr: PEM learning rate
        pem_resample_every: PEM resample interval
        pem_noise_std: PEM noise std for exploration
        pem_project_interval: Steps between discrete projection
        track_convergence: Whether to track convergence metrics
        convergence_interval: Steps between convergence tracking
        with_replacement: Sample incident constraints with replacement

    Returns:
        Tuple of (samples, info)
    """
    if sampler == "gibbs":
        if isinstance(model, DirectNQueensRowModel):
            return gibbs_sample_row(
                model=model,
                n=n,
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
        return gibbs_sample(
            model=model,
            n=n,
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
        initial_state = init_one_queen_per_row(n_particles, n, str(device))

        # Create wrapper for Gibbs step with n param bound
        def gibbs_step_wrapper(
            board: torch.Tensor,
            model: DirectNQueensModel,
            temperature: float = 1.0,
        ) -> torch.Tensor:
            return row_constrained_gibbs_step(board, model, n, temperature)

        # Validation functions for convergence tracking
        def validate_fn(v: torch.Tensor) -> torch.Tensor:
            return is_valid_solution(v, n)

        def count_violations_fn(v: torch.Tensor) -> torch.Tensor:
            return count_violations(v, n)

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

        # Add violation stats to match gibbs_sample output format
        violations = count_violations(samples, n)
        info["best_violations_mean"] = violations.float().mean().item()
        info["best_min_violations"] = int(violations.min().item())

        return samples, info
    elif sampler == "pem":
        # Initialize random state
        device = model.device
        initial_state = init_one_queen_per_row(n_particles, n, str(device))

        # Validation functions for convergence tracking
        def validate_fn(v: torch.Tensor) -> torch.Tensor:
            return is_valid_solution(v, n)

        def count_violations_fn(v: torch.Tensor) -> torch.Tensor:
            return count_violations(v, n)

        samples, info = parallel_energy_minimization_sample(
            model=model,
            initial_state=initial_state,
            n_steps=n_steps,
            lr=pem_lr,
            resample_every=pem_resample_every,
            noise_std=pem_noise_std,
            project_interval=pem_project_interval,
            n_groups=n,  # N rows
            group_size=n,  # N columns per row
            is_binary=False,  # One-hot per row
            clamped_visible=None,  # No clamped cells
            stochastic_sample_size=stochastic_sample_size,
            track_convergence=track_convergence,
            convergence_interval=convergence_interval,
            validate_fn=validate_fn if track_convergence else None,
            count_violations_fn=count_violations_fn if track_convergence else None,
        )

        # Add violation stats to match gibbs_sample output format
        violations = count_violations(samples, n)
        info["best_violations_mean"] = violations.float().mean().item()
        info["best_min_violations"] = int(violations.min().item())

        return samples, info
    else:
        raise ValueError(f"Unknown sampler: {sampler}. Use 'gibbs', 'pt', or 'pem'.")
