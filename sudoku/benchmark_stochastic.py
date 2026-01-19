"""Benchmark: Stochastic Constraint Sampling for Sudoku.

Tests whether stochastic sampling finds valid Sudoku solutions.
Uses cell-constrained Gibbs sampling (like vertex-constrained in Graph Coloring).

Key difference from other problems: Sudoku has GIVENS (pre-filled cells)
that must be respected during sampling.

Supports multiple sampling methods:
- gibbs: Temperature-annealed Gibbs sampling (default)
- pt: Parallel Tempering with replica exchange
"""

from __future__ import annotations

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
from sudoku.constraint_model import (
    DirectSudokuModel,
    count_violations,
    is_valid_solution,
)
from sudoku.instance_generator import SudokuInstance


def init_random_sudoku(
    n_particles: int,
    instance: SudokuInstance,
    device: str = "cpu",
) -> torch.Tensor:
    """Initialize random one-hot Sudoku grids with givens fixed.

    Args:
        n_particles: Number of grids to generate
        instance: Sudoku instance with givens
        device: Computation device

    Returns:
        Tensor of shape (n_particles, n_cells * n_values) in one-hot format
    """
    device_obj = torch.device(device)
    n_cells = instance.n_cells
    n_values = instance.n_values
    grid_size = instance.grid_size

    # Initialize with random values for each cell
    grid = torch.zeros(n_particles, n_cells * n_values, device=device_obj)

    for cell in range(n_cells):
        r = cell // grid_size
        c = cell % grid_size

        start_idx = cell * n_values

        if instance.givens_mask[r, c]:
            # Given cell: set to the given value
            given_val = instance.grid[r, c] - 1  # Convert to 0-indexed
            grid[:, start_idx + given_val] = 1.0
        else:
            # Empty cell: random value
            random_vals = torch.randint(0, n_values, (n_particles,), device=device_obj)
            grid[torch.arange(n_particles, device=device_obj), start_idx + random_vals] = 1.0

    return grid


def cell_constrained_gibbs_step(
    grid: torch.Tensor,
    model: DirectSudokuModel,
    instance: SudokuInstance,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Cell-constrained Gibbs step for Sudoku.

    For each non-given cell, compute energy for each value, then sample.
    Given cells are skipped (their values are fixed).

    Args:
        grid: Current grids (batch, n_cells * n_values)
        model: Energy model
        instance: Sudoku instance with givens
        temperature: Sampling temperature

    Returns:
        New grid (batch, n_cells * n_values)
    """
    batch_size = grid.shape[0]
    device = grid.device
    n_cells = instance.n_cells
    n_values = instance.n_values
    grid_size = instance.grid_size
    new_grid = grid.clone()

    for cell in range(n_cells):
        r = cell // grid_size
        c = cell % grid_size

        # Skip given cells
        if instance.givens_mask[r, c]:
            continue

        # Compute energy for each possible value
        energies = torch.zeros(batch_size, n_values, device=device)
        start_idx = cell * n_values

        for val in range(n_values):
            # Use new_grid (with already-updated cells) for proper sequential Gibbs
            trial = new_grid.clone()
            # Clear cell's one-hot and set new value
            trial[:, start_idx:start_idx + n_values] = 0
            trial[:, start_idx + val] = 1
            energy = model.free_energy(trial)
            energies[:, val] = energy

        # Convert to probabilities (lower energy = higher probability)
        probs = torch.softmax(-energies / temperature, dim=1)

        # Sample value
        sampled_vals = torch.multinomial(probs, 1).squeeze(-1)

        # Update grid
        new_grid[:, start_idx:start_idx + n_values] = 0
        new_grid[torch.arange(batch_size, device=device), start_idx + sampled_vals] = 1.0

    return new_grid


@torch.inference_mode()
def gibbs_sample(
    model: DirectSudokuModel,
    instance: SudokuInstance,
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
    """Run random-scan Gibbs sampling on the Sudoku energy model.

    Args:
        model: Energy model
        instance: Sudoku instance
        n_particles: Number of parallel samples
        n_steps: Number of Gibbs steps
        stochastic_sample_size: k for stochastic sampling (None = full)
        temperature: Sampling temperature (ignored if use_annealing=True)
        track_convergence: Whether to track valid rate over time
        use_annealing: If True, use temperature annealing from t_start to t_end
        t_start: Starting temperature for annealing
        t_end: Ending temperature for annealing
        convergence_interval: Steps between convergence tracking
        with_replacement: Sample incident constraints with replacement

    Returns:
        (samples, info) where samples is (n_particles, n_cells * n_values)
    """
    device = model.device

    # Initialize with random grids (respecting givens)
    v = init_random_sudoku(n_particles, instance, str(device))
    batch_size = int(v.shape[0])

    givens_mask = torch.as_tensor(instance.givens_mask, device="cpu").bool()
    allowed_cells = [
        int(idx)
        for idx, is_given in enumerate(givens_mask.flatten().tolist())
        if not is_given
    ]

    convergence_history = []
    steps_to_first_valid = None

    # Track best solutions found
    best_v = v.clone()
    best_violations = count_violations(v, instance)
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
        for _ in range(len(allowed_cells)):
            cell = int(allowed_cells[torch.randint(0, len(allowed_cells), (1,)).item()])

            if stochastic_sample_size is None:
                model.reset_sampling()
            else:
                saved_indices, saved_scale = set_incident_sampling(
                    model, cell, int(stochastic_sample_size), with_replacement=with_replacement
                )

            local_energies = model.compute_local_energy(v, cell)
            probs = torch.softmax(-beta * local_energies, dim=1)
            sampled_vals = torch.multinomial(probs, 1).squeeze(1)

            start_idx = cell * instance.n_values
            v[:, start_idx : start_idx + instance.n_values] = 0
            v[torch.arange(batch_size, device=device), start_idx + sampled_vals] = 1.0

            if stochastic_sample_size is not None:
                restore_sampling(model, saved_indices, saved_scale)

        # Update best solutions
        current_violations = count_violations(v, instance)
        update_best_solutions(v, current_violations, best_v, best_violations)

        # Track convergence
        if track_convergence and (step + 1) % convergence_interval == 0:
            valid = is_valid_solution(v, instance)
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


def decode_grid(
    one_hot: torch.Tensor,
    instance: SudokuInstance,
) -> torch.Tensor:
    """Decode one-hot grid to value grid.

    Args:
        one_hot: One-hot tensor (batch, n_cells * n_values)
        instance: Sudoku instance

    Returns:
        Value tensor (batch, n_cells) with values 1 to n_values
    """
    batch_size = one_hot.shape[0]
    n_cells = instance.n_cells
    n_values = instance.n_values

    # Reshape to (batch, n_cells, n_values)
    reshaped = one_hot.view(batch_size, n_cells, n_values)

    # Get argmax for each cell and add 1 (values are 1-indexed)
    values = reshaped.argmax(dim=2) + 1

    return values


def compute_diversity(
    grids: torch.Tensor,
    instance: SudokuInstance,
    max_pairs: int = 1000,
) -> dict:
    """Compute diversity metrics for a batch of grids."""
    def decode_fn(g: torch.Tensor) -> torch.Tensor:
        return decode_grid(g, instance)

    return _compute_diversity_generic(grids, decode_fn=decode_fn, max_pairs=max_pairs)


def sample(
    model: DirectSudokuModel,
    instance: SudokuInstance,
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
        instance: Sudoku instance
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
        initial_state = init_random_sudoku(n_particles, instance, str(device))

        # Create partial function for Gibbs step with instance bound
        def gibbs_step_wrapper(
            grid: torch.Tensor,
            model: DirectSudokuModel,
            temperature: float = 1.0,
        ) -> torch.Tensor:
            return cell_constrained_gibbs_step(grid, model, instance, temperature)

        # Validation functions for convergence tracking
        def validate_fn(v: torch.Tensor) -> torch.Tensor:
            return is_valid_solution(v, instance)

        def count_violations_fn(v: torch.Tensor) -> torch.Tensor:
            return count_violations(v, instance)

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
        violations = count_violations(samples, instance)
        info["best_violations_mean"] = violations.float().mean().item()
        info["best_min_violations"] = int(violations.min().item())

        return samples, info
    elif sampler == "pem":
        # Initialize random state
        device = model.device
        initial_state = init_random_sudoku(n_particles, instance, str(device))

        # Build clamped_visible dict for given cells
        clamped_visible: dict[int, float] = {}
        n_values = instance.n_values
        grid_size = instance.grid_size
        for cell in range(instance.n_cells):
            r = cell // grid_size
            c = cell % grid_size
            if instance.givens_mask[r, c]:
                start_idx = cell * n_values
                given_val = instance.grid[r, c] - 1  # Convert to 0-indexed
                for v in range(n_values):
                    clamped_visible[start_idx + v] = 1.0 if v == given_val else 0.0

        # Validation functions for convergence tracking
        def validate_fn(v: torch.Tensor) -> torch.Tensor:
            return is_valid_solution(v, instance)

        def count_violations_fn(v: torch.Tensor) -> torch.Tensor:
            return count_violations(v, instance)

        samples, info = parallel_energy_minimization_sample(
            model=model,
            initial_state=initial_state,
            n_steps=n_steps,
            lr=pem_lr,
            resample_every=pem_resample_every,
            noise_std=pem_noise_std,
            project_interval=pem_project_interval,
            n_groups=instance.n_cells,
            group_size=n_values,
            is_binary=False,
            clamped_visible=clamped_visible,
            stochastic_sample_size=stochastic_sample_size,
            track_convergence=track_convergence,
            convergence_interval=convergence_interval,
            validate_fn=validate_fn if track_convergence else None,
            count_violations_fn=count_violations_fn if track_convergence else None,
        )

        # Add violation stats to match gibbs_sample output format
        violations = count_violations(samples, instance)
        info["best_violations_mean"] = violations.float().mean().item()
        info["best_min_violations"] = int(violations.min().item())

        return samples, info
    else:
        raise ValueError(f"Unknown sampler: {sampler}. Use 'gibbs', 'pt', or 'pem'.")
