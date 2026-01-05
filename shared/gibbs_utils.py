"""Shared utilities for Gibbs sampling across all domains.

This module extracts common patterns from domain-specific benchmark_stochastic.py
files to reduce duplication and improve clarity.
"""

from __future__ import annotations

import torch


def compute_annealing_temperature(
    step: int,
    n_steps: int,
    t_start: float,
    t_end: float,
) -> float:
    """Compute temperature for geometric annealing schedule.

    Implements the schedule T(t) = T_start * (T_end / T_start)^(t / (T-1))
    where t is the current step and T is the total number of steps.

    Args:
        step: Current step (0-indexed)
        n_steps: Total number of steps
        t_start: Starting temperature (high, e.g., 2.0)
        t_end: Ending temperature (low, e.g., 0.1)

    Returns:
        Temperature at current step. First step returns t_start,
        last step returns t_end.
    """
    if n_steps <= 1:
        return t_end
    progress = step / (n_steps - 1)
    return t_start * (t_end / t_start) ** progress


def update_best_solutions(
    current_state: torch.Tensor,
    current_cost: torch.Tensor,
    best_state: torch.Tensor,
    best_cost: torch.Tensor,
) -> torch.Tensor:
    """Update best solutions where current cost is lower.

    Compares current_cost to best_cost element-wise. Where current is better
    (lower), updates best_state and best_cost in place.

    Args:
        current_state: Current state tensor (batch, state_dim)
        current_cost: Current cost/violations per sample (batch,)
        best_state: Best state tensor to update in place (batch, state_dim)
        best_cost: Best cost tensor to update in place (batch,)

    Returns:
        Boolean mask indicating which samples improved (batch,)
    """
    improved = current_cost < best_cost
    best_state[improved] = current_state[improved]
    best_cost[improved] = current_cost[improved]
    return improved


def create_convergence_record(
    step: int,
    mean_cost: float,
    cost_key: str,
    mean_energy: float,
    valid_rate: float,
) -> dict[str, float | int]:
    """Create a convergence history record.

    Standardizes the format of convergence tracking records across all domains.
    Each domain uses a different key for its cost metric (violations, conflicts,
    unsat clauses), but the structure is otherwise identical.

    Args:
        step: Current step number (1-indexed for display)
        mean_cost: Mean cost across batch (violations, conflicts, etc.)
        cost_key: Key name for the cost metric (e.g., "mean_violations")
        mean_energy: Mean energy across batch
        valid_rate: Fraction of valid solutions in batch

    Returns:
        Dictionary with step, cost metric, mean_energy, and valid_rate
    """
    return {
        "step": step,
        cost_key: mean_cost,
        "mean_energy": mean_energy,
        "valid_rate": valid_rate,
    }


def compute_final_energy_stats(energy: torch.Tensor) -> dict[str, float]:
    """Compute final energy statistics from a batch of energies.

    Computes mean, std, and min of the energy tensor. Handles the edge case
    where std is undefined for batch size 1.

    Args:
        energy: Energy tensor of shape (batch,)

    Returns:
        Dictionary with final_energy_mean, final_energy_std, final_energy_min
    """
    return {
        "final_energy_mean": energy.mean().item(),
        "final_energy_std": energy.std().item() if len(energy) > 1 else 0.0,
        "final_energy_min": energy.min().item(),
    }
