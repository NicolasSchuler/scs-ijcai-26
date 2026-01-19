"""Shared sampling utilities for stochastic constraint evaluation."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from shared.theory_metrics import compute_dobrushin_proxy, compute_required_k_for_target_distortion


def adaptive_sample_size(
    delta_i: int,
    beta: float,
    C: float = 1.0,
) -> int:
    """Compute adaptive sample size k_t = min(Delta_i, ceil(C * beta^2)).

    From the paper's adaptive schedule proposal: the batch size grows
    quadratically with inverse temperature to counter the "freezing problem"
    where softmax becomes increasingly sensitive to energy estimation noise.

    Args:
        delta_i: Degree of variable i (number of incident constraints)
        beta: Current inverse temperature (beta = 1/T)
        C: Scaling constant (tune empirically or from theory)

    Returns:
        Sample size k_t
    """
    k_adaptive = int(math.ceil(C * beta**2))
    return min(delta_i, max(1, k_adaptive))


def compute_adaptive_schedule(
    delta_max: int,
    beta_schedule: list[float],
    C: float = 1.0,
) -> list[int]:
    """Compute k values for an entire annealing schedule.

    Args:
        delta_max: Maximum variable degree across all variables
        beta_schedule: List of beta values over time
        C: Scaling constant

    Returns:
        List of k values, one per beta value
    """
    return [adaptive_sample_size(delta_max, beta, C) for beta in beta_schedule]


def temperature_to_beta(temperature: float) -> float:
    """Convert temperature T to inverse temperature beta = 1/T."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return 1.0 / temperature


def beta_to_temperature(beta: float) -> float:
    """Convert inverse temperature beta to temperature T = 1/beta."""
    if beta <= 0:
        raise ValueError("Beta must be positive")
    return 1.0 / beta


def compute_sample_size(
    total_constraints: int,
    strategy: str,
    problem_size: int = 0,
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
    """Compute sample size for a given strategy.

    Args:
        total_constraints: Total number of constraints
        strategy: Sampling strategy (full, sqrt, log_linear, linear, fixed_N)
        problem_size: Problem size for size-based strategies (n, n_vertices, etc.)
        min_bound: Minimum sample size for non-full strategies

    Returns:
        Sample size k, or None for full evaluation. For log_linear/linear,
        the scale factor adapts to constraint density via sqrt(total_constraints / problem_size),
        or (when scale_mode="theory") uses a coefficient derived from alpha_bar(beta_ref) and Delta_max.
    """
    if strategy == "full":
        return None
    elif strategy == "sqrt":
        return max(min_bound, int(math.sqrt(total_constraints)))
    elif strategy == "log_linear":
        if problem_size <= 1:
            return total_constraints
        base_term = problem_size * math.log2(problem_size)
        k = _scale_linear_log_linear(
            total_constraints=total_constraints,
            base_term=base_term,
            problem_size=problem_size,
            min_bound=min_bound,
            scale_mode=scale_mode,
            delta_max=delta_max,
            alpha_bar=alpha_bar,
            beta_ref=beta_ref,
            q_max=q_max,
            eps=eps,
            sigma_sq_max=sigma_sq_max,
            alpha_margin=alpha_margin,
        )
        return min(k, total_constraints)
    elif strategy == "linear":
        if problem_size <= 0:
            return total_constraints
        base_term = problem_size
        k = _scale_linear_log_linear(
            total_constraints=total_constraints,
            base_term=base_term,
            problem_size=problem_size,
            min_bound=min_bound,
            scale_mode=scale_mode,
            delta_max=delta_max,
            alpha_bar=alpha_bar,
            beta_ref=beta_ref,
            q_max=q_max,
            eps=eps,
            sigma_sq_max=sigma_sq_max,
            alpha_margin=alpha_margin,
        )
        return min(k, total_constraints)
    elif strategy.startswith("fixed_"):
        try:
            fixed_size = int(strategy.split("_")[1])
            return min(fixed_size, total_constraints)
        except (ValueError, IndexError):
            raise ValueError(f"Invalid fixed strategy format: {strategy}")
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def compute_strategy_scale_params(model: Any, *, beta_ref: float) -> dict[str, float | int]:
    """Compute theory-related inputs for linear/log-linear scaling."""
    degrees = model.compute_variable_degrees()
    delta_max = int(degrees.max().item()) if degrees.numel() else 0

    B = model.compute_constraint_overlap_matrix().detach().cpu()
    if B.numel() == 0:
        alpha_bar = 0.0
    else:
        alpha_bar = compute_dobrushin_proxy(B, float(beta_ref))

    return {
        "delta_max": delta_max,
        "alpha_bar": float(alpha_bar),
        "beta_ref": float(beta_ref),
        "q_max": infer_q_max(model),
    }


def infer_q_max(model: Any) -> int:
    """Infer the maximum domain size q_max from a model."""
    if hasattr(model, "n_colors"):
        return int(getattr(model, "n_colors"))
    if hasattr(model, "n_values"):
        return int(getattr(model, "n_values"))
    if hasattr(model, "n_cols"):
        return int(getattr(model, "n_cols"))
    return 2


def _scale_linear_log_linear(
    *,
    total_constraints: int,
    base_term: float,
    problem_size: int,
    min_bound: int,
    scale_mode: str,
    delta_max: int | None,
    alpha_bar: float | None,
    beta_ref: float | None,
    q_max: int | None,
    eps: float,
    sigma_sq_max: float,
    alpha_margin: float,
) -> int:
    if base_term <= 0:
        return total_constraints

    if scale_mode == "theory":
        if (
            delta_max is not None
            and alpha_bar is not None
            and beta_ref is not None
            and q_max is not None
            and alpha_bar < 1.0 - float(alpha_margin)
        ):
            target_eta = float(eps) * (1.0 - float(alpha_bar))
            if target_eta > 0:
                k_req = compute_required_k_for_target_distortion(
                    int(delta_max),
                    float(sigma_sq_max),
                    float(beta_ref),
                    target_eta,
                    int(q_max),
                )
                coeff = max(1.0, float(k_req) / float(base_term))
                k = int(math.ceil(coeff * base_term))
                return max(min_bound, k)

    density_scale = math.sqrt(total_constraints / max(1.0, float(problem_size)))
    k = int(math.ceil(density_scale * base_term))
    return max(min_bound, k)


def set_incident_sampling(
    model: Any,
    var_idx: int,
    k: int,
    *,
    with_replacement: bool,
) -> tuple[torch.Tensor | None, float]:
    """Sample incident constraints for a variable and set HT scaling.

    Returns the previous (sampled_indices, scale_factor) so callers can restore.
    """
    saved_indices = model.sampled_indices
    saved_scale = float(model.scale_factor)

    incident = model.get_incident_constraints(int(var_idx))
    delta_i = int(incident.numel())
    if delta_i <= 0 or int(k) <= 0:
        model.sampled_indices = None
        model.scale_factor = 1.0
        if hasattr(model, "set_incident_sampled_indices"):
            model.set_incident_sampled_indices(None)
        return saved_indices, saved_scale

    k_actual = min(int(k), delta_i)

    # Fast paths for bang-bang schedule (k=1 or k=delta)
    if k_actual >= delta_i:
        # k=delta: use all constraints, no randomness needed (sum is commutative)
        sampled_constraints = incident
    elif k_actual == 1:
        # k=1: randint is O(1), randperm would be O(delta)
        # Note: k=1 without replacement is identical to with replacement
        idx = torch.randint(0, delta_i, (1,), device=model.device)
        sampled_constraints = incident[idx]
    elif with_replacement:
        sample_idx = torch.randint(0, delta_i, (k_actual,), device=model.device)
        sampled_constraints = incident[sample_idx]
    else:
        # 1 < k < delta without replacement: need proper permutation
        perm = torch.randperm(delta_i, device=model.device)[:k_actual]
        sampled_constraints = incident[perm]

    model.sampled_indices = sampled_constraints
    model.scale_factor = float(delta_i) / float(k_actual)
    if hasattr(model, "set_incident_sampled_indices"):
        model.set_incident_sampled_indices(sampled_constraints)
    return saved_indices, saved_scale


def restore_sampling(
    model: Any,
    saved_indices: torch.Tensor | None,
    saved_scale: float,
) -> None:
    """Restore model sampling state after per-update incident sampling."""
    model.sampled_indices = saved_indices
    model.scale_factor = float(saved_scale)
    if hasattr(model, "set_incident_sampled_indices"):
        model.set_incident_sampled_indices(None)


def compute_diversity(
    states: torch.Tensor,
    decode_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    max_pairs: int = 1000,
) -> dict:
    """Compute diversity metrics for a batch of states.

    Args:
        states: State tensor (batch, state_dim)
        decode_fn: Optional function to decode states before comparison.
                   If None, states are compared directly.
        max_pairs: Maximum number of pairs to sample for Hamming distance

    Returns:
        Dictionary with diversity metrics:
        - mean_hamming: Average Hamming distance between pairs
        - n_unique: Number of distinct configurations
        - uniqueness_rate: Fraction of samples that are unique
    """
    batch_size = states.shape[0]

    if batch_size < 2:
        return {
            "mean_hamming": 0.0,
            "n_unique": batch_size,
            "uniqueness_rate": 1.0,
        }

    # Decode if function provided
    if decode_fn is not None:
        decoded = decode_fn(states)
    else:
        decoded = states

    # Count unique configurations
    unique_configs = set()
    for i in range(batch_size):
        config_tuple = tuple(decoded[i].cpu().int().tolist())
        unique_configs.add(config_tuple)
    n_unique = len(unique_configs)

    # Compute pairwise Hamming distances (sample if too many pairs)
    n_pairs_total = batch_size * (batch_size - 1) // 2

    if n_pairs_total <= max_pairs:
        # Compute all pairs
        hamming_distances = []
        for i in range(batch_size):
            for j in range(i + 1, batch_size):
                diff = (decoded[i] != decoded[j]).sum().item()
                hamming_distances.append(diff)
    else:
        # Sample pairs randomly for efficiency
        hamming_distances = []
        indices = torch.randint(0, batch_size, (max_pairs, 2), device=states.device)
        for idx in range(max_pairs):
            i, j = indices[idx].tolist()
            if i != j:
                diff = (decoded[i] != decoded[j]).sum().item()
                hamming_distances.append(diff)

    mean_hamming = float(np.mean(hamming_distances)) if hamming_distances else 0.0

    return {
        "mean_hamming": mean_hamming,
        "n_unique": n_unique,
        "uniqueness_rate": n_unique / batch_size,
    }
