"""Exact validation module for small CSP instances.

This module provides functions for:
- Enumerating state spaces for small instances
- Computing exact Gibbs distributions
- Computing marginals and TV distances
- Comparing MCMC samples to exact distributions

Used for Tier 1 validation where ground truth is available.
Feasible for:
- Graph coloring: n ≤ 15 with k ≤ 4
- 3-SAT: n ≤ 20
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class ExactDistributionResult:
    """Result of exact distribution computation."""

    all_states: torch.Tensor  # (n_states, state_dim)
    energies: torch.Tensor  # (n_states,)
    probabilities: torch.Tensor  # (n_states,)
    partition_function: float  # Z = Σ exp(-β·E(x))
    n_states: int


@dataclass
class MarginalResult:
    """Result of marginal computation."""

    marginal_states: torch.Tensor  # Unique marginal configurations
    marginal_probs: torch.Tensor  # Probabilities for each configuration
    subset_indices: list[int]  # Which variables are in the marginal


@dataclass
class ValidationResult:
    """Result of comparing MCMC samples to exact distribution."""

    global_tv_distance: float  # ||π̃ - π||_TV
    marginal_tv_distances: dict[str, float]  # TV for each computed marginal
    energy_mean_exact: float
    energy_mean_empirical: float
    energy_std_exact: float
    energy_std_empirical: float
    kl_divergence: float | None  # KL(π̃ || π), None if undefined


def enumerate_colorings(
    n_vertices: int,
    n_colors: int,
    device: str = "cpu",
    batch_size: int = 10000,
) -> torch.Tensor:
    """Enumerate all possible colorings for a graph.

    Args:
        n_vertices: Number of vertices
        n_colors: Number of colors
        device: Computation device
        batch_size: Batch size for generation (memory efficiency)

    Returns:
        Tensor of shape (k^n, n_vertices * n_colors) with one-hot encoded colorings

    Raises:
        ValueError: If state space is too large (> 10^8 states)
    """
    n_states = n_colors**n_vertices

    if n_states > 1e8:
        raise ValueError(
            f"State space too large: {n_states:.2e} states. "
            f"Max supported: 10^8. Use sampling-based validation instead."
        )

    device_obj = torch.device(device)

    # Generate all colorings efficiently using base-k representation
    # Each state index i corresponds to a unique coloring
    all_colorings = torch.zeros(n_states, n_vertices * n_colors, device=device_obj)

    for state_idx in range(n_states):
        # Convert state_idx to base-k representation
        remaining = state_idx
        for v in range(n_vertices):
            color = remaining % n_colors
            remaining //= n_colors
            # One-hot encode: position v*k + c = 1
            all_colorings[state_idx, v * n_colors + color] = 1.0

    return all_colorings


def enumerate_binary_states(
    n_vars: int,
    device: str = "cpu",
) -> torch.Tensor:
    """Enumerate all binary states for SAT or similar problems.

    Args:
        n_vars: Number of binary variables
        device: Computation device

    Returns:
        Tensor of shape (2^n, n_vars) with binary states

    Raises:
        ValueError: If state space is too large (> 10^8 states)
    """
    n_states = 2**n_vars

    if n_states > 1e8:
        raise ValueError(
            f"State space too large: {n_states:.2e} states. "
            f"Max supported: 10^8. Use sampling-based validation instead."
        )

    device_obj = torch.device(device)

    # Generate all binary combinations
    indices = torch.arange(n_states, device=device_obj)
    # Convert to binary representation
    all_states = torch.zeros(n_states, n_vars, device=device_obj)

    for v in range(n_vars):
        all_states[:, v] = (indices >> v) & 1

    return all_states.float()


def compute_exact_distribution(
    model,
    all_states: torch.Tensor,
    beta: float,
    batch_size: int = 1000,
) -> ExactDistributionResult:
    """Compute exact Gibbs distribution π(x) ∝ exp(-β·E(x)).

    Args:
        model: Constraint model with free_energy method
        all_states: All possible states (n_states, state_dim)
        beta: Inverse temperature
        batch_size: Batch size for energy computation

    Returns:
        ExactDistributionResult with distribution details
    """
    n_states = all_states.shape[0]
    device = all_states.device

    # Ensure full constraint evaluation
    model.reset_sampling()

    # Compute energies in batches
    energies = torch.zeros(n_states, device=device)
    for i in range(0, n_states, batch_size):
        batch = all_states[i : i + batch_size]
        energies[i : i + batch_size] = model.free_energy(batch)

    # Normalize energies to avoid numerical issues
    # Subtract penalty_strength to get violation counts
    violation_counts = energies / model.penalty_strength

    # Compute log probabilities: log π(x) = -β·E(x) - log Z
    log_unnorm = -beta * violation_counts

    # Use log-sum-exp for numerical stability
    log_Z = torch.logsumexp(log_unnorm, dim=0)
    log_probs = log_unnorm - log_Z

    probs = torch.exp(log_probs)

    return ExactDistributionResult(
        all_states=all_states,
        energies=violation_counts,
        probabilities=probs,
        partition_function=torch.exp(log_Z).item(),
        n_states=n_states,
    )


def compute_marginal(
    exact_dist: ExactDistributionResult,
    subset_indices: list[int],
    decode_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> MarginalResult:
    """Compute marginal distribution π_S for a subset of variables.

    Args:
        exact_dist: Exact distribution result
        subset_indices: Indices of variables to marginalize over
        decode_fn: Optional function to decode states (e.g., one-hot to integers)

    Returns:
        MarginalResult with marginal distribution
    """
    all_states = exact_dist.all_states
    probs = exact_dist.probabilities

    # Extract subset of variables
    if decode_fn is not None:
        decoded = decode_fn(all_states)
        subset_states = decoded[:, subset_indices]
    else:
        subset_states = all_states[:, subset_indices]

    # Find unique marginal configurations and sum probabilities
    unique_configs, inverse_indices = torch.unique(
        subset_states, dim=0, return_inverse=True
    )

    marginal_probs = torch.zeros(len(unique_configs), device=probs.device)
    for i, prob in enumerate(probs):
        marginal_probs[inverse_indices[i]] += prob

    return MarginalResult(
        marginal_states=unique_configs,
        marginal_probs=marginal_probs,
        subset_indices=subset_indices,
    )


def tv_distance(p: torch.Tensor, q: torch.Tensor) -> float:
    """Compute total variation distance ||p - q||_TV.

    Args:
        p, q: Probability distributions (same length, sum to 1)

    Returns:
        TV distance in [0, 1]
    """
    return 0.5 * torch.abs(p - q).sum().item()


def estimate_empirical_distribution(
    samples: torch.Tensor,
    all_states: torch.Tensor,
    smoothing: float = 0.0,
) -> torch.Tensor:
    """Estimate empirical distribution from MCMC samples.

    Args:
        samples: MCMC samples (n_samples, state_dim)
        all_states: All possible states for matching
        smoothing: Laplace smoothing parameter (0 = no smoothing)

    Returns:
        Empirical probability distribution over all_states
    """
    n_samples = samples.shape[0]
    n_states = all_states.shape[0]
    device = samples.device

    # Count occurrences of each state
    counts = torch.zeros(n_states, device=device)

    # For efficiency, hash states to integers
    # This works for moderate state dimensions
    for i in range(n_samples):
        sample = samples[i]
        # Find matching state
        matches = (all_states == sample).all(dim=1)
        if matches.any():
            idx = torch.where(matches)[0][0]
            counts[idx] += 1

    # Convert to probabilities with optional smoothing
    if smoothing > 0:
        probs = (counts + smoothing) / (n_samples + smoothing * n_states)
    else:
        probs = counts / n_samples

    return probs


def estimate_marginal_from_samples(
    samples: torch.Tensor,
    subset_indices: list[int],
    decode_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> MarginalResult:
    """Estimate marginal distribution from samples.

    Args:
        samples: MCMC samples (n_samples, state_dim)
        subset_indices: Indices of variables for marginal
        decode_fn: Optional decoding function

    Returns:
        MarginalResult estimated from samples
    """
    if decode_fn is not None:
        decoded = decode_fn(samples)
        subset_states = decoded[:, subset_indices]
    else:
        subset_states = samples[:, subset_indices]

    # Count unique configurations
    unique_configs, counts = torch.unique(subset_states, dim=0, return_counts=True)

    marginal_probs = counts.float() / samples.shape[0]

    return MarginalResult(
        marginal_states=unique_configs,
        marginal_probs=marginal_probs,
        subset_indices=subset_indices,
    )


def compare_marginals(
    exact_marginal: MarginalResult,
    empirical_marginal: MarginalResult,
) -> float:
    """Compare exact and empirical marginals via TV distance.

    Handles the case where empirical samples may not cover all states.

    Args:
        exact_marginal: Marginal from exact distribution
        empirical_marginal: Marginal estimated from samples

    Returns:
        TV distance between marginals
    """
    # Create mapping from config to probability for empirical
    empirical_map = {}
    for i, config in enumerate(empirical_marginal.marginal_states):
        key = tuple(config.cpu().tolist())
        empirical_map[key] = empirical_marginal.marginal_probs[i].item()

    # Compute TV distance
    tv = 0.0
    for i, config in enumerate(exact_marginal.marginal_states):
        key = tuple(config.cpu().tolist())
        exact_prob = exact_marginal.marginal_probs[i].item()
        empirical_prob = empirical_map.get(key, 0.0)
        tv += abs(exact_prob - empirical_prob)

    # Add probability mass for empirical states not in exact (shouldn't happen)
    for key, prob in empirical_map.items():
        if key not in {
            tuple(c.cpu().tolist()) for c in exact_marginal.marginal_states
        }:
            tv += prob

    return 0.5 * tv


def validate_mcmc_samples(
    model,
    samples: torch.Tensor,
    all_states: torch.Tensor,
    exact_dist: ExactDistributionResult,
    beta: float,
    marginal_subsets: list[list[int]] | None = None,
    decode_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> ValidationResult:
    """Comprehensive validation of MCMC samples against exact distribution.

    Args:
        model: Constraint model
        samples: MCMC samples (n_samples, state_dim)
        all_states: All possible states
        exact_dist: Pre-computed exact distribution
        beta: Inverse temperature
        marginal_subsets: List of variable subsets for marginal comparison
        decode_fn: Optional decoding function

    Returns:
        ValidationResult with all comparison metrics
    """
    device = samples.device

    # Estimate empirical distribution
    empirical_probs = estimate_empirical_distribution(samples, all_states)

    # Global TV distance
    global_tv = tv_distance(exact_dist.probabilities, empirical_probs)

    # Marginal TV distances
    marginal_tvs = {}
    if marginal_subsets:
        for subset in marginal_subsets:
            subset_key = f"vars_{'-'.join(map(str, subset))}"
            exact_marg = compute_marginal(exact_dist, subset, decode_fn)
            emp_marg = estimate_marginal_from_samples(samples, subset, decode_fn)
            marginal_tvs[subset_key] = compare_marginals(exact_marg, emp_marg)

    # Energy statistics
    model.reset_sampling()

    # Exact energy statistics
    energy_mean_exact = (exact_dist.energies * exact_dist.probabilities).sum().item()
    energy_var_exact = (
        ((exact_dist.energies - energy_mean_exact) ** 2) * exact_dist.probabilities
    ).sum().item()
    energy_std_exact = energy_var_exact**0.5

    # Empirical energy statistics
    sample_energies = model.free_energy(samples) / model.penalty_strength
    energy_mean_empirical = sample_energies.mean().item()
    energy_std_empirical = sample_energies.std().item()

    # KL divergence KL(empirical || exact)
    # KL = Σ p̃(x) log(p̃(x)/π(x))
    # Undefined if any p̃(x) > 0 where π(x) = 0, but shouldn't happen for valid samples
    kl_div = None
    nonzero_mask = empirical_probs > 0
    if nonzero_mask.any():
        exact_probs_safe = exact_dist.probabilities.clone()
        exact_probs_safe[exact_probs_safe == 0] = 1e-10  # Avoid log(0)

        kl_terms = empirical_probs[nonzero_mask] * torch.log(
            empirical_probs[nonzero_mask] / exact_probs_safe[nonzero_mask]
        )
        kl_div = kl_terms.sum().item()

    return ValidationResult(
        global_tv_distance=global_tv,
        marginal_tv_distances=marginal_tvs,
        energy_mean_exact=energy_mean_exact,
        energy_mean_empirical=energy_mean_empirical,
        energy_std_exact=energy_std_exact,
        energy_std_empirical=energy_std_empirical,
        kl_divergence=kl_div,
    )


def check_enumeration_feasibility(
    n_vars: int,
    domain_size: int,
    max_states: int = 100_000_000,
) -> tuple[bool, int]:
    """Check if exact enumeration is feasible.

    Args:
        n_vars: Number of variables
        domain_size: Size of each variable's domain
        max_states: Maximum allowed states

    Returns:
        Tuple of (is_feasible, n_states)
    """
    n_states = domain_size**n_vars
    return n_states <= max_states, n_states
