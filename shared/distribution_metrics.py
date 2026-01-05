"""Distribution comparison metrics for MCMC validation.

Provides metrics for comparing empirical distributions from MCMC sampling
against exact or reference distributions, including:
- Wasserstein (Earth Mover's) distance on energy distributions
- Histogram overlap metrics
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class WassersteinResult:
    """Results from Wasserstein distance computation."""

    wasserstein_distance: float  # W_1 distance
    n_samples1: int
    n_samples2: int


def wasserstein_1d(
    samples1: torch.Tensor,
    samples2: torch.Tensor,
) -> float:
    """Compute 1D Wasserstein (Earth Mover's) distance between two distributions.

    For 1D empirical distributions, W_1 can be computed exactly by sorting
    and computing the L1 distance between quantile functions:

        W_1(P, Q) = ∫|F_P^{-1}(u) - F_Q^{-1}(u)| du

    For equal-sized samples, this simplifies to the mean absolute difference
    of sorted values.

    Args:
        samples1: 1D tensor of samples from first distribution
        samples2: 1D tensor of samples from second distribution

    Returns:
        Wasserstein-1 distance
    """
    s1 = samples1.flatten().float()
    s2 = samples2.flatten().float()

    n1, n2 = len(s1), len(s2)

    if n1 == 0 or n2 == 0:
        return 0.0

    # Sort both distributions
    sorted1 = torch.sort(s1)[0]
    sorted2 = torch.sort(s2)[0]

    if n1 == n2:
        # Equal sizes: direct comparison of sorted values
        return torch.abs(sorted1 - sorted2).mean().item()

    # Different sizes: interpolate to common grid
    # Use the larger size as the reference
    n_common = max(n1, n2)

    # Compute quantile positions
    quantiles = torch.linspace(0, 1, n_common, device=s1.device)

    # Interpolate both CDFs to common quantile positions
    q1 = _quantile_interpolate(sorted1, quantiles)
    q2 = _quantile_interpolate(sorted2, quantiles)

    return torch.abs(q1 - q2).mean().item()


def _quantile_interpolate(sorted_values: torch.Tensor, quantiles: torch.Tensor) -> torch.Tensor:
    """Interpolate sorted values to given quantile positions.

    Args:
        sorted_values: Sorted 1D tensor
        quantiles: Target quantile positions in [0, 1]

    Returns:
        Interpolated values at the quantile positions
    """
    n = len(sorted_values)
    if n == 1:
        return sorted_values.expand(len(quantiles))

    # Map quantiles to indices (with linear interpolation)
    indices = quantiles * (n - 1)
    lower_idx = indices.long().clamp(0, n - 2)
    upper_idx = (lower_idx + 1).clamp(0, n - 1)
    frac = indices - lower_idx.float()

    # Linear interpolation
    lower_vals = sorted_values[lower_idx]
    upper_vals = sorted_values[upper_idx]

    return lower_vals + frac * (upper_vals - lower_vals)


def wasserstein_energy_distance(
    empirical_energies: torch.Tensor,
    reference_energies: torch.Tensor,
    reference_weights: torch.Tensor | None = None,
) -> WassersteinResult:
    """Compute Wasserstein distance between empirical and reference energy distributions.

    This is the metric mentioned in the paper (line 639): "Wasserstein distance
    between empirical energy histograms".

    For exact validation, reference_energies are all possible state energies
    and reference_weights are the exact Gibbs probabilities.

    For empirical-to-empirical comparison, both are sample energies with
    uniform weights.

    Args:
        empirical_energies: Energy values from MCMC samples (n_samples,)
        reference_energies: Reference energy values
        reference_weights: Optional weights for reference (for exact distribution).
                          If None, assumes uniform weights.

    Returns:
        WassersteinResult with distance and sample counts
    """
    emp = empirical_energies.flatten().float()
    ref = reference_energies.flatten().float()

    if reference_weights is not None:
        # Weighted reference distribution: sample from it proportional to weights
        # to create an empirical approximation
        weights = reference_weights.flatten().float()
        weights = weights / weights.sum()

        # Sample from weighted distribution
        n_samples = len(emp)
        indices = torch.multinomial(weights, n_samples, replacement=True)
        ref_sampled = ref[indices]

        w1 = wasserstein_1d(emp, ref_sampled)
    else:
        w1 = wasserstein_1d(emp, ref)

    return WassersteinResult(
        wasserstein_distance=w1,
        n_samples1=len(emp),
        n_samples2=len(ref),
    )


def compute_histogram_overlap(
    samples1: torch.Tensor,
    samples2: torch.Tensor,
    n_bins: int = 50,
) -> float:
    """Compute histogram overlap between two distributions.

    Histogram overlap is defined as:
        overlap = Σ_i min(h1_i, h2_i)

    where h1_i and h2_i are normalized histogram bin counts.

    Args:
        samples1: Samples from first distribution
        samples2: Samples from second distribution
        n_bins: Number of histogram bins

    Returns:
        Overlap coefficient in [0, 1]
    """
    s1 = samples1.flatten().float()
    s2 = samples2.flatten().float()

    if len(s1) == 0 or len(s2) == 0:
        return 0.0

    # Determine common bin edges
    combined = torch.cat([s1, s2])
    min_val, max_val = combined.min().item(), combined.max().item()

    if min_val == max_val:
        return 1.0  # All values identical

    edges = torch.linspace(min_val, max_val, n_bins + 1, device=s1.device)

    # Compute histograms
    h1 = torch.histc(s1, bins=n_bins, min=min_val, max=max_val)
    h2 = torch.histc(s2, bins=n_bins, min=min_val, max=max_val)

    # Normalize to probability distributions
    h1 = h1 / h1.sum()
    h2 = h2 / h2.sum()

    # Compute overlap
    overlap = torch.minimum(h1, h2).sum().item()

    return overlap
