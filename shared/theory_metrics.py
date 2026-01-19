"""Metrics for validating theoretical claims from the SCS paper.

This module provides functions to compute:
- Dobrushin proxy (ᾱ): Global stability measure
- Local variance proxy (σ_i²): Redundancy measure
- One-step conditional distortion: ||P̃_i - P_i||_TV

These metrics correspond directly to quantities defined in the theoretical analysis
of Stochastic Constraint Sampling for Energy-Based Models.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class OneStepDistortionResult:
    """Results from one-step distortion measurement."""

    exact_conditional: torch.Tensor  # P_i(d|x_{-i}) for all d
    stochastic_conditionals: list[torch.Tensor]  # P̃_i samples
    tv_distance_mean: float
    tv_distance_std: float
    sigma_i_squared: float  # Local variance proxy
    violation_rates: torch.Tensor  # p_i(d; x_{-i}) for all d


@dataclass
class IntegratedConditionalDistortionResult:
    """Distortion between exact and integrated SCS conditionals.

    Matches the paper's definition:
        ε_loc(i; x_{-i}) = || P̃_i(·|x_{-i}) - P_i(·|x_{-i}) ||_TV
    where P̃_i is the *integrated* conditional P̃_i = E_S[P̃_{i,S}].
    """

    exact_conditional: torch.Tensor  # P_i(d|x_{-i})
    integrated_conditional: torch.Tensor  # Monte Carlo estimate of P̃_i(d|x_{-i})
    tv_distance: float

    beta: float
    k: int
    delta_i: int
    n_minibatches: int
    with_replacement: bool

    sigma_i_squared: float
    violation_rates: torch.Tensor


@dataclass
class RefinedDistortionResult:
    """Refined one-step distortion with proper theoretical validation.

    Addresses the issue that comparing to bound=1.0 is vacuous.
    Instead computes:
    - u_p: p-th percentile of max_d |Ẽ_i(d) - E_i(d)| (energy estimation error)
    - delta_hat: empirical bad-event frequency (error > u_p)
    - theoretical_bound: tanh(β·u_p) + delta_hat (non-vacuous bound)
    """

    # TV distance statistics
    tv_distance_mean: float
    tv_distance_std: float
    tv_distance_samples: list[float]

    # Energy estimation errors (the key addition)
    energy_errors: list[float]  # max_d |Ẽ_i(d) - E_i(d)| for each sample
    u_p50: float  # 50th percentile of energy errors
    u_p95: float  # 95th percentile of energy errors
    u_max: float  # Maximum observed energy error

    # Proper theoretical bound
    delta_hat_95: float  # Frequency of bad event (error > u_95) ≈ 0.05
    theoretical_bound_95: float  # tanh(β·u_95) + delta_hat_95

    # Context info
    beta: float
    k: int
    delta_i: int  # Degree of variable i
    n_samples: int
    sigma_i_squared: float


def compute_dobrushin_proxy(
    B: torch.Tensor,
    beta: float,
) -> float:
    """Compute Dobrushin proxy ᾱ = max_i Σ_{j≠i} tanh(β·B_ij).

    The condition ᾱ < 1 is a sufficient Dobrushin-type criterion ensuring
    contraction of the random-scan Gibbs kernel.

    Args:
        B: Constraint overlap matrix B_ij of shape (n, n)
        beta: Inverse temperature (β = 1/T)

    Returns:
        ᾱ value (scalar)
    """
    n = B.shape[0]

    # Compute tanh(β·B_ij) for all i,j
    influence = torch.tanh(beta * B.float())

    # Zero out diagonal (j ≠ i)
    influence.fill_diagonal_(0.0)

    # ᾱ = max_i Σ_{j≠i} c_ij where c_ij ≤ tanh(β·B_ij)
    row_sums = influence.sum(dim=1)
    alpha_bar = row_sums.max().item()

    return alpha_bar


def compute_dobrushin_proxy_per_variable(
    B: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Compute per-variable Dobrushin influence Σ_{j≠i} tanh(β·B_ij).

    Args:
        B: Constraint overlap matrix B_ij of shape (n, n)
        beta: Inverse temperature (β = 1/T)

    Returns:
        Tensor of shape (n,) with Σ_{j≠i} tanh(β·B_ij) for each i
    """
    influence = torch.tanh(beta * B.float())
    influence.fill_diagonal_(0.0)
    return influence.sum(dim=1)


# =============================================================================
# Structural Alpha Metrics (β-independent diagnostics)
# =============================================================================


@dataclass
class StructuralAlphaMetrics:
    """Structural diagnostics for the constraint overlap graph.

    These are β-independent metrics that characterize the interaction structure.
    Important distinction:
    - α_struct (old): Normalized by m, always < 1, NOT a contraction indicator
    - α_mass: Unnormalized local overlap, the meaningful structural proxy
    - Δ_graph: Interaction degree (number of neighbors in overlap graph)
    """

    # Normalized version (OLD - always < 1, not meaningful for contraction)
    alpha_struct: float  # (1/m) max_i Σ_{j≠i} B_ij

    # Local overlap mass (v2 - the meaningful structural proxy)
    alpha_mass: float  # max_i Σ_{j≠i} B_ij

    # Interaction degree (number of variables that share constraints with worst-case variable)
    delta_graph: int  # max_i |{j≠i : B_ij > 0}|

    # Total number of constraints (for context)
    m: int

    # Number of variables
    n: int

    # Per-variable overlap sums (for diagnostics)
    overlap_sums: torch.Tensor  # Σ_{j≠i} B_ij for each i


def compute_structural_alpha_metrics(B: torch.Tensor, m: int) -> StructuralAlphaMetrics:
    """Compute structural alpha metrics from the overlap matrix.

    These are β-independent diagnostics:
    - α_struct = (1/m) max_i Σ_{j≠i} B_ij (OLD, normalized, always < 1)
    - α_mass = max_i Σ_{j≠i} B_ij (v2, local overlap mass)
    - Δ_graph = max_i |{j≠i : B_ij > 0}| (interaction degree)

    Note: α_struct < 1 does NOT indicate contraction! It's just normalized by m.
    The actual contraction condition is ᾱ(β) = max_i Σ_{j≠i} tanh(β·B_ij) < 1.

    Args:
        B: Constraint overlap matrix B_ij of shape (n, n)
        m: Total number of constraints

    Returns:
        StructuralAlphaMetrics with all diagnostics

    Raises:
        ValueError: If B is not a square matrix
    """
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError(f"B must be a square matrix, got shape {B.shape}")

    n = B.shape[0]

    # Handle edge case: empty matrix (n=0)
    if n == 0:
        return StructuralAlphaMetrics(
            alpha_struct=0.0,
            alpha_mass=0.0,
            delta_graph=0,
            m=m,
            n=0,
            overlap_sums=torch.tensor([], device=B.device),
        )

    B_float = B.float()

    # Zero out diagonal (we want j ≠ i)
    B_offdiag = B_float.clone()
    B_offdiag.fill_diagonal_(0.0)

    # Overlap sums: Σ_{j≠i} B_ij for each i
    overlap_sums = B_offdiag.sum(dim=1)

    # Handle edge case: single variable (n=1) - no off-diagonal elements
    if n == 1:
        return StructuralAlphaMetrics(
            alpha_struct=0.0,
            alpha_mass=0.0,
            delta_graph=0,
            m=m,
            n=1,
            overlap_sums=overlap_sums,
        )

    # α_mass = max_i Σ_{j≠i} B_ij (unnormalized - the meaningful one)
    alpha_mass = overlap_sums.max().item()

    # α_struct = (1/m) max_i Σ_{j≠i} B_ij (normalized - always < 1, not meaningful)
    alpha_struct = alpha_mass / m if m > 0 else 0.0

    # Δ_graph = max_i |{j≠i : B_ij > 0}| (interaction degree)
    interaction_counts = (B_offdiag > 0).sum(dim=1)
    delta_graph = int(interaction_counts.max().item())

    return StructuralAlphaMetrics(
        alpha_struct=alpha_struct,
        alpha_mass=alpha_mass,
        delta_graph=delta_graph,
        m=m,
        n=n,
        overlap_sums=overlap_sums,
    )


def compute_alpha_linear(alpha_mass: float, beta: float) -> float:
    """Compute first-order approximation of Dobrushin proxy: ᾱ_lin(β) = β × α_mass.

    For small β, tanh(β·B_ij) ≈ β·B_ij, so:
    ᾱ(β) = max_i Σ_{j≠i} tanh(β·B_ij) ≈ β × max_i Σ_{j≠i} B_ij = β × α_mass

    This is useful for understanding the β² scaling:
    - ᾱ_lin < 1 implies β < 1/α_mass
    - The regime β > 1/α_mass is where tanh saturation matters

    Args:
        alpha_mass: Local overlap mass max_i Σ_{j≠i} B_ij
        beta: Inverse temperature

    Returns:
        First-order approximation of ᾱ(β)
    """
    return beta * alpha_mass


def compute_critical_beta(alpha_mass: float) -> float:
    """Compute critical β where linear approximation gives ᾱ_lin = 1.

    β_crit = 1 / α_mass

    Above this β, the linear approximation suggests ᾱ > 1 (non-contractive),
    but tanh saturation may still allow ᾱ(β) < 1.

    Args:
        alpha_mass: Local overlap mass max_i Σ_{j≠i} B_ij

    Returns:
        Critical β value (or inf if α_mass = 0)
    """
    if alpha_mass <= 0:
        return float("inf")
    return 1.0 / alpha_mass


def compute_local_variance_proxy(
    violation_rates: torch.Tensor,
) -> float:
    """Compute state-dependent variance proxy σ_i²(x_{-i}).

    σ_i²(x_{-i}) = max_{d∈D_i} p_i(d)(1 - p_i(d))

    where p_i(d; x_{-i}) is the fraction of incident constraints violated
    when variable i takes value d.

    Args:
        violation_rates: Tensor of shape (n_candidates,) with p_i(d; x_{-i})
            for each candidate value d

    Returns:
        σ_i² value (scalar in [0, 0.25])
    """
    # Bernoulli variance: p(1-p), maximized at p=0.5
    variances = violation_rates * (1 - violation_rates)
    return variances.max().item()


def compute_local_variance_proxy_tensor(
    violation_rates: torch.Tensor,
) -> torch.Tensor:
    """Tensor version of compute_local_variance_proxy (avoids .item() sync on CUDA)."""
    variances = violation_rates * (1 - violation_rates)
    return variances.max()


def compute_violation_rates(
    model,
    state: torch.Tensor,
    vertex_idx: int,
) -> torch.Tensor:
    """Compute violation rates p_i(d; x_{-i}) for each candidate value.

    p_i(d; x_{-i}) = (1/Δ_i) Σ_{c∈C_i} 1[c violated by (x_{-i}, d)]

    Args:
        model: Constraint model (must have compute_local_energy and
            get_incident_constraints methods)
        state: Current state tensor (1, n_visible)
        vertex_idx: Index of the variable

    Returns:
        Tensor of shape (n_candidates,) with violation rates
    """
    # Get number of incident constraints
    incident_constraints = model.get_incident_constraints(vertex_idx)
    delta_i = len(incident_constraints)

    if delta_i == 0:
        # No incident constraints: return zeros with the correct candidate dimension.
        saved_indices = model.sampled_indices
        saved_scale = model.scale_factor
        model.reset_sampling()
        local_energies = model.compute_local_energy(state, vertex_idx)
        model.sampled_indices = saved_indices
        model.scale_factor = saved_scale
        return local_energies[0]

    # Compute local energies (without scaling)
    model_was_sampling = model.sampled_indices is not None
    saved_indices = model.sampled_indices
    saved_scale = model.scale_factor

    # Reset to full evaluation to get true violation counts
    model.reset_sampling()

    # Compute local energy for each candidate
    # Local energy = number of violated constraints (when penalty_strength=1, scale_factor=1)
    local_energies = model.compute_local_energy(state, vertex_idx)

    # Restore sampling state
    model.sampled_indices = saved_indices
    model.scale_factor = saved_scale

    # violation_rate = violations / Δ_i
    # NOTE: compute_local_energy returns violation counts (not scaled by penalty_strength).
    violations = local_energies[0]
    violation_rates = violations / delta_i

    return violation_rates


def compute_exact_conditional(
    model,
    state: torch.Tensor,
    vertex_idx: int,
    beta: float,
) -> torch.Tensor:
    """Compute exact conditional P_i(d | x_{-i}) using full constraint evaluation.

    P_i(d | x_{-i}) ∝ exp(-β·E_i(d; x_{-i}))

    Args:
        model: Constraint model
        state: Current state tensor (1, n_visible)
        vertex_idx: Index of the variable
        beta: Inverse temperature

    Returns:
        Tensor of shape (n_candidates,) with P_i(d | x_{-i})
    """
    # Save current sampling state
    saved_indices = model.sampled_indices
    saved_scale = model.scale_factor

    # Reset to full evaluation
    model.reset_sampling()

    # Compute local energies for all candidate values
    local_energies = model.compute_local_energy(state, vertex_idx)

    # Restore sampling state
    model.sampled_indices = saved_indices
    model.scale_factor = saved_scale

    # Convert to probabilities: P(d) ∝ exp(-β·E(d))
    # Note: local_energies returns violation counts scaled by scale_factor (NOT penalty_strength)
    # When scale_factor=1 (after reset_sampling), this is just the violation count
    energies = local_energies[0]
    log_probs = -beta * energies
    probs = torch.softmax(log_probs, dim=0)

    return probs


def compute_stochastic_conditional(
    model,
    state: torch.Tensor,
    vertex_idx: int,
    beta: float,
    k: int,
    with_replacement: bool = False,
    minibatch_sharing: str = "shared",
    *,
    incident_indices: torch.Tensor | None = None,
    delta_i: int | None = None,
) -> torch.Tensor:
    """Compute stochastic conditional P̃_i(d | x_{-i}) using sampled constraints.

    P̃_i(d | x_{-i}) ∝ exp(-β·Ẽ_i(d; x_{-i}))

    where Ẽ_i is the stochastic energy estimator.

    Args:
        model: Constraint model
        state: Current state tensor (1, n_visible)
        vertex_idx: Index of the variable
        beta: Inverse temperature
        k: Number of constraints to sample
        with_replacement: Sampling mode
        minibatch_sharing: "shared" (default) uses one minibatch for all candidates d,
            matching the paper's default; "per_candidate" samples an independent
            minibatch per candidate d (ablation).

    Returns:
        Tensor of shape (n_candidates,) with P̃_i(d | x_{-i})
    """
    if minibatch_sharing == "shared":
        energies = compute_stochastic_local_energy(
            model=model,
            state=state,
            vertex_idx=vertex_idx,
            k=k,
            with_replacement=with_replacement,
            incident_indices=incident_indices,
            delta_i=delta_i,
        )
    elif minibatch_sharing == "per_candidate":
        # Expensive but simple: draw an independent minibatch per candidate d.
        energies0 = compute_stochastic_local_energy(
            model=model,
            state=state,
            vertex_idx=vertex_idx,
            k=k,
            with_replacement=with_replacement,
            incident_indices=incident_indices,
            delta_i=delta_i,
        )
        energies = torch.empty_like(energies0)
        n_candidates = int(energies0.numel())
        for d in range(n_candidates):
            energies_d = compute_stochastic_local_energy(
                model=model,
                state=state,
                vertex_idx=vertex_idx,
                k=k,
                with_replacement=with_replacement,
                incident_indices=incident_indices,
                delta_i=delta_i,
            )
            energies[d] = energies_d[d]
    else:
        raise ValueError(f"Unknown minibatch_sharing={minibatch_sharing!r}")

    return torch.softmax(-beta * energies, dim=0)


def tv_distance_tensor(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Tensor version of tv_distance (avoids .item() sync on CUDA)."""
    return 0.5 * torch.abs(p - q).sum()


def tv_distance(p: torch.Tensor, q: torch.Tensor) -> float:
    """Compute total variation distance ||p - q||_TV = 0.5 * Σ|p_i - q_i|.

    Args:
        p, q: Probability distributions (same shape, sum to 1)

    Returns:
        TV distance in [0, 1]
    """
    return 0.5 * torch.abs(p - q).sum().item()


def compute_one_step_distortion(
    model,
    state: torch.Tensor,
    vertex_idx: int,
    beta: float,
    k: int,
    with_replacement: bool = False,
    n_samples: int = 100,
    minibatch_sharing: str = "shared",
) -> OneStepDistortionResult:
    """Compute empirical one-step conditional distortion.

    Measures E_S[ ||P̃_{i,S}(·|x_{-i}) - P_i(·|x_{-i})||_TV ] by:
    1. Computing exact conditional P_i using full incident constraints C_i
    2. Sampling n_samples minibatches S and their conditionals P̃_{i,S}
    3. Computing TV distance for each sample
    4. Reporting mean and std of these TV distances

    Note: This is *not* the same as ||E_S[P̃_{i,S}] - P_i||_TV (the paper's ε_loc).
    Use compute_integrated_conditional_distortion for ε_loc.

    Args:
        model: Constraint model (e.g., DirectGraphColoringModel)
        state: Current state tensor (1, n_visible)
        vertex_idx: Index of the variable to update
        beta: Inverse temperature (β = 1/T)
        k: Number of constraints to sample for stochastic estimator
        with_replacement: If True, sample with replacement
        n_samples: Number of stochastic samples for averaging

    Returns:
        OneStepDistortionResult with distortion statistics
    """
    # Compute exact conditional
    exact_cond = compute_exact_conditional(model, state, vertex_idx, beta)

    # Compute violation rates for σ_i² calculation
    violation_rates = compute_violation_rates(model, state, vertex_idx)
    sigma_i_sq = compute_local_variance_proxy(violation_rates)

    # Sample stochastic conditionals and compute TV distances
    stochastic_conds = []
    tv_distances = []

    for _ in range(n_samples):
        stoch_cond = compute_stochastic_conditional(
            model,
            state,
            vertex_idx,
            beta,
            k,
            with_replacement,
            minibatch_sharing=minibatch_sharing,
        )
        stochastic_conds.append(stoch_cond)
        tv_distances.append(tv_distance(exact_cond, stoch_cond))

    tv_distances_tensor = torch.tensor(tv_distances)

    return OneStepDistortionResult(
        exact_conditional=exact_cond,
        stochastic_conditionals=stochastic_conds,
        tv_distance_mean=tv_distances_tensor.mean().item(),
        tv_distance_std=tv_distances_tensor.std().item(),
        sigma_i_squared=sigma_i_sq,
        violation_rates=violation_rates,
    )


def compute_integrated_conditional_distortion(
    model,
    state: torch.Tensor,
    vertex_idx: int,
    beta: float,
    k: int,
    with_replacement: bool = False,
    n_minibatches: int = 100,
    minibatch_sharing: str = "shared",
) -> IntegratedConditionalDistortionResult:
    """Compute ε_loc(i; x_{-i}) = ||P̃_i - P_i||_TV with Monte Carlo integration.

    Approximates P̃_i(·|x_{-i}) = E_S[P̃_{i,S}(·|x_{-i})] by averaging over
    n_minibatches independent minibatches S.
    """
    # Compute exact local energies once, and reuse for both P_i and violation rates.
    # This preserves behavior but avoids a redundant compute_local_energy call.
    saved_indices = model.sampled_indices
    saved_scale = model.scale_factor
    model.reset_sampling()
    local_energies = model.compute_local_energy(state, vertex_idx)
    model.sampled_indices = saved_indices
    model.scale_factor = saved_scale

    energies = local_energies[0]
    exact_cond = torch.softmax(-beta * energies, dim=0)

    # Redundancy proxy σ_i² via exact violation rates
    incident_indices = model.get_incident_constraints(vertex_idx)
    delta_i = len(incident_indices)
    if delta_i == 0:
        violation_rates = energies
    else:
        violation_rates = energies / delta_i
    sigma_i_sq = compute_local_variance_proxy(violation_rates)

    # Integrated conditional estimate
    if n_minibatches <= 0:
        raise ValueError(f"n_minibatches must be positive, got {n_minibatches}")

    # Preallocate tensor to avoid list append + stack overhead
    n_candidates = exact_cond.shape[0]
    device = exact_cond.device
    conds = torch.empty(n_minibatches, n_candidates, device=device)
    for i in range(n_minibatches):
        conds[i] = compute_stochastic_conditional(
            model=model,
            state=state,
            vertex_idx=vertex_idx,
            beta=beta,
            k=k,
            with_replacement=with_replacement,
            minibatch_sharing=minibatch_sharing,
            incident_indices=incident_indices,
            delta_i=delta_i,
        )

    integrated = conds.mean(dim=0)
    tv = tv_distance(exact_cond, integrated)

    return IntegratedConditionalDistortionResult(
        exact_conditional=exact_cond,
        integrated_conditional=integrated,
        tv_distance=tv,
        beta=beta,
        k=k,
        delta_i=delta_i,
        n_minibatches=n_minibatches,
        with_replacement=with_replacement,
        sigma_i_squared=sigma_i_sq,
        violation_rates=violation_rates,
    )


def compute_integrated_conditional_distortion_tensors(
    model,
    state: torch.Tensor,
    vertex_idx: int,
    beta: float,
    k: int,
    with_replacement: bool = False,
    n_minibatches: int = 100,
    minibatch_sharing: str = "shared",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sync-free variant for tight CUDA loops.

    Returns:
        (tv_distance, sigma_i_squared) as scalar tensors on the model device.
    """
    saved_indices = model.sampled_indices
    saved_scale = model.scale_factor
    model.reset_sampling()
    local_energies = model.compute_local_energy(state, vertex_idx)
    model.sampled_indices = saved_indices
    model.scale_factor = saved_scale

    energies = local_energies[0]
    exact_cond = torch.softmax(-beta * energies, dim=0)

    incident_indices = model.get_incident_constraints(vertex_idx)
    delta_i = len(incident_indices)
    violation_rates = energies if delta_i == 0 else energies / delta_i
    sigma_i_sq = compute_local_variance_proxy_tensor(violation_rates)

    if n_minibatches <= 0:
        raise ValueError(f"n_minibatches must be positive, got {n_minibatches}")

    # Preallocate tensor to avoid list append + stack overhead
    n_candidates = exact_cond.shape[0]
    device = exact_cond.device
    conds = torch.empty(n_minibatches, n_candidates, device=device)
    for i in range(n_minibatches):
        conds[i] = compute_stochastic_conditional(
            model=model,
            state=state,
            vertex_idx=vertex_idx,
            beta=beta,
            k=k,
            with_replacement=with_replacement,
            minibatch_sharing=minibatch_sharing,
            incident_indices=incident_indices,
            delta_i=delta_i,
        )

    integrated = conds.mean(dim=0)
    tv = tv_distance_tensor(exact_cond, integrated)
    return tv, sigma_i_sq


def compute_theoretical_distortion_bound(
    beta: float,
    u: float,
) -> float:
    """Compute theoretical bound on one-step distortion: tanh(β·u).

    From Lemma "Softmax Stability": if |Ẽ_i(d) - E_i(d)| ≤ u for all d,
    then ||P̃_i - P_i||_TV ≤ tanh(β·u).

    Args:
        beta: Inverse temperature
        u: Energy estimation error threshold

    Returns:
        Theoretical upper bound on TV distance
    """
    import math

    return math.tanh(beta * u)


def compute_stochastic_local_energy(
    model,
    state: torch.Tensor,
    vertex_idx: int,
    k: int,
    with_replacement: bool = False,
    *,
    incident_indices: torch.Tensor | None = None,
    delta_i: int | None = None,
) -> torch.Tensor:
    """Compute stochastic local energy Ẽ_i(d; x_{-i}) for all candidates.

    This samples k constraints from C_i (incident to variable i) and computes
    the Horvitz-Thompson scaled estimate: Ẽ_i^k(d) = (Δ_i / k) * sum(violations).

    IMPORTANT: For proper concentration analysis (Lemma 1), we must sample from
    C_i specifically, not globally. The scaling is Δ_i / k, not total_constraints / k.

    Args:
        model: Constraint model
        state: Current state (1, n_visible)
        vertex_idx: Variable index
        k: Number of constraints to sample from C_i
        with_replacement: Sampling mode

    Returns:
        Tensor of shape (n_candidates,) with Ẽ_i(d; x_{-i})
    """
    # Get incident constraints C_i
    if incident_indices is None:
        incident_indices = model.get_incident_constraints(vertex_idx)
    if delta_i is None:
        delta_i = len(incident_indices)

    if delta_i == 0:
        # No incident constraints - local energy is 0 for all candidates.
        # Use the exact local energy helper to get the correct candidate dimension.
        return compute_exact_local_energy(model, state, vertex_idx)

    # Cap k at delta_i (can't sample more than we have)
    k_actual = min(k, delta_i)

    # Sample k constraints from C_i specifically
    # Fast paths for bang-bang schedule (k=1 or k=delta)
    if k_actual >= delta_i:
        # k=delta: use all constraints, no randomness needed
        sampled_constraints = incident_indices
    elif k_actual == 1:
        # k=1: randint is O(1), randperm would be O(delta)
        idx = torch.randint(0, delta_i, (1,), device=model.device)
        sampled_constraints = incident_indices[idx]
    elif with_replacement:
        # Sample with replacement from incident constraints
        sample_idx = torch.randint(0, delta_i, (k_actual,), device=model.device)
        sampled_constraints = incident_indices[sample_idx]
    else:
        # 1 < k < delta without replacement: need proper permutation
        perm = torch.randperm(delta_i, device=model.device)[:k_actual]
        sampled_constraints = incident_indices[perm]

    # Set up model to evaluate only these sampled constraints
    saved_indices = model.sampled_indices
    saved_scale = model.scale_factor
    model.sampled_indices = sampled_constraints
    model.scale_factor = delta_i / k_actual  # Correct per-variable scaling
    set_incident_sampled_indices = getattr(model, "set_incident_sampled_indices", None)
    if set_incident_sampled_indices is not None:
        set_incident_sampled_indices(sampled_constraints)

    # Compute local energies with sampled constraints
    # Returns: n_violated_in_sample * scale_factor = n_violated_in_sample * (delta_i / k_actual)
    local_energies = model.compute_local_energy(state, vertex_idx)

    # Restore model state
    model.sampled_indices = saved_indices
    model.scale_factor = saved_scale
    if set_incident_sampled_indices is not None:
        set_incident_sampled_indices(None)

    # local_energies[0] is already the properly scaled estimate
    # Ẽ_i^k(d) = (Δ_i / k) * sum(violations in sample) ∈ [0, Δ_i]
    energies = local_energies[0]

    return energies


def compute_exact_local_energy(
    model,
    state: torch.Tensor,
    vertex_idx: int,
) -> torch.Tensor:
    """Compute exact local energy E_i(d; x_{-i}) for all candidates.

    Returns the raw violation count for each candidate d.
    E_i(d) ∈ [0, Δ_i] where Δ_i is the number of constraints incident to variable i.

    Args:
        model: Constraint model
        state: Current state (1, n_visible)
        vertex_idx: Variable index

    Returns:
        Tensor of shape (n_candidates,) with E_i(d; x_{-i}) in [0, Δ_i]
    """
    # Save and reset sampling state
    saved_indices = model.sampled_indices
    saved_scale = model.scale_factor
    model.reset_sampling()

    # Compute local energies - returns n_violated * scale_factor
    # With scale_factor=1 (reset state), this is raw violation count
    local_energies = model.compute_local_energy(state, vertex_idx)

    # Restore
    model.sampled_indices = saved_indices
    model.scale_factor = saved_scale
    if hasattr(model, "set_incident_sampled_indices"):
        model.set_incident_sampled_indices(None)

    # local_energies[0] is already the violation count (scale_factor=1)
    # No need to divide by penalty_strength
    energies = local_energies[0]

    return energies


def compute_refined_one_step_distortion(
    model,
    state: torch.Tensor,
    vertex_idx: int,
    beta: float,
    k: int,
    with_replacement: bool = False,
    n_samples: int = 200,
) -> RefinedDistortionResult:
    """Compute refined one-step distortion with proper theoretical validation.

    Unlike the basic version, this computes:
    1. The energy estimation error u = max_d |Ẽ_i(d) - E_i(d)| for each minibatch
    2. The p-th percentile u_p of these errors
    3. The empirical bad-event frequency δ̂
    4. The proper theoretical bound: tanh(β·u_p) + δ̂

    This makes the bound non-vacuous (not just "< 1.0").

    Args:
        model: Constraint model
        state: Current state (1, n_visible)
        vertex_idx: Variable index
        beta: Inverse temperature
        k: Number of constraints to sample
        with_replacement: Sampling mode
        n_samples: Number of minibatch samples

    Returns:
        RefinedDistortionResult with proper bound validation
    """
    import math
    import numpy as np

    # Get exact energies and conditional
    exact_energies = compute_exact_local_energy(model, state, vertex_idx)
    exact_cond = torch.softmax(-beta * exact_energies, dim=0)

    # Get degree
    incident_constraints = model.get_incident_constraints(vertex_idx)
    delta_i = len(incident_constraints)

    # Compute violation rates and σ_i²
    violation_rates = compute_violation_rates(model, state, vertex_idx)
    sigma_i_sq = compute_local_variance_proxy(violation_rates)

    # Collect samples
    tv_distances = []
    energy_errors = []

    for _ in range(n_samples):
        # Compute stochastic energies
        stoch_energies = compute_stochastic_local_energy(
            model, state, vertex_idx, k, with_replacement
        )

        # Energy estimation error: max_d |Ẽ(d) - E(d)|
        error = torch.abs(stoch_energies - exact_energies).max().item()
        energy_errors.append(error)

        # Stochastic conditional
        stoch_cond = torch.softmax(-beta * stoch_energies, dim=0)

        # TV distance
        tv = tv_distance(exact_cond, stoch_cond)
        tv_distances.append(tv)

    # Compute percentiles of energy errors
    energy_errors_np = np.array(energy_errors)
    u_p50 = float(np.percentile(energy_errors_np, 50))
    u_p95 = float(np.percentile(energy_errors_np, 95))
    u_max = float(np.max(energy_errors_np))

    # Compute bad-event frequency at u_95 threshold
    # By construction, this should be ~5%
    delta_hat_95 = float(np.mean(energy_errors_np > u_p95))

    # Proper theoretical bound: tanh(β·u_95) + δ̂_95
    theoretical_bound_95 = math.tanh(beta * u_p95) + delta_hat_95

    tv_distances_np = np.array(tv_distances)

    return RefinedDistortionResult(
        tv_distance_mean=float(np.mean(tv_distances_np)),
        tv_distance_std=float(np.std(tv_distances_np)),
        tv_distance_samples=tv_distances,
        energy_errors=energy_errors,
        u_p50=u_p50,
        u_p95=u_p95,
        u_max=u_max,
        delta_hat_95=delta_hat_95,
        theoretical_bound_95=theoretical_bound_95,
        beta=beta,
        k=k,
        delta_i=delta_i,
        n_samples=n_samples,
        sigma_i_squared=sigma_i_sq,
    )


def compute_k_min_for_target_tv(
    model,
    states: list[torch.Tensor],
    vertex_indices: list[int],
    beta: float,
    target_tv: float,
    k_candidates: list[int],
    with_replacement: bool = False,
    n_samples_per_k: int = 50,
) -> dict:
    """Find minimum k to achieve target one-step TV distance.

    This is the proper validation for the k ~ β² scaling claim.
    Instead of tautologically showing that k_adaptive = ceil(β²), we
    empirically find the minimum k that achieves a target TV threshold.

    Args:
        model: Constraint model
        states: List of states to evaluate (contexts x_{-i})
        vertex_indices: List of variable indices to evaluate
        beta: Inverse temperature
        target_tv: Target mean TV distance
        k_candidates: List of k values to try (should be sorted ascending)
        with_replacement: Sampling mode
        n_samples_per_k: Minibatch samples per k value

    Returns:
        Dict with:
        - k_min: Minimum k achieving target (or None if not achieved)
        - k_tv_curve: List of (k, mean_tv, std_tv) tuples
        - n_contexts: Number of contexts evaluated
    """
    k_tv_curve = []

    for k in k_candidates:
        tv_values = []

        for state, vertex_idx in zip(states, vertex_indices):
            # Compute distortion for this context
            result = compute_refined_one_step_distortion(
                model, state, vertex_idx, beta, k,
                with_replacement=with_replacement,
                n_samples=n_samples_per_k,
            )
            tv_values.append(result.tv_distance_mean)

        mean_tv = float(sum(tv_values) / len(tv_values))
        std_tv = float((sum((x - mean_tv) ** 2 for x in tv_values) / len(tv_values)) ** 0.5)
        k_tv_curve.append((k, mean_tv, std_tv))

    # Find minimum k achieving target
    k_min = None
    for k, mean_tv, _ in k_tv_curve:
        if mean_tv <= target_tv:
            k_min = k
            break

    return {
        "k_min": k_min,
        "k_tv_curve": k_tv_curve,
        "n_contexts": len(states),
        "beta": beta,
        "target_tv": target_tv,
    }


def compute_required_k_for_target_distortion(
    delta_max: int,
    sigma_sq_max: float,
    beta: float,
    target_eta: float,
    q_max: int,
) -> int:
    """Compute sufficient k for target per-step distortion η.

    From Corollary "Worst-Case Global Fidelity Scaling":
    k ≳ (8 β² Δ²_max σ²_max / η²) × log(4 q_max / η)

    This is a simplified estimate assuming the variance term dominates.

    Args:
        delta_max: Maximum variable degree
        sigma_sq_max: Maximum variance proxy (≤ 0.25)
        beta: Inverse temperature
        target_eta: Target per-step distortion
        q_max: Maximum domain size

    Returns:
        Sufficient sample size k
    """
    import math

    if target_eta <= 0:
        raise ValueError("target_eta must be positive")

    log_term = math.log(4 * q_max / target_eta)
    k = (8 * beta**2 * delta_max**2 * sigma_sq_max / target_eta**2) * log_term

    return int(math.ceil(k))


def find_contractive_beta(
    B: torch.Tensor,
    target_alpha: float = 0.9,
) -> float:
    """Find β such that ᾱ(β) ≈ target_alpha.

    For testing in the contractive regime (ᾱ < 1), we need to find
    a β value that achieves contraction. This uses binary search.

    Args:
        B: Constraint overlap matrix
        target_alpha: Target Dobrushin proxy (should be < 1)

    Returns:
        β value achieving approximately target_alpha
    """
    import math

    # For pairwise models: ᾱ ≈ Δ_max · tanh(β · B_max)
    # where B_max is the max off-diagonal entry of B
    B_float = B.float()
    B_float.fill_diagonal_(0)
    B_max = B_float.max().item()

    if B_max == 0:
        return 1.0  # No interactions

    # Row sums for finding max degree in the interaction graph
    row_sums = (B_float > 0).sum(dim=1)
    delta_graph_max = row_sums.max().item()

    if delta_graph_max == 0:
        return 1.0

    # Binary search for β
    beta_low, beta_high = 0.001, 10.0

    for _ in range(50):
        beta_mid = (beta_low + beta_high) / 2
        alpha = compute_dobrushin_proxy(B, beta_mid)

        if alpha < target_alpha:
            beta_low = beta_mid
        else:
            beta_high = beta_mid

        if abs(alpha - target_alpha) < 0.01:
            break

    return beta_mid


@dataclass
class ContractiveRegimeResult:
    """Results from testing in the contractive regime (ᾱ < 1)."""

    # Instance info
    n_variables: int
    delta_max: int
    B_max: int  # Maximum off-diagonal entry of B

    # Regime info
    beta: float
    alpha_bar: float
    is_contractive: bool  # ᾱ < 1

    # Theoretical prediction
    eta_star: float  # ε(1-ᾱ)/n per-step budget
    predicted_k: int  # From theory

    # Empirical results
    empirical_tv_mean: float
    empirical_tv_std: float

    # Proper bound validation
    u_p95: float
    theoretical_bound_95: float
    bound_holds: bool  # empirical_tv_mean <= theoretical_bound_95


def validate_contractive_regime(
    model,
    B: torch.Tensor,
    beta: float,
    k: int,
    epsilon: float,
    n_contexts: int = 10,
    n_samples: int = 100,
    with_replacement: bool = False,
) -> ContractiveRegimeResult:
    """Validate the theory in the contractive regime (ᾱ < 1).

    This is the "positive control" - testing where the theorem actually applies.

    Args:
        model: Constraint model (small instance for exact validation)
        B: Constraint overlap matrix
        beta: Inverse temperature (should give ᾱ < 1)
        k: Sample size
        epsilon: Target accuracy
        n_contexts: Number of random contexts to evaluate
        n_samples: Minibatch samples per context
        with_replacement: Sampling mode

    Returns:
        ContractiveRegimeResult with validation metrics
    """
    import numpy as np

    # Compute Dobrushin proxy
    alpha_bar = compute_dobrushin_proxy(B, beta)
    is_contractive = alpha_bar < 1.0

    # Get instance info
    n_variables = B.shape[0]
    degrees = model.compute_variable_degrees()
    delta_max = int(degrees.max().item())

    B_float = B.float()
    B_float.fill_diagonal_(0)
    B_max = int(B_float.max().item())

    # Compute theoretical per-step budget
    if is_contractive:
        eta_star = epsilon * (1 - alpha_bar) / n_variables
    else:
        eta_star = 0.0  # Not applicable

    # Predicted k from theory
    sigma_sq_max = 0.25  # Worst case
    q_max = model.n_colors if hasattr(model, 'n_colors') else 2
    if is_contractive and eta_star > 0:
        predicted_k = compute_required_k_for_target_distortion(
            delta_max, sigma_sq_max, beta, eta_star, q_max
        )
    else:
        predicted_k = delta_max

    # Generate random contexts and evaluate
    tv_values = []
    u_values = []

    for _ in range(n_contexts):
        # Random state
        state = torch.zeros(1, model.n_visible, device=model.device)
        if hasattr(model, 'n_colors'):
            # Graph coloring: one-hot per vertex
            for v in range(model.n_vertices):
                c = torch.randint(0, model.n_colors, (1,)).item()
                state[0, v * model.n_colors + c] = 1
        else:
            # Binary: random assignment
            state[0] = (torch.rand(model.n_visible) > 0.5).float()

        # Random vertex
        vertex_idx = torch.randint(0, n_variables, (1,)).item()

        # Compute refined distortion
        result = compute_refined_one_step_distortion(
            model, state, vertex_idx, beta, k,
            with_replacement=with_replacement,
            n_samples=n_samples,
        )

        tv_values.append(result.tv_distance_mean)
        u_values.append(result.u_p95)

    empirical_tv_mean = float(np.mean(tv_values))
    empirical_tv_std = float(np.std(tv_values))
    u_p95 = float(np.mean(u_values))

    # Compute theoretical bound
    import math
    theoretical_bound_95 = math.tanh(beta * u_p95) + 0.05  # delta_hat ≈ 0.05

    bound_holds = empirical_tv_mean <= theoretical_bound_95

    return ContractiveRegimeResult(
        n_variables=n_variables,
        delta_max=delta_max,
        B_max=B_max,
        beta=beta,
        alpha_bar=alpha_bar,
        is_contractive=is_contractive,
        eta_star=eta_star,
        predicted_k=predicted_k,
        empirical_tv_mean=empirical_tv_mean,
        empirical_tv_std=empirical_tv_std,
        u_p95=u_p95,
        theoretical_bound_95=theoretical_bound_95,
        bound_holds=bound_holds,
    )


# =============================================================================
# LOCAL FIDELITY METRICS (Theorem 2)
# =============================================================================


@dataclass
class LocalFidelityMetrics:
    """Metrics for local fidelity guarantees (Theorem 2).

    The key insight: ||M||_w can be < 1 even when global ᾱ >= 1,
    because the weighted norm discounts influence from far-away variables.
    """

    # Target set info
    target_set: list[int]  # S ⊆ V
    lambda_decay: float  # λ ∈ (0, 1)

    # Weighted Dobrushin norm ||M||_w
    weighted_norm: float  # max_i Σ_{j≠i} c_ij * λ^(dist(j,S) - dist(i,S))
    is_locally_contractive: bool  # ||M||_w < 1

    # Correlation volume V(S, λ)
    correlation_volume: float  # Σ_v λ^dist(v, S)

    # Comparison with global
    global_alpha_bar: float  # ᾱ (for comparison)

    # Per-variable distances from S
    distances_from_S: torch.Tensor  # dist_G(v, S) for each v

    # The effective "locality radius" where influence matters
    effective_radius: int  # Distance at which λ^d < 0.01


def compute_shortest_path_distances(
    B: torch.Tensor,
    source_set: list[int],
) -> torch.Tensor:
    """Compute shortest-path distances from source set S to all vertices.

    Uses BFS on the interaction graph G where (i,j) ∈ E iff B_ij > 0.

    Args:
        B: Constraint overlap matrix (n, n)
        source_set: List of source vertex indices S

    Returns:
        Tensor of shape (n,) with dist_G(v, S) for each vertex v
    """
    n = B.shape[0]
    device = B.device

    # Build adjacency from B (edge exists if B_ij > 0)
    adj = (B > 0).float()
    adj.fill_diagonal_(0)  # No self-loops

    # Initialize distances (inf for unreachable)
    distances = torch.full((n,), float("inf"), device=device)

    # Source set has distance 0
    for s in source_set:
        distances[s] = 0

    # BFS
    queue = list(source_set)
    visited = set(source_set)

    while queue:
        current = queue.pop(0)
        current_dist = distances[current].item()

        # Find neighbors
        neighbors = torch.where(adj[current] > 0)[0].tolist()

        for neighbor in neighbors:
            if neighbor not in visited:
                visited.add(neighbor)
                distances[neighbor] = current_dist + 1
                queue.append(neighbor)

    return distances


def compute_weighted_dobrushin_norm(
    B: torch.Tensor,
    beta: float,
    target_set: list[int],
    lambda_decay: float = 0.5,
) -> float:
    """Compute weighted Dobrushin norm ||M||_w for local fidelity.

    ||M||_w = max_i Σ_{j≠i} tanh(β·B_ij) · λ^(dist_G(j,S) - dist_G(i,S))

    This can be < 1 even when global ᾱ >= 1, because:
    - Variables far from S have large dist(j,S)
    - When i is close to S and j is far, λ^(dist(j,S) - dist(i,S)) is small
    - This discounts the influence of far-away variables

    Args:
        B: Constraint overlap matrix (n, n)
        beta: Inverse temperature
        target_set: List of target variable indices S
        lambda_decay: Decay parameter λ ∈ (0, 1)

    Returns:
        Weighted Dobrushin norm ||M||_w
    """
    n = B.shape[0]

    if n == 0:
        return 0.0

    # Compute distances from S
    distances = compute_shortest_path_distances(B, target_set)

    # Compute influence matrix tanh(β·B_ij)
    influence = torch.tanh(beta * B.float())
    influence.fill_diagonal_(0)

    # Vectorized weighted row sums: Σ_{j≠i} c_ij · λ^(dist(j,S) - dist(i,S))
    # Create mask for finite distances
    finite_mask = distances != float("inf")  # (n,)

    # If no finite distances, return 0
    if not finite_mask.any():
        return 0.0

    # Compute distance differences using broadcasting: (n, 1) - (1, n) → (n, n)
    dist_i = distances.unsqueeze(1)  # (n, 1)
    dist_j = distances.unsqueeze(0)  # (1, n)
    dist_diff = dist_j - dist_i      # (n, n): dist(j,S) - dist(i,S)

    # Compute weights: λ^(dist_j - dist_i)
    # Use exp(log(λ) * dist_diff) for numerical stability with large differences
    weights = lambda_decay ** dist_diff  # (n, n)

    # Create validity mask: both i and j must have finite distances, and i ≠ j
    valid_mask = finite_mask.unsqueeze(1) & finite_mask.unsqueeze(0)  # (n, n)
    valid_mask = valid_mask & ~torch.eye(n, dtype=torch.bool, device=B.device)

    # Weighted sum per row: Σ_j c_ij · weight_ij (only for valid pairs)
    weighted_sums = (influence * weights * valid_mask).sum(dim=1)  # (n,)

    # Only consider rows with finite distance for the max
    weighted_sums_finite = torch.where(finite_mask, weighted_sums, torch.tensor(0.0, device=B.device))

    return weighted_sums_finite.max().item()


def compute_correlation_volume(
    B: torch.Tensor,
    target_set: list[int],
    lambda_decay: float = 0.5,
) -> float:
    """Compute correlation volume V(S, λ) = Σ_v λ^dist_G(v, S).

    This measures the effective number of variables that influence marginals on S.

    Args:
        B: Constraint overlap matrix (n, n)
        target_set: List of target variable indices S
        lambda_decay: Decay parameter λ ∈ (0, 1)

    Returns:
        Correlation volume V(S, λ)
    """
    distances = compute_shortest_path_distances(B, target_set)

    # V(S, λ) = Σ_v λ^dist(v, S)
    # For unreachable vertices (dist = inf), contribution is 0
    finite_mask = distances < float("inf")
    volume = (lambda_decay ** distances[finite_mask]).sum().item()

    return volume


def compute_local_fidelity_metrics(
    B: torch.Tensor,
    beta: float,
    target_set: list[int],
    lambda_decay: float = 0.5,
) -> LocalFidelityMetrics:
    """Compute all local fidelity metrics for Theorem 2.

    The key result: Local marginal fidelity on S is guaranteed when ||M||_w < 1,
    even if the global ᾱ >= 1.

    Args:
        B: Constraint overlap matrix (n, n)
        beta: Inverse temperature
        target_set: List of target variable indices S
        lambda_decay: Decay parameter λ ∈ (0, 1)

    Returns:
        LocalFidelityMetrics with all relevant quantities
    """
    import math

    # Compute distances
    distances = compute_shortest_path_distances(B, target_set)

    # Compute weighted norm
    weighted_norm = compute_weighted_dobrushin_norm(B, beta, target_set, lambda_decay)

    # Compute correlation volume
    correlation_volume = compute_correlation_volume(B, target_set, lambda_decay)

    # Compute global alpha_bar for comparison
    global_alpha_bar = compute_dobrushin_proxy(B, beta)

    # Compute effective radius (where λ^d < 0.01)
    effective_radius = int(math.ceil(math.log(0.01) / math.log(lambda_decay))) if lambda_decay < 1 else 0

    return LocalFidelityMetrics(
        target_set=target_set,
        lambda_decay=lambda_decay,
        weighted_norm=weighted_norm,
        is_locally_contractive=weighted_norm < 1.0,
        correlation_volume=correlation_volume,
        global_alpha_bar=global_alpha_bar,
        distances_from_S=distances,
        effective_radius=effective_radius,
    )


# =============================================================================
# THROUGHPUT AND EFFICIENCY METRICS
# =============================================================================


@dataclass
class ReplicaMultiplierResult:
    """Theoretical parallel replica multiplier from SCS constraint savings.

    SCS reduces constraint checks from Δ_i (exact) to k_i = max(1, ⌊k_frac × Δ_i⌋).
    The saved work can theoretically support more parallel replicas for the same
    compute budget.

    Key insight: Even when wall-clock time doesn't improve (due to GPU occupancy),
    "checks saved" can be converted into a throughput win:
    "At fixed wall-clock, we can run X% more chains/particles/sweeps."
    """

    # Input parameters
    k_fraction: float  # k/Δ ratio used
    n_vars: int  # Number of variables

    # Core metrics
    replica_multiplier: float  # Δ_total / k_total: how many more replicas possible
    constraint_savings_ratio: float  # 1 - k_total/Δ_total: fraction of checks saved
    throughput_gain_percent: float  # 100 × (multiplier - 1): percentage speedup

    # Detailed statistics
    total_exact_checks: int  # Σ_i Δ_i per sweep with exact Gibbs
    total_scs_checks: int  # Σ_i k_i per sweep with SCS

    # Degree distribution statistics
    delta_max: int  # max_i Δ_i
    delta_mean: float  # mean_i Δ_i
    k_mean: float  # mean_i k_i (effective k after max(1, ...) and capping)


def compute_theoretical_replica_multiplier(
    degrees: list[float] | torch.Tensor,
    k_fraction: float,
) -> ReplicaMultiplierResult:
    """Compute theoretical parallel replica multiplier from SCS savings.

    SCS reduces constraint checks per variable from Δ_i to k_i where:
        k_i = max(1, ⌊k_fraction × Δ_i⌋)

    The saved work translates to a theoretical capacity for more replicas:
        replica_multiplier = Σ_i Δ_i / Σ_i k_i

    This is the factor by which throughput could increase at fixed compute budget.
    For example, multiplier=2.5 means 2.5× more chains/particles could run.

    Implementation note: This is O(n_vars) computation with no sampling,
    so it introduces negligible overhead when called once per configuration.

    Args:
        degrees: Variable degrees Δ_i (list or tensor of length n_vars)
        k_fraction: k/Δ ratio in (0, 1]; 1.0 means exact evaluation

    Returns:
        ReplicaMultiplierResult with all throughput metrics

    Example:
        >>> degrees = [10, 15, 20, 8, 12]  # 5 variables with varying degrees
        >>> result = compute_theoretical_replica_multiplier(degrees, k_fraction=0.2)
        >>> print(f"Replica multiplier: {result.replica_multiplier:.2f}x")
        >>> print(f"Checks saved: {result.constraint_savings_ratio:.1%}")
    """
    # Convert to list if tensor
    if isinstance(degrees, torch.Tensor):
        degrees = degrees.cpu().tolist()

    n_vars = len(degrees)

    if n_vars == 0:
        return ReplicaMultiplierResult(
            k_fraction=k_fraction,
            n_vars=0,
            replica_multiplier=1.0,
            constraint_savings_ratio=0.0,
            throughput_gain_percent=0.0,
            total_exact_checks=0,
            total_scs_checks=0,
            delta_max=0,
            delta_mean=0.0,
            k_mean=0.0,
        )

    # Compute per-variable k values
    # k_i = max(1, floor(k_fraction * Δ_i)), capped at Δ_i
    k_values = []
    for d in degrees:
        d_int = int(d)
        if k_fraction >= 1.0:
            k_i = d_int  # Exact evaluation
        else:
            k_i = max(1, int(k_fraction * d_int))
            k_i = min(k_i, d_int)  # Can't sample more than available
        k_values.append(k_i)

    # Compute totals
    total_exact = sum(int(d) for d in degrees)
    total_scs = sum(k_values)

    # Handle edge case: all variables have 0 degree
    if total_exact == 0:
        return ReplicaMultiplierResult(
            k_fraction=k_fraction,
            n_vars=n_vars,
            replica_multiplier=1.0,
            constraint_savings_ratio=0.0,
            throughput_gain_percent=0.0,
            total_exact_checks=0,
            total_scs_checks=0,
            delta_max=0,
            delta_mean=0.0,
            k_mean=0.0,
        )

    # Core metrics
    replica_multiplier = total_exact / total_scs if total_scs > 0 else float("inf")
    constraint_savings_ratio = 1.0 - (total_scs / total_exact)
    throughput_gain_percent = 100.0 * (replica_multiplier - 1.0)

    # Statistics
    delta_max = int(max(degrees))
    delta_mean = sum(degrees) / n_vars
    k_mean = sum(k_values) / n_vars

    return ReplicaMultiplierResult(
        k_fraction=k_fraction,
        n_vars=n_vars,
        replica_multiplier=replica_multiplier,
        constraint_savings_ratio=constraint_savings_ratio,
        throughput_gain_percent=throughput_gain_percent,
        total_exact_checks=total_exact,
        total_scs_checks=total_scs,
        delta_max=delta_max,
        delta_mean=delta_mean,
        k_mean=k_mean,
    )
