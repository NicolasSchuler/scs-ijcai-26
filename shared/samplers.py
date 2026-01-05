"""Sampling methods for DirectConstraintModel benchmarks.

Provides Parallel Tempering (PT) and Parallel Energy Minimization (PEM)
for constraint satisfaction problems that use DirectConstraintModels
(energy-only, no hidden units).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Protocol

import torch

from shared.parallel_energy_minimization import ParallelEnergyMinimizationSampler


class DirectConstraintModel(Protocol):
    """Protocol for constraint models used in benchmarks."""

    device: torch.device

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        """Compute energy for visible states.

        Args:
            v: Visible state tensor (batch, n_visible)

        Returns:
            Energy tensor (batch,)
        """
        ...

    def resample_instances(self, k: int) -> None:
        """Sample k constraints for stochastic evaluation."""
        ...

    def reset_sampling(self) -> None:
        """Reset to full constraint evaluation."""
        ...


def create_temperature_ladder(
    t_min: float,
    t_max: float,
    num_chains: int,
) -> torch.Tensor:
    """Create geometric temperature ladder.

    Args:
        t_min: Minimum (coldest) temperature
        t_max: Maximum (hottest) temperature
        num_chains: Number of temperature levels

    Returns:
        Tensor of temperatures with geometric spacing
    """
    if num_chains == 1:
        return torch.tensor([t_min])

    return torch.logspace(
        math.log10(t_min),
        math.log10(t_max),
        num_chains,
    )


def attempt_replica_swap(
    energies: torch.Tensor,
    temperatures: torch.Tensor,
    chain_i: int,
    chain_j: int,
) -> torch.Tensor:
    """Attempt Metropolis-Hastings replica exchange between two chains.

    For each particle pair, decide whether to swap based on:
    delta = (beta_i - beta_j) * (E_j - E_i)
    Accept if delta < 0 or rand() < exp(-delta)

    Args:
        energies: Energy tensor (num_chains, n_particles)
        temperatures: Temperature tensor (num_chains,)
        chain_i: Index of first chain
        chain_j: Index of second chain

    Returns:
        Boolean tensor (n_particles,) indicating which swaps to accept
    """
    beta_i = 1.0 / temperatures[chain_i]
    beta_j = 1.0 / temperatures[chain_j]

    E_i = energies[chain_i]  # (n_particles,)
    E_j = energies[chain_j]  # (n_particles,)

    # Metropolis criterion: swap if E_j is lower at higher temperature
    # or probabilistically accept based on energy difference
    delta = (beta_i - beta_j) * (E_j - E_i)

    # Accept if delta <= 0 (favorable) or with probability exp(-delta)
    # Note: for delta > 0, exp(-delta) < 1 gives proper rejection probability
    accept = (delta <= 0) | (torch.rand_like(delta) < torch.exp(-delta))

    return accept


def parallel_tempering_sample(
    gibbs_step_fn: Callable[..., torch.Tensor],
    model: DirectConstraintModel,
    initial_state: torch.Tensor,
    n_steps: int,
    gibbs_step_kwargs: dict[str, Any] | None = None,
    num_chains: int = 7,
    t_min: float = 0.1,
    t_max: float = 10.0,
    swap_interval: int = 10,
    stochastic_sample_size: int | None = None,
    track_convergence: bool = False,
    convergence_interval: int = 100,
    validate_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    count_violations_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Parallel Tempering sampler for DirectConstraintModels.

    Runs multiple Gibbs chains at different temperatures with periodic
    replica exchange. Returns samples from the coldest chain.

    Args:
        gibbs_step_fn: Problem-specific Gibbs step function with signature:
            (state, model, ..., temperature) -> new_state
        model: DirectConstraintModel for energy evaluation
        initial_state: Initial visible state (n_particles, n_visible)
        n_steps: Number of sampling steps
        gibbs_step_kwargs: Additional kwargs to pass to gibbs_step_fn
        num_chains: Number of temperature levels (default: 7)
        t_min: Minimum temperature (default: 0.1)
        t_max: Maximum temperature (default: 10.0)
        swap_interval: Steps between swap attempts (default: 10)
        stochastic_sample_size: k for stochastic constraint sampling
        track_convergence: Whether to track convergence metrics
        convergence_interval: Steps between convergence tracking
        validate_fn: Function to check if state is valid (returns bool tensor)
        count_violations_fn: Function to count violations (returns int tensor)

    Returns:
        Tuple of (samples, info) where:
        - samples: Final states from coldest chain (n_particles, n_visible)
        - info: Dictionary with diagnostics
    """
    if gibbs_step_kwargs is None:
        gibbs_step_kwargs = {}

    # Input validation
    if n_steps <= 0:
        raise ValueError(f"n_steps must be positive, got {n_steps}")
    if num_chains <= 0:
        raise ValueError(f"num_chains must be positive, got {num_chains}")
    if swap_interval <= 0:
        raise ValueError(f"swap_interval must be positive, got {swap_interval}")
    if t_min <= 0:
        raise ValueError(f"t_min must be positive, got {t_min}")
    if t_max <= t_min:
        raise ValueError(f"t_max ({t_max}) must be greater than t_min ({t_min})")

    n_particles, n_visible = initial_state.shape
    device = initial_state.device

    # Create temperature ladder
    temperatures = create_temperature_ladder(t_min, t_max, num_chains).to(device)
    # Pre-convert to Python list to avoid .item() calls in the loop
    temperatures_list = temperatures.tolist()

    # Initialize all chains with copies of initial state
    # Shape: (num_chains, n_particles, n_visible)
    states = initial_state.unsqueeze(0).expand(num_chains, -1, -1).clone()

    # Track best solutions (lowest energy) from cold chain
    best_states = initial_state.clone()
    model.reset_sampling()
    best_energies = model.free_energy(initial_state)

    # Tracking - use GPU tensor for swap counts to avoid per-swap .item() calls
    swap_attempts = 0
    swap_accepts_gpu = torch.tensor(0, dtype=torch.long, device=device)
    convergence_history = []
    steps_to_first_valid = None

    for step in range(n_steps):
        # Run one Gibbs step for each chain at its temperature
        # IMPORTANT: Resample constraints independently for EACH chain to ensure
        # stochastic independence between replicas (per paper Section 3).
        # Note: For full compliance with the paper's random-scan analysis, the
        # gibbs_step_fn should also resample per single-site update internally.
        for chain_idx in range(num_chains):
            if stochastic_sample_size is not None:
                model.resample_instances(k=stochastic_sample_size)
            else:
                model.reset_sampling()

            # Use pre-converted Python float to avoid GPU sync
            temp = temperatures_list[chain_idx]
            states[chain_idx] = gibbs_step_fn(
                states[chain_idx],
                model,
                **gibbs_step_kwargs,
                temperature=temp,
            )

        # Attempt replica exchange every swap_interval steps
        if (step + 1) % swap_interval == 0:
            # Compute energies for all chains at once using batched evaluation
            # Reshape states: (num_chains, n_particles, n_visible) -> (num_chains * n_particles, n_visible)
            model.reset_sampling()
            states_flat = states.view(num_chains * n_particles, n_visible)
            energies_flat = model.free_energy(states_flat)
            energies = energies_flat.view(num_chains, n_particles)

            # Attempt swaps between adjacent chains
            for i in range(num_chains - 1):
                j = i + 1
                accept_mask = attempt_replica_swap(energies, temperatures, i, j)

                swap_attempts += n_particles
                # Accumulate on GPU, defer .item() to end
                swap_accepts_gpu = swap_accepts_gpu + accept_mask.sum()

                # Perform accepted swaps (only clone accepted particles for efficiency)
                if accept_mask.any():
                    # Swap states for accepted particles using indexed assignment
                    temp_states = states[i, accept_mask].clone()
                    states[i, accept_mask] = states[j, accept_mask]
                    states[j, accept_mask] = temp_states

                    # Also swap energies for next swap decision
                    temp_energies = energies[i, accept_mask].clone()
                    energies[i, accept_mask] = energies[j, accept_mask]
                    energies[j, accept_mask] = temp_energies

        # Update best solutions from cold chain
        model.reset_sampling()
        cold_energies = model.free_energy(states[0])
        improved = cold_energies < best_energies
        best_states[improved] = states[0][improved]
        best_energies[improved] = cold_energies[improved]

        # Track convergence (M5 fix: batch GPU computations before CPU transfer)
        if track_convergence and (step + 1) % convergence_interval == 0:
            # Compute all GPU values first
            mean_energy = cold_energies.mean()
            valid = validate_fn(states[0]) if validate_fn is not None else None
            violations = count_violations_fn(states[0]) if count_violations_fn is not None else None

            # Build entry with batched CPU transfers
            entry = {
                "step": step + 1,
                "mean_energy": mean_energy.item(),
            }

            if valid is not None:
                entry["valid_rate"] = valid.float().mean().item()
                if steps_to_first_valid is None and valid.any():
                    steps_to_first_valid = step + 1

            if violations is not None:
                entry["mean_violations"] = violations.float().mean().item()

            convergence_history.append(entry)

    # Final energy computation
    model.reset_sampling()
    final_energies = model.free_energy(best_states)

    # Transfer swap count from GPU to CPU (single sync at the end)
    swap_accepts = int(swap_accepts_gpu.item())

    # Build info dict
    swap_acceptance_rate = swap_accepts / max(swap_attempts, 1)

    info = {
        "sampler": "pt",
        "num_chains": num_chains,
        "temperatures": temperatures_list,  # Already a Python list
        "t_min": t_min,
        "t_max": t_max,
        "swap_interval": swap_interval,
        "swap_attempts": swap_attempts,
        "swap_accepts": swap_accepts,
        "swap_acceptance_rate": swap_acceptance_rate,
        "convergence_history": convergence_history,
        "steps_to_first_valid": steps_to_first_valid,
        "final_energy_mean": final_energies.mean().item(),
        "final_energy_std": final_energies.std().item() if n_particles > 1 else 0.0,
        "final_energy_min": final_energies.min().item(),
    }

    return best_states, info


def project_to_onehot(
    logits: torch.Tensor,
    n_groups: int,
    group_size: int,
    hard: bool = True,
) -> torch.Tensor:
    """Project continuous logits to one-hot format.

    Args:
        logits: Continuous values (batch, n_groups * group_size)
        n_groups: Number of one-hot groups (cells/vertices)
        group_size: Size of each group (n_values/n_colors)
        hard: If True, use argmax. If False, use softmax probs.

    Returns:
        One-hot tensor (batch, n_groups * group_size)
    """
    batch_size = logits.shape[0]

    # Reshape: (batch, n_groups * group_size) -> (batch, n_groups, group_size)
    reshaped = logits.view(batch_size, n_groups, group_size)

    if hard:
        # Argmax per group
        indices = reshaped.argmax(dim=-1)  # (batch, n_groups)
        one_hot = torch.zeros_like(reshaped)
        one_hot.scatter_(-1, indices.unsqueeze(-1), 1.0)
    else:
        # Softmax per group
        one_hot = torch.softmax(reshaped, dim=-1)

    # Reshape back: (batch, n_groups, group_size) -> (batch, n_groups * group_size)
    return one_hot.view(batch_size, -1)


def project_binary(
    logits: torch.Tensor,
    hard: bool = True,
) -> torch.Tensor:
    """Project continuous logits to binary {0, 1}.

    Used for 3-SAT which has binary variables instead of one-hot groups.

    Args:
        logits: Continuous values (batch, n_vars)
        hard: If True, use threshold at 0.5. If False, use sigmoid probs.

    Returns:
        Binary tensor (batch, n_vars)
    """
    if hard:
        return (logits > 0.5).float()
    else:
        return torch.sigmoid(logits)


def parallel_energy_minimization_sample(
    model: DirectConstraintModel,
    initial_state: torch.Tensor,
    n_steps: int,
    # PEM-specific params
    lr: float = 0.1,
    resample_every: int = 1,
    noise_std: float = 0.01,
    resample_temperature: float = 1.0,
    step_order: str = "resample_first",
    # Structure info for projection
    n_groups: int | None = None,
    group_size: int | None = None,
    is_binary: bool = False,
    project_interval: int = 1,
    # Clamped variables (for Sudoku givens, etc.)
    clamped_visible: dict[int, float] | None = None,
    # Common
    stochastic_sample_size: int | None = None,
    track_convergence: bool = False,
    convergence_interval: int = 100,
    validate_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    count_violations_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict]:
    """PEM sampler for DirectConstraintModels with discrete projection.

    Uses gradient descent + resampling from the existing PEM implementation,
    with periodic projection to maintain discrete one-hot structure.

    Args:
        model: DirectConstraintModel for energy evaluation
        initial_state: Initial visible state (n_particles, n_visible)
        n_steps: Number of PEM steps
        lr: Learning rate for gradient descent (default: 0.1)
        resample_every: Resample every N steps (default: 1)
        noise_std: Noise std for exploration (default: 0.01)
        resample_temperature: Temperature for importance weighting (default: 1.0)
        step_order: "resample_first" (paper) or "gradient_first" (default: "resample_first")
        n_groups: Number of one-hot groups (cells/vertices). Required if not is_binary.
        group_size: Size of each group (n_values/n_colors). Required if not is_binary.
        is_binary: If True, use binary projection instead of one-hot (for 3-SAT)
        project_interval: Steps between discrete projection (default: 1)
        clamped_visible: Dict of {index: value} for clamped variables
        stochastic_sample_size: k for stochastic constraint sampling
        track_convergence: Whether to track convergence metrics
        convergence_interval: Steps between convergence tracking
        validate_fn: Function to check if state is valid (returns bool tensor)
        count_violations_fn: Function to count violations (returns int tensor)

    Returns:
        Tuple of (samples, info) where:
        - samples: Final states (n_particles, n_visible) in one-hot/binary format
        - info: Dictionary with diagnostics
    """
    # Input validation
    if n_steps <= 0:
        raise ValueError(f"n_steps must be positive, got {n_steps}")
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}")
    if project_interval <= 0:
        raise ValueError(f"project_interval must be positive, got {project_interval}")
    if not is_binary and (n_groups is None or group_size is None):
        raise ValueError("n_groups and group_size required for one-hot projection")

    n_particles, n_visible = initial_state.shape
    device = initial_state.device

    # Validate n_groups * group_size matches n_visible for one-hot mode
    if not is_binary and n_groups * group_size != n_visible:
        raise ValueError(
            f"n_groups * group_size ({n_groups * group_size}) must equal n_visible ({n_visible})"
        )

    # Pre-compute clamped indices and values as tensors for efficient restoration
    # Sort by key for deterministic ordering
    clamped_indices: torch.Tensor | None = None
    clamped_values: torch.Tensor | None = None
    if clamped_visible is not None and len(clamped_visible) > 0:
        sorted_items = sorted(clamped_visible.items())
        clamped_indices = torch.tensor([k for k, _ in sorted_items], device=device, dtype=torch.long)
        clamped_values = torch.tensor([v for _, v in sorted_items], device=device, dtype=initial_state.dtype)

    def apply_clamped(tensor: torch.Tensor) -> torch.Tensor:
        """Apply clamped values efficiently using tensor indexing."""
        if clamped_indices is not None:
            tensor[:, clamped_indices] = clamped_values
        return tensor

    # Create PEM sampler
    sampler = ParallelEnergyMinimizationSampler(
        lr=lr,
        resample_every=resample_every,
        noise_std=noise_std,
        resample_temperature=resample_temperature,
        step_order=step_order,
        device=device,
    )

    # Initialize states - start from continuous relaxation of initial state
    # Add small noise to break symmetry
    states = initial_state.clone().float() + torch.randn_like(initial_state.float()) * 0.01

    # Track best solutions
    best_states = initial_state.clone()
    model.reset_sampling()
    best_energies = model.free_energy(initial_state)

    # Tracking
    convergence_history = []
    steps_to_first_valid = None
    ess_history = []

    for step in range(n_steps):
        # Resample constraints if stochastic
        if stochastic_sample_size is not None:
            model.resample_instances(k=stochastic_sample_size)
        else:
            model.reset_sampling()

        # Run one PEM step
        states = sampler.sample(
            model=model,
            initial_state=states,
            num_steps=1,
            clamped_visible=clamped_visible,
            stochastic_sample_size=stochastic_sample_size,
        )

        # Project to discrete at specified intervals and update best solutions
        if (step + 1) % project_interval == 0:
            # Project states to discrete
            if is_binary:
                states = project_binary(states, hard=True)
            else:
                states = project_to_onehot(states, n_groups, group_size, hard=True)

            # Restore clamped values after projection
            states = apply_clamped(states)

            # Update best solutions - states is already projected, use directly
            model.reset_sampling()
            current_energies = model.free_energy(states)
            improved = current_energies < best_energies
            best_states[improved] = states[improved]
            best_energies[improved] = current_energies[improved]

        # Track convergence
        if track_convergence and (step + 1) % convergence_interval == 0:
            model.reset_sampling()
            # Get projected states for evaluation (may need projection if not at project_interval)
            if (step + 1) % project_interval == 0:
                # Already projected above
                eval_states = states
            else:
                # Need to project for evaluation
                if is_binary:
                    eval_states = project_binary(states, hard=True)
                else:
                    eval_states = project_to_onehot(states, n_groups, group_size, hard=True)
                eval_states = apply_clamped(eval_states)

            eval_energies = model.free_energy(eval_states)

            entry = {
                "step": step + 1,
                "mean_energy": eval_energies.mean().item(),
            }

            if validate_fn is not None:
                valid = validate_fn(eval_states)
                valid_rate = valid.float().mean().item()
                entry["valid_rate"] = valid_rate

                if steps_to_first_valid is None and valid.any():
                    steps_to_first_valid = step + 1

            if count_violations_fn is not None:
                violations = count_violations_fn(eval_states)
                entry["mean_violations"] = violations.float().mean().item()

            convergence_history.append(entry)

        # Track ESS from sampler diagnostics
        diag = sampler.get_diagnostics()
        if diag.get("ess_history") is not None and len(diag["ess_history"]) > 0:
            ess_history.append(float(diag["ess_history"][-1]))

    # Final projection
    if is_binary:
        final_states = project_binary(best_states, hard=True)
    else:
        final_states = project_to_onehot(best_states, n_groups, group_size, hard=True)

    # Restore clamped values
    final_states = apply_clamped(final_states)

    # Final energy computation
    model.reset_sampling()
    final_energies = model.free_energy(final_states)

    # Compute average ESS
    avg_ess = sum(ess_history) / len(ess_history) if ess_history else 0.0

    info = {
        "sampler": "pem",
        "lr": lr,
        "resample_every": resample_every,
        "noise_std": noise_std,
        "resample_temperature": resample_temperature,
        "step_order": step_order,
        "project_interval": project_interval,
        "n_groups": n_groups,
        "group_size": group_size,
        "is_binary": is_binary,
        "convergence_history": convergence_history,
        "steps_to_first_valid": steps_to_first_valid,
        "final_energy_mean": final_energies.mean().item(),
        "final_energy_std": final_energies.std().item() if n_particles > 1 else 0.0,
        "final_energy_min": final_energies.min().item(),
        "avg_ess": avg_ess,
    }

    return final_states, info
