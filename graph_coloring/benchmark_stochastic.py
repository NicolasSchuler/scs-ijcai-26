"""Benchmark: Stochastic Constraint Sampling for Graph Coloring.

Tests whether stochastic sampling finds valid graph colorings.
Adapts the N-Queens "police patrol" approach to graph coloring.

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
from graph_coloring.constraint_model import (
    DirectGraphColoringModel,
    count_conflicts,
    is_valid_coloring,
)
from graph_coloring.graph_generator import GraphInstance


@dataclass
class GCGenerativeResult:
    """Results from generative quality benchmark."""

    n_vertices: int
    n_edges: int
    n_colors: int
    graph_type: str
    total_constraints: int
    sample_size: int | None  # None = full
    strategy: str
    n_particles: int
    n_steps: int

    # Quality metrics
    valid_rate: float  # % of samples with 0 conflicts
    valid_count: int  # Number of valid colorings
    mean_conflicts: float
    min_conflicts: int
    std_conflicts: float
    median_conflicts: float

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


def init_random_coloring(
    n_particles: int,
    n_vertices: int,
    n_colors: int,
    device: str = "cpu",
) -> torch.Tensor:
    """Initialize colorings with exactly one color per vertex.

    Args:
        n_particles: Number of colorings
        n_vertices: Number of vertices
        n_colors: Number of colors
        device: Computation device

    Returns:
        Tensor of shape (n_particles, n_vertices * n_colors), one-hot encoded
    """
    device_obj = torch.device(device)
    coloring = torch.zeros(n_particles, n_vertices * n_colors, device=device_obj)

    for v in range(n_vertices):
        # Random color for each particle at this vertex
        colors = torch.randint(0, n_colors, (n_particles,), device=device_obj)
        indices = v * n_colors + colors
        coloring[torch.arange(n_particles, device=device_obj), indices] = 1.0

    return coloring


def vertex_constrained_gibbs_step(
    coloring: torch.Tensor,
    model: DirectGraphColoringModel,
    n_vertices: int,
    n_colors: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Gibbs step that maintains exactly one color per vertex.

    For each vertex, compute energy for each possible color and sample.

    Args:
        coloring: Current colorings (batch, n_vertices * n_colors)
        model: Energy model
        n_vertices: Number of vertices
        n_colors: Number of colors
        temperature: Sampling temperature

    Returns:
        New coloring with exactly one color per vertex
    """
    batch_size = coloring.shape[0]
    device = coloring.device
    new_coloring = torch.zeros_like(coloring)

    for v in range(n_vertices):
        # Compute energy for assigning each color to this vertex
        energies = torch.zeros(batch_size, n_colors, device=device)

        for c in range(n_colors):
            # Create trial coloring with vertex v having color c
            # Use new_coloring (with already-updated vertices) for proper sequential Gibbs
            trial = new_coloring.clone()
            # Remove any color from this vertex
            trial[:, v * n_colors:(v + 1) * n_colors] = 0
            # Assign color c to vertex v
            trial[:, v * n_colors + c] = 1

            # Compute energy
            energy = model.free_energy(trial)
            energies[:, c] = energy

        # Convert to probabilities (lower energy = higher probability)
        probs = torch.softmax(-energies / temperature, dim=1)

        # Sample color
        colors = torch.multinomial(probs, 1).squeeze(1)

        # Assign colors
        indices = v * n_colors + colors
        new_coloring[torch.arange(batch_size, device=device), indices] = 1.0

    return new_coloring


@torch.inference_mode()
def gibbs_sample(
    model: DirectGraphColoringModel,
    graph: GraphInstance,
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
    """Run random-scan Gibbs sampling on the graph coloring energy model.

    Args:
        model: Energy model
        graph: Graph instance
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
        (samples, info) where samples is (n_particles, n_visible)
    """
    device = model.device
    n_vertices = graph.n_vertices
    n_colors = graph.n_colors

    # Initialize with random coloring (one color per vertex)
    v = init_random_coloring(n_particles, n_vertices, n_colors, str(device))
    allowed_vertices = list(range(n_vertices))
    batch_size = int(v.shape[0])

    convergence_history = []
    steps_to_first_valid = None

    # Track best solutions found
    best_v = v.clone()
    best_conflicts = count_conflicts(v, graph)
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
        for _ in range(len(allowed_vertices)):
            var_idx = int(allowed_vertices[torch.randint(0, len(allowed_vertices), (1,)).item()])

            if stochastic_sample_size is None:
                model.reset_sampling()
            else:
                saved_indices, saved_scale = set_incident_sampling(
                    model, var_idx, int(stochastic_sample_size), with_replacement=with_replacement
                )

            local_energies = model.compute_local_energy(v, var_idx)
            probs = torch.softmax(-beta * local_energies, dim=1)
            sampled_vals = torch.multinomial(probs, 1).squeeze(1)

            start = var_idx * n_colors
            v[:, start : start + n_colors] = 0
            v[torch.arange(batch_size, device=device), start + sampled_vals] = 1.0

            if stochastic_sample_size is not None:
                restore_sampling(model, saved_indices, saved_scale)

        # Update best solutions
        current_conflicts = count_conflicts(v, graph)
        update_best_solutions(v, current_conflicts, best_v, best_conflicts)

        # Track convergence
        if track_convergence and (step + 1) % convergence_interval == 0:
            valid = is_valid_coloring(v, graph)
            valid_rate = valid.float().mean().item()

            avg_conflicts = current_conflicts.float().mean().item()

            # Track energy (use full evaluation for consistent comparison)
            checks_before = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
            model.reset_sampling()
            energy = model.free_energy(v)
            checks_after = int(model.get_constraint_checks()) if hasattr(model, "get_constraint_checks") else 0
            energy_eval_constraint_checks += max(0, checks_after - checks_before)
            avg_energy = energy.mean().item()

            convergence_history.append(create_convergence_record(
                step=step + 1,
                mean_cost=avg_conflicts,
                cost_key="mean_conflicts",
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
        "best_conflicts_mean": best_conflicts.float().mean().item(),
        "best_min_conflicts": int(best_conflicts.min().item()),
        **compute_final_energy_stats(final_energy),
        "constraint_checks_total": total_checks,
        "constraint_checks_energy_eval": int(energy_eval_constraint_checks),
        "constraint_checks_updates": max(0, int(total_checks - energy_eval_constraint_checks)),
    }

    return best_v, info


def compute_diversity(
    colorings: torch.Tensor,
    n_vertices: int,
    n_colors: int,
    max_pairs: int = 1000,
) -> dict:
    """Compute diversity metrics for a batch of colorings."""
    def decode_coloring(c: torch.Tensor) -> torch.Tensor:
        return c.view(c.shape[0], n_vertices, n_colors).argmax(dim=2)

    return _compute_diversity_generic(colorings, decode_fn=decode_coloring, max_pairs=max_pairs)


def sample(
    model: DirectGraphColoringModel,
    graph: GraphInstance,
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
        graph: Graph instance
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
            graph=graph,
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
        n_vertices = graph.n_vertices
        n_colors = graph.n_colors
        initial_state = init_random_coloring(n_particles, n_vertices, n_colors, str(device))

        # Create wrapper for Gibbs step with graph params bound
        def gibbs_step_wrapper(
            coloring: torch.Tensor,
            model: DirectGraphColoringModel,
            temperature: float = 1.0,
        ) -> torch.Tensor:
            return vertex_constrained_gibbs_step(
                coloring, model, n_vertices, n_colors, temperature
            )

        # Validation functions for convergence tracking
        def validate_fn(v: torch.Tensor) -> torch.Tensor:
            return is_valid_coloring(v, graph)

        def count_violations_fn(v: torch.Tensor) -> torch.Tensor:
            return count_conflicts(v, graph)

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

        # Add conflict stats to match gibbs_sample output format
        conflicts = count_conflicts(samples, graph)
        info["best_conflicts_mean"] = conflicts.float().mean().item()
        info["best_min_conflicts"] = int(conflicts.min().item())

        return samples, info
    elif sampler == "pem":
        # Initialize random state
        device = model.device
        n_vertices = graph.n_vertices
        n_colors = graph.n_colors
        initial_state = init_random_coloring(n_particles, n_vertices, n_colors, str(device))

        # Validation functions for convergence tracking
        def validate_fn(v: torch.Tensor) -> torch.Tensor:
            return is_valid_coloring(v, graph)

        def count_violations_fn(v: torch.Tensor) -> torch.Tensor:
            return count_conflicts(v, graph)

        samples, info = parallel_energy_minimization_sample(
            model=model,
            initial_state=initial_state,
            n_steps=n_steps,
            lr=pem_lr,
            resample_every=pem_resample_every,
            noise_std=pem_noise_std,
            project_interval=pem_project_interval,
            n_groups=n_vertices,
            group_size=n_colors,
            is_binary=False,
            clamped_visible=None,  # No clamped vertices
            stochastic_sample_size=stochastic_sample_size,
            track_convergence=track_convergence,
            convergence_interval=convergence_interval,
            validate_fn=validate_fn if track_convergence else None,
            count_violations_fn=count_violations_fn if track_convergence else None,
        )

        # Add conflict stats to match gibbs_sample output format
        conflicts = count_conflicts(samples, graph)
        info["best_conflicts_mean"] = conflicts.float().mean().item()
        info["best_min_conflicts"] = int(conflicts.min().item())

        return samples, info
    else:
        raise ValueError(f"Unknown sampler: {sampler}. Use 'gibbs', 'pt', or 'pem'.")
