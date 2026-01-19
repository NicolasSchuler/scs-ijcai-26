"""
Domain-specific model initialization and tau computation.

Provides helpers for creating constraint models, initial states,
and computing/caching the signal density proxy tau.

Tau Formula: τ = s / Δ_max
  - s = maximum violations a single variable can cause (worst-case configuration)
  - Δ_max = maximum constraint degree

Note on Empirical Overrides:
  The computed tau values are mathematically correct, but bang-bang schedule
  validation found that Graph Coloring benefits from an empirical override:
    - Computed GC tau: ~0.33 (for q=3 colors)
    - Empirical override: 0.26 (improved schedule quality)
  If GC shows quality regressions, consider using tau=0.26 instead.
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import torch

from .constants import INSTANCE_SEED


# =============================================================================
# TAU COMPUTATION CACHE
# =============================================================================

class TauResult(NamedTuple):
    """Result of tau computation."""
    tau: float
    delta_max: int
    s: float  # max violations


# Cache for computed tau values: (domain, n, extra_params_hash) -> TauResult
_tau_cache: dict[tuple, TauResult] = {}


def _make_cache_key(domain: str, n: int, instance_seed: int | None = None, **extra_params) -> tuple:
    """Create hashable cache key from parameters.

    Note: instance_seed is included because tau depends on the generated instance for
    SAT and Graph Coloring. Sudoku tau is analytical (depends only on n), but we
    still accept/propagate the seed for API uniformity.
    """
    # Sort extra_params for consistent hashing
    extra_sorted = tuple(sorted(extra_params.items()))
    return (domain, n, instance_seed, extra_sorted)


def compute_tau(domain: str, n: int, instance_seed: int | None = None, **extra_params) -> TauResult:
    """
    Compute tau (signal density proxy) for a domain instance.

    tau = s / delta_max where:
    - s = maximum violations a single variable can cause
    - delta_max = maximum variable degree

    Results are cached - repeated calls with same parameters return cached value.

    Parameters:
        domain: One of "nqueens", "sat", "gc", "sudoku"
        n: Problem size parameter
        instance_seed: Seed for instance generation. If None, uses INSTANCE_SEED.
        **extra_params: Domain-specific parameters (e.g., alpha for SAT)

    Returns:
        TauResult: Named tuple with (tau, delta_max, s)
    """
    # Resolve instance_seed for cache key
    seed = instance_seed if instance_seed is not None else INSTANCE_SEED
    cache_key = _make_cache_key(domain, n, instance_seed=seed, **extra_params)

    if cache_key in _tau_cache:
        return _tau_cache[cache_key]

    # Compute tau for the domain (uses seed for instance generation)
    if domain == "nqueens":
        result = _compute_tau_nqueens(n)
    elif domain == "sat":
        result = _compute_tau_sat(n, extra_params.get("alpha", 3.0), seed=seed)
    elif domain == "gc":
        result = _compute_tau_gc(
            n,
            extra_params.get("q", 3),
            extra_params.get("p", 0.15),
            extra_params.get("planted", False),
            extra_params.get("edge_density", 0.5),
            seed=seed,
        )
    elif domain == "sudoku":
        result = _compute_tau_sudoku(n, seed=seed)
    else:
        raise ValueError(f"Unknown domain: {domain}")

    _tau_cache[cache_key] = result
    return result


def get_tau(domain: str, n: int, instance_seed: int | None = None, **extra_params) -> float:
    """
    Get tau value for a domain, computing if necessary.

    This is the main interface for getting tau values.
    Values are cached after first computation.

    Parameters:
        domain: One of "nqueens", "sat", "gc", "sudoku"
        n: Problem size parameter
        instance_seed: Seed for instance generation. If None, uses INSTANCE_SEED.
        **extra_params: Domain-specific parameters

    Returns:
        tau: Signal density proxy
    """
    return compute_tau(domain, n, instance_seed=instance_seed, **extra_params).tau


def clear_tau_cache() -> None:
    """Clear the tau cache (useful for testing)."""
    _tau_cache.clear()


# =============================================================================
# DOMAIN-SPECIFIC TAU COMPUTATION
# =============================================================================

def _compute_tau_nqueens(n: int) -> TauResult:
    """Compute tau for N-Queens."""
    from nqueens.constraint_model import DirectNQueensModel

    model = DirectNQueensModel(n=n, device="cpu")
    degrees = model.compute_variable_degrees()
    delta_max = int(degrees.max().item())

    # For N-Queens (binary: queen present/absent):
    # If we place a queen, it can attack all cells on its row, col, diagonals
    # In worst case, it violates ALL delta_i incident constraints
    n_vars = n * n
    state_all_ones = torch.ones(1, n_vars, dtype=torch.float32)

    max_energy = 0.0
    for var_idx in range(n_vars):
        model.reset_sampling()
        local_e = model.compute_local_energy(state_all_ones, var_idx)
        e_with_queen = local_e[0, 1].item()
        max_energy = max(max_energy, e_with_queen)

    s = max_energy
    tau = s / delta_max if delta_max > 0 else 0.0

    return TauResult(tau=tau, delta_max=delta_max, s=s)


def _compute_tau_sat(n: int, alpha: float, seed: int = INSTANCE_SEED) -> TauResult:
    """Compute tau for 3-SAT."""
    from sat3.constraint_model import DirectSATModel
    from sat3.instance_generator import generate_random_3sat

    instance = generate_random_3sat(n, alpha=alpha, seed=seed)
    model = DirectSATModel(instance=instance, device="cpu")
    degrees = model.compute_variable_degrees()
    delta_max = int(degrees.max().item())

    # For 3-SAT, check worst-case energy for both 0 and 1 fills
    max_energy = 0.0
    for var_idx in range(n):
        for fill_val in [0, 1]:
            state = torch.full((1, n), float(fill_val), dtype=torch.float32)
            model.reset_sampling()
            local_e = model.compute_local_energy(state, var_idx)
            for d in range(2):
                e = local_e[0, d].item()
                max_energy = max(max_energy, e)

    s = max_energy
    tau = s / delta_max if delta_max > 0 else 0.0

    return TauResult(tau=tau, delta_max=delta_max, s=s)


def _compute_tau_gc(
    n: int, q: int, p: float, planted: bool = False, edge_density: float = 0.5,
    seed: int = INSTANCE_SEED,
) -> TauResult:
    """Compute tau for Graph Coloring.

    Note: The computed tau (~0.33 for q=3) is the true structural value.
    Bang-bang schedule validation used an empirical override of tau=0.26
    to improve schedule quality. If experiments show quality regressions
    for GC, consider using the override value instead.

    Args:
        n: Number of vertices
        q: Number of colors
        p: Edge probability (for Erdős-Rényi graphs)
        planted: If True, use planted colorable graph instead of Erdős-Rényi
        edge_density: Edge density for planted graphs (ignored if planted=False)
        seed: Random seed for instance generation
    """
    from dataclasses import replace

    from graph_coloring.constraint_model import DirectGraphColoringModel
    from graph_coloring.graph_generator import (
        generate_erdos_renyi,
        generate_planted_colorable,
    )

    if planted:
        graph = generate_planted_colorable(n, q=q, edge_density=edge_density, seed=seed)
    else:
        graph = generate_erdos_renyi(n, p, seed=seed)
        if q != graph.n_colors:
            graph = replace(graph, n_colors=q)

    model = DirectGraphColoringModel(graph=graph, device="cpu")
    degrees = model.compute_variable_degrees()
    delta_max = int(degrees.max().item())
    n_colors = graph.n_colors

    # For graph coloring, check worst case: all vertices same color
    max_energy = 0.0
    for var_idx in range(n):
        for c in range(n_colors):
            state = torch.zeros(1, n * n_colors, dtype=torch.float32)
            for v in range(n):
                state[0, v * n_colors + c] = 1.0

            model.reset_sampling()
            local_e = model.compute_local_energy(state, var_idx)
            for d in range(n_colors):
                e = local_e[0, d].item()
                max_energy = max(max_energy, e)

    s = max_energy
    tau = s / delta_max if delta_max > 0 else 0.0

    return TauResult(tau=tau, delta_max=delta_max, s=s)


def _compute_tau_sudoku(n: int, seed: int = INSTANCE_SEED) -> TauResult:
    """Compute tau for Sudoku using analytical formulas.

    Sudoku has completely regular constraint structure - every cell has the same
    number of peers and constraint degree. This allows us to compute tau without
    generating an actual puzzle (which requires expensive backtracking).

    Note: The seed parameter is accepted for API consistency but is unused since
    Sudoku's tau depends only on the box size n, not the specific puzzle.

    For Sudoku with box size n:
      - grid_size = n² (e.g., 9 for standard Sudoku with n=3)
      - n_values = grid_size (each cell can hold values 1..grid_size)
      - Each cell has n_peers = 3n² - 2n - 1 peers:
          * Row peers: n² - 1 (other cells in same row)
          * Col peers: n² - 1 (other cells in same column)
          * Box peers not in same row/col: (n-1)² (remaining cells in same box)
      - delta_max = n_peers × n_values (each peer creates n_values constraints)
      - s = n_peers (worst case: all peers have same value, violating all)
      - tau = s / delta_max = 1/n²

    Examples:
      - n=2 (4×4 grid): n_peers=7, delta_max=28, tau=0.25
      - n=3 (9×9 grid): n_peers=20, delta_max=180, tau≈0.111
    """
    del seed  # Unused - Sudoku tau is analytical and doesn't depend on instance
    grid_size = n * n
    n_values = grid_size

    # Number of peers per cell (row + col + box, excluding overlaps)
    # Row peers: n² - 1
    # Col peers: n² - 1
    # Box peers not in same row/col: (n-1)²
    # Total: 2(n² - 1) + (n-1)² = 2n² - 2 + n² - 2n + 1 = 3n² - 2n - 1
    n_peers = 3 * n * n - 2 * n - 1

    # Constraint degree: n_peers peer pairs × n_values constraints per pair
    delta_max = n_peers * n_values

    # Max violations: when all peers have same value, we violate all n_peers
    s = float(n_peers)

    # tau = s / delta_max = n_peers / (n_peers * n²) = 1/n²
    tau = s / delta_max if delta_max > 0 else 0.0

    return TauResult(tau=tau, delta_max=delta_max, s=s)


# =============================================================================
# MODEL AND STATE CREATION
# =============================================================================

def create_model_and_state(
    domain: str,
    n: int,
    n_particles: int,
    device: str,
    instance_seed: int | None = None,
    **extra_params,
) -> tuple:
    """
    Create constraint model and initial state for a domain.

    Parameters:
        domain: One of "nqueens", "sat", "gc", "sudoku"
        n: Problem size parameter (domain-specific meaning)
        n_particles: Number of parallel chains
        device: PyTorch device string ("cpu" or "cuda")
        instance_seed: Seed for instance generation. If None, uses INSTANCE_SEED.
        **extra_params: Domain-specific parameters (e.g., alpha for SAT)

    Returns:
        tuple: (model, state, degrees, n_vars, n_colors, one_hot)
            - model: DirectConstraintModel instance
            - state: Initial state tensor [n_particles, state_dim]
            - degrees: Variable degrees tensor [n_vars]
            - n_vars: Number of Potts variables
            - n_colors: Domain size per variable
            - one_hot: Whether state is one-hot encoded
    """
    # Use provided instance_seed or fall back to global INSTANCE_SEED
    seed = instance_seed if instance_seed is not None else INSTANCE_SEED
    if domain == "nqueens":
        from nqueens.constraint_model import DirectNQueensModel

        model = DirectNQueensModel(n=n, device=device)
        degrees = model.compute_variable_degrees()
        n_vars = n * n
        state = torch.randint(
            0, 2, (n_particles, n_vars), device=device, dtype=torch.float32
        )
        return model, state, degrees, n_vars, 2, False

    elif domain == "sat":
        from sat3.constraint_model import DirectSATModel
        from sat3.instance_generator import generate_random_3sat

        alpha = extra_params.get("alpha", 3.0)
        instance = generate_random_3sat(n, alpha=alpha, seed=seed)
        model = DirectSATModel(instance=instance, device=device)
        degrees = model.compute_variable_degrees()
        state = torch.randint(
            0, 2, (n_particles, n), device=device, dtype=torch.float32
        )
        return model, state, degrees, n, 2, False

    elif domain == "gc":
        from dataclasses import replace

        from graph_coloring.constraint_model import DirectGraphColoringModel
        from graph_coloring.graph_generator import (
            generate_erdos_renyi,
            generate_planted_colorable,
        )

        q = extra_params.get("q", 3)
        planted = extra_params.get("planted", False)

        if planted:
            # Planted coloring: guaranteed q-colorable graph
            edge_density = extra_params.get("edge_density", 0.5)
            graph = generate_planted_colorable(
                n, q=q, edge_density=edge_density, seed=seed
            )
        else:
            # Standard Erdős-Rényi random graph
            p = extra_params.get("p", 0.15)
            graph = generate_erdos_renyi(n, p, seed=seed)
            if q != graph.n_colors:
                graph = replace(graph, n_colors=q)

        model = DirectGraphColoringModel(graph=graph, device=device)
        degrees = model.compute_variable_degrees()
        n_colors = graph.n_colors

        # One-hot initialization
        state = torch.zeros(
            n_particles, n * n_colors, device=device, dtype=torch.float32
        )
        for v in range(n):
            colors = torch.randint(0, n_colors, (n_particles,), device=device)
            state[torch.arange(n_particles, device=device), v * n_colors + colors] = 1.0

        return model, state, degrees, n, n_colors, True

    elif domain == "sudoku":
        from sudoku.benchmark_stochastic import init_random_sudoku
        from sudoku.constraint_model import DirectSudokuModel
        from sudoku.instance_generator import generate_sudoku

        givens_ratio = extra_params.get("givens_ratio", 0.3)
        instance = generate_sudoku(n=n, givens_ratio=givens_ratio, seed=seed)
        model = DirectSudokuModel(instance=instance, device=device)
        degrees = model.compute_variable_degrees()
        grid_size = n * n
        n_vars = grid_size * grid_size
        n_colors = grid_size

        # Givens-aware initialization: fixed values for given cells, random for empty
        # This uses the same initialization as sudoku/benchmark_stochastic.py
        state = init_random_sudoku(n_particles, instance, device=device)

        return model, state, degrees, n_vars, n_colors, True

    else:
        raise ValueError(f"Unknown domain: {domain}. Supported: nqueens, sat, gc, sudoku")
