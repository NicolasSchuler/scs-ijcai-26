"""Configuration for subset-marginal fidelity experiments.

This module defines:
- SubsetSpec: Specification for a subset S of variables
- SubsetMarginalRunResult: Results from subset-marginal experiments
- Subset generators for each domain (Sudoku, Graph Coloring, SAT, N-Queens)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graph_coloring.graph_generator import GraphInstance
    from sat3.instance_generator import SATInstance


# =============================================================================
# Subset Specification
# =============================================================================


@dataclass(frozen=True)
class SubsetSpec:
    """Specification for a subset S of variables.

    This frozen dataclass is hashable, allowing use as dictionary keys
    for caching marginal computations.

    Attributes:
        subset_type: Category name (e.g., "row", "column", "box", "neighborhood")
        subset_id: Identifier within the category (e.g., row index, node ID)
        indices: Tuple of variable indices in S (hashable)
    """

    subset_type: str
    subset_id: int | str
    indices: tuple[int, ...]

    @property
    def size(self) -> int:
        """Return |S|, the number of variables in the subset."""
        return len(self.indices)


# =============================================================================
# Result Dataclass
# =============================================================================


@dataclass
class SubsetMarginalRunResult:
    """Results from a single subset-marginal fidelity experiment.

    Each result corresponds to one (instance, beta, k_fraction, subset, seed)
    combination and reports TV distance between empirical marginals from
    exact Gibbs vs SCS chains.

    The key metric is:
        tv_distance = ||π_S(exact) - π̃_S(scs)||_TV

    where π_S is estimated from post-burn-in samples.
    """

    # Identification
    instance_label: str
    domain: str
    n: int
    beta: float
    k_fraction: float  # k/Δ ratio used for SCS chain
    seed: int

    # Subset identification
    subset_type: str  # "row", "column", "box", "neighborhood", "clause_block", "row_band"
    subset_id: int | str  # e.g., row index, box index, or node ID
    subset_size: int  # |S|
    subset_indices: list[int]  # Actual variable indices in subset

    # Core marginal fidelity metric
    tv_distance: float  # ||π_S(exact) - π_S(scs)||_TV

    # Sample statistics
    n_unique_configs_exact: int  # Number of unique marginal configurations in exact samples
    n_unique_configs_scs: int  # Number in SCS samples
    overlap_fraction: float  # Fraction of configs seen in both chains

    # Chain parameters
    n_sweeps: int  # Total sweeps per chain
    n_burnin: int  # Burn-in sweeps
    n_samples: int  # Post-burn-in samples collected
    sample_spacing: int  # Spacing between samples

    # Instance diagnostics
    delta_max: int
    alpha_bar: float

    # Local bound ingredients (paper: Theorem "Local Marginal Stationary Bias Criterion")
    # These depend on (instance, subset S, beta) only (not on k_fraction / seed).
    lambda_value: float | None = None  # chosen λ ∈ (0,1) from a small candidate grid
    correlation_volume: float | None = None  # V(S,λ) = Σ_v λ^{dist_G(v,S)}
    weighted_dobrushin_norm: float | None = None  # ||M||_w upper bound via tanh(β B_ij)
    local_bound_prefactor: float | None = None  # 2 V(S,λ) / (1 - ||M||_w) if ||M||_w < 1

    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


# =============================================================================
# Default Experiment Parameters
# =============================================================================

DEFAULT_SM_N_SWEEPS: int = 500
DEFAULT_SM_N_BURNIN: int = 100
DEFAULT_SM_N_SAMPLES: int = 200
DEFAULT_SM_SAMPLE_SPACING: int = 2
DEFAULT_SM_N_SEEDS: int = 5
DEFAULT_SM_MAX_SUBSETS: int = 10


# =============================================================================
# Subset Generators
# =============================================================================


def get_sudoku_subsets(n: int) -> list[SubsetSpec]:
    """Generate canonical subsets for Sudoku.

    For n×n box Sudoku (grid_size = n²):
    - n² rows (n² cells each)
    - n² columns (n² cells each)
    - n² boxes (n² cells each)

    Args:
        n: Box size (e.g., 2 for 4×4, 3 for 9×9 Sudoku)

    Returns:
        List of SubsetSpec objects (3n² total)

    Example:
        >>> subsets = get_sudoku_subsets(3)
        >>> len(subsets)
        27
        >>> subsets[0]
        SubsetSpec(subset_type='row', subset_id=0, indices=(0, 1, 2, 3, 4, 5, 6, 7, 8))
    """
    grid_size = n * n
    subsets: list[SubsetSpec] = []

    # Row subsets
    for row in range(grid_size):
        indices = tuple(row * grid_size + col for col in range(grid_size))
        subsets.append(SubsetSpec("row", row, indices))

    # Column subsets
    for col in range(grid_size):
        indices = tuple(row * grid_size + col for row in range(grid_size))
        subsets.append(SubsetSpec("column", col, indices))

    # Box subsets
    for box_row in range(n):
        for box_col in range(n):
            box_id = box_row * n + box_col
            indices = []
            for dr in range(n):
                for dc in range(n):
                    row = box_row * n + dr
                    col = box_col * n + dc
                    indices.append(row * grid_size + col)
            subsets.append(SubsetSpec("box", box_id, tuple(indices)))

    return subsets


def get_graph_coloring_subsets(
    graph: "GraphInstance",
    max_subsets: int = DEFAULT_SM_MAX_SUBSETS,
) -> list[SubsetSpec]:
    """Generate canonical subsets for Graph Coloring.

    Subsets are node neighborhoods: {v} ∪ N(v) where N(v) = {u : (u,v) ∈ E}.
    Selects the highest-degree nodes to get the most interesting subsets.

    Args:
        graph: GraphInstance with edges attribute
        max_subsets: Maximum number of subsets to return

    Returns:
        List of SubsetSpec objects (up to max_subsets)

    Note:
        For graphs with no edges, returns single-vertex subsets since each
        neighborhood contains only the vertex itself.

    Example:
        >>> from graph_coloring.graph_generator import generate_erdos_renyi
        >>> graph = generate_erdos_renyi(50, 0.15, seed=42)
        >>> subsets = get_graph_coloring_subsets(graph, max_subsets=5)
        >>> len(subsets)
        5
    """
    # Handle empty graph (no edges): each neighborhood is just {v}
    if not graph.edges:
        return [
            SubsetSpec("neighborhood", v, (v,))
            for v in range(min(max_subsets, graph.n_vertices))
        ]

    # Build adjacency lists
    adj: list[set[int]] = [set() for _ in range(graph.n_vertices)]
    for u, v in graph.edges:
        adj[u].add(v)
        adj[v].add(u)

    # Compute degrees and sort by degree descending
    degrees = [(v, len(adj[v])) for v in range(graph.n_vertices)]
    degrees.sort(key=lambda x: -x[1])

    subsets: list[SubsetSpec] = []
    for v, _ in degrees[:max_subsets]:
        # Neighborhood includes the vertex itself
        indices = tuple(sorted([v] + list(adj[v])))
        subsets.append(SubsetSpec("neighborhood", v, indices))

    return subsets


def get_sat_subsets(
    instance: "SATInstance",
    max_subsets: int = DEFAULT_SM_MAX_SUBSETS,
) -> list[SubsetSpec]:
    """Generate canonical subsets for 3-SAT.

    Subsets are clause-induced variable blocks: variables appearing in the same clause.
    Selects clauses with highest combined variable degrees for interesting subsets.

    Args:
        instance: SATInstance with clauses attribute
        max_subsets: Maximum number of subsets to return

    Returns:
        List of SubsetSpec objects (up to max_subsets, deduplicated by variable set)

    Example:
        >>> from sat3.instance_generator import generate_random_3sat
        >>> instance = generate_random_3sat(40, alpha=3.0, seed=42)
        >>> subsets = get_sat_subsets(instance, max_subsets=5)
        >>> len(subsets)
        5
    """
    # Compute variable degrees (how many clauses each variable appears in)
    var_counts = [0] * instance.n_vars
    for clause in instance.clauses:
        for var, _ in clause:
            var_counts[var] += 1

    # Score each clause by sum of variable degrees
    clause_scores: list[tuple[int, tuple[int, ...], int]] = []
    for i, clause in enumerate(instance.clauses):
        vars_in_clause = tuple(sorted(var for var, _ in clause))
        score = sum(var_counts[v] for v in vars_in_clause)
        clause_scores.append((i, vars_in_clause, score))

    # Sort by score descending
    clause_scores.sort(key=lambda x: -x[2])

    # Deduplicate (same variable set can appear in multiple clauses)
    seen: set[tuple[int, ...]] = set()
    subsets: list[SubsetSpec] = []
    for clause_idx, vars_tuple, _ in clause_scores:
        if vars_tuple not in seen and len(subsets) < max_subsets:
            seen.add(vars_tuple)
            subsets.append(SubsetSpec("clause_block", clause_idx, vars_tuple))

    return subsets


def get_nqueens_subsets(
    n: int,
    band_size: int = 10,
) -> list[SubsetSpec]:
    """Generate canonical subsets for N-Queens.

    Subsets are row bands: consecutive rows of the board.
    For an n×n board, row band [i, i+band_size) contains band_size × n cells.

    Args:
        n: Board size
        band_size: Number of consecutive rows per subset

    Returns:
        List of SubsetSpec objects (covering the board with non-overlapping bands)

    Example:
        >>> subsets = get_nqueens_subsets(20, band_size=10)
        >>> len(subsets)
        2
        >>> subsets[0].subset_type
        'row_band'
    """
    subsets: list[SubsetSpec] = []
    actual_band = min(band_size, n)

    # Generate non-overlapping row bands
    for start_row in range(0, n, actual_band):
        end_row = min(start_row + actual_band, n)
        indices = []
        for row in range(start_row, end_row):
            for col in range(n):
                indices.append(row * n + col)
        subsets.append(
            SubsetSpec("row_band", f"{start_row}-{end_row-1}", tuple(indices))
        )

    return subsets


def get_subsets_for_instance(
    domain: str,
    n: int,
    model: Any = None,
    instance: Any = None,
    max_subsets: int = DEFAULT_SM_MAX_SUBSETS,
    **extra_params: Any,
) -> list[SubsetSpec]:
    """Get canonical subsets for any domain.

    Unified interface for subset generation across all domains.

    Args:
        domain: One of "nqueens", "sat", "gc", "sudoku"
        n: Problem size
        model: Model instance (required for gc to access graph)
        instance: Problem instance (required for sat to access clauses)
        max_subsets: Maximum subsets to return
        **extra_params: Domain-specific parameters:
            - nqueens_band_size: Row band size for N-Queens (default: 10)

    Returns:
        List of SubsetSpec objects

    Raises:
        ValueError: If domain is unknown or required parameters are missing

    Example:
        >>> subsets = get_subsets_for_instance("sudoku", n=3)
        >>> len(subsets)
        27
    """
    if domain == "sudoku":
        all_subsets = get_sudoku_subsets(n)
        return all_subsets[:max_subsets] if max_subsets < len(all_subsets) else all_subsets

    elif domain == "gc":
        if model is None:
            raise ValueError("model required for gc domain (to access graph)")
        return get_graph_coloring_subsets(model.graph, max_subsets)

    elif domain == "sat":
        if instance is None:
            raise ValueError("instance required for sat domain (to access clauses)")
        return get_sat_subsets(instance, max_subsets)

    elif domain == "nqueens":
        band_size = extra_params.get("nqueens_band_size", 10)
        all_subsets = get_nqueens_subsets(n, band_size)
        return all_subsets[:max_subsets] if max_subsets < len(all_subsets) else all_subsets

    else:
        raise ValueError(
            f"Unknown domain: {domain}. "
            f"Valid domains: nqueens, sat, gc, sudoku"
        )
