# final/diagnostics.py
"""Instance diagnostics for CSP constraint structure analysis.

Provides programmatic access to structural metrics needed for evaluation:
- Dobrushin proxy ᾱ(β) for regime classification
- Structural alpha metrics (α_struct, α_mass, Δ_graph)
- Critical beta β* where ᾱ(β*) = 1
- Overlap matrix statistics

This module adapts experiments/compute_instance_diagnostics.py for the
final/ package infrastructure, using dynamic tau computation from domains.py.

Usage:
    from final.diagnostics import compute_diagnostics, compute_alpha_bar

    # Compute full diagnostics
    diag = compute_diagnostics("nqueens", n=8)
    print(format_diagnostics(diag))

    # Compute alpha_bar for specific beta
    alpha_bar = compute_alpha_bar("nqueens", beta=0.5, n=8)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import torch
from scipy.optimize import brentq

from shared.theory_metrics import (
    compute_dobrushin_proxy,
    compute_structural_alpha_metrics,
)

from .constants import C, INSTANCE_SEED
from .domains import get_tau, compute_tau


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass
class InstanceDiagnostics:
    """Complete structural diagnostics for a CSP instance.

    Attributes:
        domain: Domain name (nqueens, sat, gc, sudoku)
        instance_size: The n parameter (board size, vertices, variables, box size)
        instance_params: Domain-specific parameters (alpha, q, p, etc.)

        n_gibbs_variables: Dimension of Gibbs sampling state (one-hot expanded)
        n_potts_variables: Dimension of B matrix (coarse Potts variables)
        n_constraints: Total number of constraints

        delta_max: Maximum variable degree
        delta_min: Minimum variable degree
        delta_mean: Mean variable degree

        alpha_struct: (1/m) max_i Σ_{j≠i} B_ij (normalized, always < 1)
        alpha_mass: max_i Σ_{j≠i} B_ij (unnormalized)
        delta_graph: max_i |{j≠i : B_ij > 0}| (interaction degree)

        b_max: Maximum off-diagonal B_ij
        b_mean: Mean of non-zero off-diagonal B_ij
        b_nnz: Number of non-zero off-diagonal entries

        alpha_bar_by_beta: ᾱ(β) values at standard beta points
        beta_critical: β* where ᾱ(β*) = 1, or None if no transition

        tau: Signal density proxy τ = s / Δ_max
        beta_safe: C × τ (threshold for safe cheap updates)
    """

    domain: str
    instance_size: int
    instance_params: dict = field(default_factory=dict)

    # Variable dimensions
    n_gibbs_variables: int = 0
    n_potts_variables: int = 0
    n_constraints: int = 0

    # Variable degrees
    delta_max: int = 0
    delta_min: int = 0
    delta_mean: float = 0.0

    # Structural metrics
    alpha_struct: float = 0.0
    alpha_mass: float = 0.0
    delta_graph: int = 0

    # Overlap matrix stats
    b_max: int = 0
    b_mean: float = 0.0
    b_nnz: int = 0

    # Dobrushin proxy
    alpha_bar_by_beta: dict = field(default_factory=dict)
    beta_critical: float | None = None

    # Adaptive schedule parameters
    tau: float = 0.0
    beta_safe: float = 0.0


# =============================================================================
# PROGRAMMATIC API
# =============================================================================


def compute_alpha_bar(
    domain: str,
    beta: float,
    n: int,
    *,
    seed: int = INSTANCE_SEED,
    device: str = "cpu",
    **params,
) -> float:
    """Compute ᾱ(β) Dobrushin proxy for a given domain instance and beta.

    This is the main programmatic interface for getting alpha_bar values
    without computing full diagnostics.

    Args:
        domain: One of 'nqueens', 'sat', 'gc', 'sudoku'
        beta: Inverse temperature value
        n: Instance size (board size, vertices, variables, or box size)
        seed: Random seed for instance generation (default: INSTANCE_SEED)
        device: Computation device (default: 'cpu')
        **params: Domain-specific parameters (alpha for sat, q/p for gc)

    Returns:
        ᾱ(β) = max_i Σ_{j≠i} tanh(β·B_ij)

    Example:
        >>> alpha_bar = compute_alpha_bar('nqueens', beta=0.1, n=8)
        >>> print(f"ᾱ(0.1) = {alpha_bar:.4f}")
    """
    # Use the same implementation as the curve evaluation (which is memory-aware).
    curve = compute_alpha_bar_curve(domain, [float(beta)], n, seed=seed, device=device, **params)
    return float(curve[float(beta)])


def compute_alpha_bar_curve(
    domain: str,
    betas: list[float],
    n: int,
    *,
    seed: int = INSTANCE_SEED,
    device: str = "cpu",
    nqueens_encoding: NQueensEncoding | None = None,
    **params,
) -> dict[float, float]:
    """Compute ᾱ(β) for multiple beta values efficiently.

    Computes the overlap matrix B once and evaluates ᾱ(β) at all beta points.

    Args:
        domain: One of 'nqueens', 'sat', 'gc', 'sudoku'
        betas: List of inverse temperature values
        n: Instance size
        seed: Random seed for instance generation (default: INSTANCE_SEED)
        device: Computation device (default: 'cpu')
        **params: Domain-specific parameters

    Returns:
        Dictionary mapping beta -> ᾱ(β)

    Example:
        >>> curve = compute_alpha_bar_curve('nqueens', [0.01, 0.1, 1.0], n=8)
        >>> for beta, alpha_bar in curve.items():
        ...     print(f"ᾱ({beta}) = {alpha_bar:.4f}")
    """
    # NOTE: N-Queens in cell encoding has N=n^2 Potts variables; for n>120,
    # N is ~14k+ and any NxN float32 tensor is multiple GB. Even if we batch
    # betas, a single (N,N) float tensor can push peak memory over the edge.
    #
    # The implementation below computes
    #   ᾱ(β) = max_i Σ_{j≠i} tanh(β·B_ij)
    # without materializing tanh(β·B) as a full dense float matrix.
    # Back-compat: allow passing nqueens_encoding via **params.
    if "nqueens_encoding" in params and nqueens_encoding is None:
        nqueens_encoding = params.pop("nqueens_encoding")

    B = _get_overlap_matrix(
        domain,
        n,
        seed=seed,
        device=device,
        nqueens_encoding=nqueens_encoding,
        **params,
    )

    betas_list = [float(b) for b in betas]
    if len(betas_list) == 0:
        return {}

    N = int(B.shape[0])
    dev = B.device

    # Chunk size is a tradeoff: larger is faster but uses more temporary memory.
    # Use a conservative default that is stable on both CPU and MPS.
    # Temporary tensor is roughly: (row_chunk * N) float32.
    row_chunk = int(params.pop("_alpha_bar_row_chunk", 512))
    row_chunk = max(32, min(row_chunk, N))

    # Evaluate each beta separately to keep peak memory bounded.
    out: dict[float, float] = {}
    with torch.inference_mode():
        # Keep B in int32 and only cast the current block to float.
        for beta in betas_list:
            beta_t = torch.tensor(float(beta), device=dev, dtype=torch.float32)
            max_row_sum = torch.tensor(0.0, device=dev, dtype=torch.float32)

            for r0 in range(0, N, row_chunk):
                r1 = min(N, r0 + row_chunk)
                block = B[r0:r1, :].to(dtype=torch.float32)
                infl = torch.tanh(beta_t * block)

                # zero diagonal elements that fall inside this row slab
                diag_cols = torch.arange(r0, r1, device=dev)
                infl[torch.arange(r1 - r0, device=dev), diag_cols] = 0.0

                row_sums = infl.sum(dim=1)
                max_row_sum = torch.maximum(max_row_sum, row_sums.max())

            out[float(beta)] = float(max_row_sum.detach().cpu().item())

    return out


# =============================================================================
# OVERLAP MATRIX CONSTRUCTION
# =============================================================================


NQueensEncoding = Literal["row", "cell"]


def _get_overlap_matrix(
    domain: str,
    n: int,
    *,
    seed: int = INSTANCE_SEED,
    device: str = "cpu",
    nqueens_encoding: NQueensEncoding | None = None,
    **params,
) -> torch.Tensor:
    r"""Return overlap matrix B for a domain instance.

    Notes on N-Queens in `final/`:
        The `final/` package (and its unit tests) historically define N-Queens
        using the *cell-variable* encoding: there are $n^2$ binary variables
        (one per board cell). In that representation, B is (n^2×n^2).

        There is also an alternative *row-variable* encoding (variables are rows,
        domain size n) which yields an (n×n) B. You can request it explicitly via
        nqueens_encoding="row".
    """
    dom = str(domain).lower()
    dev = str(device)

    if dom == "nqueens":
        # IMPORTANT: `final/` (and its tests) historically define N-Queens with
        # n^2 binary variables (one per cell). Keep that as the default here.
        enc: NQueensEncoding = "cell" if nqueens_encoding is None else nqueens_encoding
        if enc not in ("row", "cell"):
            raise ValueError(f"Unknown nqueens_encoding={nqueens_encoding!r} (expected 'row' or 'cell')")

        if enc == "row":
            from nqueens.row_constraint_model import DirectNQueensRowModel

            model = DirectNQueensRowModel(int(n), device=dev)
            B = model.compute_constraint_overlap_matrix()
        else:
            # Legacy: cell-variable encoding used by some older experiments.
            from nqueens.constraint_model import DirectNQueensModel

            model = DirectNQueensModel(int(n), device=dev)
            B = model.compute_constraint_overlap_matrix()

        return B.to(dtype=torch.int32)

    if dom == "sat":
        from sat3.instance_generator import generate_random_3sat
        from sat3.constraint_model import DirectSATModel

        alpha = float(params.get("alpha", 3.0))
        instance = generate_random_3sat(n_vars=int(n), alpha=alpha, seed=int(seed))
        model = DirectSATModel(instance=instance, device=dev)
        return model.compute_constraint_overlap_matrix().to(dtype=torch.int32)

    if dom == "gc":
        from dataclasses import replace

        from graph_coloring.graph_generator import generate_erdos_renyi_fixed_colors
        from graph_coloring.constraint_model import DirectGraphColoringModel

        q = int(params.get("q", 3))
        p = float(params.get("p", 0.15))
        graph = generate_erdos_renyi_fixed_colors(n=int(n), p=p, n_colors=q, seed=int(seed))
        # Keep for safety in case upstream changes.
        graph = replace(graph, n_colors=q)
        model = DirectGraphColoringModel(graph=graph, device=dev)
        return model.compute_constraint_overlap_matrix().to(dtype=torch.int32)

    if dom == "sudoku":
        # NOTE: For theory curves we only need the *structural* constraint graph.
        # Generating Sudoku instances via `generate_sudoku()` is extremely expensive
        # for n>=5 because it attempts to *solve* a full n^2×n^2 grid by backtracking.
        # The overlap matrix B depends only on (n) because the all-different peer
        # structure is fixed, so we can construct B directly.
        grid_size = int(n) * int(n)
        n_cells = grid_size * grid_size
        n_values = grid_size

        # Build B in int32 directly: B_ij = n_values if cells i,j are peers else 0.
        # This is equivalent to DirectSudokuModel.compute_constraint_overlap_matrix().
        B = torch.zeros((n_cells, n_cells), dtype=torch.int32, device=dev)

        # Helper to map (r,c) -> cell index
        def _idx(r: int, c: int) -> int:
            return r * grid_size + c

        # Row peers
        for r in range(grid_size):
            row = [(_idx(r, c)) for c in range(grid_size)]
            for i in range(grid_size):
                a = row[i]
                for j in range(i + 1, grid_size):
                    b = row[j]
                    B[a, b] = n_values
                    B[b, a] = n_values

        # Column peers
        for c in range(grid_size):
            col = [(_idx(r, c)) for r in range(grid_size)]
            for i in range(grid_size):
                a = col[i]
                for j in range(i + 1, grid_size):
                    b = col[j]
                    B[a, b] = n_values
                    B[b, a] = n_values

        # Box peers (avoid duplicating row/col by writing same value)
        for br in range(0, grid_size, int(n)):
            for bc in range(0, grid_size, int(n)):
                box_cells = []
                for dr in range(int(n)):
                    for dc in range(int(n)):
                        box_cells.append(_idx(br + dr, bc + dc))
                L = len(box_cells)
                for i in range(L):
                    a = box_cells[i]
                    for j in range(i + 1, L):
                        b = box_cells[j]
                        B[a, b] = n_values
                        B[b, a] = n_values

        return B

    raise ValueError(f"Unknown domain: {domain!r}")


# =============================================================================
# DIAGNOSTIC COMPUTATION
# =============================================================================


def compute_diagnostics(
    domain: str,
    n: int,
    *,
    seed: int = INSTANCE_SEED,
    device: str = "cpu",
    **params,
) -> InstanceDiagnostics:
    """Compute full structural diagnostics for a CSP instance.

    Unified interface for all domains. Use domain-specific functions for
    more explicit parameter handling.

    Args:
        domain: One of 'nqueens', 'sat', 'gc', 'sudoku'
        n: Instance size parameter
        seed: Random seed for reproducibility (default: INSTANCE_SEED)
        device: Computation device (default: 'cpu')
        **params: Domain-specific parameters:
            - sat: alpha (clause-to-variable ratio, default 3.0)
            - gc: q (colors, default 3), p (edge probability, default 0.15)
            - sudoku: (no extra params)
            - nqueens: (no extra params)

    Returns:
        InstanceDiagnostics with all structural metrics

    Example:
        >>> diag = compute_diagnostics("sat", n=30, alpha=4.26)
        >>> print(f"ᾱ(β=1) = {diag.alpha_bar_by_beta[1.0]:.4f}")
    """
    if domain == "nqueens":
        nqueens_encoding = params.get("nqueens_encoding", None)
        return compute_diagnostics_nqueens(n, nqueens_encoding=nqueens_encoding, device=device)
    elif domain == "sat":
        alpha = float(params.get("alpha", 3.0))
        return compute_diagnostics_sat(n, alpha=alpha, seed=seed, device=device)
    elif domain == "gc":
        q = int(params.get("q", 3))
        p = float(params.get("p", 0.15))
        return compute_diagnostics_gc(n, q=q, p=p, seed=seed, device=device)
    elif domain == "sudoku":
        return compute_diagnostics_sudoku(n, seed=seed, device=device)
    else:
        raise ValueError(f"Unknown domain: {domain}. Use one of: nqueens, sat, gc, sudoku")


def compute_diagnostics_nqueens(
    n: int,
    *,
    nqueens_encoding: NQueensEncoding | None = None,
    device: str = "cpu",
) -> InstanceDiagnostics:
    """Compute diagnostics for N-Queens instance.

    Notes:
        The default encoding in `final/` is the cell-variable encoding (n^2 binary vars).
        You can request the row-variable encoding explicitly via `nqueens_encoding="row"`.
    """
    enc: NQueensEncoding = "cell" if nqueens_encoding is None else nqueens_encoding
    if enc not in ("row", "cell"):
        raise ValueError(f"Unknown nqueens_encoding={nqueens_encoding!r} (expected 'row' or 'cell')")

    if enc == "row":
        from nqueens.row_constraint_model import DirectNQueensRowModel

        model = DirectNQueensRowModel(n=int(n), device=device)
    else:
        from nqueens.constraint_model import DirectNQueensModel

        model = DirectNQueensModel(n=int(n), device=device)

    return _compute_from_model(model, "nqueens", int(n), {"nqueens_encoding": enc})


def compute_diagnostics_sat(
    n: int,
    alpha: float = 3.0,
    seed: int = INSTANCE_SEED,
    device: str = "cpu",
) -> InstanceDiagnostics:
    """Compute diagnostics for 3-SAT instance.

    Args:
        n: Number of variables
        alpha: Clause-to-variable ratio (m = alpha × n clauses)
        seed: Random seed for reproducibility
        device: Computation device
    """
    from sat3.instance_generator import generate_random_3sat
    from sat3.constraint_model import DirectSATModel

    instance = generate_random_3sat(n_vars=n, alpha=alpha, seed=seed)
    model = DirectSATModel(instance=instance, device=device)
    return _compute_from_model(model, "sat", n, {"alpha": alpha})


def compute_diagnostics_gc(
    n: int,
    q: int = 3,
    p: float = 0.15,
    seed: int = INSTANCE_SEED,
    device: str = "cpu",
) -> InstanceDiagnostics:
    """Compute diagnostics for Graph Coloring instance.

    Args:
        n: Number of vertices
        q: Number of colors
        p: Edge probability for Erdos-Renyi graph
        seed: Random seed for reproducibility
        device: Computation device
    """
    from dataclasses import replace
    from graph_coloring.graph_generator import generate_erdos_renyi_fixed_colors
    from graph_coloring.constraint_model import DirectGraphColoringModel

    # Match the overlap-matrix constructor used by `compute_alpha_bar_curve`.
    graph = generate_erdos_renyi_fixed_colors(n=int(n), p=float(p), n_colors=int(q), seed=int(seed))
    graph = replace(graph, n_colors=int(q))
    model = DirectGraphColoringModel(graph=graph, device=device)
    return _compute_from_model(model, "gc", n, {"q": q, "p": p})


def compute_diagnostics_sudoku(
    n: int,
    seed: int = INSTANCE_SEED,
    device: str = "cpu",
) -> InstanceDiagnostics:
    """Compute diagnostics for Sudoku instance.

    Args:
        n: Box size (grid is n² × n²)
            - n=2: 4×4 grid (toy)
            - n=3: 9×9 grid (standard Sudoku)
            - n=4: 16×16 grid (slow, ~minutes)
            - n≥5: Very slow (hours+), not recommended
        seed: Random seed for reproducibility
        device: Computation device

    Warning:
        Sudoku scales as O(n⁶) for constraint model construction.
    """
    from sudoku.instance_generator import generate_sudoku
    from sudoku.constraint_model import DirectSudokuModel

    if n > 4:
        grid_size = n * n
        n_cells = grid_size * grid_size
        warnings.warn(
            f"Sudoku n={n} creates a {grid_size}×{grid_size} grid with {n_cells:,} cells. "
            f"This will be very slow (O(n⁶) scaling). Consider n≤4 for diagnostics.",
            RuntimeWarning,
        )

    instance = generate_sudoku(n=n, n_givens=0, seed=seed)
    model = DirectSudokuModel(instance=instance, device=device)
    return _compute_from_model(model, "sudoku", n, {})


def _compute_from_model(
    model,
    domain: str,
    instance_size: int,
    instance_params: dict,
) -> InstanceDiagnostics:
    """Compute diagnostics from any constraint model."""
    # Get basic counts
    n_gibbs = model.n_visible
    m = model.total_constraints

    # Compute variable degrees
    degrees = model.compute_variable_degrees()
    delta_max = int(degrees.max().item()) if len(degrees) > 0 else 0
    delta_min = int(degrees.min().item()) if len(degrees) > 0 else 0
    delta_mean = float(degrees.float().mean().item()) if len(degrees) > 0 else 0.0

    # Compute overlap matrix B_ij
    B = model.compute_constraint_overlap_matrix()
    n_potts = B.shape[0]

    # Compute structural alpha metrics
    struct_metrics = compute_structural_alpha_metrics(B, m)

    # Compute overlap matrix statistics
    B_float = B.float()
    B_offdiag = B_float.clone()
    B_offdiag.fill_diagonal_(0.0)

    b_max = int(B_offdiag.max().item()) if B.numel() > 0 else 0
    b_nnz = int((B_offdiag > 0).sum().item())
    b_mean = float(B_offdiag[B_offdiag > 0].mean().item()) if b_nnz > 0 else 0.0

    # Compute Dobrushin proxy at multiple β values
    beta_values = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    alpha_bar_by_beta = {}
    for beta in beta_values:
        alpha_bar = compute_dobrushin_proxy(B, beta)
        alpha_bar_by_beta[beta] = alpha_bar

    # Find critical β* where ᾱ(β*) = 1 using bisection
    beta_critical = _find_critical_beta(B)

    # Get tau (signal density proxy) dynamically from domains.py
    tau = get_tau(domain, instance_size, **instance_params)

    # Compute beta_safe = C × τ
    beta_safe = C * tau

    return InstanceDiagnostics(
        domain=domain,
        instance_size=instance_size,
        instance_params=instance_params,
        n_gibbs_variables=n_gibbs,
        n_potts_variables=n_potts,
        n_constraints=m,
        delta_max=delta_max,
        delta_min=delta_min,
        delta_mean=delta_mean,
        alpha_struct=struct_metrics.alpha_struct,
        alpha_mass=struct_metrics.alpha_mass,
        delta_graph=struct_metrics.delta_graph,
        b_max=b_max,
        b_mean=b_mean,
        b_nnz=b_nnz,
        alpha_bar_by_beta=alpha_bar_by_beta,
        beta_critical=beta_critical,
        tau=tau,
        beta_safe=beta_safe,
    )


def _find_critical_beta(B: torch.Tensor) -> float | None:
    """Find critical β* where ᾱ(β*) = 1.

    Uses Brent's method to find the root of f(β) = ᾱ(β) - 1.

    Returns:
        β* such that ᾱ(β*) = 1, or None if no transition in [0.001, 100]
    """
    def f(beta: float) -> float:
        return compute_dobrushin_proxy(B, beta) - 1.0

    # Check boundary values
    alpha_low = compute_dobrushin_proxy(B, 0.001)
    alpha_high = compute_dobrushin_proxy(B, 100.0)

    # If both endpoints have same sign, no root in interval
    if alpha_low >= 1.0:
        return 0.001  # Always non-contractive (Regime II)
    if alpha_high < 1.0:
        return None  # Always contractive (Regime I) - unlikely for CSPs

    # Find root using Brent's method
    try:
        beta_star = brentq(f, 0.001, 100.0, xtol=1e-6)
        return float(beta_star)  # type: ignore[arg-type]  # scipy stubs issue
    except ValueError:
        return None


# =============================================================================
# FORMATTERS
# =============================================================================


def format_diagnostics(diag: InstanceDiagnostics) -> str:
    """Format diagnostics as human-readable string."""
    # Determine encoding type
    dims_differ = diag.n_gibbs_variables != diag.n_potts_variables

    lines = [
        f"{'=' * 60}",
        f"Instance Diagnostics: {diag.domain.upper()} (n={diag.instance_size})",
        f"{'=' * 60}",
        "",
        "Basic Structure:",
        f"  n_gibbs:           {diag.n_gibbs_variables:,}  (Gibbs sampling dimension)",
        f"  n_potts:           {diag.n_potts_variables:,}  (B_ij matrix dimension for ᾱ)",
        f"  m (constraints):   {diag.n_constraints:,}",
    ]

    if dims_differ:
        ratio = diag.n_gibbs_variables // diag.n_potts_variables if diag.n_potts_variables > 0 else 0
        lines.append(f"  encoding:          One-hot/Potts (n_gibbs = n_potts × {ratio})")
    else:
        lines.append("  encoding:          Binary (n_gibbs = n_potts)")

    if diag.instance_params:
        params_str = ", ".join(f"{k}={v}" for k, v in diag.instance_params.items())
        lines.append(f"  params:            {params_str}")

    lines.extend([
        "",
        "Variable Degrees (Δ_i = constraints incident to variable i):",
        f"  Δmax:              {diag.delta_max}",
        f"  Δmin:              {diag.delta_min}",
        f"  Δmean:             {diag.delta_mean:.2f}",
        "",
        "Structural Alpha Metrics:",
        f"  α_struct:          {diag.alpha_struct:.6f}  (normalized, always < 1)",
        f"  α_mass:            {diag.alpha_mass:.2f}  (max_i Σ_j B_ij)",
        f"  Δ_graph:           {diag.delta_graph}  (max interaction neighbors)",
        "",
        f"Overlap Matrix B_ij ({diag.n_potts_variables}×{diag.n_potts_variables}):",
        f"  B_max:             {diag.b_max}  (max off-diagonal B_ij)",
        f"  B_mean:            {diag.b_mean:.2f}  (mean of nonzero B_ij)",
        f"  B_nnz:             {diag.b_nnz:,}  (non-zero off-diagonal entries)",
        "",
        "Dobrushin Proxy ᾱ(β) = max_i Σ_{j≠i} tanh(β·B_ij):",
        f"  {'β':>6}  {'ᾱ(β)':>10}  {'Regime':>15}",
        f"  {'-' * 6}  {'-' * 10}  {'-' * 15}",
    ])

    for beta, alpha_bar in sorted(diag.alpha_bar_by_beta.items()):
        regime = "I (contractive)" if alpha_bar < 1.0 else "II (non-contr.)"
        lines.append(f"  {beta:>6.2f}  {alpha_bar:>10.4f}  {regime:>15}")

    lines.append("")
    if diag.beta_critical is not None:
        lines.append(f"  β* (critical):  {diag.beta_critical:.4f}  (where ᾱ(β*) = 1)")
        lines.append(f"  Use β < {diag.beta_critical:.4f} for Regime I (contractive)")
    else:
        lines.append("  β* (critical):  N/A (always in single regime)")

    lines.extend([
        "",
        "Adaptive Schedule Parameters:",
        f"  τ (tau):           {diag.tau:.4f}  (signal density proxy)",
        f"  β_safe:            {diag.beta_safe:.4f}  (= C × τ, cheap update threshold)",
        "",
        f"{'=' * 60}",
    ])

    return "\n".join(lines)


def format_diagnostics_csv(diag: InstanceDiagnostics) -> str:
    """Format diagnostics as CSV (header + row).

    Returns a string with two lines: header and values.
    """
    # Build header
    header = [
        "domain", "n", "n_gibbs", "n_potts", "n_constraints",
        "delta_max", "delta_min", "delta_mean",
        "alpha_struct", "alpha_mass", "delta_graph",
        "b_max", "b_mean", "b_nnz", "beta_critical",
        "tau", "beta_safe",
    ]
    # Add beta columns
    for beta in sorted(diag.alpha_bar_by_beta.keys()):
        header.append(f"alpha_bar_beta{beta}")

    # Build values
    beta_crit_str = f"{diag.beta_critical:.6f}" if diag.beta_critical is not None else ""
    values = [
        diag.domain,
        str(diag.instance_size),
        str(diag.n_gibbs_variables),
        str(diag.n_potts_variables),
        str(diag.n_constraints),
        str(diag.delta_max),
        str(diag.delta_min),
        f"{diag.delta_mean:.2f}",
        f"{diag.alpha_struct:.6f}",
        f"{diag.alpha_mass:.2f}",
        str(diag.delta_graph),
        str(diag.b_max),
        f"{diag.b_mean:.2f}",
        str(diag.b_nnz),
        beta_crit_str,
        f"{diag.tau:.4f}",
        f"{diag.beta_safe:.4f}",
    ]
    for beta in sorted(diag.alpha_bar_by_beta.keys()):
        values.append(f"{diag.alpha_bar_by_beta[beta]:.4f}")

    return ",".join(header) + "\n" + ",".join(values)
