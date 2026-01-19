"""Graph generation for Graph Coloring experiments.

Supports multiple graph types from Oarga & Du (NeurIPS 2025):
- Erdos-Renyi: Random edges with probability p
- Holme-Kim: Preferential attachment with clustering
- Regular Expander: Random regular graph
- Paley: Quadratic residue graph (prime n only)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal


@dataclass
class GraphInstance:
    """A graph instance for coloring experiments.

    Attributes:
        n_vertices: Number of vertices in the graph
        edges: List of (u, v) edge pairs (undirected)
        n_colors: Upper bound on chromatic number (greedy coloring result).
            NOTE: This is an upper bound, not the exact chromatic number χ(G).
            The true chromatic number may be smaller. For benchmark purposes,
            using the greedy bound ensures a valid k-coloring always exists.
        graph_type: Type of graph (erdos_renyi, holme_kim, etc.)
        seed: Random seed used for generation (for reproducibility)
    """

    n_vertices: int
    edges: list[tuple[int, int]]  # List of (u, v) pairs
    n_colors: int  # Upper bound on chromatic number (greedy)
    graph_type: str
    seed: int | None = None

    @property
    def n_edges(self) -> int:
        return len(self.edges)


def greedy_chromatic_number(edges: list[tuple[int, int]], n_vertices: int) -> int:
    """Compute upper bound on chromatic number using greedy coloring.

    Uses a simple greedy algorithm that processes vertices in order and assigns
    the smallest available color. This provides an upper bound on χ(G), not the
    exact chromatic number (which is NP-hard to compute).

    For most random graphs, the greedy bound is reasonably tight. Using this
    value as k ensures a valid k-coloring exists, which is important for
    benchmark fairness.

    Args:
        edges: List of (u, v) edge pairs
        n_vertices: Number of vertices

    Returns:
        Upper bound k such that graph is k-colorable (greedy result)
    """
    # Build adjacency list
    adj = [set() for _ in range(n_vertices)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    colors = [-1] * n_vertices

    for v in range(n_vertices):
        # Find colors used by neighbors
        neighbor_colors = {colors[u] for u in adj[v] if colors[u] != -1}

        # Assign smallest available color
        color = 0
        while color in neighbor_colors:
            color += 1
        colors[v] = color

    return max(colors) + 1 if colors else 1


def generate_erdos_renyi(
    n: int,
    p: float = 0.2,
    seed: int | None = None,
) -> GraphInstance:
    """Generate Erdos-Renyi random graph G(n, p).

    Each edge exists independently with probability p.

    Args:
        n: Number of vertices
        p: Edge probability (default 0.2)
        seed: Random seed for reproducibility

    Returns:
        GraphInstance with random edges
    """
    if seed is not None:
        random.seed(seed)

    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if random.random() < p:
                edges.append((i, j))

    n_colors = greedy_chromatic_number(edges, n)

    return GraphInstance(
        n_vertices=n,
        edges=edges,
        n_colors=n_colors,
        graph_type="erdos_renyi",
        seed=seed,
    )


def generate_erdos_renyi_fixed_colors(
    n: int,
    p: float,
    n_colors: int,
    seed: int | None = None,
) -> GraphInstance:
    """Generate Erdos-Renyi random graph G(n, p) with a fixed n_colors.

    This is a lightweight variant of :func:`generate_erdos_renyi` that skips the
    greedy coloring pass. It's useful when downstream code will override the
    number of colors anyway (e.g., for theory/overlap computations).
    """
    if seed is not None:
        random.seed(seed)

    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if random.random() < p:
                edges.append((i, j))

    return GraphInstance(
        n_vertices=n,
        edges=edges,
        n_colors=int(n_colors),
        graph_type="erdos_renyi",
        seed=seed,
    )


def generate_holme_kim(
    n: int,
    m: int = 2,
    p_triangle: float = 0.5,
    seed: int | None = None,
) -> GraphInstance:
    """Generate Holme-Kim graph with preferential attachment and clustering.

    Starts with a clique of m nodes, then adds nodes one by one:
    1. Connect to m existing nodes with preferential attachment
    2. With probability p_triangle, form triangle with last added neighbor

    Args:
        n: Number of vertices
        m: Number of edges per new node (default 2)
        p_triangle: Probability of triangle formation (default 0.5)
        seed: Random seed for reproducibility

    Returns:
        GraphInstance with preferential attachment structure
    """
    if seed is not None:
        random.seed(seed)

    if n < m + 1:
        m = n - 1

    # Start with clique of m+1 nodes
    edges = []
    for i in range(m + 1):
        for j in range(i + 1, m + 1):
            edges.append((i, j))

    # Track degree for preferential attachment
    degree = [m] * (m + 1)

    # Add remaining nodes
    for new_node in range(m + 1, n):
        degree.append(0)

        # Select m targets with preferential attachment
        targets = set()
        total_degree = sum(degree[:new_node])

        while len(targets) < min(m, new_node):
            r = random.random() * total_degree
            cumsum = 0
            for v in range(new_node):
                cumsum += degree[v]
                if cumsum >= r and v not in targets:
                    targets.add(v)
                    break

        # Connect to targets
        targets_list = list(targets)
        for target in targets_list:
            edges.append((new_node, target))
            degree[new_node] += 1
            degree[target] += 1

        # Triangle formation step
        if len(targets_list) >= 2 and random.random() < p_triangle:
            # Find neighbors of last target for potential triangle
            last_target = targets_list[-1]
            neighbors = set()
            for u, v in edges:
                if u == last_target and v < new_node:
                    neighbors.add(v)
                elif v == last_target and u < new_node:
                    neighbors.add(u)

            # Exclude already connected nodes
            candidates = neighbors - targets
            if candidates:
                triangle_target = random.choice(list(candidates))
                edges.append((new_node, triangle_target))
                degree[new_node] += 1
                degree[triangle_target] += 1

    n_colors = greedy_chromatic_number(edges, n)

    return GraphInstance(
        n_vertices=n,
        edges=edges,
        n_colors=n_colors,
        graph_type="holme_kim",
        seed=seed,
    )


def generate_regular_expander(
    n: int,
    degree: int = 3,
    seed: int | None = None,
) -> GraphInstance:
    """Generate random regular graph (approximate expander).

    Uses the pairing model: create degree stubs per node, randomly match them.

    Args:
        n: Number of vertices
        degree: Degree of each vertex (default 3)
        seed: Random seed for reproducibility

    Returns:
        GraphInstance with regular degree
    """
    if seed is not None:
        random.seed(seed)

    # Must have even total degree (n * degree must be even for valid pairing)
    # If n is odd, degree must be even. If n is even, any degree works.
    if (n * degree) % 2 != 0:
        # n must be odd and degree must be odd for product to be odd
        # Make degree even by incrementing (prefer higher connectivity)
        degree = degree + 1

    # Ensure minimum degree
    if degree < 1:
        degree = 2

    max_attempts = 100
    for attempt in range(max_attempts):
        # Create stubs
        stubs = []
        for v in range(n):
            stubs.extend([v] * degree)

        random.shuffle(stubs)

        # Pair stubs
        edges_set = set()
        valid = True

        for i in range(0, len(stubs), 2):
            if i + 1 >= len(stubs):
                break
            u, v = stubs[i], stubs[i + 1]

            # No self-loops or multi-edges
            if u == v:
                valid = False
                break
            edge = (min(u, v), max(u, v))
            if edge in edges_set:
                valid = False
                break
            edges_set.add(edge)

        if valid:
            edges = list(edges_set)
            n_colors = greedy_chromatic_number(edges, n)
            return GraphInstance(
                n_vertices=n,
                edges=edges,
                n_colors=n_colors,
                graph_type="regular_expander",
                seed=seed,
            )

    # Fallback: use simple approach with possible degree variance
    edges_set = set()
    adj_count = [0] * n

    vertices = list(range(n))
    random.shuffle(vertices)

    for v in vertices:
        while adj_count[v] < degree:
            candidates = [u for u in range(n) if u != v and adj_count[u] < degree]
            if not candidates:
                break
            u = random.choice(candidates)
            edge = (min(u, v), max(u, v))
            if edge not in edges_set:
                edges_set.add(edge)
                adj_count[u] += 1
                adj_count[v] += 1

    edges = list(edges_set)
    n_colors = greedy_chromatic_number(edges, n)

    return GraphInstance(
        n_vertices=n,
        edges=edges,
        n_colors=n_colors,
        graph_type="regular_expander",
        seed=seed,
    )


def is_prime(n: int) -> bool:
    """Check if n is prime."""
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for i in range(3, int(math.sqrt(n)) + 1, 2):
        if n % i == 0:
            return False
    return True


def quadratic_residues(p: int) -> set[int]:
    """Compute quadratic residues modulo prime p."""
    return {(x * x) % p for x in range(1, p)}


def next_prime(n: int) -> int:
    """Find smallest prime >= n."""
    while not is_prime(n):
        n += 1
    return n


def generate_paley(
    n: int,
    seed: int | None = None,
) -> GraphInstance:
    """Generate Paley graph.

    Vertices are elements of Z_p where p is prime and p ≡ 1 (mod 4).
    Edge (i, j) exists iff (i - j) is a quadratic residue mod p.

    Args:
        n: Target number of vertices (will use nearest valid prime)
        seed: Random seed (not used, graph is deterministic)

    Returns:
        GraphInstance with Paley structure
    """
    # Find prime p ≡ 1 (mod 4) closest to n
    p = n
    while not (is_prime(p) and p % 4 == 1):
        p += 1
        if p > n * 2:  # Safety bound
            # Fall back to p ≡ 1 (mod 4) primes
            p = 5  # First valid: 5, 13, 17, 29, 37, 41, ...
            while p < n:
                p += 4
                while not is_prime(p):
                    p += 4

    # Compute quadratic residues
    qr = quadratic_residues(p)

    # Create edges
    edges = []
    for i in range(p):
        for j in range(i + 1, p):
            diff = (i - j) % p
            if diff in qr:
                edges.append((i, j))

    n_colors = greedy_chromatic_number(edges, p)

    return GraphInstance(
        n_vertices=p,
        edges=edges,
        n_colors=n_colors,
        graph_type="paley",
        seed=seed,
    )


def generate_planted_colorable(
    n: int,
    q: int = 3,
    edge_density: float = 0.5,
    seed: int | None = None,
) -> GraphInstance:
    """Generate a graph with planted q-coloring.

    Creates a graph that is guaranteed to be q-colorable by construction.
    This is useful for benchmarking since the chromatic number is known exactly.

    Algorithm:
    1. Randomly assign each vertex to one of q color classes
    2. For each pair of vertices in DIFFERENT color classes,
       add an edge with probability edge_density
    3. Never add edges within the same color class (guarantees q-colorability)

    Practical note (hardness depends on solver):
    - Very dense planted graphs can be *easy* for local search / annealing because
      local energy signals are strong and quickly guide vertices to compatible colors.
    - The more challenging regime is often at lower edge_density (sparser graphs),
      where local signals are weaker and annealing needs sufficient β / sweeps.

    Args:
        n: Number of vertices
        q: Number of colors (chromatic number upper bound, typically exact)
        edge_density: Probability of edge between vertices in different classes
                     (0.5 = half of possible inter-class edges exist)
        seed: Random seed for reproducibility

    Returns:
        GraphInstance with planted q-coloring structure.
        The n_colors field is set to q (the planted chromatic number).
    """
    if seed is not None:
        random.seed(seed)

    if q < 2:
        raise ValueError(f"q must be at least 2, got {q}")
    if not 0 < edge_density <= 1:
        raise ValueError(f"edge_density must be in (0, 1], got {edge_density}")

    # Step 1: Randomly assign vertices to color classes
    color_assignment = [random.randint(0, q - 1) for _ in range(n)]

    # Step 2: Add edges between vertices in different color classes
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            # Only add edge if vertices are in DIFFERENT color classes
            if color_assignment[i] != color_assignment[j]:
                if random.random() < edge_density:
                    edges.append((i, j))

    return GraphInstance(
        n_vertices=n,
        edges=edges,
        n_colors=q,  # Planted chromatic number
        graph_type="planted_colorable",
        seed=seed,
    )


GraphType = Literal["erdos_renyi", "holme_kim", "regular_expander", "paley", "planted_colorable"]


def generate_graph(
    graph_type: GraphType,
    n_vertices: int,
    seed: int | None = None,
    **kwargs,
) -> GraphInstance:
    """Generate graph of specified type.

    Args:
        graph_type: Type of graph to generate
        n_vertices: Number of vertices
        seed: Random seed
        **kwargs: Type-specific parameters

    Returns:
        GraphInstance
    """
    generators = {
        "erdos_renyi": generate_erdos_renyi,
        "holme_kim": generate_holme_kim,
        "regular_expander": generate_regular_expander,
        "paley": generate_paley,
        "planted_colorable": generate_planted_colorable,
    }

    if graph_type not in generators:
        raise ValueError(f"Unknown graph type: {graph_type}")

    return generators[graph_type](n_vertices, seed=seed, **kwargs)
