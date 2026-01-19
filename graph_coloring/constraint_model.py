"""Constraint model for Graph Coloring experiments.

Encodes the graph coloring constraint:
For each edge (u, v) and each color c, it's a violation if both u and v have color c.
"""

from __future__ import annotations

import torch

from graph_coloring.graph_generator import GraphInstance
from shared.base_constraint_model import BaseConstraintModel


class DirectGraphColoringModel(BaseConstraintModel):
    """Direct constraint energy model for graph coloring.

    Uses a simple energy function: E = penalty_strength * count(violations)

    Each constraint corresponds to an (edge, color) pair:
    - For edge (u, v) and color c: violation if both vertices have color c
    - Total constraints: |E| × k (edges × colors)
    """

    def __init__(
        self,
        graph: GraphInstance,
        device: str | None = None,
        penalty_strength: float = 10.0,
    ):
        """Initialize direct constraint model.

        Args:
            graph: Graph instance with edges and chromatic number
            device: Computation device (auto-detect if None)
            penalty_strength: Energy penalty per violation
        """
        self.graph = graph
        self.n_vertices = graph.n_vertices
        self.n_colors = graph.n_colors
        self.n_visible = graph.n_vertices * graph.n_colors  # One-hot encoding
        if device is None:
            from shared.device_manager import get_default_device
            self.device = get_default_device()
        else:
            self.device = torch.device(device)
        self.penalty_strength = penalty_strength

        # Build constraint pairs
        # For each edge (u, v) and each color c:
        # idx1 = u * n_colors + c (vertex u has color c)
        # idx2 = v * n_colors + c (vertex v has color c)
        self.constraint_pairs = []
        vertex_to_constraints: list[list[int]] = [[] for _ in range(self.n_vertices)]

        for u, v in graph.edges:
            for c in range(graph.n_colors):
                idx1 = u * graph.n_colors + c
                idx2 = v * graph.n_colors + c
                constraint_idx = len(self.constraint_pairs)
                self.constraint_pairs.append((idx1, idx2))
                vertex_to_constraints[u].append(constraint_idx)
                vertex_to_constraints[v].append(constraint_idx)

        # Convert to tensors for efficient indexing
        if self.constraint_pairs:
            pairs = torch.tensor(self.constraint_pairs, device=self.device)
            self.idx1 = pairs[:, 0]
            self.idx2 = pairs[:, 1]
        else:
            # Handle empty graph (no edges)
            self.idx1 = torch.tensor([], dtype=torch.long, device=self.device)
            self.idx2 = torch.tensor([], dtype=torch.long, device=self.device)

        self.total_constraints = len(self.constraint_pairs)
        self.sampled_indices = None  # For stochastic sampling
        self.scale_factor = 1.0
        self.constraint_checks = 0
        self._sampled_indices_are_incident = False

        # Precompute per-vertex incident constraint indices for fast random-scan chains.
        # Store as one flat tensor + Python offsets to avoid per-call tensor allocations.
        incident_flat: list[int] = []
        incident_offsets: list[int] = [0]
        for constraints in vertex_to_constraints:
            incident_flat.extend(constraints)
            incident_offsets.append(len(incident_flat))

        self._incident_offsets = incident_offsets
        self._incident_flat = torch.tensor(incident_flat, dtype=torch.long, device=self.device)
        self._variable_degrees = torch.tensor(
            [incident_offsets[i + 1] - incident_offsets[i] for i in range(self.n_vertices)],
            dtype=torch.long,
            device=self.device,
        )

        # Pre-allocated buffer for compute_local_energy() to avoid per-call allocations.
        # Will be lazily resized if batch_size changes.
        self._local_energy_buffer: torch.Tensor | None = None
        self._local_energy_buffer_batch_size: int = 0

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        """Compute energy as scaled count of violated constraints.

        Args:
            v: Binary coloring tensor (batch, n_vertices * n_colors)
                One-hot encoded: position v*k + c = 1 if vertex v has color c

        Returns:
            Energy tensor (batch,)
        """
        if self.total_constraints == 0:
            return torch.zeros(v.shape[0], device=self.device)

        if self.sampled_indices is not None:
            # Stochastic: evaluate sampled constraints only
            idx1 = self.idx1[self.sampled_indices]
            idx2 = self.idx2[self.sampled_indices]
        else:
            idx1 = self.idx1
            idx2 = self.idx2

        # Track constraint checks for efficiency analysis
        self._count_constraints(len(idx1) * v.shape[0])

        # Ensure input is on the correct device
        v = v.to(self.device)

        # Count violations: both v[idx1] and v[idx2] are 1
        v1 = v[:, idx1]  # (batch, k)
        v2 = v[:, idx2]  # (batch, k)
        violations = (v1 * v2).sum(dim=1)  # (batch,)

        # Scale up for unbiased estimate
        energy = self.penalty_strength * violations * self.scale_factor

        return energy

    def compute_variable_degrees(self) -> torch.Tensor:
        """Compute Δ_i: number of constraints incident to each variable (vertex).

        For graph coloring, a constraint is an (edge, color) pair.
        Variable i is involved in a constraint if i is an endpoint of the edge.
        Δ_i = degree(i) × n_colors

        Returns:
            Tensor of shape (n_vertices,) with Δ_i for each vertex
        """
        return self._variable_degrees

    def compute_constraint_overlap_matrix(self) -> torch.Tensor:
        """Compute B_ij: number of constraints involving both variables i and j.

        For graph coloring:
        - If (i,j) is an edge: B_ij = n_colors (one constraint per color)
        - If (i,j) is not an edge: B_ij = 0

        Returns:
            Tensor of shape (n_vertices, n_vertices) with B_ij values
        """
        B = torch.zeros((self.n_vertices, self.n_vertices), dtype=torch.long, device=self.device)
        if not self.graph.edges:
            return B

        edges = torch.tensor(self.graph.edges, dtype=torch.long, device=self.device)
        u = edges[:, 0]
        v = edges[:, 1]
        B[u, v] = self.n_colors
        B[v, u] = self.n_colors
        return B

    def get_incident_constraints(self, vertex_idx: int) -> torch.Tensor:
        """Get indices of constraints incident to a specific vertex.

        Args:
            vertex_idx: Index of the vertex

        Returns:
            Tensor of constraint indices (into constraint_pairs)
        """
        start = self._incident_offsets[vertex_idx]
        end = self._incident_offsets[vertex_idx + 1]
        return self._incident_flat[start:end]

    def set_incident_sampled_indices(self, sampled_indices: torch.Tensor | None) -> None:
        """Mark that `sampled_indices` already contains only incident constraints.

        This allows `compute_local_energy()` to avoid a costly `torch.isin` filter
        during random-scan chains where we explicitly sample from incident sets.
        """
        self._sampled_indices_are_incident = sampled_indices is not None

    def _get_local_energy_buffer(self, batch_size: int) -> torch.Tensor:
        """Get or create a pre-allocated buffer for local energy computation."""
        if self._local_energy_buffer is None or self._local_energy_buffer_batch_size < batch_size:
            self._local_energy_buffer = torch.zeros(
                batch_size, self.n_colors, device=self.device
            )
            self._local_energy_buffer_batch_size = batch_size
        # Zero out and return the appropriate slice
        buf = self._local_energy_buffer[:batch_size]
        buf.zero_()
        return buf

    def compute_local_energy(
        self, v: torch.Tensor, vertex_idx: int
    ) -> torch.Tensor:
        """Compute local energy E_i(d; x_{-i}) for all candidate colors d.

        This computes the energy contribution from constraints incident to
        vertex_idx, for each possible color assignment to that vertex.

        Args:
            v: Current state tensor (batch, n_vertices * n_colors)
            vertex_idx: Index of the vertex to compute local energy for

        Returns:
            Tensor of shape (batch, n_colors) with E_i(d; x_{-i}) for each color d
        """
        batch_size = v.shape[0]
        local_energies = self._get_local_energy_buffer(batch_size)

        # Get constraints incident to this vertex
        incident_indices = self.get_incident_constraints(vertex_idx)

        if incident_indices.numel() == 0:
            return local_energies

        # Apply sampling if active
        if self.sampled_indices is not None:
            if self._sampled_indices_are_incident:
                incident_indices = self.sampled_indices
            else:
                # Restrict to sampled constraints while preserving multiplicity
                # (important when sampling with replacement).
                mask = torch.isin(self.sampled_indices, incident_indices)
                incident_indices = self.sampled_indices[mask]
                if incident_indices.numel() == 0:
                    return local_energies

        idx1 = self.idx1[incident_indices]
        idx2 = self.idx2[incident_indices]

        # Track constraint checks: each incident constraint evaluated once per sample.
        self._count_constraints(int(incident_indices.numel()) * batch_size)

        if v.device != self.device:
            v = v.to(self.device)

        # Each constraint corresponds to one (edge, color) pair. For a fixed vertex,
        # only the constraints matching the candidate color can be violated. We can
        # therefore accumulate, per color, the neighbor's one-hot value for that color.
        vertex_is_idx1 = (idx1 // self.n_colors) == int(vertex_idx)
        vertex_side = torch.where(vertex_is_idx1, idx1, idx2)
        neighbor_side = torch.where(vertex_is_idx1, idx2, idx1)

        colors = torch.remainder(vertex_side, self.n_colors).long()  # (n_incident,)
        neighbor_vals = v[:, neighbor_side]  # (batch, n_incident)

        color_index = colors.unsqueeze(0).expand(batch_size, -1)
        local_energies.scatter_add_(1, color_index, neighbor_vals)
        local_energies.mul_(float(self.scale_factor))
        return local_energies


def count_conflicts(
    coloring: torch.Tensor,
    graph: GraphInstance,
) -> torch.Tensor:
    """Count graph coloring conflicts for a batch of colorings.

    Args:
        coloring: Binary tensor (batch, n_vertices * n_colors), one-hot encoded
        graph: Graph instance with edges

    Returns:
        Tensor of shape (batch,) with conflict counts per sample
    """
    if not graph.edges:
        return torch.zeros(coloring.shape[0], device=coloring.device)

    n_colors = graph.n_colors
    batch_size = coloring.shape[0]
    device = coloring.device

    # Decode colors for each vertex
    # Reshape to (batch, n_vertices, n_colors) then argmax
    coloring_3d = coloring.view(batch_size, graph.n_vertices, n_colors)
    vertex_colors = coloring_3d.argmax(dim=2)  # (batch, n_vertices)

    # Vectorized conflict counting - convert edges to tensors for batch indexing
    edges = list(graph.edges)
    u_nodes = torch.tensor([e[0] for e in edges], dtype=torch.long, device=device)
    v_nodes = torch.tensor([e[1] for e in edges], dtype=torch.long, device=device)

    # Batch comparison: (batch, n_edges) boolean tensor
    same_color = vertex_colors[:, u_nodes] == vertex_colors[:, v_nodes]

    # Sum conflicts per sample
    conflicts = same_color.float().sum(dim=1)

    return conflicts


def is_valid_coloring(
    coloring: torch.Tensor,
    graph: GraphInstance,
) -> torch.Tensor:
    """Check if colorings are valid (no conflicts).

    Args:
        coloring: Binary tensor (batch, n_vertices * n_colors), one-hot encoded
        graph: Graph instance

    Returns:
        Boolean tensor of shape (batch,)
    """
    conflicts = count_conflicts(coloring, graph)
    return conflicts == 0


def decode_coloring(
    coloring: torch.Tensor,
    n_vertices: int,
    n_colors: int,
) -> torch.Tensor:
    """Decode one-hot coloring to color assignments.

    Args:
        coloring: Binary tensor (batch, n_vertices * n_colors)
        n_vertices: Number of vertices
        n_colors: Number of colors

    Returns:
        Integer tensor (batch, n_vertices) with color assignments
    """
    batch_size = coloring.shape[0]
    coloring_3d = coloring.view(batch_size, n_vertices, n_colors)
    return coloring_3d.argmax(dim=2)
