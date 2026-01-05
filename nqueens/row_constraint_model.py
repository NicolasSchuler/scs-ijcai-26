"""Constraint model for N-Queens in row-variable (one-hot) form.

This representation matches the paper's product state space:
  - Variables i are rows (i in {0..n-1})
  - Domain D_i are columns (size n)
  - A state is one-hot per row (exactly one queen per row by construction)

Constraints are pairwise between rows:
  - Same column: (row r1 picks c) and (row r2 picks c)
  - Same diagonal: |c1 - c2| == |r1 - r2|

We encode constraints as "not-both" pairs between one-hot positions, similar to
graph coloring and Sudoku encodings in this repo.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from shared.base_constraint_model import BaseConstraintModel


class DirectNQueensRowModel(BaseConstraintModel):
    """Direct constraint energy model for N-Queens with row variables."""

    def __init__(
        self,
        n: int,
        device: str | None = None,
        penalty_strength: float = 10.0,
    ):
        self.n = int(n)
        self.n_rows = int(n)
        self.n_cols = int(n)
        self.n_visible = self.n_rows * self.n_cols  # One-hot per row
        if device is None:
            from shared.device_manager import get_default_device

            self.device = get_default_device()
        else:
            self.device = torch.device(device)
        self.penalty_strength = float(penalty_strength)

        constraint_pairs: list[tuple[int, int]] = []
        row_to_constraints: list[list[int]] = [[] for _ in range(self.n_rows)]

        # For each row pair (r1 < r2), add forbidden column-pairs.
        for r1 in range(self.n_rows):
            for r2 in range(r1 + 1, self.n_rows):
                delta = r2 - r1

                # Same column conflicts: c1 == c2
                for c in range(self.n_cols):
                    pos1 = r1 * self.n_cols + c
                    pos2 = r2 * self.n_cols + c
                    idx = len(constraint_pairs)
                    constraint_pairs.append((pos1, pos2))
                    row_to_constraints[r1].append(idx)
                    row_to_constraints[r2].append(idx)

                # Diagonal conflicts: c2 == c1 ± delta
                for c1 in range(self.n_cols):
                    c2 = c1 + delta
                    if c2 < self.n_cols:
                        pos1 = r1 * self.n_cols + c1
                        pos2 = r2 * self.n_cols + c2
                        idx = len(constraint_pairs)
                        constraint_pairs.append((pos1, pos2))
                        row_to_constraints[r1].append(idx)
                        row_to_constraints[r2].append(idx)
                    c2 = c1 - delta
                    if c2 >= 0:
                        pos1 = r1 * self.n_cols + c1
                        pos2 = r2 * self.n_cols + c2
                        idx = len(constraint_pairs)
                        constraint_pairs.append((pos1, pos2))
                        row_to_constraints[r1].append(idx)
                        row_to_constraints[r2].append(idx)

        self.constraint_pairs = constraint_pairs
        if constraint_pairs:
            pairs = torch.tensor(constraint_pairs, dtype=torch.long, device=self.device)
            self.idx1 = pairs[:, 0]
            self.idx2 = pairs[:, 1]
        else:
            self.idx1 = torch.tensor([], dtype=torch.long, device=self.device)
            self.idx2 = torch.tensor([], dtype=torch.long, device=self.device)

        self.total_constraints = int(len(constraint_pairs))
        self.sampled_indices = None
        self.scale_factor = 1.0
        self.constraint_checks = 0

        # Precompute incident constraints (flat+offsets) for fast local energies.
        incident_flat: list[int] = []
        incident_offsets: list[int] = [0]
        for constraints in row_to_constraints:
            incident_flat.extend(constraints)
            incident_offsets.append(len(incident_flat))
        self._incident_offsets = incident_offsets
        self._incident_flat = torch.tensor(incident_flat, dtype=torch.long, device=self.device)
        self._variable_degrees = torch.tensor(
            [incident_offsets[i + 1] - incident_offsets[i] for i in range(self.n_rows)],
            dtype=torch.long,
            device=self.device,
        )

        # Optimization hint: when sampled_indices are set by incident sampling logic,
        # they already refer to constraints incident to the queried row.
        self._sampled_indices_are_incident = False

        # Pre-allocated buffer for compute_local_energy() to avoid per-call allocations.
        # Will be lazily resized if batch_size changes.
        self._local_energy_buffer: torch.Tensor | None = None
        self._local_energy_buffer_batch_size: int = 0

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        if self.total_constraints == 0:
            return torch.zeros(v.shape[0], device=self.device)

        v = v.to(self.device)

        if self.sampled_indices is None:
            # Exact energy without materializing v[:, idx] for all constraints.
            # Decode per-row chosen columns and count attacking pairs via histograms.
            batch_size = int(v.shape[0])
            self._count_constraints(int(self.total_constraints) * batch_size)

            cols = v.view(batch_size, self.n_rows, self.n_cols).argmax(dim=2)  # (batch, n)
            rows = torch.arange(self.n_rows, device=self.device).unsqueeze(0)  # (1, n)
            diag1 = rows - cols + (self.n_cols - 1)  # (batch, n) in [0, 2n-2]
            diag2 = rows + cols  # (batch, n) in [0, 2n-2]

            col_counts = F.one_hot(cols, num_classes=self.n_cols).sum(dim=1)
            diag_bins = 2 * self.n_cols - 1
            d1_counts = F.one_hot(diag1, num_classes=diag_bins).sum(dim=1)
            d2_counts = F.one_hot(diag2, num_classes=diag_bins).sum(dim=1)

            def pairs_from_counts(counts: torch.Tensor) -> torch.Tensor:
                return (counts * (counts - 1) // 2).sum(dim=1)

            violations = pairs_from_counts(col_counts) + pairs_from_counts(d1_counts) + pairs_from_counts(d2_counts)
            return float(self.penalty_strength) * violations.to(torch.float32)

        if self.sampled_indices is not None:
            idx1 = self.idx1[self.sampled_indices]
            idx2 = self.idx2[self.sampled_indices]
        else:
            idx1 = self.idx1
            idx2 = self.idx2

        self._count_constraints(int(idx1.numel()) * int(v.shape[0]))
        violations = (v[:, idx1] * v[:, idx2]).sum(dim=1)
        return self.penalty_strength * violations * float(self.scale_factor)

    def reset_sampling(self) -> None:
        super().reset_sampling()
        self._sampled_indices_are_incident = False

    def compute_variable_degrees(self) -> torch.Tensor:
        return self._variable_degrees

    def compute_constraint_overlap_matrix(self) -> torch.Tensor:
        """Return B_{ij} (#constraints involving both rows i and j)."""
        n = self.n_rows
        B = torch.zeros((n, n), dtype=torch.long, device=self.device)
        if n <= 1:
            return B
        for i in range(n):
            for j in range(i + 1, n):
                delta = j - i
                # For a fixed row pair with separation delta:
                # same-column constraints: n
                # diagonal constraints: 2*(n - delta)
                B_ij = self.n_cols + 2 * (self.n_cols - delta)
                B[i, j] = B_ij
                B[j, i] = B_ij
        return B

    def get_incident_constraints(self, row_idx: int) -> torch.Tensor:
        start = self._incident_offsets[int(row_idx)]
        end = self._incident_offsets[int(row_idx) + 1]
        return self._incident_flat[start:end]

    def set_incident_sampled_indices(self, sampled_indices: torch.Tensor | None) -> None:
        """Set sampled indices known to be incident to the next queried row."""
        self._sampled_indices_are_incident = sampled_indices is not None

    def _get_local_energy_buffer(self, batch_size: int) -> torch.Tensor:
        """Get or create a pre-allocated buffer for local energy computation."""
        if self._local_energy_buffer is None or self._local_energy_buffer_batch_size < batch_size:
            self._local_energy_buffer = torch.zeros(
                batch_size, self.n_cols, device=self.device
            )
            self._local_energy_buffer_batch_size = batch_size
        # Zero out and return the appropriate slice
        buf = self._local_energy_buffer[:batch_size]
        buf.zero_()
        return buf

    def compute_local_energy(self, v: torch.Tensor, row_idx: int) -> torch.Tensor:
        """Return local energy for all candidate columns in row row_idx.

        Output shape: (batch, n_cols); values are scaled violation counts (scale_factor applied).
        """
        batch_size = int(v.shape[0])
        local_energies = self._get_local_energy_buffer(batch_size)

        if self.total_constraints == 0:
            return local_energies

        if self.sampled_indices is not None and self._sampled_indices_are_incident:
            incident_indices = self.sampled_indices
        else:
            incident_indices = self.get_incident_constraints(row_idx)
            if incident_indices.numel() == 0:
                return local_energies
            if self.sampled_indices is not None:
                mask = torch.isin(self.sampled_indices, incident_indices)
                incident_indices = self.sampled_indices[mask]
                if incident_indices.numel() == 0:
                    return local_energies

        idx1 = self.idx1[incident_indices]
        idx2 = self.idx2[incident_indices]

        # Track constraint checks: each sampled incident constraint evaluated once per sample.
        self._count_constraints(int(incident_indices.numel()) * batch_size)

        v = v.to(self.device)

        row_is_idx1 = (idx1 // self.n_cols) == int(row_idx)
        row_side = torch.where(row_is_idx1, idx1, idx2)
        other_side = torch.where(row_is_idx1, idx2, idx1)

        cols = torch.remainder(row_side, self.n_cols).long()  # (n_incident,)
        other_vals = v[:, other_side]  # (batch, n_incident)

        col_index = cols.unsqueeze(0).expand(batch_size, -1)
        local_energies.scatter_add_(1, col_index, other_vals)
        local_energies.mul_(float(self.scale_factor))
        return local_energies


def init_random_row_one_hot(
    n_particles: int,
    n: int,
    device: str,
) -> torch.Tensor:
    """Initialize one-hot per row with uniformly random columns."""
    device_obj = torch.device(device)
    n_particles = int(n_particles)
    n = int(n)
    state = torch.zeros((n_particles, n * n), dtype=torch.float32, device=device_obj)
    cols = torch.randint(0, n, (n_particles, n), device=device_obj)
    rows = torch.arange(n, device=device_obj).unsqueeze(0).expand(n_particles, -1)
    flat = rows * n + cols
    state.scatter_(1, flat, 1.0)
    return state


def count_row_violations(state: torch.Tensor, n: int) -> torch.Tensor:
    """Count N-Queens violations for row-variable one-hot states."""
    batch_size = int(state.shape[0])
    device = state.device
    cols = state.view(batch_size, n, n).argmax(dim=2)
    rows = torch.arange(n, device=device).unsqueeze(0)
    diag1 = rows - cols + (n - 1)
    diag2 = rows + cols

    col_counts = F.one_hot(cols, num_classes=n).sum(dim=1)
    diag_bins = 2 * n - 1
    d1_counts = F.one_hot(diag1, num_classes=diag_bins).sum(dim=1)
    d2_counts = F.one_hot(diag2, num_classes=diag_bins).sum(dim=1)

    def pairs_from_counts(counts: torch.Tensor) -> torch.Tensor:
        return (counts * (counts - 1) // 2).sum(dim=1)

    return pairs_from_counts(col_counts) + pairs_from_counts(d1_counts) + pairs_from_counts(d2_counts)


def is_valid_solution_row(state: torch.Tensor, n: int) -> torch.Tensor:
    """Check if row-variable one-hot states are valid N-Queens solutions."""
    return count_row_violations(state, n) == 0
