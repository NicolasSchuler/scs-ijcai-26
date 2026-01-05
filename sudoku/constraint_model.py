"""Constraint model for Sudoku experiments.

Encodes the Sudoku all-different constraints as pairwise constraints:
For each pair of cells (c1, c2) in the same row/col/box and each value v,
the constraint is violated if both c1 and c2 have value v.

This is similar to Graph Coloring edge constraints.
"""

from __future__ import annotations

import torch

from shared.base_constraint_model import BaseConstraintModel
from sudoku.instance_generator import SudokuInstance


class DirectSudokuModel(BaseConstraintModel):
    """Direct constraint energy model for Sudoku.

    Uses a simple energy function: E = penalty_strength * count(violated_constraints)

    A constraint is violated when two cells in the same row/col/box have the same value.

    Encoding: One-hot representation
    - n_visible = n_cells × n_values = n⁴ × n² = n⁶
    - Cell (r, c) with value v → index (r * grid_size + c) * n_values + (v - 1)
    """

    def __init__(
        self,
        instance: SudokuInstance,
        device: str | None = None,
        penalty_strength: float = 10.0,
    ):
        """Initialize direct constraint model.

        Args:
            instance: Sudoku instance with grid size and givens
            device: Computation device (auto-detect if None)
            penalty_strength: Energy penalty per violated constraint
        """
        self.instance = instance
        self.n = instance.n
        self.grid_size = instance.grid_size
        self.n_cells = instance.n_cells
        self.n_values = instance.n_values
        self.n_visible = self.n_cells * self.n_values
        if device is None:
            from shared.device_manager import get_default_device
            self.device = get_default_device()
        else:
            self.device = torch.device(device)
        self.penalty_strength = penalty_strength

        # Precompute all cell pairs that share a row, column, or box.
        # Each pair (cell1, cell2) with cell1 < cell2 appears exactly once.
        cell_pairs: list[tuple[int, int]] = []

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                cell1 = r * self.grid_size + c

                # Same row (cells to the right)
                for c2 in range(c + 1, self.grid_size):
                    cell2 = r * self.grid_size + c2
                    cell_pairs.append((cell1, cell2))

                # Same column (cells below)
                for r2 in range(r + 1, self.grid_size):
                    cell2 = r2 * self.grid_size + c
                    cell_pairs.append((cell1, cell2))

                # Same box (cells not already counted)
                box_r = (r // self.n) * self.n
                box_c = (c // self.n) * self.n
                for dr in range(self.n):
                    for dc in range(self.n):
                        r2 = box_r + dr
                        c2 = box_c + dc
                        cell2 = r2 * self.grid_size + c2
                        # Only add if cell2 > cell1 and not same row/col
                        if cell2 > cell1 and r2 != r and c2 != c:
                            cell_pairs.append((cell1, cell2))

        self.n_pairs = len(cell_pairs)

        # Build constraint pairs in the same representation as graph coloring:
        # a constraint is a pair of one-hot indices (pos1, pos2) that cannot both be 1.
        #
        # For each (cell1, cell2) and each value v (0-indexed):
        #   pos1 = cell1 * n_values + v
        #   pos2 = cell2 * n_values + v
        self.constraint_pairs: list[tuple[int, int]] = []
        self._cell_to_constraints: list[list[int]] = [[] for _ in range(self.n_cells)]

        for cell1, cell2 in cell_pairs:
            for v in range(self.n_values):
                pos1 = cell1 * self.n_values + v
                pos2 = cell2 * self.n_values + v
                constraint_idx = len(self.constraint_pairs)
                self.constraint_pairs.append((pos1, pos2))
                self._cell_to_constraints[cell1].append(constraint_idx)
                self._cell_to_constraints[cell2].append(constraint_idx)

        if self.constraint_pairs:
            pairs_tensor = torch.tensor(
                self.constraint_pairs, dtype=torch.long, device=self.device
            )
            self.idx1 = pairs_tensor[:, 0]
            self.idx2 = pairs_tensor[:, 1]
        else:
            self.idx1 = torch.tensor([], dtype=torch.long, device=self.device)
            self.idx2 = torch.tensor([], dtype=torch.long, device=self.device)

        self.total_constraints = len(self.constraint_pairs)
        self.sampled_indices = None
        self.scale_factor = 1.0
        self._sampled_indices_are_incident = False
        self.constraint_checks = 0

        # Precompute per-cell incident constraint indices for fast random-scan chains.
        # Store as one flat tensor + Python offsets to avoid per-call tensor allocations.
        incident_flat: list[int] = []
        incident_offsets: list[int] = [0]
        for constraints in self._cell_to_constraints:
            incident_flat.extend(constraints)
            incident_offsets.append(len(incident_flat))

        self._incident_offsets = incident_offsets
        self._incident_flat = torch.tensor(incident_flat, dtype=torch.long, device=self.device)
        self._variable_degrees = torch.tensor(
            [incident_offsets[i + 1] - incident_offsets[i] for i in range(self.n_cells)],
            dtype=torch.long,
            device=self.device,
        )

        # Pre-allocated buffer for compute_local_energy() to avoid per-call allocations.
        # Will be lazily resized if batch_size changes.
        self._local_energy_buffer: torch.Tensor | None = None
        self._local_energy_buffer_batch_size: int = 0

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        """Compute energy as scaled count of violated constraints.

        A constraint (cell1, cell2, value) is violated when both cells have that value.

        Args:
            v: One-hot grid tensor (batch, n_cells * n_values)
               Each cell has n_values consecutive bits, exactly one should be 1.

        Returns:
            Energy tensor (batch,)
        """
        if self.total_constraints == 0:
            return torch.zeros(v.shape[0], device=self.device)

        if self.sampled_indices is not None:
            idx1 = self.idx1[self.sampled_indices]
            idx2 = self.idx2[self.sampled_indices]
        else:
            idx1 = self.idx1
            idx2 = self.idx2

        # Track constraint checks for efficiency analysis
        self._count_constraints(len(idx1) * v.shape[0])

        v = v.to(self.device)
        v1 = v[:, idx1]
        v2 = v[:, idx2]
        violations = (v1 * v2).sum(dim=1)

        return self.penalty_strength * violations * self.scale_factor

    def compute_variable_degrees(self) -> torch.Tensor:
        """Compute Δ_i: number of constraints incident to each cell.

        For Sudoku, each constraint is a (cell1, cell2, value) triple encoded as a
        pair of one-hot indices. A cell participates in all constraints with its peers
        across all values, so Δ_i = (#peers of cell i) × n_values.
        """
        return self._variable_degrees

    def compute_constraint_overlap_matrix(self) -> torch.Tensor:
        """Compute B_ij: number of constraints involving both cells i and j.

        In this encoding, for any peer pair of cells (i, j) there are exactly
        n_values constraints (one per value), so B_ij ∈ {0, n_values}.
        """
        if self.total_constraints == 0:
            return torch.zeros((self.n_cells, self.n_cells), dtype=torch.long, device=self.device)

        cell1 = (self.idx1 // self.n_values).long()
        cell2 = (self.idx2 // self.n_values).long()

        # Count how many constraints connect each (cell1, cell2) pair.
        # Each peer pair appears once per value, so B_ij ∈ {0, n_values}.
        flat_size = int(self.n_cells) * int(self.n_cells)
        B_flat = torch.zeros(flat_size, dtype=torch.long, device=self.device)
        ones = torch.ones_like(cell1, dtype=torch.long)

        idx_flat = cell1 * int(self.n_cells) + cell2
        idx_flat_sym = cell2 * int(self.n_cells) + cell1

        B_flat.scatter_add_(0, idx_flat, ones)
        B_flat.scatter_add_(0, idx_flat_sym, ones)
        return B_flat.view(self.n_cells, self.n_cells)

    def get_incident_constraints(self, cell_idx: int) -> torch.Tensor:
        """Get indices of constraints incident to a specific cell."""
        start = self._incident_offsets[cell_idx]
        end = self._incident_offsets[cell_idx + 1]
        return self._incident_flat[start:end]

    def set_incident_sampled_indices(self, sampled_indices: torch.Tensor | None) -> None:
        """Mark that `sampled_indices` already contains only incident constraints."""
        self._sampled_indices_are_incident = sampled_indices is not None

    def _get_local_energy_buffer(self, batch_size: int) -> torch.Tensor:
        """Get or create a pre-allocated buffer for local energy computation."""
        if self._local_energy_buffer is None or self._local_energy_buffer_batch_size < batch_size:
            self._local_energy_buffer = torch.zeros(
                batch_size, self.n_values, device=self.device
            )
            self._local_energy_buffer_batch_size = batch_size
        # Zero out and return the appropriate slice
        buf = self._local_energy_buffer[:batch_size]
        buf.zero_()
        return buf

    def compute_local_energy(self, v: torch.Tensor, cell_idx: int) -> torch.Tensor:
        """Compute local energy E_i(d; x_{-i}) for all candidate values.

        Args:
            v: Current one-hot grid (batch, n_cells * n_values)
            cell_idx: Cell index in [0, n_cells)

        Returns:
            Tensor of shape (batch, n_values) with violation counts contributed by
            constraints incident to cell_idx, for each candidate value.
        """
        batch_size = v.shape[0]
        local_energies = self._get_local_energy_buffer(batch_size)

        incident_indices = self.get_incident_constraints(cell_idx)
        if incident_indices.numel() == 0:
            return local_energies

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

        cell_is_idx1 = (idx1 // self.n_values) == int(cell_idx)
        cell_side = torch.where(cell_is_idx1, idx1, idx2)
        peer_side = torch.where(cell_is_idx1, idx2, idx1)

        values = torch.remainder(cell_side, self.n_values).long()  # (n_incident,)
        peer_vals = v[:, peer_side]  # (batch, n_incident)

        value_index = values.unsqueeze(0).expand(batch_size, -1)
        local_energies.scatter_add_(1, value_index, peer_vals)
        local_energies.mul_(float(self.scale_factor))
        return local_energies


def count_violations(
    grid: torch.Tensor,
    instance: SudokuInstance,
) -> torch.Tensor:
    """Count constraint violations for a batch of grids.

    Args:
        grid: One-hot tensor (batch, n_cells * n_values)
        instance: Sudoku instance

    Returns:
        Tensor of shape (batch,) with violation counts per grid
    """
    # Create model for counting (no stochastic sampling)
    model = DirectSudokuModel(instance, device=str(grid.device), penalty_strength=1.0)

    # Energy = penalty * violations, with penalty=1 this gives violation count
    return model.free_energy(grid)


def is_valid_solution(
    grid: torch.Tensor,
    instance: SudokuInstance,
) -> torch.Tensor:
    """Check if grids are valid solutions.

    Args:
        grid: One-hot tensor (batch, n_cells * n_values)
        instance: Sudoku instance

    Returns:
        Boolean tensor of shape (batch,)
    """
    violations = count_violations(grid, instance)
    return violations == 0
