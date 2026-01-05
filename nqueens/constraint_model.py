"""Constraint model for N-Queens experiments.

Encodes the N-Queens constraints as pairwise "not-both" constraints:
For each pair of cells (c1, c2) that share a row, column, or diagonal,
the constraint is violated if both cells have a queen.
"""

from __future__ import annotations

import torch

from shared.base_constraint_model import BaseConstraintModel


class DirectNQueensModel(BaseConstraintModel):
    """Direct constraint energy model for N-Queens.

    Uses a simple energy function: E = penalty_strength * count(violations)

    Each constraint corresponds to a pair of cells that cannot both have queens:
    - Same row: N rows × C(N,2) pairs = N × N(N-1)/2 constraints
    - Same column: N columns × C(N,2) pairs = N × N(N-1)/2 constraints
    - Same diagonal: ~2N diagonals with varying lengths

    Total constraints scale as O(N³).
    """

    def __init__(
        self,
        n: int,
        device: str | None = None,
        penalty_strength: float = 10.0,
    ):
        """Initialize direct constraint model.

        Args:
            n: Board size (N×N board)
            device: Computation device (auto-detect if None)
            penalty_strength: Energy penalty per violation
        """
        self.n = n
        self.n_visible = n * n
        if device is None:
            from shared.device_manager import get_default_device
            self.device = get_default_device()
        else:
            self.device = torch.device(device)
        self.penalty_strength = penalty_strength

        # Build constraint pairs
        self.constraint_pairs = []

        # Row constraints: no two queens in same row
        for row in range(n):
            for c1 in range(n):
                for c2 in range(c1 + 1, n):
                    idx1 = row * n + c1
                    idx2 = row * n + c2
                    self.constraint_pairs.append((idx1, idx2))

        # Column constraints: no two queens in same column
        for col in range(n):
            for r1 in range(n):
                for r2 in range(r1 + 1, n):
                    idx1 = r1 * n + col
                    idx2 = r2 * n + col
                    self.constraint_pairs.append((idx1, idx2))

        # Diagonal constraints (main diagonals: r - c = constant)
        for d in range(-(n - 1), n):
            diag_cells = [(r, r + d) for r in range(n) if 0 <= r + d < n]
            for i, (r1, c1) in enumerate(diag_cells):
                for r2, c2 in diag_cells[i + 1:]:
                    idx1 = r1 * n + c1
                    idx2 = r2 * n + c2
                    self.constraint_pairs.append((idx1, idx2))

        # Anti-diagonal constraints (r + c = constant)
        for d in range(-(n - 1), n):
            diag_cells = [(r, (n - 1 - r) + d) for r in range(n) if 0 <= (n - 1 - r) + d < n]
            for i, (r1, c1) in enumerate(diag_cells):
                for r2, c2 in diag_cells[i + 1:]:
                    idx1 = r1 * n + c1
                    idx2 = r2 * n + c2
                    self.constraint_pairs.append((idx1, idx2))

        # Convert to tensors for efficient indexing
        if self.constraint_pairs:
            pairs = torch.tensor(self.constraint_pairs, device=self.device)
            self.idx1 = pairs[:, 0]
            self.idx2 = pairs[:, 1]
        else:
            self.idx1 = torch.tensor([], dtype=torch.long, device=self.device)
            self.idx2 = torch.tensor([], dtype=torch.long, device=self.device)

        self.total_constraints = len(self.constraint_pairs)
        self.sampled_indices = None  # For stochastic sampling
        self.scale_factor = 1.0
        self.constraint_checks = 0  # For efficiency tracking

        # Precompute per-cell incident constraint indices for fast random-scan chains.
        # Store as one flat tensor + offsets to avoid per-call tensor allocations.
        cell_to_constraints: list[list[int]] = [[] for _ in range(n * n)]
        for constraint_idx, (c1, c2) in enumerate(self.constraint_pairs):
            cell_to_constraints[c1].append(constraint_idx)
            cell_to_constraints[c2].append(constraint_idx)

        incident_flat: list[int] = []
        incident_offsets: list[int] = [0]
        for constraints in cell_to_constraints:
            incident_flat.extend(constraints)
            incident_offsets.append(len(incident_flat))

        self._incident_offsets = incident_offsets
        self._incident_flat = torch.tensor(incident_flat, dtype=torch.long, device=self.device)
        self._variable_degrees = torch.tensor(
            [incident_offsets[i + 1] - incident_offsets[i] for i in range(n * n)],
            dtype=torch.long,
            device=self.device,
        )
        self._sampled_indices_are_incident = False

        # Pre-allocated buffer for compute_local_energy() to avoid per-call allocations.
        # Will be lazily resized if batch_size changes.
        self._local_energy_buffer: torch.Tensor | None = None
        self._local_energy_buffer_batch_size: int = 0

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        """Compute energy as scaled count of violated constraints.

        Args:
            v: Binary board tensor (batch, n*n)
               Position i*n + j = 1 if queen at (row=i, col=j)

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

        # Ensure input is on the correct device
        v = v.to(self.device)

        # Count violations: both v[idx1] and v[idx2] are 1
        v1 = v[:, idx1]  # (batch, k)
        v2 = v[:, idx2]  # (batch, k)
        violations = (v1 * v2).sum(dim=1)  # (batch,)

        # Scale up for unbiased estimate
        energy = self.penalty_strength * violations * self.scale_factor

        # Track constraint checks (one constraint evaluation per sample).
        self._count_constraints(len(idx1) * v.shape[0])

        return energy

    def compute_variable_degrees(self) -> torch.Tensor:
        """Compute Δ_i: number of constraints incident to each cell.

        For N-Queens, Δ_i is the number of constraint pairs involving cell i.
        Each cell participates in constraints for its row, column, and diagonals.

        Returns:
            Tensor of shape (n*n,) with Δ_i for each cell
        """
        return self._variable_degrees

    def compute_constraint_overlap_matrix(self) -> torch.Tensor:
        """Compute B_ij: number of constraints involving both cells i and j.

        For N-Queens, B_ij > 0 when cells i and j share a row, column, or diagonal
        and there exists a third cell that forms constraints with both.

        Returns:
            Tensor of shape (n*n, n*n) with B_ij values
        """
        n_cells = self.n * self.n
        B = torch.zeros((n_cells, n_cells), dtype=torch.long, device=self.device)

        # For each constraint pair (c1, c2), both c1 and c2 are involved
        # B_ij counts constraints where both i and j participate
        # This happens when i and j are BOTH endpoints of the same constraint
        for c1, c2 in self.constraint_pairs:
            B[c1, c2] += 1
            B[c2, c1] += 1

        return B

    def get_incident_constraints(self, cell_idx: int) -> torch.Tensor:
        """Get indices of constraints incident to a specific cell.

        Args:
            cell_idx: Index of the cell (0 to n*n-1)

        Returns:
            Tensor of constraint indices involving this cell
        """
        start = self._incident_offsets[cell_idx]
        end = self._incident_offsets[cell_idx + 1]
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
                batch_size, 2, device=self.device  # 2 for binary {0, 1}
            )
            self._local_energy_buffer_batch_size = batch_size
        # Zero out and return the appropriate slice
        buf = self._local_energy_buffer[:batch_size]
        buf.zero_()
        return buf

    def compute_local_energy(
        self, v: torch.Tensor, cell_idx: int
    ) -> torch.Tensor:
        """Compute local energy E_i(d; x_{-i}) for all candidate values d ∈ {0, 1}.

        This computes the energy contribution from constraints incident to
        cell_idx, for each possible assignment (0 or 1) to that cell.

        Args:
            v: Current state tensor (batch, n*n), binary values
            cell_idx: Index of the cell to compute local energy for

        Returns:
            Tensor of shape (batch, 2) with E_i(d; x_{-i}) for d ∈ {0, 1}
        """
        batch_size = v.shape[0]
        local_energies = self._get_local_energy_buffer(batch_size)

        # Get constraints incident to this cell
        incident_indices = self.get_incident_constraints(cell_idx)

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

        # Track constraint checks: |incident| × |D_i| × batch_size.
        self._count_constraints(int(incident_indices.numel()) * 2 * batch_size)

        if v.device != self.device:
            v = v.to(self.device)

        # PERF FIX: Avoid O(N²) clone by using mathematical insight for binary N-Queens:
        #   - E(d=0) = 0 always (empty cell can't violate any constraint)
        #   - E(d=1) = sum of v[neighbor] (other endpoints of incident constraints)
        # This is O(k) where k = incident constraints, vs O(batch × N²) for clone.

        # For d=0: local_energies[:, 0] is already 0 from buffer initialization

        # For d=1: Sum of neighbor values
        # Each constraint has cell_idx as one endpoint; get the "other" endpoint
        other_idx = torch.where(idx1 == cell_idx, idx2, idx1)
        neighbor_values = v[:, other_idx]  # [batch, num_incident]
        local_energies[:, 1] = neighbor_values.sum(dim=1) * self.scale_factor

        return local_energies


def count_violations(board: torch.Tensor, n: int) -> torch.Tensor:
    """Count N-Queens constraint violations for a batch of boards.

    Counts the number of queen pairs that attack each other (share row,
    column, or diagonal). This is a more intuitive metric than raw energy.

    Args:
        board: Binary tensor of shape (batch, n*n) representing queen positions
        n: Board size

    Returns:
        Tensor of shape (batch,) with violation counts per sample
    """
    batch_size = board.shape[0]
    board_2d = board.view(batch_size, n, n)

    violations = torch.zeros(batch_size, device=board.device)

    # Row violations: more than one queen per row
    row_sums = board_2d.sum(dim=2)  # (batch, n)
    row_violations = torch.clamp(row_sums - 1, min=0).sum(dim=1)
    violations += row_violations

    # Column violations: more than one queen per column
    col_sums = board_2d.sum(dim=1)  # (batch, n)
    col_violations = torch.clamp(col_sums - 1, min=0).sum(dim=1)
    violations += col_violations

    # Diagonal violations
    for d in range(-(n - 1), n):
        # Main diagonal
        diag = torch.diagonal(board_2d, offset=d, dim1=1, dim2=2)
        diag_sum = diag.sum(dim=1)
        violations += torch.clamp(diag_sum - 1, min=0)

        # Anti-diagonal (flip columns)
        anti_diag = torch.diagonal(board_2d.flip(dims=[2]), offset=d, dim1=1, dim2=2)
        anti_diag_sum = anti_diag.sum(dim=1)
        violations += torch.clamp(anti_diag_sum - 1, min=0)

    return violations


def is_valid_solution(board: torch.Tensor, n: int) -> torch.Tensor:
    """Check if boards are valid N-Queens solutions.

    A valid solution has:
    - Exactly N queens total
    - Exactly one queen per row
    - Exactly one queen per column
    - No two queens on same diagonal

    Args:
        board: Binary tensor of shape (batch, n*n)
        n: Board size

    Returns:
        Boolean tensor of shape (batch,)
    """
    batch_size = board.shape[0]
    board_2d = board.view(batch_size, n, n)

    # Must have exactly N queens
    queen_count = board.sum(dim=1)
    valid_count = queen_count == n

    # Exactly one per row
    row_sums = board_2d.sum(dim=2)
    valid_rows = (row_sums == 1).all(dim=1)

    # Exactly one per column
    col_sums = board_2d.sum(dim=1)
    valid_cols = (col_sums == 1).all(dim=1)

    # No diagonal conflicts
    violations = count_violations(board, n)
    valid_diags = violations == 0

    return valid_count & valid_rows & valid_cols & valid_diags


def count_queens(board: torch.Tensor, n: int) -> torch.Tensor:
    """Count total queens on each board.

    Args:
        board: Binary tensor of shape (batch, n*n)
        n: Board size (unused, for API consistency)

    Returns:
        Tensor of shape (batch,) with queen counts
    """
    return board.sum(dim=1)


def decode_board(board: torch.Tensor, n: int) -> torch.Tensor:
    """Decode flat board to 2D representation.

    Args:
        board: Binary tensor (batch, n*n)
        n: Board size

    Returns:
        Tensor (batch, n, n) with queen positions
    """
    return board.view(board.shape[0], n, n)
