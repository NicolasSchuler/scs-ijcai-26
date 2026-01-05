"""Instance generation for Sudoku experiments.

Generates random Sudoku puzzles for n²×n² grids:
- n=2: 4×4 grid, 4 values, 2×2 boxes
- n=3: 9×9 grid, 9 values, 3×3 boxes (standard Sudoku)
- n=4: 16×16 grid, 16 values, 4×4 boxes
- n=5: 25×25 grid, 25 values, 5×5 boxes

Difficulty is parameterized by number of givens (pre-filled cells).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np


@dataclass
class SudokuInstance:
    """A Sudoku puzzle instance for experiments.

    Attributes:
        n: Box size (grid is n²×n², values are 1 to n²)
        grid: 2D array of shape (n², n²) with values 0 (empty) to n²
        givens_mask: Boolean mask of shape (n², n²), True for given cells
        solution: Optional complete solution grid
        n_givens: Number of pre-filled cells
        seed: Random seed used for generation
    """

    n: int  # Box size
    grid: np.ndarray  # Shape (n², n²), values 0 to n²
    givens_mask: np.ndarray  # Shape (n², n²), boolean
    solution: np.ndarray | None = None  # Complete solution
    n_givens: int = 0
    seed: int | None = None

    @property
    def grid_size(self) -> int:
        """Size of the grid (n²)."""
        return self.n * self.n

    @property
    def n_cells(self) -> int:
        """Total number of cells (n⁴)."""
        return self.grid_size * self.grid_size

    @property
    def n_values(self) -> int:
        """Number of possible values per cell (n²)."""
        return self.grid_size

    @property
    def n_empty(self) -> int:
        """Number of empty cells to fill."""
        return self.n_cells - self.n_givens


def _is_valid_placement(
    grid: np.ndarray,
    row: int,
    col: int,
    val: int,
    n: int,
) -> bool:
    """Check if placing val at (row, col) is valid.

    Args:
        grid: Current grid state
        row: Row index
        col: Column index
        val: Value to place (1 to n²)
        n: Box size

    Returns:
        True if placement is valid
    """
    grid_size = n * n

    # Check row
    if val in grid[row, :]:
        return False

    # Check column
    if val in grid[:, col]:
        return False

    # Check box
    box_row = (row // n) * n
    box_col = (col // n) * n
    if val in grid[box_row:box_row + n, box_col:box_col + n]:
        return False

    return True


def _solve_sudoku(grid: np.ndarray, n: int, randomize: bool = True) -> bool:
    """Solve Sudoku using backtracking.

    Args:
        grid: Grid to solve (modified in place)
        n: Box size
        randomize: If True, try values in random order for diversity

    Returns:
        True if solved, False if no solution
    """
    grid_size = n * n

    # Find empty cell
    empty_pos = None
    for r in range(grid_size):
        for c in range(grid_size):
            if grid[r, c] == 0:
                empty_pos = (r, c)
                break
        if empty_pos:
            break

    if empty_pos is None:
        # All cells filled - solved!
        return True

    row, col = empty_pos

    # Try values
    values = list(range(1, grid_size + 1))
    if randomize:
        random.shuffle(values)

    for val in values:
        if _is_valid_placement(grid, row, col, val, n):
            grid[row, col] = val

            if _solve_sudoku(grid, n, randomize):
                return True

            grid[row, col] = 0  # Backtrack

    return False


def generate_complete_grid(
    n: int,
    seed: int | None = None,
    max_attempts: int = 50,
) -> np.ndarray:
    """Generate a complete valid Sudoku grid.

    Args:
        n: Box size (grid will be n²×n²)
        seed: Random seed for reproducibility
        max_attempts: Number of independent attempts before failing.

    Returns:
        Complete grid with values 1 to n²
    """
    grid_size = n * n
    for attempt in range(max_attempts):
        # Re-seed deterministically per attempt. This avoids rare failures where
        # a random diagonal-box initialization does not extend to any full grid.
        if seed is not None:
            random.seed(seed + attempt)

        grid = np.zeros((grid_size, grid_size), dtype=np.int32)

        # Fill diagonal boxes first (they don't conflict)
        for box_idx in range(n):
            box_row = box_idx * n
            box_col = box_idx * n
            values = list(range(1, grid_size + 1))
            random.shuffle(values)
            idx = 0
            for r in range(n):
                for c in range(n):
                    grid[box_row + r, box_col + c] = values[idx]
                    idx += 1

        # Solve the rest
        if _solve_sudoku(grid, n, randomize=True):
            return grid

    raise RuntimeError(
        f"Failed to generate complete Sudoku grid for n={n} after {max_attempts} attempts"
    )


def generate_sudoku(
    n: int = 3,
    n_givens: int | None = None,
    givens_ratio: float | None = None,
    seed: int | None = None,
) -> SudokuInstance:
    """Generate a random Sudoku puzzle.

    Args:
        n: Box size (grid will be n²×n²). Default 3 for standard 9×9.
        n_givens: Number of pre-filled cells. If None, use givens_ratio.
        givens_ratio: Fraction of cells to keep as givens (0 to 1).
                     Default ~0.3 if neither n_givens nor givens_ratio specified.
        seed: Random seed for reproducibility

    Returns:
        SudokuInstance with puzzle and solution
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if n < 2:
        raise ValueError(f"n must be at least 2, got {n}")

    grid_size = n * n
    n_cells = grid_size * grid_size

    # Determine number of givens
    if n_givens is not None:
        if n_givens < 0 or n_givens > n_cells:
            raise ValueError(f"n_givens must be in [0, {n_cells}], got {n_givens}")
    elif givens_ratio is not None:
        if givens_ratio < 0 or givens_ratio > 1:
            raise ValueError(f"givens_ratio must be in [0, 1], got {givens_ratio}")
        n_givens = int(n_cells * givens_ratio)
    else:
        # Default: ~30% givens
        n_givens = int(n_cells * 0.3)

    # Generate complete solution
    solution = generate_complete_grid(n, seed)

    # Create puzzle by removing cells
    grid = solution.copy()
    givens_mask = np.ones((grid_size, grid_size), dtype=bool)

    # Randomly select cells to remove
    n_to_remove = n_cells - n_givens
    if n_to_remove > 0:
        all_positions = [(r, c) for r in range(grid_size) for c in range(grid_size)]
        random.shuffle(all_positions)
        positions_to_remove = all_positions[:n_to_remove]

        for r, c in positions_to_remove:
            grid[r, c] = 0
            givens_mask[r, c] = False

    return SudokuInstance(
        n=n,
        grid=grid,
        givens_mask=givens_mask,
        solution=solution,
        n_givens=n_givens,
        seed=seed,
    )


def grid_to_string(grid: np.ndarray, n: int) -> str:
    """Convert grid to human-readable string.

    Args:
        grid: 2D grid array
        n: Box size

    Returns:
        Formatted string representation
    """
    grid_size = n * n
    lines = []

    # Determine cell width based on max value
    cell_width = len(str(grid_size))

    for r in range(grid_size):
        if r > 0 and r % n == 0:
            # Horizontal separator between boxes
            sep_len = (cell_width + 1) * grid_size + (n - 1) * 2
            lines.append("-" * sep_len)

        row_str = ""
        for c in range(grid_size):
            if c > 0 and c % n == 0:
                row_str += "| "

            val = grid[r, c]
            if val == 0:
                row_str += "." * cell_width + " "
            else:
                row_str += f"{val:>{cell_width}} "

        lines.append(row_str.rstrip())

    return "\n".join(lines)


def instance_to_string(instance: SudokuInstance) -> str:
    """Convert instance to human-readable string.

    Args:
        instance: Sudoku instance

    Returns:
        Formatted string with puzzle info
    """
    lines = [
        f"Sudoku {instance.grid_size}×{instance.grid_size} (n={instance.n})",
        f"Givens: {instance.n_givens}/{instance.n_cells} ({100*instance.n_givens/instance.n_cells:.1f}%)",
        "",
        "Puzzle:",
        grid_to_string(instance.grid, instance.n),
    ]

    if instance.solution is not None:
        lines.extend([
            "",
            "Solution:",
            grid_to_string(instance.solution, instance.n),
        ])

    return "\n".join(lines)
