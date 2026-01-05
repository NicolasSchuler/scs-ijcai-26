"""Instance generation for N-Queens experiments.

Provides NQueensInstance dataclass and utility functions for generating
and working with N-Queens problem instances.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class NQueensInstance:
    """An N-Queens problem instance.

    Attributes:
        n: Board size (N×N board with N queens to place)
        n_cells: Total cells on board (n²)
        n_constraints: Total pairwise constraints
        seed: Random seed used for any stochastic elements (for reproducibility)
    """

    n: int
    n_constraints: int
    seed: int | None = None

    @property
    def n_cells(self) -> int:
        """Total cells on board."""
        return self.n * self.n

    @property
    def n_visible(self) -> int:
        """Alias for n_cells (matches model interface)."""
        return self.n_cells


def count_nqueens_constraints(n: int) -> dict[str, int]:
    """Count constraint instances for N-Queens problem.

    Returns:
        Dict with counts for each constraint type:
        - row: Row pairwise constraints
        - column: Column pairwise constraints
        - diagonal: Both diagonal direction constraints
        - total: Sum of all constraints
    """
    # Row constraints: N rows, each with C(N,2) pairs
    row_pairs = n * (n * (n - 1) // 2)

    # Column constraints: N columns, each with C(N,2) pairs
    col_pairs = n * (n * (n - 1) // 2)

    # Diagonal constraints (both directions)
    diag_pairs = 0
    for d in range(-(n - 1), n):
        diag_len = n - abs(d)
        if diag_len >= 2:
            diag_pairs += diag_len * (diag_len - 1) // 2
    diag_pairs *= 2  # Both diagonal directions

    return {
        "row": row_pairs,
        "column": col_pairs,
        "diagonal": diag_pairs,
        "total": row_pairs + col_pairs + diag_pairs,
    }


def generate_nqueens_instance(n: int, seed: int | None = None) -> NQueensInstance:
    """Generate an N-Queens problem instance.

    Unlike graph coloring or SAT, N-Queens instances are fully determined
    by the board size N. This function creates an instance dataclass for
    consistency with other benchmarks.

    Args:
        n: Board size
        seed: Random seed (stored for reproducibility, not used for generation)

    Returns:
        NQueensInstance with computed constraint count
    """
    constraints = count_nqueens_constraints(n)

    return NQueensInstance(
        n=n,
        n_constraints=constraints["total"],
        seed=seed,
    )


def generate_all_solutions(n: int) -> list[list[int]]:
    """Generate all valid N-Queens solutions for board size N.

    Uses backtracking to find all solutions. Returns column positions
    for each row (one queen per row guaranteed).

    Warning: Exponential in N. Only practical for N <= 15 or so.

    Args:
        n: Board size

    Returns:
        List of solutions, where each solution is a list of column indices
        [c0, c1, ..., c_{n-1}] meaning queen in row i is at column c[i]
    """
    solutions = []

    def is_safe(board: list[int], row: int, col: int) -> bool:
        """Check if placing queen at (row, col) is safe."""
        for r in range(row):
            c = board[r]
            # Same column
            if c == col:
                return False
            # Same diagonal
            if abs(c - col) == abs(r - row):
                return False
        return True

    def solve(board: list[int], row: int) -> None:
        """Backtrack to find all solutions."""
        if row == n:
            solutions.append(board.copy())
            return
        for col in range(n):
            if is_safe(board, row, col):
                board.append(col)
                solve(board, row + 1)
                board.pop()

    solve([], 0)
    return solutions


def count_solutions(n: int) -> int:
    """Count the number of valid N-Queens solutions.

    Known values:
    - N=1: 1
    - N=2: 0
    - N=3: 0
    - N=4: 2
    - N=5: 10
    - N=6: 4
    - N=7: 40
    - N=8: 92
    - N=9: 352
    - N=10: 724
    - N=11: 2680
    - N=12: 14200

    Args:
        n: Board size

    Returns:
        Number of valid solutions
    """
    return len(generate_all_solutions(n))


def solution_to_board(solution: list[int], n: int) -> list[list[int]]:
    """Convert column-position solution to 2D board representation.

    Args:
        solution: List of column indices [c0, c1, ..., c_{n-1}]
        n: Board size

    Returns:
        2D list (n×n) with 1 for queen positions, 0 otherwise
    """
    board = [[0] * n for _ in range(n)]
    for row, col in enumerate(solution):
        board[row][col] = 1
    return board
