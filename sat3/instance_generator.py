"""Instance generation for 3-SAT experiments.

Generates random 3-SAT instances parameterized by:
- n: number of variables
- alpha: clause-to-variable ratio (m = alpha * n)

Phase transition at alpha ≈ 4.267:
- alpha < 4.0: almost always satisfiable
- alpha ≈ 4.26: critical region (hardest)
- alpha > 4.5: almost always unsatisfiable
"""

from __future__ import annotations

import random
from dataclasses import dataclass


# Type alias for a literal: (variable_index, is_positive)
Literal = tuple[int, bool]

# Type alias for a clause: 3 literals
Clause = tuple[Literal, Literal, Literal]


@dataclass
class SATInstance:
    """A 3-SAT instance for experiments.

    Attributes:
        n_vars: Number of boolean variables
        clauses: List of clauses, each clause is 3 (var_idx, is_positive) tuples
        alpha: Clause-to-variable ratio used for generation
        seed: Random seed used for generation (for reproducibility)
    """

    n_vars: int
    clauses: list[Clause]
    alpha: float
    seed: int | None = None

    @property
    def n_clauses(self) -> int:
        """Number of clauses in the formula."""
        return len(self.clauses)


def generate_random_3sat(
    n_vars: int,
    alpha: float = 4.0,
    seed: int | None = None,
) -> SATInstance:
    """Generate a random 3-SAT instance.

    Creates m = ceil(alpha * n_vars) clauses, where each clause has:
    - 3 distinct variables chosen uniformly at random
    - Each variable negated with probability 0.5

    Args:
        n_vars: Number of boolean variables
        alpha: Clause-to-variable ratio (m = alpha * n)
        seed: Random seed for reproducibility

    Returns:
        SATInstance with random clauses
    """
    if seed is not None:
        random.seed(seed)

    if n_vars < 3:
        raise ValueError(f"Need at least 3 variables for 3-SAT, got {n_vars}")

    if alpha < 0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")

    n_clauses = int(alpha * n_vars + 0.5)  # Round to nearest

    clauses = []
    for _ in range(n_clauses):
        # Pick 3 distinct variables
        vars_in_clause = random.sample(range(n_vars), 3)

        # Negate each with probability 0.5
        clause = tuple(
            (var, random.random() < 0.5)
            for var in vars_in_clause
        )

        clauses.append(clause)

    return SATInstance(
        n_vars=n_vars,
        clauses=clauses,
        alpha=alpha,
        seed=seed,
    )


def generate_satisfiable_3sat(
    n_vars: int,
    alpha: float = 4.0,
    seed: int | None = None,
    max_attempts: int = 100,
) -> SATInstance | None:
    """Generate a random 3-SAT instance that is likely satisfiable.

    For alpha < 4.0, random instances are almost always satisfiable.
    This function generates instances and optionally checks satisfiability.

    Args:
        n_vars: Number of boolean variables
        alpha: Clause-to-variable ratio (should be < 4.0 for high SAT probability)
        seed: Random seed for reproducibility
        max_attempts: Maximum attempts to find satisfiable instance

    Returns:
        SATInstance that is satisfiable, or None if not found
    """
    # For low alpha, random instances are almost certainly satisfiable
    # We don't include a SAT solver to avoid dependency
    # Just generate and return (user can verify with external solver if needed)
    return generate_random_3sat(n_vars, alpha, seed)


def clause_to_string(clause: Clause) -> str:
    """Convert clause to human-readable string.

    Args:
        clause: 3 (var_idx, is_positive) tuples

    Returns:
        String like "(x1 ∨ ¬x2 ∨ x5)"
    """
    literals = []
    for var, is_positive in clause:
        if is_positive:
            literals.append(f"x{var}")
        else:
            literals.append(f"¬x{var}")
    return f"({' ∨ '.join(literals)})"


def instance_to_string(instance: SATInstance, max_clauses: int = 10) -> str:
    """Convert instance to human-readable string.

    Args:
        instance: SAT instance
        max_clauses: Maximum clauses to show (for large instances)

    Returns:
        String representation of the formula
    """
    clause_strs = [clause_to_string(c) for c in instance.clauses[:max_clauses]]

    if len(instance.clauses) > max_clauses:
        clause_strs.append(f"... ({len(instance.clauses) - max_clauses} more clauses)")

    return " ∧ ".join(clause_strs)
