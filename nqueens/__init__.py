"""N-Queens benchmark for stochastic constraint sampling."""

from nqueens.constraint_model import (
    DirectNQueensModel,
    count_violations,
    decode_board,
    is_valid_solution,
)
from nqueens.instance_generator import (
    NQueensInstance,
    count_nqueens_constraints,
    generate_all_solutions,
    generate_nqueens_instance,
)
from nqueens.benchmark_stochastic import (
    NQGenerativeResult,
    compute_diversity,
    compute_sample_size,
    gibbs_sample,
    init_one_queen_per_row,
    row_constrained_gibbs_step,
    sample,
)

__all__ = [
    # constraint_model
    "DirectNQueensModel",
    "count_violations",
    "is_valid_solution",
    "decode_board",
    # instance_generator
    "NQueensInstance",
    "count_nqueens_constraints",
    "generate_nqueens_instance",
    "generate_all_solutions",
    # benchmark_stochastic
    "NQGenerativeResult",
    "init_one_queen_per_row",
    "row_constrained_gibbs_step",
    "gibbs_sample",
    "compute_sample_size",
    "compute_diversity",
    "sample",
]
