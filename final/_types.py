"""Shared type definitions for the final experiment infrastructure.

This module provides type aliases used across multiple modules to ensure
consistent type annotations and enable proper type narrowing.
"""
from typing import Literal

# Domain types for combinatorial optimization problems
DomainType = Literal["nqueens", "sat", "gc", "sudoku"]

# Schedule types for Gibbs sampling
ScheduleType = Literal["exact", "scs"]

# All baseline schedule types for comparison experiments
BaselineScheduleType = Literal[
    "exact",
    "scs",
    "scs-front",
    "const-avgk",
    "always-k1",
    "const-5%",
    "const-10%",
    "beta-squared",
]

# Ablation mode types
AblationModeType = Literal["wor_shared", "wr_shared", "wor_per_candidate", "wr_per_candidate"]

# Subset-marginal subset types by domain
SubsetTypeSudoku = Literal["row", "column", "box"]
SubsetTypeGC = Literal["neighborhood"]
SubsetTypeSAT = Literal["clause_block"]
SubsetTypeNQueens = Literal["row_band"]

__all__ = [
    "DomainType",
    "ScheduleType",
    "BaselineScheduleType",
    "AblationModeType",
    "SubsetTypeSudoku",
    "SubsetTypeGC",
    "SubsetTypeSAT",
    "SubsetTypeNQueens",
]
