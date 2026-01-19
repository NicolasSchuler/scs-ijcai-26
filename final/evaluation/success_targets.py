"""
Success Target Registry for SCS Experiments.

Defines instance-aware success targets for TTT/TTS computation.
Different instance families require different success definitions:
- Planted/guaranteed-solvable: target = 0 (exact solution)
- Hard/potentially-unsat: target relative to baseline or fixed threshold

References:
    - Assessment document: final/docs/empirical-metrics-assessment.md Section 7.3.3
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable


class InstanceFamily(Enum):
    """Classification of instance difficulty/solvability."""

    PLANTED = "planted"  # Guaranteed solvable, target=0 is meaningful
    EASY = "easy"  # Likely solvable, target=0 reasonable
    HARD = "hard"  # Phase transition, target relative to baseline
    UNKNOWN = "unknown"  # Unknown solvability, use relative target


@dataclass(frozen=True)
class SuccessTarget:
    """Success target definition for an instance configuration.

    Attributes:
        target_violations: Absolute target violations threshold (if is_absolute=True)
        family: Instance family classification
        description: Human-readable description of the target
        is_absolute: True if target is absolute (e.g., 0), False if relative to baseline
        validator_required: True if violations==0 doesn't imply solved (e.g., N-Queens cell encoding)
        relative_multiplier: If is_absolute=False, target = multiplier × baseline_violations
        max_absolute: Optional absolute cap for relative targets
    """

    target_violations: float | None
    family: InstanceFamily
    description: str
    is_absolute: bool = True
    validator_required: bool = False
    relative_multiplier: float | None = None
    max_absolute: float | None = None


# =============================================================================
# TARGET REGISTRY
# =============================================================================

# Default targets for standard instance configurations
# Key format: (domain, instance_key or "default")

_TARGET_REGISTRY: dict[tuple[str, str], SuccessTarget] = {
    # ---------------------------------------------------------------------------
    # N-Queens: Easy instances (polynomial-time solvable)
    # NOTE: Cell-variable encoding means violations==0 doesn't imply valid solution!
    # For "solved" metrics, need validator or row-variable encoding.
    # ---------------------------------------------------------------------------
    ("nqueens", "default"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.EASY,
        description="N-Queens (cell encoding): violations=0 is independent set, not necessarily solution",
        is_absolute=True,
        validator_required=True,  # Important: need validator for true "solved" check
    ),
    ("nqueens", "nq-50"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.EASY,
        description="N-Queens n=50: easy, guaranteed solvable",
        is_absolute=True,
        validator_required=True,
    ),
    # ---------------------------------------------------------------------------
    # SAT: Depends on clause-to-variable ratio (alpha)
    # Phase transition at alpha ≈ 4.26
    # ---------------------------------------------------------------------------
    ("sat", "default"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.EASY,
        description="SAT default (alpha < 4.0): likely satisfiable",
        is_absolute=True,
    ),
    ("sat", "sat-100"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.EASY,
        description="SAT n=100, alpha=3.0: easily satisfiable",
        is_absolute=True,
    ),
    ("sat", "sat-100-hard-4.0"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.HARD,
        description="SAT n=100, alpha=4.0: near phase transition, mostly satisfiable",
        is_absolute=True,
    ),
    ("sat", "sat-100-hard-4.1"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.HARD,
        description="SAT n=100, alpha=4.1: near phase transition",
        is_absolute=True,
    ),
    ("sat", "sat-100-hard-4.26"): SuccessTarget(
        target_violations=1.0,  # Allow 1 violated clause at phase transition
        family=InstanceFamily.HARD,
        description="SAT n=100, alpha=4.26: at phase transition, ~50% satisfiable",
        is_absolute=True,
    ),
    ("sat", "sat-150-hard-4.0"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.HARD,
        description="SAT n=150, alpha=4.0: near phase transition",
        is_absolute=True,
    ),
    ("sat", "sat-150-hard-4.1"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.HARD,
        description="SAT n=150, alpha=4.1: near phase transition",
        is_absolute=True,
    ),
    ("sat", "sat-150-hard-4.26"): SuccessTarget(
        target_violations=0.0,  # Pilot-consistent: strict SAT success
        family=InstanceFamily.HARD,
        description="SAT n=150, alpha=4.26: at phase transition (pilot-calibrated)",
        is_absolute=True,
    ),
    # ---------------------------------------------------------------------------
    # Graph Coloring: Depends on average degree
    # 3-colorability phase transition at average degree c ≈ 4.03
    # ---------------------------------------------------------------------------
    ("gc", "default"): SuccessTarget(
        target_violations=None,
        family=InstanceFamily.UNKNOWN,
        description="Graph Coloring default: use a baseline-relative target (random graphs may not be q-colorable)",
        is_absolute=False,
        relative_multiplier=1.1,
    ),
    ("gc", "gc-100"): SuccessTarget(
        target_violations=None,
        family=InstanceFamily.HARD,
        description="GC n=100, p=0.15: dense random graph; define success relative to a baseline (likely not 3-colorable)",
        is_absolute=False,
        relative_multiplier=1.1,
    ),
    ("gc", "gc-100-hard-4.03"): SuccessTarget(
        target_violations=None,
        family=InstanceFamily.HARD,
        description="GC n=100, c≈4.03: near the 3-colorability transition; use a baseline-relative target",
        is_absolute=False,
        relative_multiplier=1.1,
    ),
    ("gc", "gc-100-hard-4.5"): SuccessTarget(
        target_violations=None,
        family=InstanceFamily.HARD,
        description="GC n=100, c≈4.5: beyond the 3-colorability transition; use a baseline-relative target",
        is_absolute=False,
        relative_multiplier=1.1,
    ),
    ("gc", "gc-150-hard-4.03"): SuccessTarget(
        target_violations=None,
        family=InstanceFamily.HARD,
        description="GC n=150, c≈4.03: near transition; use a baseline-relative target",
        is_absolute=False,
        relative_multiplier=1.1,
    ),
    # ---------------------------------------------------------------------------
    # Planted Graph Coloring (Pilot Study 2)
    # Planted instances are GUARANTEED q-colorable by construction.
    # ---------------------------------------------------------------------------
    ("gc", "gc-planted-500"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.PLANTED,
        description="Planted GC n=500: guaranteed 3-colorable by construction (pilot-calibrated)",
        is_absolute=True,
    ),
    # ---------------------------------------------------------------------------
    # Sudoku: Always solvable (well-posed puzzles)
    # ---------------------------------------------------------------------------
    ("sudoku", "default"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.PLANTED,
        description="Sudoku: well-posed puzzles are always uniquely solvable",
        is_absolute=True,
    ),
    ("sudoku", "sudoku-9"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.PLANTED,
        description="Sudoku 9x9: always solvable",
        is_absolute=True,
    ),
    # ---------------------------------------------------------------------------
    # Sudoku with Givens (Pilot Study 3)
    # These require givens-aware sampling (fixed init + skip given cells).
    # ---------------------------------------------------------------------------
    ("sudoku", "sudoku-9-g0.20"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.PLANTED,
        description="Sudoku 9x9 with 20% givens: uniquely solvable (pilot-calibrated)",
        is_absolute=True,
    ),
    ("sudoku", "sudoku-9-g0.15"): SuccessTarget(
        target_violations=0.0,
        family=InstanceFamily.PLANTED,
        description="Sudoku 9x9 with 15% givens: uniquely solvable (harder variant)",
        is_absolute=True,
    ),
}


def get_success_target(
    domain: str,
    instance_key: str | None = None,
) -> SuccessTarget:
    """
    Get success target for a domain/instance configuration.

    Parameters:
        domain: Domain name ("nqueens", "sat", "gc", "sudoku")
        instance_key: Optional instance key (e.g., "sat-100-hard-4.26")
            If None or not found, returns domain default.

    Returns:
        SuccessTarget for the configuration
    """
    # Try specific instance first
    if instance_key is not None:
        key = (domain, instance_key)
        if key in _TARGET_REGISTRY:
            return _TARGET_REGISTRY[key]
        key_norm = (domain, instance_key.lower())
        if key_norm in _TARGET_REGISTRY:
            return _TARGET_REGISTRY[key_norm]

    # Fall back to domain default
    default_key = (domain, "default")
    if default_key in _TARGET_REGISTRY:
        return _TARGET_REGISTRY[default_key]

    # Ultimate fallback: unknown instance
    return SuccessTarget(
        target_violations=None,
        family=InstanceFamily.UNKNOWN,
        description=f"Unknown instance: {domain}/{instance_key}",
        is_absolute=False,
        relative_multiplier=1.1,
    )


def register_target(
    domain: str,
    instance_key: str,
    target: SuccessTarget,
) -> None:
    """
    Register a custom success target.

    Parameters:
        domain: Domain name
        instance_key: Instance key (use "default" for domain default)
        target: SuccessTarget to register
    """
    _TARGET_REGISTRY[(domain, instance_key)] = target


def get_relative_target(
    baseline_violations: float,
    multiplier: float = 1.1,
    max_absolute: float | None = None,
) -> float:
    """
    Compute relative target from baseline violations.

    Useful for hard instances where absolute target=0 is unrealistic.

    Parameters:
        baseline_violations: Mean violations from baseline (e.g., exact Gibbs)
        multiplier: Target = multiplier × baseline (default: 1.1 = within 10%)
        max_absolute: Optional cap on absolute target

    Returns:
        Target violations threshold
    """
    target = baseline_violations * multiplier
    if max_absolute is not None:
        target = min(target, max_absolute)
    return target


def resolve_target_violations(
    domain: str,
    instance_key: str | None = None,
    baseline_violations: float | None = None,
) -> float:
    """
    Resolve an instance's SuccessTarget to a numeric violations threshold.

    For absolute targets, this returns the configured value.
    For relative targets, this computes a threshold from the provided baseline.
    """
    target = get_success_target(domain, instance_key)

    if target.is_absolute:
        if target.target_violations is None:
            raise ValueError(
                f"Absolute target requested but target_violations is None for {domain}/{instance_key}"
            )
        return float(target.target_violations)

    if baseline_violations is None:
        raise ValueError(
            f"Baseline violations are required for relative success targets ({domain}/{instance_key})"
        )

    multiplier = 1.1 if target.relative_multiplier is None else float(target.relative_multiplier)
    return float(
        get_relative_target(
            baseline_violations=baseline_violations,
            multiplier=multiplier,
            max_absolute=target.max_absolute,
        )
    )


# =============================================================================
# SUCCESS CHECKING UTILITIES
# =============================================================================


def check_success(
    violations: float,
    domain: str,
    instance_key: str | None = None,
    baseline_violations: float | None = None,
    validator_fn: Callable[[], bool] | None = None,
) -> bool:
    """
    Check if a result is successful according to the target registry.

    Parameters:
        violations: Violations count to check
        domain: Domain name
        instance_key: Optional instance key
        validator_fn: Optional validator function for domains where
            violations==0 doesn't imply solved (e.g., N-Queens cell encoding).
            Called only if violations <= target and validator_required is True.

    Returns:
        True if successful (violations <= target and validator passes if required)
    """
    target = get_success_target(domain, instance_key)
    threshold = resolve_target_violations(
        domain=domain,
        instance_key=instance_key,
        baseline_violations=baseline_violations,
    )

    # Check violations threshold
    if violations > threshold:
        return False

    # If validator required, require an explicit validator (to avoid silent misclassification).
    if target.validator_required:
        if validator_fn is None:
            raise ValueError(
                f"validator_fn is required for {domain}/{instance_key} when validator_required=True"
            )
        return bool(validator_fn())

    return True


def get_all_registered_targets() -> dict[tuple[str, str], SuccessTarget]:
    """Return a copy of the target registry for inspection."""
    return dict(_TARGET_REGISTRY)
