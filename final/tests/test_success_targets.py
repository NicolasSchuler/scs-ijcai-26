"""Tests for final/evaluation/success_targets.py."""

import pytest

from final.evaluation.success_targets import (
    check_success,
    get_success_target,
    resolve_target_violations,
)


def test_absolute_target_resolution():
    target = get_success_target("sat", "sat-100")
    assert target.is_absolute is True
    assert resolve_target_violations("sat", "sat-100") == 0.0


def test_relative_target_requires_baseline():
    target = get_success_target("gc", "gc-100")
    assert target.is_absolute is False
    with pytest.raises(ValueError, match="Baseline violations are required"):
        resolve_target_violations("gc", "gc-100", baseline_violations=None)

    assert resolve_target_violations("gc", "gc-100", baseline_violations=10.0) == pytest.approx(11.0)


def test_validator_required_is_enforced():
    target = get_success_target("nqueens", "nq-50")
    assert target.validator_required is True

    with pytest.raises(ValueError, match="validator_fn is required"):
        check_success(violations=0.0, domain="nqueens", instance_key="nq-50")

    assert (
        check_success(
            violations=0.0,
            domain="nqueens",
            instance_key="nq-50",
            validator_fn=lambda: False,
        )
        is False
    )
