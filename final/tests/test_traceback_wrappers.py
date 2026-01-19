"""Regression tests for *_worker_safe error reporting.

The runners return traceback.format_exc() so parallel failures preserve full context.
"""

from __future__ import annotations

from pathlib import Path


def test_baselines_worker_safe_returns_traceback():
    from final.evaluation.run_baselines import _baseline_worker_safe

    task, result, err = _baseline_worker_safe(  # type: ignore[arg-type]
        None,
        n_sweeps=1,
        n_particles=1,
        device="cpu",
        output_path=Path("/tmp/dummy.jsonl"),
        run_id="test",
    )
    assert task is None
    assert result is None
    assert isinstance(err, str) and "Traceback" in err and "AttributeError" in err


def test_sensitivity_worker_safe_returns_traceback():
    from final.evaluation.run_sensitivity import _sensitivity_worker_safe

    task, result, err = _sensitivity_worker_safe(  # type: ignore[arg-type]
        None,
        n_sweeps=1,
        n_particles=1,
        device="cpu",
        output_path=Path("/tmp/dummy.jsonl"),
        run_id="test",
    )
    assert task is None
    assert result is None
    assert isinstance(err, str) and "Traceback" in err and "AttributeError" in err


def test_annealing_worker_safe_returns_traceback():
    from final.evaluation.annealing_runner import _annealing_worker_safe

    task, result, err = _annealing_worker_safe(  # type: ignore[arg-type]
        None,
        device="cpu",
        output_path=Path("/tmp/dummy.jsonl"),
        run_id="test",
    )
    assert task is None
    assert result is None
    assert isinstance(err, str) and "Traceback" in err and "AttributeError" in err
