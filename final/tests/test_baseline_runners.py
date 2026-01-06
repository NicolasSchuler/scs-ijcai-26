# final/tests/test_baseline_runners.py
"""Tests for baseline comparison and sensitivity analysis runners."""

import json
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from final.evaluation.annealing_config import (
    ANNEALING_INSTANCES,
    AnnealingRunResult,
    SensitivityRunResult,
    InstanceConfig,
)
from final.evaluation.run_baselines import (
    run_baseline_comparison,
    _get_completed_runs as baselines_get_completed,
    _append_jsonl as baselines_append_jsonl,
    load_results_jsonl as baselines_load_results,
)
from final.evaluation.run_sensitivity import (
    create_sensitivity_schedule_fn,
    run_sensitivity_analysis,
    _get_completed_runs as sensitivity_get_completed,
    _append_jsonl as sensitivity_append_jsonl,
    load_results_jsonl as sensitivity_load_results,
    DEFAULT_B_VALUES,
    DEFAULT_FLOOR_VALUES,
)
from final.schedule import BASELINE_SCHEDULE_TYPES


class TestBaselineScheduleTypes:
    """Tests for baseline schedule types configuration."""

    def test_expected_schedule_types(self):
        """BASELINE_SCHEDULE_TYPES should contain expected values."""
        expected = {
            "exact",
            "scs",
            "scs-front",
            "const-avgk",
            "always-k1",
            "const-5%",
            "const-10%",
            "beta-squared",
        }
        assert set(BASELINE_SCHEDULE_TYPES) == expected

    def test_schedule_types_are_strings(self):
        """All schedule types should be strings."""
        for st in BASELINE_SCHEDULE_TYPES:
            assert isinstance(st, str)


class TestSensitivityScheduleFn:
    """Tests for create_sensitivity_schedule_fn."""

    def test_returns_callable(self):
        """Should return a callable schedule function."""
        fn, t_switch = create_sensitivity_schedule_fn(tau=0.33, beta_max=10.0)
        assert callable(fn)
        assert isinstance(t_switch, float)

    def test_t_switch_in_valid_range(self):
        """t_switch should be in [0, 1]."""
        for tau in [0.1, 0.33, 0.5, 1.0]:
            for beta_max in [1.0, 5.0, 10.0]:
                _, t_switch = create_sensitivity_schedule_fn(tau=tau, beta_max=beta_max)
                assert 0.0 <= t_switch <= 1.0

    def test_b_override_affects_t_switch(self):
        """Larger B should give smaller t_switch (more exact phase)."""
        tau, beta_max = 0.33, 10.0
        _, t_low = create_sensitivity_schedule_fn(tau, beta_max, B_override=0.03)
        _, t_high = create_sensitivity_schedule_fn(tau, beta_max, B_override=0.06)
        # Higher B -> higher exact_frac -> lower t_switch
        assert t_high <= t_low

    def test_floor_override_affects_t_switch(self):
        """Larger floor should give smaller t_switch (more exact phase)."""
        tau, beta_max = 0.33, 10.0
        _, t_low = create_sensitivity_schedule_fn(tau, beta_max, floor_override=0.15)
        _, t_high = create_sensitivity_schedule_fn(tau, beta_max, floor_override=0.25)
        # Higher floor -> higher exact_frac -> lower t_switch
        assert t_high <= t_low

    def test_schedule_fn_bang_bang_behavior(self):
        """Schedule function should exhibit bang-bang behavior."""
        fn, t_switch = create_sensitivity_schedule_fn(tau=0.33, beta_max=10.0)
        delta = 50

        # Before switch: k=1
        if t_switch > 0.1:
            assert fn(t_switch * 0.5, delta) == 1

        # After switch: k=delta
        if t_switch < 0.9:
            assert fn((t_switch + 1.0) / 2, delta) == delta

    def test_schedule_fn_handles_delta_one(self):
        """Schedule function should return 1 when delta=1."""
        fn, _ = create_sensitivity_schedule_fn(tau=0.33, beta_max=10.0)
        assert fn(0.5, 1) == 1
        assert fn(0.0, 1) == 1
        assert fn(1.0, 1) == 1


class TestSensitivityDefaults:
    """Tests for sensitivity analysis default values."""

    def test_default_b_values(self):
        """DEFAULT_B_VALUES should contain baseline and variations."""
        assert 0.045 in DEFAULT_B_VALUES  # baseline
        assert len(DEFAULT_B_VALUES) >= 3

    def test_default_floor_values(self):
        """DEFAULT_FLOOR_VALUES should contain baseline and variations."""
        assert 0.20 in DEFAULT_FLOOR_VALUES  # baseline
        assert len(DEFAULT_FLOOR_VALUES) >= 3


class TestBaselineRunResult:
    """Tests for AnnealingRunResult with extended schedule types."""

    def test_result_with_always_k1(self):
        """AnnealingRunResult should accept always-k1 schedule type."""
        result = AnnealingRunResult(
            instance_label="GC-100",
            domain="gc",
            n=100,
            beta_max=5.0,
            seed=0,
            schedule_type="always-k1",
            final_violations=5.0,
            total_constraint_checks=500000,
            time_sec=5.0,
            time_constraint_checks_sec=3.0,
            tau=0.33,
            t_switch=None,
        )
        assert result.schedule_type == "always-k1"

    def test_result_with_const_fraction(self):
        """AnnealingRunResult should accept const-X% schedule types."""
        for stype in ["const-5%", "const-10%"]:
            result = AnnealingRunResult(
                instance_label="SAT-100",
                domain="sat",
                n=100,
                beta_max=10.0,
                seed=1,
                schedule_type=stype,
                final_violations=3.0,
                total_constraint_checks=750000,
                time_sec=7.0,
                time_constraint_checks_sec=5.0,
                tau=0.29,
                t_switch=None,
            )
            assert result.schedule_type == stype

    def test_result_with_beta_squared(self):
        """AnnealingRunResult should accept beta-squared schedule type."""
        result = AnnealingRunResult(
            instance_label="NQ-50",
            domain="nqueens",
            n=50,
            beta_max=10.0,
            seed=0,
            schedule_type="beta-squared",
            final_violations=2.0,
            total_constraint_checks=600000,
            time_sec=6.0,
            time_constraint_checks_sec=4.0,
            tau=1.0,
            t_switch=None,
        )
        assert result.schedule_type == "beta-squared"


class TestSensitivityRunResult:
    """Tests for SensitivityRunResult dataclass."""

    def test_result_creation(self):
        """SensitivityRunResult should be created with all fields."""
        result = SensitivityRunResult(
            instance_label="GC-100",
            domain="gc",
            n=100,
            beta_max=5.0,
            seed=0,
            schedule_type="scs",
            final_violations=2.5,
            total_constraint_checks=1000000,
            time_sec=10.5,
            time_constraint_checks_sec=8.2,
            tau=0.33,
            param_name="B",
            param_value=0.045,
            t_switch=0.72,
        )
        assert result.instance_label == "GC-100"
        assert result.param_name == "B"
        assert result.param_value == 0.045

    def test_result_to_dict(self):
        """to_dict should include all fields."""
        result = SensitivityRunResult(
            instance_label="SAT-100",
            domain="sat",
            n=100,
            beta_max=10.0,
            seed=5,
            schedule_type="scs",
            final_violations=1.5,
            total_constraint_checks=800000,
            time_sec=8.0,
            time_constraint_checks_sec=6.0,
            tau=0.29,
            param_name="f_min",
            param_value=0.20,
            t_switch=0.68,
        )
        d = result.to_dict()
        assert d["param_name"] == "f_min"
        assert d["param_value"] == 0.20
        assert "timestamp" in d


class TestBaselineJSONL:
    """Tests for baseline JSONL operations."""

    def test_append_and_load(self):
        """Should append results to JSONL and load them back."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"

            # Create and append results
            result1 = AnnealingRunResult(
                instance_label="GC-100",
                domain="gc",
                n=100,
                beta_max=5.0,
                seed=0,
                schedule_type="exact",
                final_violations=2.0,
                total_constraint_checks=1000000,
                time_sec=10.0,
                time_constraint_checks_sec=8.0,
                tau=0.33,
            )
            result2 = AnnealingRunResult(
                instance_label="GC-100",
                domain="gc",
                n=100,
                beta_max=5.0,
                seed=1,
                schedule_type="scs",
                final_violations=2.2,
                total_constraint_checks=600000,
                time_sec=6.0,
                time_constraint_checks_sec=4.0,
                tau=0.33,
                t_switch=0.72,
            )

            baselines_append_jsonl(result1, path)
            baselines_append_jsonl(result2, path)

            # Load back
            loaded = baselines_load_results(path)
            assert len(loaded) == 2
            assert loaded[0].schedule_type == "exact"
            assert loaded[1].schedule_type == "scs"

    def test_get_completed_runs(self):
        """Should correctly identify completed runs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"

            result = AnnealingRunResult(
                instance_label="SAT-100",
                domain="sat",
                n=100,
                beta_max=10.0,
                seed=5,
                schedule_type="const-10%",
                final_violations=3.0,
                total_constraint_checks=700000,
                time_sec=7.0,
                time_constraint_checks_sec=5.0,
                tau=0.29,
            )
            baselines_append_jsonl(result, path)

            completed = baselines_get_completed(path)
            assert ("SAT-100", 10.0, 5, "const-10%") in completed

    def test_get_completed_runs_empty_file(self):
        """Should return empty set for non-existent file."""
        completed = baselines_get_completed(Path("/nonexistent/file.jsonl"))
        assert completed == set()


class TestSensitivityJSONL:
    """Tests for sensitivity JSONL operations."""

    def test_append_and_load(self):
        """Should append sensitivity results and load them back."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"

            result = SensitivityRunResult(
                instance_label="GC-100",
                domain="gc",
                n=100,
                beta_max=5.0,
                seed=0,
                schedule_type="scs",
                final_violations=2.5,
                total_constraint_checks=900000,
                time_sec=9.0,
                time_constraint_checks_sec=7.0,
                tau=0.33,
                t_switch=0.72,
                param_name="B",
                param_value=0.06,
            )

            sensitivity_append_jsonl(result, path)

            loaded = sensitivity_load_results(path)
            assert len(loaded) == 1
            assert loaded[0].param_name == "B"
            assert loaded[0].param_value == 0.06

    def test_get_completed_runs(self):
        """Should correctly identify completed sensitivity runs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"

            result = SensitivityRunResult(
                instance_label="NQ-50",
                domain="nqueens",
                n=50,
                beta_max=10.0,
                seed=3,
                schedule_type="scs",
                final_violations=1.0,
                total_constraint_checks=500000,
                time_sec=5.0,
                time_constraint_checks_sec=3.0,
                tau=1.0,
                t_switch=0.80,
                param_name="f_min",
                param_value=0.25,
            )
            sensitivity_append_jsonl(result, path)

            completed = sensitivity_get_completed(path)
            assert ("NQ-50", "f_min", 0.25, 10.0, 3) in completed


class TestValidation:
    """Tests for input validation."""

    def test_baseline_invalid_instance(self):
        """Should raise error for unknown instance key."""
        with pytest.raises(ValueError, match="Unknown instance keys"):
            run_baseline_comparison(
                instances=["nonexistent-instance"],
                schedule_types=["exact"],
                beta_max_values=[1.0],
                n_seeds=1,
                device="cpu",
                output_path=Path("/tmp/test.jsonl"),
                warmup=False,
            )

    def test_baseline_invalid_schedule(self):
        """Should raise error for unknown schedule type."""
        with pytest.raises(ValueError, match="Unknown schedule types"):
            run_baseline_comparison(
                instances=["gc-100"],
                schedule_types=["invalid-schedule"],
                beta_max_values=[1.0],
                n_seeds=1,
                device="cpu",
                output_path=Path("/tmp/test.jsonl"),
                warmup=False,
            )

    def test_sensitivity_invalid_param(self):
        """Should raise error for invalid parameter name."""
        with pytest.raises(ValueError, match="must be 'B' or 'f_min'"):
            run_sensitivity_analysis(
                instances=["gc-100"],
                param_name="invalid",
                param_values=[0.05],
                beta_max_values=[1.0],
                n_seeds=1,
                device="cpu",
                output_path=Path("/tmp/test.jsonl"),
                warmup=False,
            )

    def test_sensitivity_invalid_instance(self):
        """Should raise error for unknown instance key."""
        with pytest.raises(ValueError, match="Unknown instance keys"):
            run_sensitivity_analysis(
                instances=["nonexistent"],
                param_name="B",
                param_values=[0.045],
                beta_max_values=[1.0],
                n_seeds=1,
                device="cpu",
                output_path=Path("/tmp/test.jsonl"),
                warmup=False,
            )


# =============================================================================
# PARALLELIZATION TESTS
# =============================================================================

from final.evaluation.run_baselines import (
    _BaselineTask,
    _compute_deterministic_seed as baselines_compute_seed,
    _append_jsonl_locked as baselines_append_locked,
)
from final.evaluation.run_sensitivity import (
    _SensitivityTask,
    _compute_deterministic_seed as sensitivity_compute_seed,
    _append_jsonl_locked as sensitivity_append_locked,
)
import inspect
from concurrent.futures import ThreadPoolExecutor


class TestBaselineDeterministicSeeding:
    """Tests for baseline runner deterministic seeding."""

    def test_same_inputs_same_seed(self):
        """Same (seed, beta_max) should produce same run_seed."""
        seed1 = baselines_compute_seed(5, 10.0)
        seed2 = baselines_compute_seed(5, 10.0)
        assert seed1 == seed2

    def test_different_seeds_different_output(self):
        """Different seeds should produce different run_seeds."""
        seed1 = baselines_compute_seed(1, 10.0)
        seed2 = baselines_compute_seed(2, 10.0)
        assert seed1 != seed2

    def test_different_beta_different_output(self):
        """Different beta_max should produce different run_seeds."""
        seed1 = baselines_compute_seed(5, 5.0)
        seed2 = baselines_compute_seed(5, 10.0)
        assert seed1 != seed2

    def test_counter_based_formula(self):
        """Seeding formula should be seed * 10000 + int(beta_max * 100)."""
        assert baselines_compute_seed(3, 7.5) == 3 * 10000 + int(7.5 * 100)
        assert baselines_compute_seed(0, 1.0) == 0 * 10000 + int(1.0 * 100)

    def test_seed_in_valid_range(self):
        """Run seeds should be positive integers."""
        for seed in [0, 1, 10, 100]:
            for beta in [1.0, 5.0, 10.0, 50.0]:
                result = baselines_compute_seed(seed, beta)
                assert result >= 0
                assert isinstance(result, int)


class TestSensitivityDeterministicSeeding:
    """Tests for sensitivity runner deterministic seeding."""

    def test_same_inputs_same_seed(self):
        """Same (seed, beta_max) should produce same run_seed."""
        seed1 = sensitivity_compute_seed(5, 10.0)
        seed2 = sensitivity_compute_seed(5, 10.0)
        assert seed1 == seed2

    def test_counter_based_formula(self):
        """Seeding formula should be seed * 10000 + int(beta_max * 100)."""
        assert sensitivity_compute_seed(3, 7.5) == 3 * 10000 + int(7.5 * 100)


class TestBaselineTaskDataclass:
    """Tests for _BaselineTask frozen dataclass."""

    def test_task_is_hashable(self):
        """Frozen task should be hashable for use in sets/dicts."""
        task = _BaselineTask(
            instance_label="GC-100",
            domain="gc",
            n=100,
            inst_params=(("p", 0.5),),
            beta_max=10.0,
            seed=0,
            schedule_type="scs",
            run_seed=100,
            tau=0.33,
        )
        # Should not raise
        hash(task)
        assert task in {task}

    def test_task_is_immutable(self):
        """Frozen task should reject attribute modification."""
        task = _BaselineTask(
            instance_label="GC-100",
            domain="gc",
            n=100,
            inst_params=(("p", 0.5),),
            beta_max=10.0,
            seed=0,
            schedule_type="scs",
            run_seed=100,
            tau=0.33,
        )
        with pytest.raises(Exception):  # FrozenInstanceError
            task.seed = 1


class TestSensitivityTaskDataclass:
    """Tests for _SensitivityTask frozen dataclass."""

    def test_task_is_hashable(self):
        """Frozen task should be hashable for use in sets/dicts."""
        task = _SensitivityTask(
            instance_label="GC-100",
            domain="gc",
            n=100,
            inst_params=(("p", 0.5),),
            beta_max=10.0,
            seed=0,
            run_seed=100,
            param_name="B",
            param_value=0.045,
            tau=0.33,
        )
        hash(task)
        assert task in {task}

    def test_task_is_immutable(self):
        """Frozen task should reject attribute modification."""
        task = _SensitivityTask(
            instance_label="GC-100",
            domain="gc",
            n=100,
            inst_params=(("p", 0.5),),
            beta_max=10.0,
            seed=0,
            run_seed=100,
            param_name="B",
            param_value=0.045,
            tau=0.33,
        )
        with pytest.raises(Exception):  # FrozenInstanceError
            task.param_value = 0.06


class TestBaselineFileLocking:
    """Tests for baseline runner file locking."""

    def test_single_write_succeeds(self, tmp_path):
        """Single write should succeed."""
        path = tmp_path / "test.jsonl"
        result = AnnealingRunResult(
            instance_label="GC-100",
            domain="gc",
            n=100,
            beta_max=5.0,
            seed=0,
            schedule_type="scs",
            final_violations=2.0,
            total_constraint_checks=1000000,
            time_sec=10.0,
            time_constraint_checks_sec=8.0,
            tau=0.33,
            t_switch=0.72,
        )
        baselines_append_locked(result, path)
        assert path.exists()
        with open(path) as f:
            lines = f.readlines()
        assert len(lines) == 1

    def test_multiple_sequential_writes(self, tmp_path):
        """Multiple sequential writes should all succeed."""
        path = tmp_path / "test.jsonl"
        for i in range(5):
            result = AnnealingRunResult(
                instance_label="GC-100",
                domain="gc",
                n=100,
                beta_max=5.0,
                seed=i,
                schedule_type="scs",
                final_violations=2.0,
                total_constraint_checks=1000000,
                time_sec=10.0,
                time_constraint_checks_sec=8.0,
                tau=0.33,
                t_switch=0.72,
            )
            baselines_append_locked(result, path)

        with open(path) as f:
            lines = f.readlines()
        assert len(lines) == 5

    def test_concurrent_writes_with_threads(self, tmp_path):
        """Concurrent writes from threads should not corrupt file."""
        path = tmp_path / "test.jsonl"
        n_writes = 20

        def write_result(seed: int):
            result = AnnealingRunResult(
                instance_label="GC-100",
                domain="gc",
                n=100,
                beta_max=5.0,
                seed=seed,
                schedule_type="scs",
                final_violations=2.0,
                total_constraint_checks=1000000,
                time_sec=10.0,
                time_constraint_checks_sec=8.0,
                tau=0.33,
                t_switch=0.72,
            )
            baselines_append_locked(result, path)

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(write_result, range(n_writes)))

        # Verify all writes succeeded and file is valid JSON
        with open(path) as f:
            lines = f.readlines()
        assert len(lines) == n_writes

        # Each line should be valid JSON
        for line in lines:
            json.loads(line)

    def test_creates_parent_directories(self, tmp_path):
        """Should create parent directories if they don't exist."""
        path = tmp_path / "nested" / "dirs" / "test.jsonl"
        result = AnnealingRunResult(
            instance_label="GC-100",
            domain="gc",
            n=100,
            beta_max=5.0,
            seed=0,
            schedule_type="scs",
            final_violations=2.0,
            total_constraint_checks=1000000,
            time_sec=10.0,
            time_constraint_checks_sec=8.0,
            tau=0.33,
            t_switch=0.72,
        )
        baselines_append_locked(result, path)
        assert path.exists()


class TestSensitivityFileLocking:
    """Tests for sensitivity runner file locking."""

    def test_single_write_succeeds(self, tmp_path):
        """Single write should succeed."""
        path = tmp_path / "test.jsonl"
        result = SensitivityRunResult(
            instance_label="GC-100",
            domain="gc",
            n=100,
            beta_max=5.0,
            seed=0,
            schedule_type="scs",
            final_violations=2.0,
            total_constraint_checks=1000000,
            time_sec=10.0,
            time_constraint_checks_sec=8.0,
            tau=0.33,
            t_switch=0.72,
            param_name="B",
            param_value=0.045,
        )
        sensitivity_append_locked(result, path)
        assert path.exists()

    def test_concurrent_writes_with_threads(self, tmp_path):
        """Concurrent writes from threads should not corrupt file."""
        path = tmp_path / "test.jsonl"
        n_writes = 20

        def write_result(seed: int):
            result = SensitivityRunResult(
                instance_label="GC-100",
                domain="gc",
                n=100,
                beta_max=5.0,
                seed=seed,
                schedule_type="scs",
                final_violations=2.0,
                total_constraint_checks=1000000,
                time_sec=10.0,
                time_constraint_checks_sec=8.0,
                tau=0.33,
                t_switch=0.72,
                param_name="B",
                param_value=0.045,
            )
            sensitivity_append_locked(result, path)

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(write_result, range(n_writes)))

        with open(path) as f:
            lines = f.readlines()
        assert len(lines) == n_writes


class TestBaselineAPICompatibility:
    """Tests for baseline runner API backwards compatibility."""

    def test_n_workers_has_default(self):
        """n_workers parameter should default to 1."""
        sig = inspect.signature(run_baseline_comparison)
        assert "n_workers" in sig.parameters
        assert sig.parameters["n_workers"].default == 1

    def test_old_calling_convention_works(self):
        """Calling without n_workers should work (backwards compatible)."""
        # Just verify the function accepts the old signature without n_workers
        # We don't actually run the experiments here
        sig = inspect.signature(run_baseline_comparison)
        params_without_defaults = [
            p for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty and p.name != "self"
        ]
        # Ensure n_workers is not required
        param_names = [p.name for p in params_without_defaults]
        assert "n_workers" not in param_names


class TestSensitivityAPICompatibility:
    """Tests for sensitivity runner API backwards compatibility."""

    def test_n_workers_has_default(self):
        """n_workers parameter should default to 1."""
        sig = inspect.signature(run_sensitivity_analysis)
        assert "n_workers" in sig.parameters
        assert sig.parameters["n_workers"].default == 1

    def test_old_calling_convention_works(self):
        """Calling without n_workers should work (backwards compatible)."""
        sig = inspect.signature(run_sensitivity_analysis)
        params_without_defaults = [
            p for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty and p.name != "self"
        ]
        param_names = [p.name for p in params_without_defaults]
        assert "n_workers" not in param_names
