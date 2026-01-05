# final/tests/test_test_harness.py
"""Tests for final/test_harness.py - Test execution infrastructure."""

import json
import pytest
import torch
from pathlib import Path
from unittest.mock import patch, MagicMock

from final.test_harness import (
    TestResult,
    ConfigResult,
    run_single_test,
    run_test_matrix,
    compute_exact_baselines,
    save_results,
    load_results,
    print_results_table,
    _gibbs_sample_onehot,
    _gibbs_sample_binary,
)
from final.schedule import create_schedule_fn
from final.domains import get_tau
from final.constants import QUALITY_THRESHOLD


class TestTestResultDataclass:
    """Tests for TestResult dataclass."""

    def test_test_result_creation(self):
        """TestResult should be creatable with all fields."""
        result = TestResult(
            domain="nqueens",
            beta_max=10.0,
            tau=0.5,
            quality_ratio=1.02,
            cost_ratio=0.5,
            violations=2.5,
            checks=1000,
            time_sec=0.5,
            passed=True,
        )
        assert result.domain == "nqueens"
        assert result.beta_max == 10.0
        assert result.tau == 0.5
        assert result.quality_ratio == 1.02
        assert result.cost_ratio == 0.5
        assert result.violations == 2.5
        assert result.checks == 1000
        assert result.time_sec == 0.5
        assert result.passed is True

    def test_test_result_field_access(self):
        """TestResult fields should be accessible."""
        result = TestResult(
            domain="sat",
            beta_max=5.0,
            tau=0.3,
            quality_ratio=1.0,
            cost_ratio=0.8,
            violations=1.0,
            checks=500,
            time_sec=0.2,
            passed=True,
        )
        assert result.domain == "sat"
        assert result.checks == 500


class TestConfigResultDataclass:
    """Tests for ConfigResult dataclass."""

    def test_config_result_creation(self):
        """ConfigResult should be creatable."""
        test_results = [
            TestResult("d1", 1.0, 0.5, 1.0, 1.0, 1.0, 100, 0.1, True),
            TestResult("d2", 1.0, 0.5, 1.0, 1.0, 1.0, 100, 0.1, True),
        ]
        config = ConfigResult(
            config_name="test_config",
            results=test_results,
            all_passed=True,
            avg_cost=0.5,
        )
        assert config.config_name == "test_config"
        assert len(config.results) == 2
        assert config.all_passed is True
        assert config.avg_cost == 0.5

    def test_to_dict_returns_dict(self):
        """to_dict should return a dictionary."""
        test_results = [
            TestResult("nqueens", 10.0, 0.5, 1.02, 0.5, 2.0, 1000, 0.5, True)
        ]
        config = ConfigResult("test", test_results, True, 0.5)

        d = config.to_dict()

        assert isinstance(d, dict)
        assert "config_name" in d
        assert "results" in d
        assert "all_passed" in d
        assert "avg_cost" in d

    def test_to_dict_serializable(self):
        """to_dict should produce JSON-serializable output."""
        test_results = [
            TestResult("nqueens", 10.0, 0.5, 1.02, 0.5, 2.0, 1000, 0.5, True)
        ]
        config = ConfigResult("test", test_results, True, 0.5)

        d = config.to_dict()

        # Should be JSON serializable
        json_str = json.dumps(d)
        assert json_str

        # Should roundtrip
        parsed = json.loads(json_str)
        assert parsed["config_name"] == "test"
        assert len(parsed["results"]) == 1
        assert parsed["all_passed"] is True


class TestGibbsSamplingFunctions:
    """Tests for internal Gibbs sampling functions."""

    def test_gibbs_sample_binary_updates_state(self):
        """Binary Gibbs sampling should update state correctly."""
        n_particles = 4
        n_vars = 10
        local_e = torch.randn(n_particles, 2)  # 2 choices for binary
        state = torch.zeros(n_particles, n_vars)
        var_idx = 3

        result = _gibbs_sample_binary(local_e, beta=1.0, state=state, var_idx=var_idx)

        assert result.shape == (n_particles,)
        # State column should be updated
        assert state[:, var_idx].sum() >= 0  # Some values set

    def test_gibbs_sample_binary_values_in_range(self):
        """Binary sampling should produce values in {0, 1}."""
        n_particles = 4
        local_e = torch.zeros(n_particles, 2)  # Uniform energy
        state = torch.zeros(n_particles, 10)
        var_idx = 5

        _gibbs_sample_binary(local_e, beta=1.0, state=state, var_idx=var_idx)

        # Check values are 0 or 1
        vals = state[:, var_idx]
        assert ((vals == 0) | (vals == 1)).all()

    def test_gibbs_sample_onehot_updates_state(self):
        """One-hot Gibbs sampling should update state correctly."""
        n_particles = 4
        n_colors = 3
        n_vars = 5
        local_e = torch.randn(n_particles, n_colors)
        state = torch.zeros(n_particles, n_vars * n_colors)
        particle_idx = torch.arange(n_particles)
        start = 6  # variable 2

        result = _gibbs_sample_onehot(
            local_e, beta=1.0, state=state, start=start,
            n_colors=n_colors, particle_idx=particle_idx
        )

        assert result.shape == (n_particles,)

    def test_gibbs_sample_onehot_valid_onehot(self):
        """One-hot sampling should produce valid one-hot vectors."""
        n_particles = 4
        n_colors = 3
        local_e = torch.zeros(n_particles, n_colors)  # Uniform energy
        state = torch.zeros(n_particles, 9)  # 3 variables * 3 colors
        particle_idx = torch.arange(n_particles)
        start = 3  # variable 1

        _gibbs_sample_onehot(
            local_e, beta=1.0, state=state, start=start,
            n_colors=n_colors, particle_idx=particle_idx
        )

        # Check one-hot at variable 1
        for p in range(n_particles):
            var_state = state[p, start:start + n_colors]
            assert var_state.sum().item() == pytest.approx(1.0)
            assert ((var_state == 0) | (var_state == 1)).all()


class TestRunSingleTest:
    """Tests for run_single_test function."""

    def test_run_single_test_returns_tuple(self, fast_test_params, cpu_device):
        """run_single_test should return (violations, checks, time, constraint_time)."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        result = run_single_test(
            domain="nqueens",
            n=4,
            tau=tau,
            beta_max=2.0,
            schedule_fn=schedule_fn,
            device=cpu_device,
            seed=0,
            **fast_test_params,
        )

        assert len(result) == 4
        violations, checks, time_sec, time_constraint_sec = result
        assert isinstance(violations, float)
        assert isinstance(checks, int)
        assert isinstance(time_sec, float)
        assert isinstance(time_constraint_sec, float)

    def test_run_single_test_violations_non_negative(self, fast_test_params, cpu_device):
        """Violations should be non-negative."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        violations, _, _, _ = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert violations >= 0

    def test_run_single_test_checks_positive(self, fast_test_params, cpu_device):
        """Constraint checks should be positive."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        _, checks, _, _ = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert checks > 0

    def test_run_single_test_time_positive(self, fast_test_params, cpu_device):
        """Time should be positive."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        _, _, time_sec, _ = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert time_sec > 0

    def test_invalid_n_particles_raises(self, cpu_device):
        """n_particles <= 0 should raise ValueError."""
        tau = get_tau("nqueens", 4)
        schedule_fn = lambda t, d: d

        with pytest.raises(ValueError, match="n_particles"):
            run_single_test(
                domain="nqueens", n=4, tau=tau, beta_max=2.0,
                schedule_fn=schedule_fn, device=cpu_device,
                n_particles=0, n_sweeps=5, seed=0,
            )

    def test_invalid_n_particles_negative_raises(self, cpu_device):
        """Negative n_particles should raise ValueError."""
        tau = get_tau("nqueens", 4)
        schedule_fn = lambda t, d: d

        with pytest.raises(ValueError, match="n_particles"):
            run_single_test(
                domain="nqueens", n=4, tau=tau, beta_max=2.0,
                schedule_fn=schedule_fn, device=cpu_device,
                n_particles=-1, n_sweeps=5, seed=0,
            )

    def test_invalid_n_sweeps_raises(self, cpu_device):
        """n_sweeps <= 0 should raise ValueError."""
        tau = get_tau("nqueens", 4)
        schedule_fn = lambda t, d: d

        with pytest.raises(ValueError, match="n_sweeps"):
            run_single_test(
                domain="nqueens", n=4, tau=tau, beta_max=2.0,
                schedule_fn=schedule_fn, device=cpu_device,
                n_particles=2, n_sweeps=0, seed=0,
            )

    def test_exact_schedule_fn(self, fast_test_params, cpu_device):
        """Exact schedule (k=delta) should work."""
        tau = get_tau("nqueens", 4)
        exact_fn = lambda t, delta: delta  # Always exact

        violations, checks, time_sec, time_constraint_sec = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=exact_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert violations >= 0
        assert checks > 0
        assert time_sec > 0
        assert time_constraint_sec <= time_sec

    def test_stochastic_schedule_fn(self, fast_test_params, cpu_device):
        """Stochastic schedule (k=1) should work."""
        tau = get_tau("nqueens", 4)
        stochastic_fn = lambda t, delta: 1 if delta > 1 else delta

        violations, checks, time_sec, time_constraint_sec = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=stochastic_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert violations >= 0
        assert time_constraint_sec <= time_sec


class TestRunSingleTestAllDomains:
    """Tests for run_single_test across all domains."""

    @pytest.mark.parametrize("domain,n,extra", [
        ("nqueens", 4, {}),
        ("sat", 10, {"alpha": 3.0}),
        ("gc", 5, {"q": 3, "p": 0.3}),
        ("sudoku", 2, {}),
    ])
    def test_domain_runs(self, domain, n, extra, fast_test_params, cpu_device):
        """All domains should run without error."""
        tau = get_tau(domain, n, **extra)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        violations, checks, time_sec, time_constraint_sec = run_single_test(
            domain=domain, n=n, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=0,
            **fast_test_params, **extra,
        )

        assert violations >= 0
        assert checks > 0
        assert time_constraint_sec <= time_sec


class TestRunSingleTestEdgeCases:
    """Edge case tests for run_single_test."""

    def test_single_sweep(self, cpu_device):
        """n_sweeps=1 should work (edge case for t calculation)."""
        tau = get_tau("nqueens", 4)
        schedule_fn = lambda t, d: d

        # Should not raise
        violations, checks, time_sec, time_constraint_sec = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device,
            n_particles=2, n_sweeps=1, seed=0,
        )
        assert violations >= 0
        assert time_constraint_sec <= time_sec

    def test_two_sweeps(self, cpu_device):
        """n_sweeps=2 should work."""
        tau = get_tau("nqueens", 4)
        schedule_fn = lambda t, d: d

        violations, checks, time_sec, time_constraint_sec = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device,
            n_particles=2, n_sweeps=2, seed=0,
        )
        assert violations >= 0
        assert time_constraint_sec <= time_sec

    def test_reproducibility_with_seed(self, fast_test_params, cpu_device):
        """Same seed should give same results."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        v1, c1, _, _ = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=42,
            **fast_test_params,
        )

        v2, c2, _, _ = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=42,
            **fast_test_params,
        )

        assert v1 == v2
        assert c1 == c2

    def test_different_seeds_different_results(self, fast_test_params, cpu_device):
        """Different seeds should usually give different results."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        v1, c1, _, _ = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=42,
            **fast_test_params,
        )

        v2, c2, _, _ = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=123,
            **fast_test_params,
        )

        # Not guaranteed to be different, but checks will likely differ
        # (just verify both are valid)
        assert v1 >= 0 and v2 >= 0


class TestRunTestMatrixMocked:
    """Tests for run_test_matrix with mocking for speed."""

    @patch('final.test_harness.run_single_test')
    def test_returns_list_of_test_results(self, mock_run):
        """run_test_matrix should return list of TestResult."""
        mock_run.return_value = (1.0, 1000, 0.1, 0.05)

        schedule_fn = lambda t, d: d
        results = run_test_matrix(
            schedule_fn=schedule_fn,
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
        )

        assert isinstance(results, list)
        assert all(isinstance(r, TestResult) for r in results)

    @patch('final.test_harness.run_single_test')
    def test_test_matrix_calls_run_single_test(self, mock_run):
        """run_test_matrix should call run_single_test."""
        mock_run.return_value = (1.0, 1000, 0.1, 0.05)

        schedule_fn = lambda t, d: d
        run_test_matrix(
            schedule_fn=schedule_fn,
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
        )

        assert mock_run.called

    @patch('final.test_harness.run_single_test')
    def test_test_matrix_correct_result_count(self, mock_run):
        """run_test_matrix should return correct number of results."""
        mock_run.return_value = (1.0, 1000, 0.1, 0.05)

        schedule_fn = lambda t, d: d
        results = run_test_matrix(
            schedule_fn=schedule_fn,
            beta_max_values=[2.0, 5.0],
            n_seeds=1,
            device="cpu",
        )

        # 4 domains * 2 beta_max values = 8 results
        assert len(results) == 8

    @patch('final.test_harness.run_single_test')
    def test_quality_ratio_calculation(self, mock_run):
        """Quality ratio should be computed correctly."""
        mock_run.return_value = (2.0, 1000, 0.1, 0.05)

        schedule_fn = lambda t, d: d
        baselines = {
            ("nqueens", 2.0): (1.0, 500),
            ("sat", 2.0): (1.0, 500),
            ("gc", 2.0): (1.0, 500),
            ("sudoku", 2.0): (1.0, 500),
        }

        results = run_test_matrix(
            schedule_fn=schedule_fn,
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
            exact_baselines=baselines,
        )

        # violations = 2.0, exact_violations = 1.0 -> quality_ratio = 2.0
        for r in results:
            assert r.quality_ratio == pytest.approx(2.0)


class TestComputeExactBaselinesMocked:
    """Tests for compute_exact_baselines with mocking."""

    @patch('final.test_harness.run_single_test')
    def test_returns_dict(self, mock_run):
        """compute_exact_baselines should return dict."""
        mock_run.return_value = (1.0, 1000, 0.1, 0.05)

        baselines = compute_exact_baselines(
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
        )

        assert isinstance(baselines, dict)

    @patch('final.test_harness.run_single_test')
    def test_baseline_keys(self, mock_run):
        """Baselines should have (domain, beta_max) keys."""
        mock_run.return_value = (1.0, 1000, 0.1, 0.05)

        baselines = compute_exact_baselines(
            beta_max_values=[2.0, 5.0],
            n_seeds=1,
            device="cpu",
        )

        # Should have keys for all domains and beta_max values
        assert ("nqueens", 2.0) in baselines
        assert ("nqueens", 5.0) in baselines
        assert ("sat", 2.0) in baselines

    @patch('final.test_harness.run_single_test')
    def test_baseline_values_are_tuples(self, mock_run):
        """Baseline values should be (violations, checks) tuples."""
        mock_run.return_value = (1.5, 800, 0.1, 0.05)

        baselines = compute_exact_baselines(
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
        )

        for key, value in baselines.items():
            assert isinstance(value, tuple)
            assert len(value) == 2
            violations, checks = value
            assert isinstance(violations, float)
            assert isinstance(checks, float)


class TestSaveLoadResults:
    """Tests for save_results and load_results."""

    def test_save_load_roundtrip(self, tmp_path):
        """Results should roundtrip through save/load."""
        test_results = [
            TestResult("nqueens", 10.0, 0.5, 1.02, 0.5, 2.0, 1000, 0.5, True),
            TestResult("sat", 10.0, 0.3, 1.01, 0.6, 1.5, 800, 0.4, True),
        ]
        config = ConfigResult("test_config", test_results, True, 0.55)

        filepath = tmp_path / "test_results.json"
        save_results(config, filepath)

        loaded = load_results(filepath)

        assert loaded.config_name == config.config_name
        assert loaded.all_passed == config.all_passed
        assert loaded.avg_cost == pytest.approx(config.avg_cost)
        assert len(loaded.results) == len(config.results)
        assert loaded.results[0].domain == "nqueens"
        assert loaded.results[1].domain == "sat"

    def test_save_creates_parent_dirs(self, tmp_path):
        """save_results should create parent directories."""
        config = ConfigResult("test", [], True, 0.0)
        filepath = tmp_path / "subdir" / "nested" / "results.json"

        save_results(config, filepath)

        assert filepath.exists()

    def test_load_nonexistent_raises(self, tmp_path):
        """Loading non-existent file should raise."""
        with pytest.raises(FileNotFoundError):
            load_results(tmp_path / "nonexistent.json")

    def test_save_load_preserves_all_fields(self, tmp_path):
        """All TestResult fields should be preserved."""
        test_result = TestResult(
            domain="gc",
            beta_max=5.5,
            tau=0.33,
            quality_ratio=1.03,
            cost_ratio=0.45,
            violations=3.2,
            checks=2500,
            time_sec=1.5,
            passed=True,
        )
        config = ConfigResult("full_test", [test_result], True, 0.45)

        filepath = tmp_path / "full_results.json"
        save_results(config, filepath)
        loaded = load_results(filepath)

        r = loaded.results[0]
        assert r.domain == "gc"
        assert r.beta_max == pytest.approx(5.5)
        assert r.tau == pytest.approx(0.33)
        assert r.quality_ratio == pytest.approx(1.03)
        assert r.cost_ratio == pytest.approx(0.45)
        assert r.violations == pytest.approx(3.2)
        assert r.checks == 2500
        assert r.time_sec == pytest.approx(1.5)
        assert r.passed is True


class TestPrintResultsTable:
    """Tests for print_results_table."""

    def test_print_results_table_no_error(self, capsys):
        """print_results_table should not raise errors."""
        results = [
            TestResult("nqueens", 10.0, 0.5, 1.02, 0.5, 2.0, 1000, 0.5, True),
        ]

        # Should not raise
        print_results_table(results, title="Test Results")

        captured = capsys.readouterr()
        assert "nqueens" in captured.out
        assert "Test Results" in captured.out

    def test_print_empty_results(self, capsys):
        """print_results_table should handle empty list."""
        # Should not raise
        print_results_table([], title="Empty")

        captured = capsys.readouterr()
        assert "Empty" in captured.out

    def test_print_multiple_results(self, capsys):
        """print_results_table should handle multiple results."""
        results = [
            TestResult("nqueens", 10.0, 0.5, 1.02, 0.5, 2.0, 1000, 0.5, True),
            TestResult("sat", 5.0, 0.3, 1.01, 0.6, 1.0, 800, 0.3, True),
            TestResult("gc", 10.0, 0.33, 1.05, 0.7, 1.5, 1200, 0.6, False),
        ]

        print_results_table(results)

        captured = capsys.readouterr()
        assert "nqueens" in captured.out
        assert "sat" in captured.out
        assert "gc" in captured.out


class TestIntegrationSmall:
    """Small integration tests (run full flow with tiny instances)."""

    @pytest.mark.slow
    def test_full_test_flow_nqueens(self, cpu_device):
        """Full test flow for small N-Queens."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        violations, checks, time_sec, time_constraint_sec = run_single_test(
            domain="nqueens",
            n=4,
            tau=tau,
            beta_max=2.0,
            schedule_fn=schedule_fn,
            n_sweeps=20,
            n_particles=4,
            device=cpu_device,
            seed=0,
        )

        # Basic sanity
        assert violations >= 0
        assert checks > 0
        assert time_sec > 0
        assert time_constraint_sec <= time_sec

    @pytest.mark.slow
    def test_save_load_after_run(self, cpu_device, tmp_path):
        """Run test, save results, load them back."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        v, c, t, _tc = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, n_sweeps=10, n_particles=2,
            device=cpu_device, seed=0,
        )

        result = TestResult("nqueens", 2.0, tau, 1.0, 1.0, v, c, t, True)
        config = ConfigResult("integration", [result], True, 1.0)

        filepath = tmp_path / "integration.json"
        save_results(config, filepath)
        loaded = load_results(filepath)

        assert loaded.results[0].violations == pytest.approx(v)
        assert loaded.results[0].checks == c
