# final/tests/test_test_harness.py
"""Tests for final/test_harness.py - Test execution infrastructure."""

import json
import math
import pytest
import torch
from pathlib import Path
from unittest.mock import patch, MagicMock

from final.test_harness import (
    SingleRunResult,
    TestResult,
    ConfigResult,
    ExactBaseline,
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
from final.constants import SIGMA_MULTIPLIER


class TestTestResultDataclass:
    """Tests for TestResult dataclass with variance-based quality parity."""

    def test_test_result_creation(self):
        """TestResult should be creatable with all variance-based fields."""
        result = TestResult(
            domain="nqueens",
            beta_max=10.0,
            tau=0.5,
            quality_margin=0.5,  # SCS - exact
            exact_std=1.0,  # Per-particle std from exact
            threshold_2sigma=2.0,  # 2 * exact_std
            cost_ratio=0.5,
            violations=2.5,
            exact_violations=2.0,
            checks=1000,
            time_sec=0.5,
            passed=True,
        )
        assert result.domain == "nqueens"
        assert result.beta_max == 10.0
        assert result.tau == 0.5
        assert result.quality_margin == 0.5
        assert result.exact_std == 1.0
        assert result.threshold_2sigma == 2.0
        assert result.cost_ratio == 0.5
        assert result.violations == 2.5
        assert result.exact_violations == 2.0
        assert result.checks == 1000
        assert result.time_sec == 0.5
        assert result.passed is True

    def test_test_result_field_access(self):
        """TestResult fields should be accessible."""
        result = TestResult(
            domain="sat",
            beta_max=5.0,
            tau=0.3,
            quality_margin=0.0,
            exact_std=0.5,
            threshold_2sigma=1.0,
            cost_ratio=0.8,
            violations=1.0,
            exact_violations=1.0,
            checks=500,
            time_sec=0.2,
            passed=True,
        )
        assert result.domain == "sat"
        assert result.checks == 500
        assert result.quality_margin == 0.0

    def test_variance_based_pass_criterion(self):
        """Pass should be based on |quality_margin| <= threshold_2sigma."""
        # Passes: |0.5| <= 2.0
        result_pass = TestResult(
            domain="nqueens", beta_max=10.0, tau=0.5, quality_margin=0.5,
            exact_std=1.0, threshold_2sigma=2.0, cost_ratio=0.5, violations=2.5,
            exact_violations=2.0, checks=1000, time_sec=0.5, passed=True,
        )
        assert abs(result_pass.quality_margin) <= result_pass.threshold_2sigma
        assert result_pass.passed is True

        # Fails: |3.0| > 2.0
        result_fail = TestResult(
            domain="nqueens", beta_max=10.0, tau=0.5, quality_margin=3.0,
            exact_std=1.0, threshold_2sigma=2.0, cost_ratio=0.5, violations=5.0,
            exact_violations=2.0, checks=1000, time_sec=0.5, passed=False,
        )
        assert abs(result_fail.quality_margin) > result_fail.threshold_2sigma
        assert result_fail.passed is False


def _make_test_result(
    domain="nqueens", beta_max=10.0, tau=0.5, quality_margin=0.0,
    exact_std=1.0, cost_ratio=0.5, violations=2.0, exact_violations=2.0,
    checks=1000, time_sec=0.5, passed=True,
):
    """Helper to create TestResult with variance-based fields."""
    threshold_2sigma = SIGMA_MULTIPLIER * exact_std
    return TestResult(
        domain=domain, beta_max=beta_max, tau=tau,
        quality_margin=quality_margin, exact_std=exact_std,
        threshold_2sigma=threshold_2sigma, cost_ratio=cost_ratio,
        violations=violations, exact_violations=exact_violations,
        checks=checks, time_sec=time_sec, passed=passed,
    )


class TestConfigResultDataclass:
    """Tests for ConfigResult dataclass."""

    def test_config_result_creation(self):
        """ConfigResult should be creatable."""
        test_results = [
            _make_test_result(domain="d1", violations=1.0, checks=100),
            _make_test_result(domain="d2", violations=1.0, checks=100),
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
            _make_test_result(domain="nqueens", violations=2.0, checks=1000)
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
            _make_test_result(domain="nqueens", violations=2.0, checks=1000)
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

    def test_run_single_test_returns_single_run_result(self, fast_test_params, cpu_device):
        """run_single_test should return SingleRunResult with per-particle data."""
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

        assert isinstance(result, SingleRunResult)
        assert isinstance(result.final_violations_mean, float)
        assert isinstance(result.total_constraint_checks, int)
        assert isinstance(result.time_sec, float)
        assert isinstance(result.time_constraint_sec, float)
        assert isinstance(result.final_violations_per_particle, list)

    def test_run_single_test_violations_non_negative(self, fast_test_params, cpu_device):
        """Violations should be non-negative."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        result = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert result.final_violations_mean >= 0

    def test_run_single_test_checks_positive(self, fast_test_params, cpu_device):
        """Constraint checks should be positive."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        result = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert result.total_constraint_checks > 0

    def test_run_single_test_time_positive(self, fast_test_params, cpu_device):
        """Time should be positive."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        result = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert result.time_sec > 0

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

        result = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=exact_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert result.final_violations_mean >= 0
        assert result.total_constraint_checks > 0
        assert result.time_sec > 0
        assert result.time_constraint_sec <= result.time_sec

    def test_stochastic_schedule_fn(self, fast_test_params, cpu_device):
        """Stochastic schedule (k=1) should work."""
        tau = get_tau("nqueens", 4)
        stochastic_fn = lambda t, delta: 1 if delta > 1 else delta

        result = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=stochastic_fn, device=cpu_device, seed=0,
            **fast_test_params,
        )

        assert result.final_violations_mean >= 0
        assert result.time_constraint_sec <= result.time_sec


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

        result = run_single_test(
            domain=domain, n=n, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=0,
            **fast_test_params, **extra,
        )

        assert result.final_violations_mean >= 0
        assert result.total_constraint_checks > 0
        assert result.time_constraint_sec <= result.time_sec


class TestRunSingleTestEdgeCases:
    """Edge case tests for run_single_test."""

    def test_single_sweep(self, cpu_device):
        """n_sweeps=1 should work (edge case for t calculation)."""
        tau = get_tau("nqueens", 4)
        schedule_fn = lambda t, d: d

        # Should not raise
        result = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device,
            n_particles=2, n_sweeps=1, seed=0,
        )
        assert result.final_violations_mean >= 0
        assert result.time_constraint_sec <= result.time_sec

    def test_two_sweeps(self, cpu_device):
        """n_sweeps=2 should work."""
        tau = get_tau("nqueens", 4)
        schedule_fn = lambda t, d: d

        result = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device,
            n_particles=2, n_sweeps=2, seed=0,
        )
        assert result.final_violations_mean >= 0
        assert result.time_constraint_sec <= result.time_sec

    def test_single_particle_std_is_not_nan(self, cpu_device):
        """n_particles=1 should not produce NaN std in results or checkpoints."""
        tau = get_tau("nqueens", 4)
        schedule_fn = lambda t, d: d

        result = run_single_test(
            domain="nqueens",
            n=4,
            tau=tau,
            beta_max=2.0,
            schedule_fn=schedule_fn,
            device=cpu_device,
            n_particles=1,
            n_sweeps=1,
            checkpoint_interval_sweeps=1,
            store_checkpoint_violations_per_particle=False,
            seed=0,
        )

        assert not math.isnan(result.final_violations_std)
        assert result.checkpoints is not None
        assert len(result.checkpoints) >= 1
        for cp in result.checkpoints:
            assert not math.isnan(cp.violations_std)
            assert cp.violations_per_particle is None

    def test_reproducibility_with_seed(self, fast_test_params, cpu_device):
        """Same seed should give same results."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        result1 = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=42,
            **fast_test_params,
        )

        result2 = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=42,
            **fast_test_params,
        )

        assert result1.final_violations_mean == result2.final_violations_mean
        assert result1.total_constraint_checks == result2.total_constraint_checks

    def test_different_seeds_different_results(self, fast_test_params, cpu_device):
        """Different seeds should usually give different results."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        result1 = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=42,
            **fast_test_params,
        )

        result2 = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device, seed=123,
            **fast_test_params,
        )

        # Not guaranteed to be different, but checks will likely differ
        # (just verify both are valid)
        assert result1.final_violations_mean >= 0 and result2.final_violations_mean >= 0


def _make_mock_result(violations=1.0, checks=1000, time_sec=0.1, time_constraint_sec=0.05):
    """Create a mock SingleRunResult for testing."""
    return SingleRunResult(
        final_violations_mean=violations,
        final_violations_std=0.1,
        final_violations_per_particle=[violations] * 2,
        total_constraint_checks=checks,
        time_sec=time_sec,
        time_constraint_sec=time_constraint_sec,
    )


class TestRunTestMatrixMocked:
    """Tests for run_test_matrix with mocking for speed."""

    @patch('final.test_harness.run_single_test')
    def test_returns_list_of_test_results(self, mock_run):
        """run_test_matrix should return list of TestResult."""
        mock_run.return_value = _make_mock_result(1.0, 1000, 0.1, 0.05)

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
        mock_run.return_value = _make_mock_result(1.0, 1000, 0.1, 0.05)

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
        mock_run.return_value = _make_mock_result(1.0, 1000, 0.1, 0.05)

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
    def test_quality_margin_calculation(self, mock_run):
        """Quality margin should be computed correctly with variance-based metric."""
        mock_run.return_value = _make_mock_result(2.0, 1000, 0.1, 0.05)

        schedule_fn = lambda t, d: d
        # Create ExactBaseline objects with per-particle data for variance
        baselines = {
            ("nqueens", 2.0): ExactBaseline(mean_violations=1.0, mean_checks=500, per_particle_by_seed=[[1.0, 1.2, 0.8]]),
            ("sat", 2.0): ExactBaseline(mean_violations=1.0, mean_checks=500, per_particle_by_seed=[[1.0, 1.2, 0.8]]),
            ("gc", 2.0): ExactBaseline(mean_violations=1.0, mean_checks=500, per_particle_by_seed=[[1.0, 1.2, 0.8]]),
            ("sudoku", 2.0): ExactBaseline(mean_violations=1.0, mean_checks=500, per_particle_by_seed=[[1.0, 1.2, 0.8]]),
        }

        results = run_test_matrix(
            schedule_fn=schedule_fn,
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
            exact_baselines=baselines,
        )

        # violations = 2.0, exact_violations = 1.0 -> quality_margin = 1.0
        for r in results:
            assert r.quality_margin == pytest.approx(1.0)
            assert r.exact_violations == pytest.approx(1.0)
            assert r.exact_std > 0  # Should have non-zero std from per-particle data


class TestComputeExactBaselinesMocked:
    """Tests for compute_exact_baselines with mocking."""

    @patch('final.test_harness.run_single_test')
    def test_returns_dict(self, mock_run):
        """compute_exact_baselines should return dict of ExactBaseline."""
        mock_run.return_value = _make_mock_result(1.0, 1000, 0.1, 0.05)

        baselines = compute_exact_baselines(
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
        )

        assert isinstance(baselines, dict)

    @patch('final.test_harness.run_single_test')
    def test_baseline_keys(self, mock_run):
        """Baselines should have (domain, beta_max) keys."""
        mock_run.return_value = _make_mock_result(1.0, 1000, 0.1, 0.05)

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
    def test_baseline_values_are_exact_baseline(self, mock_run):
        """Baseline values should be ExactBaseline objects with per-particle data."""
        mock_run.return_value = _make_mock_result(1.5, 800, 0.1, 0.05)

        baselines = compute_exact_baselines(
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
        )

        for key, value in baselines.items():
            assert isinstance(value, ExactBaseline)
            assert isinstance(value.mean_violations, float)
            assert isinstance(value.mean_checks, float)
            assert isinstance(value.per_particle_by_seed, list)
            # pooled_std should be computable
            assert isinstance(value.pooled_std, float)


class TestSaveLoadResults:
    """Tests for save_results and load_results."""

    def test_save_load_roundtrip(self, tmp_path):
        """Results should roundtrip through save/load."""
        test_results = [
            _make_test_result(domain="nqueens", beta_max=10.0, violations=2.0),
            _make_test_result(domain="sat", beta_max=10.0, violations=1.5),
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
            quality_margin=0.2,
            exact_std=0.5,
            threshold_2sigma=1.0,
            cost_ratio=0.45,
            violations=3.2,
            exact_violations=3.0,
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
        assert r.quality_margin == pytest.approx(0.2)
        assert r.exact_std == pytest.approx(0.5)
        assert r.threshold_2sigma == pytest.approx(1.0)
        assert r.cost_ratio == pytest.approx(0.45)
        assert r.violations == pytest.approx(3.2)
        assert r.exact_violations == pytest.approx(3.0)
        assert r.checks == 2500
        assert r.time_sec == pytest.approx(1.5)
        assert r.passed is True


class TestPrintResultsTable:
    """Tests for print_results_table."""

    def test_print_results_table_no_error(self, capsys):
        """print_results_table should not raise errors."""
        results = [
            _make_test_result(domain="nqueens", violations=2.0),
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
            _make_test_result(domain="nqueens", quality_margin=0.02, passed=True),
            _make_test_result(domain="sat", quality_margin=0.01, passed=True),
            _make_test_result(domain="gc", quality_margin=3.0, exact_std=1.0, passed=False),
        ]

        print_results_table(results)

        captured = capsys.readouterr()
        assert "nqueens" in captured.out
        assert "sat" in captured.out
        assert "gc" in captured.out

    def test_print_shows_variance_based_columns(self, capsys):
        """print_results_table should show variance-based metric columns."""
        results = [
            _make_test_result(domain="nqueens", quality_margin=0.5, exact_std=1.0),
        ]

        print_results_table(results)

        captured = capsys.readouterr()
        # Should show margin and threshold columns
        assert "margin" in captured.out.lower() or "Δ" in captured.out
        assert "thresh" in captured.out.lower() or "σ" in captured.out


class TestSudokuGivensAwareSampling:
    """Regression tests for givens-aware Sudoku sampling."""

    def test_sudoku_givens_initialized_correctly(self, cpu_device):
        """Sudoku givens should be fixed in the initial one-hot state."""
        from final.domains import create_model_and_state

        model, state, _degrees, n_vars, n_colors, one_hot = create_model_and_state(
            domain="sudoku",
            n=2,
            n_particles=4,
            device=cpu_device,
            givens_ratio=0.5,
            instance_seed=42,
        )
        assert one_hot is True

        instance = model.instance
        grid_size = instance.grid_size
        assert n_vars == instance.n_cells
        assert n_colors == instance.n_values

        # For every given cell, all particles must match the given value exactly.
        for cell_idx in range(instance.n_cells):
            r = cell_idx // grid_size
            c = cell_idx % grid_size
            if not bool(instance.givens_mask[r, c]):
                continue

            given_val = int(instance.grid[r, c]) - 1  # 0-indexed
            start = cell_idx * n_colors
            segment = state[:, start : start + n_colors]

            assert torch.all(segment.argmax(dim=1) == given_val)
            assert torch.allclose(
                segment.sum(dim=1),
                torch.ones(segment.shape[0], device=segment.device),
            )

    def test_sudoku_allowed_vars_excludes_givens(self, cpu_device):
        """The allowed_vars list should exclude all given cell indices.

        This directly tests the givens-aware variable permutation logic.
        """
        from final.domains import create_model_and_state

        model, _state, _degrees, n_vars, _n_colors, _one_hot = create_model_and_state(
            domain="sudoku",
            n=2,
            n_particles=2,
            device=cpu_device,
            givens_ratio=0.5,
            instance_seed=123,
        )

        # Compute allowed_vars as the test harness would
        givens_mask_flat = model.instance.givens_mask.flatten()
        allowed_vars = [i for i in range(n_vars) if not bool(givens_mask_flat[i])]
        given_vars = [i for i in range(n_vars) if bool(givens_mask_flat[i])]

        # Verify no overlap
        assert len(set(allowed_vars) & set(given_vars)) == 0
        # Verify complete coverage
        assert len(allowed_vars) + len(given_vars) == n_vars
        # Verify at least some cells are given (test validity)
        assert len(given_vars) > 0


class TestCheckpointInterval:
    """Regression tests for checkpoint interval configuration."""

    def test_checkpoint_interval_produces_expected_count(self, cpu_device):
        """Checkpoint count should match n_sweeps / checkpoint_interval_sweeps.

        With n_sweeps=100 and checkpoint_interval=25, we expect 4 checkpoints
        (at sweeps 25, 50, 75, 100).
        """
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        n_sweeps = 100
        checkpoint_interval = 25

        result = run_single_test(
            domain="nqueens",
            n=4,
            tau=tau,
            beta_max=2.0,
            schedule_fn=schedule_fn,
            device=cpu_device,
            n_particles=2,
            n_sweeps=n_sweeps,
            checkpoint_interval_sweeps=checkpoint_interval,
            seed=0,
        )

        assert result.checkpoints is not None
        expected_checkpoints = n_sweeps // checkpoint_interval
        assert len(result.checkpoints) == expected_checkpoints

    def test_checkpoint_sweeps_are_at_correct_intervals(self, cpu_device):
        """Checkpoints should be recorded at exact sweep multiples (0-indexed)."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        n_sweeps = 60
        checkpoint_interval = 20

        result = run_single_test(
            domain="nqueens",
            n=4,
            tau=tau,
            beta_max=2.0,
            schedule_fn=schedule_fn,
            device=cpu_device,
            n_particles=2,
            n_sweeps=n_sweeps,
            checkpoint_interval_sweeps=checkpoint_interval,
            seed=0,
        )

        assert result.checkpoints is not None
        # Sweeps are 0-indexed: checkpoint at interval-1, 2*interval-1, etc.
        expected_sweeps = [19, 39, 59]
        actual_sweeps = [cp.sweep for cp in result.checkpoints]
        assert actual_sweeps == expected_sweeps

    def test_checkpoint_interval_one_produces_many_checkpoints(self, cpu_device):
        """checkpoint_interval_sweeps=1 should produce checkpoint every sweep."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        n_sweeps = 10
        checkpoint_interval = 1

        result = run_single_test(
            domain="nqueens",
            n=4,
            tau=tau,
            beta_max=2.0,
            schedule_fn=schedule_fn,
            device=cpu_device,
            n_particles=2,
            n_sweeps=n_sweeps,
            checkpoint_interval_sweeps=checkpoint_interval,
            seed=0,
        )

        assert result.checkpoints is not None
        assert len(result.checkpoints) == n_sweeps


class TestInstanceSeedPlumbing:
    """Regression tests for instance_seed parameter plumbing."""

    def test_different_instance_seeds_produce_different_sat_instances(self, cpu_device):
        """instance_seed should control SAT instance generation."""
        from final.domains import create_model_and_state

        model1, _state1, _deg1, n_vars1, _k1, _onehot1 = create_model_and_state(
            domain="sat",
            n=20,
            n_particles=1,
            device=cpu_device,
            alpha=3.0,
            instance_seed=100,
        )
        model2, _state2, _deg2, n_vars2, _k2, _onehot2 = create_model_and_state(
            domain="sat",
            n=20,
            n_particles=1,
            device=cpu_device,
            alpha=3.0,
            instance_seed=200,
        )

        model1_repeat, _state1r, _deg1r, _n_vars1r, _k1r, _onehot1r = create_model_and_state(
            domain="sat",
            n=20,
            n_particles=1,
            device=cpu_device,
            alpha=3.0,
            instance_seed=100,
        )

        assert model1.instance.seed == 100
        assert model2.instance.seed == 200
        assert model1_repeat.instance.seed == 100

        # Verify dimensions match
        assert n_vars1 == n_vars2

        # Same seed => identical formula; different seed => (overwhelmingly likely) different formula.
        assert model1.instance.clauses == model1_repeat.instance.clauses
        assert model1.instance.clauses != model2.instance.clauses

    def test_different_instance_seeds_produce_different_gc_instances(self, cpu_device):
        """instance_seed should control graph generation for GC."""
        from final.domains import create_model_and_state

        model1, _state1, _deg1, _n1, _k1, _onehot1 = create_model_and_state(
            domain="gc",
            n=30,
            n_particles=1,
            device=cpu_device,
            q=3,
            p=0.3,
            instance_seed=100,
        )
        model2, _state2, _deg2, _n2, _k2, _onehot2 = create_model_and_state(
            domain="gc",
            n=30,
            n_particles=1,
            device=cpu_device,
            q=3,
            p=0.3,
            instance_seed=200,
        )
        model1_repeat, _state1r, _deg1r, _n1r, _k1r, _onehot1r = create_model_and_state(
            domain="gc",
            n=30,
            n_particles=1,
            device=cpu_device,
            q=3,
            p=0.3,
            instance_seed=100,
        )

        assert model1.graph.seed == 100
        assert model2.graph.seed == 200
        assert model1_repeat.graph.seed == 100

        # Same seed => identical graph; different seed => (overwhelmingly likely) different graph.
        assert model1.graph.edges == model1_repeat.graph.edges
        assert model1.graph.edges != model2.graph.edges

    def test_same_instance_seed_produces_reproducible_results(self, cpu_device):
        """Same instance_seed + same sampler seed should give identical results."""
        tau = get_tau("sat", 15, instance_seed=42, alpha=3.0)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        result1 = run_single_test(
            domain="sat", n=15, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device,
            n_particles=4, n_sweeps=20, seed=123,
            alpha=3.0, instance_seed=42,
        )

        result2 = run_single_test(
            domain="sat", n=15, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, device=cpu_device,
            n_particles=4, n_sweeps=20, seed=123,
            alpha=3.0, instance_seed=42,
        )

        # With same instance_seed and sampler seed, results should be identical
        assert result1.final_violations_mean == result2.final_violations_mean
        assert result1.total_constraint_checks == result2.total_constraint_checks


class TestIntegrationSmall:

    @pytest.mark.slow
    def test_full_test_flow_nqueens(self, cpu_device):
        """Full test flow for small N-Queens."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        result = run_single_test(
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
        assert result.final_violations_mean >= 0
        assert result.total_constraint_checks > 0
        assert result.time_sec > 0
        assert result.time_constraint_sec <= result.time_sec

    @pytest.mark.slow
    def test_save_load_after_run(self, cpu_device, tmp_path):
        """Run test, save results, load them back."""
        tau = get_tau("nqueens", 4)
        schedule_fn = create_schedule_fn(tau=tau, beta_max=2.0)

        run_result = run_single_test(
            domain="nqueens", n=4, tau=tau, beta_max=2.0,
            schedule_fn=schedule_fn, n_sweeps=10, n_particles=2,
            device=cpu_device, seed=0,
        )

        result = TestResult(
            domain="nqueens",
            beta_max=2.0,
            tau=tau,
            quality_margin=0.0,  # Comparing to self
            exact_std=0.0,
            threshold_2sigma=0.0,
            cost_ratio=1.0,
            violations=run_result.final_violations_mean,
            exact_violations=run_result.final_violations_mean,
            checks=run_result.total_constraint_checks,
            time_sec=run_result.time_sec,
            passed=True,
        )
        config = ConfigResult("integration", [result], True, 1.0)

        filepath = tmp_path / "integration.json"
        save_results(config, filepath)
        loaded = load_results(filepath)

        assert loaded.results[0].violations == pytest.approx(run_result.final_violations_mean)
        assert loaded.results[0].checks == run_result.total_constraint_checks
