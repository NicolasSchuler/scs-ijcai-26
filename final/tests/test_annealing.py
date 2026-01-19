# final/tests/test_annealing.py
"""Tests for final/evaluation/ annealing experiments."""

import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from final.evaluation.annealing_config import (
    ANNEALING_INSTANCES,
    DEFAULT_BETA_MAX_VALUES,
    DEFAULT_N_SEEDS,
    AnnealingRunResult,
    InstanceConfig,
)
from final.evaluation.annealing_runner import (
    _AnnealingTask,
    _annealing_worker,
    _append_jsonl,
    _format_time,
    _get_completed_runs,
    _print_progress,
    _run_single,
    _run_warmup,
    load_results_jsonl,
    print_summary,
    run_annealing_comparison,
    run_annealing_with_configs,
)


class TestInstanceConfig:
    """Tests for InstanceConfig dataclass."""

    def test_instance_config_creation(self):
        """InstanceConfig should be created with all fields."""
        config = InstanceConfig(
            domain="nqueens",
            n=50,
            label="NQ-50",
            params={},
        )
        assert config.domain == "nqueens"
        assert config.n == 50
        assert config.label == "NQ-50"
        assert config.params == {}

    def test_instance_config_with_params(self):
        """InstanceConfig should support extra params."""
        config = InstanceConfig(
            domain="gc",
            n=100,
            label="GC-100",
            params={"q": 3, "p": 0.15},
        )
        assert config.params["q"] == 3
        assert config.params["p"] == 0.15

    def test_instance_config_frozen(self):
        """InstanceConfig should be immutable."""
        config = InstanceConfig("nqueens", 50, "NQ-50", {})
        with pytest.raises(AttributeError):
            config.n = 100  # type: ignore[misc]  # Intentional mutation test

    def test_annealing_instances_registry(self):
        """ANNEALING_INSTANCES should have expected keys."""
        expected_keys = {
            # Original instances
            "gc-100", "sat-100", "sudoku-9", "nq-50",
            # Hard SAT instances (phase transition)
            "sat-100-hard-4.0", "sat-100-hard-4.1", "sat-100-hard-4.26",
            "sat-150-hard-4.0", "sat-150-hard-4.1", "sat-150-hard-4.26",
            # Hard GC instances (3-colorability phase transition)
            "gc-100-hard-4.03", "gc-100-hard-4.5", "gc-150-hard-4.03",
            # Pilot-calibrated instances
            "gc-planted-500", "sudoku-9-g0.20", "sudoku-9-g0.15",
        }
        assert set(ANNEALING_INSTANCES.keys()) == expected_keys


class TestAnnealingRunResult:
    """Tests for AnnealingRunResult dataclass."""

    def test_result_creation(self):
        """AnnealingRunResult should be created with all fields."""
        result = AnnealingRunResult(
            instance_label="GC-100",
            domain="gc",
            n=100,
            beta_max=5.0,
            seed=0,
            schedule_type="exact",
            final_violations=2.5,
            total_constraint_checks=1000000,
            time_sec=10.5,
            time_constraint_checks_sec=8.2,
            tau=0.33,
            t_switch=None,
        )
        assert result.instance_label == "GC-100"
        assert result.schedule_type == "exact"
        assert result.t_switch is None

    def test_result_with_t_switch(self):
        """SCS result should have t_switch."""
        result = AnnealingRunResult(
            instance_label="NQ-50",
            domain="nqueens",
            n=50,
            beta_max=10.0,
            seed=5,
            schedule_type="scs",
            final_violations=1.0,
            total_constraint_checks=500000,
            time_sec=5.0,
            time_constraint_checks_sec=4.0,
            tau=1.0,
            t_switch=0.72,
        )
        assert result.schedule_type == "scs"
        assert result.t_switch == 0.72

    def test_to_dict_returns_dict(self):
        """to_dict should return a dictionary."""
        result = AnnealingRunResult(
            instance_label="SAT-100",
            domain="sat",
            n=100,
            beta_max=2.0,
            seed=1,
            schedule_type="exact",
            final_violations=0.0,
            total_constraint_checks=200000,
            time_sec=2.0,
            time_constraint_checks_sec=1.5,
            tau=0.19,
        )
        d = result.to_dict()
        assert isinstance(d, dict)
        assert d["instance_label"] == "SAT-100"
        assert d["schedule_type"] == "exact"

    def test_to_dict_json_serializable(self):
        """to_dict should produce JSON-serializable output."""
        result = AnnealingRunResult(
            instance_label="Sudoku-9x9",
            domain="sudoku",
            n=3,
            beta_max=5.0,
            seed=10,
            schedule_type="scs",
            final_violations=0.5,
            total_constraint_checks=300000,
            time_sec=3.0,
            time_constraint_checks_sec=2.5,
            tau=0.11,
            t_switch=0.65,
        )
        json_str = json.dumps(result.to_dict())
        assert json_str
        parsed = json.loads(json_str)
        assert parsed["instance_label"] == "Sudoku-9x9"


class TestRunSingle:
    """Tests for _run_single function."""

    @pytest.fixture
    def small_instance(self):
        """Small instance for fast tests."""
        return InstanceConfig("nqueens", 4, "NQ-4", {})

    def test_exact_schedule_returns_result(self, small_instance):
        """Exact schedule should return valid result."""
        result = _run_single(
            small_instance, 2.0, 0, "exact", 1.0, "cpu",
            n_sweeps=5, n_particles=2
        )
        assert result.schedule_type == "exact"
        assert result.t_switch is None
        assert result.final_violations >= 0
        assert result.total_constraint_checks > 0
        assert result.time_sec > 0

    def test_scs_schedule_returns_result(self, small_instance):
        """SCS schedule should return valid result."""
        result = _run_single(
            small_instance, 2.0, 0, "scs", 1.0, "cpu",
            n_sweeps=5, n_particles=2
        )
        assert result.schedule_type == "scs"
        assert result.t_switch is not None
        assert 0 < result.t_switch < 1

    def test_constraint_time_less_than_total(self, small_instance):
        """Constraint check time should be <= total time."""
        result = _run_single(
            small_instance, 2.0, 0, "exact", 1.0, "cpu",
            n_sweeps=5, n_particles=2
        )
        assert result.time_constraint_checks_sec <= result.time_sec

    def test_different_seeds_reproducible(self, small_instance):
        """Same seed should give same violations (within floating-point tolerance)."""
        r1 = _run_single(
            small_instance, 2.0, 42, "exact", 1.0, "cpu",
            n_sweeps=5, n_particles=2
        )
        r2 = _run_single(
            small_instance, 2.0, 42, "exact", 1.0, "cpu",
            n_sweeps=5, n_particles=2
        )
        # Use approximate equality due to potential floating-point non-determinism
        assert abs(r1.final_violations - r2.final_violations) < 1e-6
        assert r1.total_constraint_checks == r2.total_constraint_checks


class TestJSONLIO:
    """Tests for JSONL I/O functions."""

    def test_append_creates_file(self, tmp_path):
        """_append_jsonl should create file if not exists."""
        path = tmp_path / "subdir" / "results.jsonl"
        result = AnnealingRunResult(
            instance_label="Test",
            domain="nqueens",
            n=4,
            beta_max=2.0,
            seed=0,
            schedule_type="exact",
            final_violations=0.0,
            total_constraint_checks=100,
            time_sec=0.1,
            time_constraint_checks_sec=0.05,
            tau=1.0,
        )

        _append_jsonl(result, path)

        assert path.exists()
        with open(path) as f:
            line = f.readline()
            parsed = json.loads(line)
            assert parsed["instance_label"] == "Test"

    def test_append_multiple_results(self, tmp_path):
        """_append_jsonl should append multiple results."""
        path = tmp_path / "results.jsonl"

        for i in range(3):
            result = AnnealingRunResult(
                instance_label=f"Test-{i}",
                domain="nqueens",
                n=4,
                beta_max=2.0,
                seed=i,
                schedule_type="exact",
                final_violations=float(i),
                total_constraint_checks=100 + i,
                time_sec=0.1,
                time_constraint_checks_sec=0.05,
                tau=1.0,
            )
            _append_jsonl(result, path)

        with open(path) as f:
            lines = f.readlines()
            assert len(lines) == 3

    def test_get_completed_runs_empty(self, tmp_path):
        """_get_completed_runs should return empty set for non-existent file."""
        path = tmp_path / "nonexistent.jsonl"
        completed = _get_completed_runs(path)
        assert completed == set()

    def test_get_completed_runs_returns_keys(self, tmp_path):
        """_get_completed_runs should return correct keys."""
        path = tmp_path / "results.jsonl"

        result = AnnealingRunResult(
            instance_label="GC-100",
            domain="gc",
            n=100,
            beta_max=5.0,
            seed=7,
            schedule_type="scs",
            final_violations=2.0,
            total_constraint_checks=100000,
            time_sec=1.0,
            time_constraint_checks_sec=0.8,
            tau=0.33,
            t_switch=0.7,
        )
        _append_jsonl(result, path)

        completed = _get_completed_runs(path)
        assert ("GC-100", 5.0, 7, "scs", None) in completed

    def test_load_results_jsonl(self, tmp_path):
        """load_results_jsonl should load all results."""
        path = tmp_path / "results.jsonl"

        for i in range(2):
            result = AnnealingRunResult(
                instance_label=f"Test-{i}",
                domain="nqueens",
                n=4,
                beta_max=2.0,
                seed=i,
                schedule_type="exact",
                final_violations=float(i),
                total_constraint_checks=100,
                time_sec=0.1,
                time_constraint_checks_sec=0.05,
                tau=1.0,
            )
            _append_jsonl(result, path)

        results = load_results_jsonl(path)
        assert len(results) == 2
        assert results[0].instance_label == "Test-0"
        assert results[1].instance_label == "Test-1"


class TestFormatTime:
    """Tests for _format_time helper."""

    def test_format_seconds(self):
        """Should format seconds correctly."""
        assert _format_time(65) == "01:05"
        assert _format_time(0) == "00:00"
        assert _format_time(59) == "00:59"

    def test_format_minutes(self):
        """Should format minutes correctly."""
        assert _format_time(600) == "10:00"
        assert _format_time(3599) == "59:59"

    def test_format_hours(self):
        """Should format hours correctly."""
        assert _format_time(3600) == "01:00:00"
        assert _format_time(7265) == "02:01:05"


class TestPrintSummary:
    """Tests for print_summary function."""

    def test_empty_results(self, capsys):
        """Should handle empty results."""
        print_summary([])
        captured = capsys.readouterr()
        assert "No results" in captured.out

    def test_with_results(self, capsys):
        """Should print summary for results."""
        results = [
            AnnealingRunResult(
                instance_label="Test",
                domain="nqueens",
                n=4,
                beta_max=2.0,
                seed=0,
                schedule_type="exact",
                final_violations=1.0,
                total_constraint_checks=1000,
                time_sec=0.5,
                time_constraint_checks_sec=0.3,
                tau=1.0,
            ),
            AnnealingRunResult(
                instance_label="Test",
                domain="nqueens",
                n=4,
                beta_max=2.0,
                seed=0,
                schedule_type="scs",
                final_violations=1.0,
                total_constraint_checks=500,
                time_sec=0.3,
                time_constraint_checks_sec=0.2,
                tau=1.0,
                t_switch=0.8,
            ),
        ]
        print_summary(results)
        captured = capsys.readouterr()
        assert "EXPERIMENT SUMMARY" in captured.out
        assert "Test" in captured.out

    def test_quality_parity_both_zero_violations(self, capsys):
        """When both exact and scs achieve 0 violations, quality margin should be 0."""
        results = [
            AnnealingRunResult(
                instance_label="Perfect",
                domain="nqueens",
                n=50,
                beta_max=100.0,
                seed=0,
                schedule_type="exact",
                final_violations=0.0,  # Perfect solution
                total_constraint_checks=1000,
                time_sec=1.0,
                time_constraint_checks_sec=0.5,
                tau=1.0,
                final_violations_per_particle=[0.0, 0.0, 0.0],  # Needed for variance calc
            ),
            AnnealingRunResult(
                instance_label="Perfect",
                domain="nqueens",
                n=50,
                beta_max=100.0,
                seed=0,
                schedule_type="scs",
                final_violations=0.0,  # Also perfect
                total_constraint_checks=500,
                time_sec=0.5,
                time_constraint_checks_sec=0.3,
                tau=1.0,
                t_switch=0.8,
                final_violations_per_particle=[0.0, 0.0, 0.0],
            ),
        ]
        print_summary(results)
        captured = capsys.readouterr()
        # With variance-based metrics, perfect results should show margin near 0
        # and pass the quality parity check
        assert "+0.000" in captured.out or "0.000" in captured.out
        # Should pass (margin 0 <= any threshold)
        lines = captured.out.split("\n")
        parity_line = [l for l in lines if "Perfect" in l and "100.0" in l]
        assert len(parity_line) >= 1
        # The quality parity line should show pass (Y)
        for line in parity_line:
            if "0.000" in line:
                assert line.strip().endswith("Y")


class TestRunAnnealingComparisonMocked:
    """Tests for run_annealing_comparison with mocking."""

    @patch('final.evaluation.annealing_runner._run_single')
    @patch('final.evaluation.annealing_runner._run_warmup')
    def test_returns_results(self, mock_warmup, mock_run_single, tmp_path):
        """run_annealing_comparison should return list of results."""
        mock_result = AnnealingRunResult(
            instance_label="NQ-50",
            domain="nqueens",
            n=50,
            beta_max=2.0,
            seed=0,
            schedule_type="exact",
            final_violations=1.0,
            total_constraint_checks=1000,
            time_sec=0.5,
            time_constraint_checks_sec=0.3,
            tau=1.0,
        )
        mock_run_single.return_value = mock_result

        output_path = tmp_path / "test.jsonl"

        results = run_annealing_comparison(
            instances=["nq-50"],
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
            output_path=output_path,
            warmup=True,
        )

        assert len(results) == 2  # exact + scs
        mock_warmup.assert_called_once()

    @patch('final.evaluation.annealing_runner._run_single')
    @patch('final.evaluation.annealing_runner._run_warmup')
    def test_skips_completed_runs(self, mock_warmup, mock_run_single, tmp_path):
        """run_annealing_comparison should skip already-completed runs."""
        mock_result = AnnealingRunResult(
            instance_label="NQ-50",
            domain="nqueens",
            n=50,
            beta_max=2.0,
            seed=0,
            schedule_type="exact",
            final_violations=1.0,
            total_constraint_checks=1000,
            time_sec=0.5,
            time_constraint_checks_sec=0.3,
            tau=1.0,
        )
        mock_run_single.return_value = mock_result

        output_path = tmp_path / "test.jsonl"

        # Pre-populate with one completed run
        _append_jsonl(mock_result, output_path)

        results = run_annealing_comparison(
            instances=["nq-50"],
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
            output_path=output_path,
            warmup=False,
        )

        # Should only run the SCS schedule since exact is already done
        assert mock_run_single.call_count == 1  # Only SCS


class TestDefaultValues:
    """Tests for default configuration values."""

    def test_default_beta_max_values(self):
        """Default beta_max values should be [1, 2, 5, 10]."""
        assert DEFAULT_BETA_MAX_VALUES == [1.0, 2.0, 5.0, 10.0]

    def test_default_n_seeds(self):
        """Default n_seeds should be 25."""
        assert DEFAULT_N_SEEDS == 25

    def test_all_instances_have_required_fields(self):
        """All instances should have required fields."""
        from collections.abc import Mapping
        for key, inst in ANNEALING_INSTANCES.items():
            assert inst.domain in {"nqueens", "sat", "gc", "sudoku"}
            assert inst.n > 0
            assert inst.label
            assert isinstance(inst.params, Mapping)


class TestPrintProgress:
    """Tests for _print_progress function."""

    def test_eta_when_no_runs_completed(self, capsys):
        """ETA should be '?' when current_run is 0."""
        import time
        _print_progress(0, 10, "Test", 2.0, "exact", time.perf_counter())
        captured = capsys.readouterr()
        assert "ETA: ?" in captured.out

    def test_eta_when_runs_completed(self, capsys):
        """ETA should be calculated when runs are completed."""
        import time
        start = time.perf_counter() - 10  # Pretend 10 seconds elapsed
        _print_progress(5, 10, "Test", 2.0, "exact", start)
        captured = capsys.readouterr()
        # Should have a calculated ETA (not "?")
        assert "ETA:" in captured.out
        assert "ETA: ?" not in captured.out

    def test_progress_format(self, capsys):
        """Progress should show correct percentage and labels."""
        import time
        _print_progress(5, 10, "NQ-50", 5.0, "scs", time.perf_counter())
        captured = capsys.readouterr()
        assert "NQ-50" in captured.out
        assert "beta=5" in captured.out
        assert "scs" in captured.out
        assert "50.0%" in captured.out


class TestLoadResultsJsonlErrors:
    """Tests for load_results_jsonl error handling."""

    def test_nonexistent_file_raises_error(self, tmp_path):
        """Should raise FileNotFoundError for non-existent file."""
        with pytest.raises(FileNotFoundError):
            load_results_jsonl(tmp_path / "nonexistent.jsonl")

    def test_empty_file_returns_empty_list(self, tmp_path):
        """Should return empty list for empty file."""
        path = tmp_path / "empty.jsonl"
        path.touch()
        results = load_results_jsonl(path)
        assert results == []

    def test_file_with_blank_lines(self, tmp_path):
        """Should handle blank lines in JSONL file."""
        path = tmp_path / "results.jsonl"
        result = AnnealingRunResult(
            instance_label="Test",
            domain="nqueens",
            n=4,
            beta_max=2.0,
            seed=0,
            schedule_type="exact",
            final_violations=0.0,
            total_constraint_checks=100,
            time_sec=0.1,
            time_constraint_checks_sec=0.05,
            tau=1.0,
        )
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result.to_dict()) + "\n")
            f.write("\n")  # Blank line
            f.write("   \n")  # Whitespace-only line

        results = load_results_jsonl(path)
        assert len(results) == 1


class TestRunWarmup:
    """Tests for _run_warmup function."""

    @patch('final.evaluation.annealing_runner.run_single_test')
    @patch('torch.cuda.empty_cache')
    def test_warmup_calls_run_single_test(self, mock_cache, mock_run_test):
        """Warmup should call run_single_test for each config."""
        mock_run_test.return_value = (0.0, 100, 0.1, 0.05)
        configs = [InstanceConfig("nqueens", 4, "NQ-4", {})]
        _run_warmup(configs, "cpu", 4)
        mock_run_test.assert_called_once()
        mock_cache.assert_not_called()  # Only called on CUDA

    @patch('final.evaluation.annealing_runner.run_single_test')
    @patch('torch.cuda.empty_cache')
    def test_warmup_clears_cuda_cache(self, mock_cache, mock_run_test):
        """Should clear CUDA cache when device is cuda."""
        mock_run_test.return_value = (0.0, 100, 0.1, 0.05)
        configs = [InstanceConfig("nqueens", 4, "NQ-4", {})]
        _run_warmup(configs, "cuda", 4)
        mock_cache.assert_called_once()

    @patch('final.evaluation.annealing_runner.run_single_test')
    def test_warmup_runs_short_sweeps(self, mock_run_test):
        """Warmup should use short sweeps (10)."""
        mock_run_test.return_value = (0.0, 100, 0.1, 0.05)
        configs = [InstanceConfig("nqueens", 4, "NQ-4", {})]
        _run_warmup(configs, "cpu", 32)
        call_kwargs = mock_run_test.call_args[1]
        assert call_kwargs["n_sweeps"] == 10
        assert call_kwargs["n_particles"] <= 4  # min(4, n_particles)


class TestFormatTimeEdgeCases:
    """Additional edge case tests for _format_time."""

    def test_format_fractional_seconds(self):
        """Fractional seconds should be truncated."""
        assert _format_time(65.9) == "01:05"
        assert _format_time(0.5) == "00:00"

    def test_format_large_hours(self):
        """Should handle large hour values."""
        assert _format_time(360000) == "100:00:00"

    def test_format_negative_handled(self):
        """Negative values produce unexpected but defined output."""
        # This documents current behavior - negative times don't make sense
        # but we should have predictable behavior
        result = _format_time(-10)
        assert isinstance(result, str)


class TestInstanceKeyValidation:
    """Tests for instance key validation."""

    def test_invalid_instance_key_raises_error(self, tmp_path):
        """Should raise ValueError for unknown instance keys."""
        with pytest.raises(ValueError, match="Unknown instance keys"):
            run_annealing_comparison(
                instances=["invalid-key"],
                beta_max_values=[2.0],
                n_seeds=1,
                device="cpu",
                output_path=tmp_path / "test.jsonl",
                warmup=False,
            )

    def test_error_message_includes_available_keys(self, tmp_path):
        """Error should list available instance keys."""
        with pytest.raises(ValueError) as exc_info:
            run_annealing_comparison(
                instances=["bad-instance"],
                beta_max_values=[2.0],
                n_seeds=1,
                device="cpu",
                output_path=tmp_path / "test.jsonl",
                warmup=False,
            )
        assert "Available:" in str(exc_info.value)


class TestAnnealingRunResultTimestamp:
    """Tests for AnnealingRunResult timestamp field."""

    def test_result_has_timestamp(self):
        """AnnealingRunResult should have auto-generated timestamp."""
        result = AnnealingRunResult(
            instance_label="Test",
            domain="nqueens",
            n=4,
            beta_max=2.0,
            seed=0,
            schedule_type="exact",
            final_violations=0.0,
            total_constraint_checks=100,
            time_sec=0.1,
            time_constraint_checks_sec=0.05,
            tau=1.0,
        )
        assert result.timestamp is not None
        # Verify it's a valid ISO timestamp
        from datetime import datetime
        datetime.fromisoformat(result.timestamp)


class TestHighBetaConfig:
    """Tests for high-beta stress test configuration."""

    def test_high_beta_values_exist(self):
        """HIGH_BETA_BETA_MAX_VALUES should be defined."""
        from final.evaluation.annealing_config import HIGH_BETA_BETA_MAX_VALUES
        assert HIGH_BETA_BETA_MAX_VALUES is not None
        assert len(HIGH_BETA_BETA_MAX_VALUES) > 0

    def test_high_beta_values_extreme(self):
        """HIGH_BETA_BETA_MAX_VALUES should contain extreme values (>=50)."""
        from final.evaluation.annealing_config import HIGH_BETA_BETA_MAX_VALUES
        assert all(b >= 50 for b in HIGH_BETA_BETA_MAX_VALUES)

    def test_high_beta_values_sorted(self):
        """HIGH_BETA_BETA_MAX_VALUES should be in ascending order."""
        from final.evaluation.annealing_config import HIGH_BETA_BETA_MAX_VALUES
        assert HIGH_BETA_BETA_MAX_VALUES == sorted(HIGH_BETA_BETA_MAX_VALUES)

    def test_high_beta_values_includes_thousand(self):
        """HIGH_BETA_BETA_MAX_VALUES should include 1000 as extreme case."""
        from final.evaluation.annealing_config import HIGH_BETA_BETA_MAX_VALUES
        assert 1000.0 in HIGH_BETA_BETA_MAX_VALUES

    def test_high_beta_n_seeds_exists(self):
        """HIGH_BETA_N_SEEDS should be defined."""
        from final.evaluation.annealing_config import HIGH_BETA_N_SEEDS
        assert HIGH_BETA_N_SEEDS is not None

    def test_high_beta_n_seeds_reasonable(self):
        """HIGH_BETA_N_SEEDS should be reasonable (>=10, <=30)."""
        from final.evaluation.annealing_config import HIGH_BETA_N_SEEDS
        assert 10 <= HIGH_BETA_N_SEEDS <= 30


class TestHighBetaCLIAnnealing:
    """Tests for --high-beta CLI in annealing mode."""

    def test_high_beta_flag_exists(self):
        """--high-beta should be a valid argument."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args(["--mode", "annealing", "--high-beta"])
        assert args.high_beta is True

    def test_high_beta_flag_default_false(self):
        """--high-beta should default to False."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args(["--mode", "annealing"])
        assert args.high_beta is False

    def test_high_beta_with_instances(self):
        """--high-beta should work with --instances."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args([
            "--mode", "annealing",
            "--high-beta",
            "--instances", "nq-50", "gc-100",
        ])
        assert args.high_beta is True
        assert args.instances == ["nq-50", "gc-100"]

    def test_high_beta_explicit_seeds_preserved_in_cli(self):
        """--seeds should be preserved when explicitly set with --high-beta."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args([
            "--mode", "annealing",
            "--high-beta",
            "--seeds", "5",
        ])
        assert args.high_beta is True
        assert args.seeds == 5  # Explicit value preserved at CLI level

    def test_high_beta_and_regime_i_mutually_exclusive(self):
        """--high-beta and --regime-i should be mutually exclusive in annealing mode."""
        from final.evaluation.run_annealing import create_parser, _run_annealing_mode
        parser = create_parser()
        args = parser.parse_args([
            "--mode", "annealing",
            "--high-beta",
            "--regime-i",
            "--dry-run",
        ])
        # The function should return error code 1
        result = _run_annealing_mode(args)
        assert result == 1


# =============================================================================
# Parallelization Tests
# =============================================================================


class TestAnnealingTask:
    """Tests for _AnnealingTask dataclass."""

    def test_task_creation(self):
        """_AnnealingTask should be created with all fields."""
        task = _AnnealingTask(
            task_id=0,
            instance_label="NQ-50",
            domain="nqueens",
            n=50,
            inst_params=(("key", "value"),),
            beta_max=5.0,
            seed=0,
            schedule_type="exact",
            tau=1.0,
            n_sweeps=100,
            n_particles=32,
        )
        assert task.instance_label == "NQ-50"
        assert task.domain == "nqueens"
        assert task.n == 50
        assert task.beta_max == 5.0
        assert task.schedule_type == "exact"

    def test_task_frozen(self):
        """_AnnealingTask should be immutable."""
        task = _AnnealingTask(
            task_id=0,
            instance_label="NQ-50",
            domain="nqueens",
            n=50,
            inst_params=(),
            beta_max=5.0,
            seed=0,
            schedule_type="exact",
            tau=1.0,
            n_sweeps=100,
            n_particles=32,
        )
        with pytest.raises(AttributeError):
            task.beta_max = 10.0  # type: ignore[misc]  # Intentional mutation test

    def test_task_hashable(self):
        """_AnnealingTask should be hashable (frozen dataclass)."""
        task = _AnnealingTask(
            task_id=0,
            instance_label="NQ-50",
            domain="nqueens",
            n=50,
            inst_params=(),
            beta_max=5.0,
            seed=0,
            schedule_type="exact",
            tau=1.0,
            n_sweeps=100,
            n_particles=32,
        )
        # Should be usable as dict key
        d = {task: "value"}
        assert d[task] == "value"


class TestAnnealingWorker:
    """Tests for _annealing_worker function."""

    def test_worker_returns_result(self):
        """_annealing_worker should return AnnealingRunResult."""
        task = _AnnealingTask(
            task_id=0,
            instance_label="NQ-4",
            domain="nqueens",
            n=4,
            inst_params=(),
            beta_max=2.0,
            seed=0,
            schedule_type="exact",
            tau=1.0,
            n_sweeps=5,
            n_particles=2,
        )
        result = _annealing_worker(task, "cpu")
        assert isinstance(result, AnnealingRunResult)
        assert result.instance_label == "NQ-4"
        assert result.schedule_type == "exact"

    def test_worker_scs_schedule(self):
        """_annealing_worker should handle SCS schedules."""
        task = _AnnealingTask(
            task_id=0,
            instance_label="NQ-4",
            domain="nqueens",
            n=4,
            inst_params=(),
            beta_max=2.0,
            seed=0,
            schedule_type="scs",
            tau=1.0,
            n_sweeps=5,
            n_particles=2,
        )
        result = _annealing_worker(task, "cpu")
        assert result.schedule_type == "scs"
        assert result.t_switch is not None

    def test_worker_with_inst_params(self):
        """_annealing_worker should reconstruct inst_params correctly."""
        task = _AnnealingTask(
            task_id=0,
            instance_label="GC-4",
            domain="gc",
            n=4,
            inst_params=(("q", 3), ("p", 0.5)),
            beta_max=2.0,
            seed=0,
            schedule_type="exact",
            tau=1.0,
            n_sweeps=5,
            n_particles=2,
        )
        result = _annealing_worker(task, "cpu")
        assert result.domain == "gc"


class TestParallelExecution:
    """Tests for parallel execution of annealing experiments."""

    @patch('final.evaluation.annealing_runner._run_single')
    @patch('final.evaluation.annealing_runner._run_warmup')
    def test_n_workers_1_sequential(self, mock_warmup, mock_run_single, tmp_path):
        """n_workers=1 should use sequential execution."""
        mock_result = AnnealingRunResult(
            instance_label="NQ-50",
            domain="nqueens",
            n=50,
            beta_max=2.0,
            seed=0,
            schedule_type="exact",
            final_violations=1.0,
            total_constraint_checks=1000,
            time_sec=0.5,
            time_constraint_checks_sec=0.3,
            tau=1.0,
        )
        mock_run_single.return_value = mock_result

        output_path = tmp_path / "test.jsonl"
        configs = [InstanceConfig("nqueens", 50, "NQ-50", {})]

        results = run_annealing_with_configs(
            configs=configs,
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
            output_path=output_path,
            warmup=False,
            n_workers=1,  # Sequential
        )

        # Should still work and return results
        assert len(results) == 2  # exact + scs
        assert mock_run_single.call_count == 2

    @patch('final.evaluation.annealing_runner._run_single')
    @patch('final.evaluation.annealing_runner._run_warmup')
    def test_run_annealing_comparison_with_n_workers(
        self, mock_warmup, mock_run_single, tmp_path
    ):
        """run_annealing_comparison should accept n_workers parameter."""
        mock_result = AnnealingRunResult(
            instance_label="NQ-50",
            domain="nqueens",
            n=50,
            beta_max=2.0,
            seed=0,
            schedule_type="exact",
            final_violations=1.0,
            total_constraint_checks=1000,
            time_sec=0.5,
            time_constraint_checks_sec=0.3,
            tau=1.0,
        )
        mock_run_single.return_value = mock_result

        output_path = tmp_path / "test.jsonl"

        # Should not raise
        results = run_annealing_comparison(
            instances=["nq-50"],
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
            output_path=output_path,
            warmup=False,
            n_workers=1,
        )
        assert len(results) >= 1


class TestParallelCLI:
    """Tests for --n-workers CLI integration with annealing mode."""

    def test_n_workers_argument_exists(self):
        """--n-workers should be a valid argument."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args(["--mode", "annealing", "--n-workers", "4"])
        assert args.n_workers == 4

    def test_n_workers_default(self):
        """--n-workers should default to 1."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args(["--mode", "annealing"])
        assert args.n_workers == 1

    def test_n_workers_with_dry_run(self, capsys):
        """--n-workers should work with --dry-run."""
        from final.evaluation.run_annealing import create_parser, _run_annealing_mode
        parser = create_parser()
        args = parser.parse_args([
            "--mode", "annealing",
            "--n-workers", "4",
            "--dry-run",
            "--instances", "nq-50",
        ])
        # Should complete without error
        result = _run_annealing_mode(args)
        assert result == 0  # Dry run exits with 0


class TestParallelIntegration:
    """Integration tests for parallel execution with actual computation."""

    def test_parallel_execution_produces_results(self, tmp_path):
        """Parallel execution with n_workers=2 should produce correct results."""
        output_path = tmp_path / "results.jsonl"
        configs = [InstanceConfig("nqueens", 4, "NQ-4", {})]

        results = run_annealing_with_configs(
            configs=configs,
            beta_max_values=[2.0],
            n_seeds=2,
            device="cpu",
            output_path=output_path,
            warmup=False,
            n_sweeps=5,
            n_particles=2,
            n_workers=2,  # Parallel execution
        )

        # Should produce 4 results: 2 seeds × 2 schedules (exact + scs)
        assert len(results) == 4

        # Verify file was written correctly
        assert output_path.exists()
        with open(output_path) as f:
            lines = f.readlines()
            assert len(lines) == 4

        # Verify all schedule types present
        schedule_types = {r.schedule_type for r in results}
        assert schedule_types == {"exact", "scs"}

        # Verify all results have valid data
        for result in results:
            assert result.instance_label == "NQ-4"
            assert result.final_violations >= 0
            assert result.total_constraint_checks > 0

    def test_parallel_matches_sequential_determinism(self, tmp_path):
        """Parallel and sequential execution should produce same results for same seeds."""
        configs = [InstanceConfig("nqueens", 4, "NQ-4", {})]

        # Run sequential
        seq_path = tmp_path / "sequential.jsonl"
        seq_results = run_annealing_with_configs(
            configs=configs,
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
            output_path=seq_path,
            warmup=False,
            n_sweeps=5,
            n_particles=2,
            n_workers=1,  # Sequential
        )

        # Run parallel
        par_path = tmp_path / "parallel.jsonl"
        par_results = run_annealing_with_configs(
            configs=configs,
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
            output_path=par_path,
            warmup=False,
            n_sweeps=5,
            n_particles=2,
            n_workers=2,  # Parallel
        )

        # Both should produce same number of results
        assert len(seq_results) == len(par_results) == 2

        # Sort by schedule_type for comparison
        seq_sorted = sorted(seq_results, key=lambda r: r.schedule_type)
        par_sorted = sorted(par_results, key=lambda r: r.schedule_type)

        # Results should match (same seed = same outcome)
        for seq, par in zip(seq_sorted, par_sorted):
            assert seq.schedule_type == par.schedule_type
            assert seq.seed == par.seed
            assert abs(seq.final_violations - par.final_violations) < 1e-6
            assert seq.total_constraint_checks == par.total_constraint_checks

    def test_parallel_with_multiple_instances(self, tmp_path):
        """Parallel execution should handle multiple instances correctly."""
        output_path = tmp_path / "results.jsonl"
        configs = [
            InstanceConfig("nqueens", 4, "NQ-4", {}),
            InstanceConfig("nqueens", 5, "NQ-5", {}),
        ]

        results = run_annealing_with_configs(
            configs=configs,
            beta_max_values=[2.0],
            n_seeds=1,
            device="cpu",
            output_path=output_path,
            warmup=False,
            n_sweeps=5,
            n_particles=2,
            n_workers=2,
        )

        # Should produce 4 results: 2 instances × 1 seed × 2 schedules
        assert len(results) == 4

        # Verify both instances present
        labels = {r.instance_label for r in results}
        assert labels == {"NQ-4", "NQ-5"}


# =============================================================================
# Hard Instance Tests
# =============================================================================


class TestHardInstancesConfig:
    """Tests for hard instance configuration (phase transition SAT & GC)."""

    def test_hard_instance_keys_exist(self):
        """ANNEALING_INSTANCES should include hard instance keys."""
        from final.evaluation.annealing_config import HARD_INSTANCE_KEYS

        for key in HARD_INSTANCE_KEYS:
            assert key in ANNEALING_INSTANCES, f"Missing hard instance: {key}"

    def test_hard_sat_instances_have_high_alpha(self):
        """Hard SAT instances should have alpha >= 4.0."""
        hard_sat_keys = [k for k in ANNEALING_INSTANCES if k.startswith("sat-") and "hard" in k]
        assert len(hard_sat_keys) == 6, "Expected 6 hard SAT instances"

        for key in hard_sat_keys:
            config = ANNEALING_INSTANCES[key]
            alpha = config.params.get("alpha", 0)
            assert alpha >= 4.0, f"{key} should have alpha >= 4.0, got {alpha}"

    def test_hard_sat_alphas_cover_phase_transition(self):
        """Hard SAT instances should cover alpha values 4.0, 4.1, and 4.26."""
        alphas = set()
        for key in ANNEALING_INSTANCES:
            if key.startswith("sat-") and "hard" in key:
                alphas.add(ANNEALING_INSTANCES[key].params.get("alpha"))

        assert 4.0 in alphas, "Should include alpha=4.0"
        assert 4.1 in alphas, "Should include alpha=4.1"
        assert 4.26 in alphas, "Should include alpha=4.26 (phase transition)"

    def test_hard_gc_instances_use_threshold_edge_density(self):
        """Hard GC instances should use edge probabilities at 3-colorability threshold.

        The 3-colorability phase transition occurs at average degree c ≈ 4.03.
        For G(n,p): c = p(n-1), so p ≈ 4.03/(n-1).
        """
        hard_gc_keys = [k for k in ANNEALING_INSTANCES if k.startswith("gc-") and "hard" in k]
        assert len(hard_gc_keys) == 3, "Expected 3 hard GC instances"

        for key in hard_gc_keys:
            config = ANNEALING_INSTANCES[key]
            p = config.params.get("p", 0)
            n = config.n
            avg_degree = p * (n - 1)

            # Average degree should be near phase transition (4.03-4.5)
            assert 3.9 <= avg_degree <= 4.6, (
                f"{key}: avg_degree={avg_degree:.2f} should be near phase transition (4.03-4.5)"
            )
            assert config.params.get("q") == 3, f"{key} should have q=3"

    def test_hard_instances_have_correct_sizes(self):
        """Hard instances should exist at both n=100 and n=150."""
        sizes = {"sat": set(), "gc": set()}
        for key in ANNEALING_INSTANCES:
            if "hard" in key:
                config = ANNEALING_INSTANCES[key]
                sizes[config.domain].add(config.n)

        assert 100 in sizes["sat"], "SAT should have n=100 hard instances"
        assert 150 in sizes["sat"], "SAT should have n=150 hard instances"
        assert 100 in sizes["gc"], "GC should have n=100 hard instances"
        assert 150 in sizes["gc"], "GC should have n=150 hard instances"


class TestPlantedGraphGenerator:
    """Tests for planted colorable graph generator."""

    def test_planted_graph_is_q_colorable(self):
        """Planted graph should be q-colorable by construction.

        Note: We verify this by checking that no edges exist within color classes
        (which is guaranteed by construction), NOT by running greedy coloring.
        Greedy coloring may use more colors than optimal.
        """
        import random
        from graph_coloring.graph_generator import generate_planted_colorable

        # Use same seed to reconstruct the planted coloring
        random.seed(42)
        n, q = 50, 3
        color_assignment = [random.randint(0, q - 1) for _ in range(n)]

        # Reset seed for graph generation
        graph = generate_planted_colorable(n=n, q=q, edge_density=0.5, seed=42)

        # Verify no edges within same color class (this is what makes it q-colorable)
        for u, v in graph.edges:
            assert color_assignment[u] != color_assignment[v], (
                f"Edge ({u}, {v}) connects vertices with same color {color_assignment[u]}"
            )

        # Verify graph metadata
        assert graph.n_colors == q
        assert graph.graph_type == "planted_colorable"

    def test_planted_graph_has_edges(self):
        """Planted graph should have reasonable number of edges."""
        from graph_coloring.graph_generator import generate_planted_colorable

        graph = generate_planted_colorable(n=100, q=3, edge_density=0.5, seed=42)

        # With n=100, q=3, roughly 2/3 of pairs are inter-class
        # Expected edges ≈ 0.5 × (2/3) × C(100,2) ≈ 1650
        assert graph.n_edges > 500, f"Too few edges: {graph.n_edges}"
        assert graph.n_edges < 3000, f"Too many edges: {graph.n_edges}"

    def test_planted_graph_deterministic(self):
        """Same seed should produce same graph."""
        from graph_coloring.graph_generator import generate_planted_colorable

        g1 = generate_planted_colorable(n=50, q=3, edge_density=0.5, seed=123)
        g2 = generate_planted_colorable(n=50, q=3, edge_density=0.5, seed=123)

        assert g1.n_vertices == g2.n_vertices
        assert g1.n_edges == g2.n_edges
        assert g1.edges == g2.edges

    def test_planted_graph_different_seeds(self):
        """Different seeds should produce different graphs."""
        from graph_coloring.graph_generator import generate_planted_colorable

        g1 = generate_planted_colorable(n=50, q=3, edge_density=0.5, seed=1)
        g2 = generate_planted_colorable(n=50, q=3, edge_density=0.5, seed=2)

        # Very unlikely to have same edges with different seeds
        assert g1.edges != g2.edges

    def test_planted_graph_validates_params(self):
        """Planted graph generator should validate parameters."""
        from graph_coloring.graph_generator import generate_planted_colorable

        with pytest.raises(ValueError):
            generate_planted_colorable(n=50, q=1, edge_density=0.5, seed=42)  # q < 2

        with pytest.raises(ValueError):
            generate_planted_colorable(n=50, q=3, edge_density=0, seed=42)  # density = 0

        with pytest.raises(ValueError):
            generate_planted_colorable(n=50, q=3, edge_density=1.5, seed=42)  # density > 1


class TestHardInstancesIntegration:
    """Integration tests for hard instances in annealing experiments."""

    def test_hard_sat_instance_runs(self, tmp_path):
        """Hard SAT instance should run without errors."""
        output_path = tmp_path / "results.jsonl"

        # Use small n for fast test, but high alpha
        config = InstanceConfig(
            domain="sat",
            n=20,  # Small for testing
            label="SAT-20-hard",
            params={"alpha": 4.0},
        )

        results = run_annealing_with_configs(
            configs=[config],
            beta_max_values=[5.0],
            n_seeds=1,
            device="cpu",
            output_path=output_path,
            warmup=False,
            n_sweeps=10,
            n_particles=4,
        )

        assert len(results) == 2  # exact + scs
        for r in results:
            assert r.final_violations >= 0  # May have violations at phase transition

    def test_threshold_gc_instance_runs(self, tmp_path):
        """Threshold GC instance should run without errors."""
        output_path = tmp_path / "results.jsonl"

        # Use edge probability at 3-colorability threshold: p = 4.03/(n-1)
        # For n=20: p ≈ 0.212
        config = InstanceConfig(
            domain="gc",
            n=20,  # Small for testing
            label="GC-20-threshold",
            params={"q": 3, "p": 0.212},  # avg_degree ≈ 4.03
        )

        results = run_annealing_with_configs(
            configs=[config],
            beta_max_values=[5.0],
            n_seeds=1,
            device="cpu",
            output_path=output_path,
            warmup=False,
            n_sweeps=10,
            n_particles=4,
        )

        assert len(results) == 2  # exact + scs
        for r in results:
            assert r.final_violations >= 0

    def test_hard_instance_tau_computation(self):
        """Tau should be computed correctly for hard instances."""
        from final.domains import compute_tau

        # Hard SAT instance
        result = compute_tau("sat", 50, alpha=4.0)
        assert result.tau > 0
        assert result.delta_max > 0

        # Threshold GC instance (p = 4.03/49 ≈ 0.082)
        result = compute_tau("gc", 50, q=3, p=0.082)
        assert result.tau > 0
        assert result.delta_max > 0
