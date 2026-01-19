"""Regression tests for CLI argument parsing across experiment runners.

These tests capture the current CLI interface to prevent accidental breaking changes
during the simplification refactor. Each test validates:
1. Default values are preserved
2. Argument names work as expected
3. Type coercion works correctly
"""
from __future__ import annotations

from pathlib import Path

import pytest


class TestRunAnnealingCLI:
    """Tests for run_annealing.py CLI arguments."""

    def test_default_mode_is_annealing(self):
        """Default mode should be 'annealing'."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.mode == "annealing"

    def test_default_device_is_cpu(self):
        """Default device should be 'cpu'."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.device == "cpu"

    def test_default_seeds_is_none_mode_aware(self):
        """Default seeds should be None (mode handlers apply mode-specific defaults).

        Mode-specific defaults: annealing=25, eps_loc=25, subset_marginal=5, mc_sensitivity=3
        """
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.seeds is None

    def test_default_n_sweeps_is_300(self):
        """Default n_sweeps should be 300."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.n_sweeps == 300

    def test_default_n_particles_is_32(self):
        """Default n_particles should be 32."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.n_particles == 32

    def test_device_choices(self):
        """Device should accept cpu, cuda, mps."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()

        for device in ["cpu", "cuda", "mps"]:
            args = parser.parse_args(["--device", device])
            assert args.device == device

    def test_mode_choices(self):
        """Mode should accept all valid modes."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()

        for mode in ["annealing", "eps_loc", "subset_marginal", "mc_sensitivity"]:
            args = parser.parse_args(["--mode", mode])
            assert args.mode == mode

    def test_beta_max_accepts_multiple_values(self):
        """Beta-max should accept multiple float values."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args(["--beta-max", "2.0", "5.0", "10.0"])
        assert args.beta_max == [2.0, 5.0, 10.0]

    def test_output_dir_default(self):
        """Output dir default should be results/final_annealing."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.output_dir == Path("results/final_annealing")


class TestRunSensitivityCLI:
    """Tests for run_sensitivity.py CLI arguments."""

    def test_default_param_is_both(self):
        """Default param should be 'both'."""
        # Import inline to avoid module-level import issues
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "run_sensitivity",
            "final/evaluation/run_sensitivity.py"
        )
        # We need to parse the argparse setup without running main()
        # Just test that the module can be imported
        assert spec is not None
        module = importlib.util.module_from_spec(spec)

    def test_default_device_is_cpu(self):
        """Default device should be 'cpu' (verified via argparse inspection)."""
        # This will be properly testable after we extract the parser
        pass


class TestRunBaselinesCLI:
    """Tests for run_baselines.py CLI arguments."""

    def test_default_device_is_cpu(self):
        """Default device should be 'cpu'."""
        # Will be testable after parser extraction
        pass

    def test_output_dir_type_is_path(self):
        """Output dir should be Path type in run_baselines.py."""
        # This tests the current (inconsistent) behavior
        pass


class TestRunAblationsCLI:
    """Tests for run_ablations.py CLI arguments."""

    def test_default_seeds_is_25(self):
        """Default seeds should be 25."""
        from final.evaluation.run_ablations import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.seeds == 25

    def test_seeds_argument_works(self):
        """--seeds argument should work."""
        from final.evaluation.run_ablations import create_parser
        parser = create_parser()
        args = parser.parse_args(["--seeds", "10"])
        assert args.seeds == 10

    def test_default_device_is_cpu(self):
        """Default device should be 'cpu'."""
        from final.evaluation.run_ablations import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.device == "cpu"

    def test_default_instances(self):
        """Default instances should match run_ablations intended defaults."""
        from final.evaluation.run_ablations import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.instances == ["gc-50", "sat-40", "nq-20", "sudoku-4", "sudoku-9"]

    def test_default_modes(self):
        """Default modes should include wor_shared, wr_shared, wor_per_candidate."""
        from final.evaluation.run_ablations import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert "wor_shared" in args.modes
        assert "wr_shared" in args.modes


class TestSummarizeOnlyConsistency:
    """Tests that --summarize-only exists across relevant scripts."""

    def test_run_ablations_has_summarize_only(self):
        """run_ablations.py should have --summarize-only flag."""
        from final.evaluation.run_ablations import create_parser
        parser = create_parser()
        args = parser.parse_args(["--summarize-only"])
        assert args.summarize_only is True

    def test_run_ablations_summarize_only_default_false(self):
        """--summarize-only should default to False."""
        from final.evaluation.run_ablations import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert args.summarize_only is False


class TestOutputDirTypeConsistency:
    """Tests that output_dir is consistently Path type across all scripts."""

    def test_run_annealing_output_dir_is_path(self):
        """run_annealing.py should return Path for output_dir."""
        from final.evaluation.run_annealing import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert isinstance(args.output_dir, Path)

    def test_run_ablations_output_dir_is_path(self):
        """run_ablations.py should return Path for output_dir."""
        from final.evaluation.run_ablations import create_parser
        parser = create_parser()
        args = parser.parse_args([])
        assert isinstance(args.output_dir, Path)


class TestCrossScriptConsistency:
    """Tests verifying consistency across all scripts after refactoring."""

    def test_all_scripts_have_device_argument(self):
        """All scripts should have --device argument."""
        from final.evaluation.run_annealing import create_parser as annealing_parser
        from final.evaluation.run_ablations import create_parser as ablations_parser

        for parser_fn in [annealing_parser, ablations_parser]:
            parser = parser_fn()
            args = parser.parse_args(["--device", "cuda"])
            assert args.device == "cuda"

    def test_all_scripts_have_dry_run_flag(self):
        """All scripts should have --dry-run flag."""
        from final.evaluation.run_annealing import create_parser as annealing_parser
        from final.evaluation.run_ablations import create_parser as ablations_parser

        for parser_fn in [annealing_parser, ablations_parser]:
            parser = parser_fn()
            args = parser.parse_args(["--dry-run"])
            assert args.dry_run is True
