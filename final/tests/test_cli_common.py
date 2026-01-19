"""Tests for shared CLI argument builders."""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest


class TestDeviceArgs:
    """Tests for add_device_args builder."""

    def test_adds_device_argument(self):
        """Should add --device argument with correct choices."""
        from final.evaluation.cli_common import add_device_args
        parser = argparse.ArgumentParser()
        add_device_args(parser)

        args = parser.parse_args([])
        assert args.device == "cpu"

    def test_device_accepts_all_choices(self):
        """Should accept cpu, cuda, mps."""
        from final.evaluation.cli_common import add_device_args
        parser = argparse.ArgumentParser()
        add_device_args(parser)

        for device in ["cpu", "cuda", "mps"]:
            args = parser.parse_args(["--device", device])
            assert args.device == device


class TestOutputArgs:
    """Tests for add_output_args builder."""

    def test_adds_output_dir_as_path(self):
        """Should add --output-dir with Path type."""
        from final.evaluation.cli_common import add_output_args
        parser = argparse.ArgumentParser()
        add_output_args(parser, default_file="test.jsonl")

        args = parser.parse_args([])
        assert isinstance(args.output_dir, Path)
        assert args.output_dir == Path("results/final_annealing")

    def test_adds_output_file_with_custom_default(self):
        """Should add --output-file with specified default."""
        from final.evaluation.cli_common import add_output_args
        parser = argparse.ArgumentParser()
        add_output_args(parser, default_file="custom.jsonl")

        args = parser.parse_args([])
        assert args.output_file == "custom.jsonl"


class TestControlFlags:
    """Tests for add_control_flags builder."""

    def test_adds_dry_run_flag(self):
        """Should add --dry-run flag."""
        from final.evaluation.cli_common import add_control_flags
        parser = argparse.ArgumentParser()
        add_control_flags(parser)

        args = parser.parse_args(["--dry-run"])
        assert args.dry_run is True

    def test_adds_no_warmup_flag(self):
        """Should add --no-warmup flag."""
        from final.evaluation.cli_common import add_control_flags
        parser = argparse.ArgumentParser()
        add_control_flags(parser)

        args = parser.parse_args(["--no-warmup"])
        assert args.no_warmup is True

    def test_adds_summarize_only_flag(self):
        """Should add --summarize-only flag."""
        from final.evaluation.cli_common import add_control_flags
        parser = argparse.ArgumentParser()
        add_control_flags(parser)

        args = parser.parse_args(["--summarize-only"])
        assert args.summarize_only is True

    def test_flags_default_to_false(self):
        """All flags should default to False."""
        from final.evaluation.cli_common import add_control_flags
        parser = argparse.ArgumentParser()
        add_control_flags(parser)

        args = parser.parse_args([])
        assert args.dry_run is False
        assert args.no_warmup is False
        assert args.summarize_only is False


class TestExecutionArgs:
    """Tests for add_execution_args builder."""

    def test_adds_n_sweeps_with_default(self):
        """Should add --n-sweeps with default 300."""
        from final.evaluation.cli_common import add_execution_args
        parser = argparse.ArgumentParser()
        add_execution_args(parser)

        args = parser.parse_args([])
        assert args.n_sweeps == 300

    def test_adds_n_particles_with_default(self):
        """Should add --n-particles with default 32."""
        from final.evaluation.cli_common import add_execution_args
        parser = argparse.ArgumentParser()
        add_execution_args(parser)

        args = parser.parse_args([])
        assert args.n_particles == 32

    def test_adds_n_workers_with_default(self):
        """Should add --n-workers with default 1."""
        from final.evaluation.cli_common import add_execution_args
        parser = argparse.ArgumentParser()
        add_execution_args(parser)

        args = parser.parse_args([])
        assert args.n_workers == 1

    def test_custom_defaults(self):
        """Should allow custom default values."""
        from final.evaluation.cli_common import add_execution_args
        parser = argparse.ArgumentParser()
        add_execution_args(parser, default_sweeps=500, default_particles=64)

        args = parser.parse_args([])
        assert args.n_sweeps == 500
        assert args.n_particles == 64


class TestSeedsArg:
    """Tests for add_seeds_arg builder."""

    def test_adds_seeds_with_default(self):
        """Should add --seeds with specified default."""
        from final.evaluation.cli_common import add_seeds_arg
        parser = argparse.ArgumentParser()
        add_seeds_arg(parser, default=25)

        args = parser.parse_args([])
        assert args.seeds == 25

    def test_seeds_accepts_custom_value(self):
        """Should accept custom seed count."""
        from final.evaluation.cli_common import add_seeds_arg
        parser = argparse.ArgumentParser()
        add_seeds_arg(parser, default=25)

        args = parser.parse_args(["--seeds", "50"])
        assert args.seeds == 50
