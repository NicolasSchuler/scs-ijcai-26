"""Shared CLI argument builders for experiment runners.

This module provides consistent argument definitions across all experiment
runner scripts in final/evaluation/. Use these builders to ensure:
- Consistent argument names (--seeds, not --n-seeds)
- Consistent types (Path for directories)
- Consistent defaults
- Consistent help text

Usage:
    from final.evaluation.cli_common import (
        add_device_args,
        add_output_args,
        add_control_flags,
        add_execution_args,
        add_seeds_arg,
    )

    parser = argparse.ArgumentParser()
    add_device_args(parser)
    add_output_args(parser, default_file="results.jsonl")
    add_control_flags(parser)
    add_execution_args(parser)
    add_seeds_arg(parser, default=25)
"""
from __future__ import annotations

import argparse
from pathlib import Path

# Default output directory for all experiment results
DEFAULT_OUTPUT_DIR = Path("results/final_annealing")


def add_device_args(parser: argparse.ArgumentParser) -> None:
    """Add --device argument for PyTorch device selection.

    Args:
        parser: ArgumentParser to add arguments to
    """
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="PyTorch device for computation. Default: cpu",
    )


def add_output_args(
    parser: argparse.ArgumentParser,
    default_file: str,
    default_dir: Path = DEFAULT_OUTPUT_DIR,
) -> None:
    """Add --output-dir and --output-file arguments.

    Args:
        parser: ArgumentParser to add arguments to
        default_file: Default output filename (e.g., "results.jsonl")
        default_dir: Default output directory. Default: results/final_annealing
    """
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_dir,
        help=f"Output directory for results. Default: {default_dir}",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=default_file,
        help=f"Output filename. Default: {default_file}",
    )


def add_control_flags(parser: argparse.ArgumentParser) -> None:
    """Add common control flags: --dry-run, --no-warmup, --summarize-only.

    Args:
        parser: ArgumentParser to add arguments to
    """
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration without running experiments",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip JIT warmup runs",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Only summarize existing results (no new runs)",
    )


def add_execution_args(
    parser: argparse.ArgumentParser,
    default_sweeps: int = 300,
    default_particles: int = 32,
) -> None:
    """Add execution parameters: --n-sweeps, --n-particles, --n-workers.

    Args:
        parser: ArgumentParser to add arguments to
        default_sweeps: Default number of Gibbs sweeps. Default: 300
        default_particles: Default number of parallel chains. Default: 32
    """
    parser.add_argument(
        "--n-sweeps",
        type=int,
        default=default_sweeps,
        help=f"Number of Gibbs sweeps per run. Default: {default_sweeps}",
    )
    parser.add_argument(
        "--n-particles",
        type=int,
        default=default_particles,
        help=f"Number of parallel chains. Default: {default_particles}",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        metavar="N",
        help="Number of parallel workers. Default: 1 (sequential)",
    )


def add_seeds_arg(
    parser: argparse.ArgumentParser,
    default: int = 25,
) -> None:
    """Add --seeds argument for random seed count.

    Args:
        parser: ArgumentParser to add arguments to
        default: Default number of random seeds. Default: 25
    """
    parser.add_argument(
        "--seeds",
        type=int,
        default=default,
        help=f"Number of random seeds per configuration. Default: {default}",
    )


def add_beta_max_args(
    parser: argparse.ArgumentParser,
    default_values: list[float] | None = None,
) -> None:
    """Add --beta-max argument for inverse temperature values.

    Args:
        parser: ArgumentParser to add arguments to
        default_values: Default beta_max values. Default: [2.0, 5.0, 10.0, 20.0]
    """
    if default_values is None:
        default_values = [2.0, 5.0, 10.0, 20.0]

    parser.add_argument(
        "--beta-max",
        nargs="+",
        type=float,
        default=default_values,
        metavar="BETA",
        help=f"Beta_max values to test. Default: {default_values}",
    )


def add_checkpoint_args(
    parser: argparse.ArgumentParser,
    default_interval: int | None = None,
) -> None:
    """Add --checkpoint-interval argument for compute-aware metrics.

    The checkpoint interval determines how often violation snapshots are recorded
    during annealing runs, enabling TTT/TTS metrics computation.

    Args:
        parser: ArgumentParser to add arguments to
        default_interval: Default checkpoint interval in sweeps.
            If None, the caller should treat this as "auto" (recommended: n_sweeps//20).
    """
    default_desc = (
        str(default_interval) if default_interval is not None else "auto (n_sweeps//20)"
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=default_interval,
        dest="checkpoint_interval_sweeps",
        metavar="SWEEPS",
        help=(
            f"Checkpoint interval in sweeps for compute-aware metrics (TTT/TTS). "
            f"Lower values give finer resolution but larger output files. "
            f"Default: {default_desc}"
        ),
    )
