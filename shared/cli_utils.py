"""Common CLI argument utilities for experiment scripts.

Provides a factory for building argument parsers with shared arguments
across all domain experiments.
"""

from __future__ import annotations

import argparse
from typing import Any


def create_base_parser(description: str) -> argparse.ArgumentParser:
    """Create an argument parser with common experiment arguments.

    This includes all arguments shared across P1 (quality) and P2 (scaling)
    experiments for all domains.

    Args:
        description: Description for the argument parser

    Returns:
        ArgumentParser with common arguments added
    """
    parser = argparse.ArgumentParser(description=description)

    # Sampling strategies
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["full", "sqrt", "log_linear", "linear"],
        help="Constraint sampling strategies to test",
    )
    parser.add_argument(
        "--strategy-scale-mode",
        type=str,
        choices=["theory", "density"],
        default=None,
        help="Scaling rule for linear/log_linear strategies (default: per-domain)",
    )
    parser.add_argument(
        "--strategy-beta-ref",
        type=float,
        default=None,
        help="Beta reference for theory scaling (default: 1 / t_end)",
    )
    parser.add_argument(
        "--strategy-eps",
        type=float,
        default=None,
        help="Target per-step distortion for theory scaling (default: per-domain)",
    )
    parser.add_argument(
        "--strategy-sigma-sq-max",
        type=float,
        default=None,
        help="Variance proxy for theory scaling (default: per-domain)",
    )
    parser.add_argument(
        "--strategy-alpha-margin",
        type=float,
        default=None,
        help="Margin gamma for alpha_bar(beta) <= 1 - gamma before theory scaling applies (default: per-domain)",
    )
    parser.add_argument(
        "--strategy-min-bound",
        type=int,
        default=None,
        help="Minimum k for non-full strategies (default: per-domain)",
    )

    # Core optimization parameters
    parser.add_argument(
        "--particles",
        type=int,
        default=500,
        help="Number of parallel particles/samples",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2000,
        help="Number of sampling steps",
    )

    # Statistical parameters
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of independent runs per configuration",
    )

    # System configuration
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (auto-detect if not specified)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility",
    )

    # Output
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path (auto-generated if not specified)",
    )

    return parser


def add_sampler_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add sampler selection and configuration arguments.

    Args:
        parser: Existing argument parser

    Returns:
        Parser with sampler arguments added
    """
    # Sampler selection
    parser.add_argument(
        "--sampler",
        type=str,
        default="gibbs",
        choices=["gibbs", "pt", "pem"],
        help="Sampling method: gibbs (annealed), pt (parallel tempering), pem (parallel energy minimization)",
    )

    # Temperature annealing (shared by gibbs and pt)
    parser.add_argument(
        "--t-start",
        type=float,
        default=2.0,
        help="Starting temperature for annealing",
    )
    parser.add_argument(
        "--t-end",
        type=float,
        default=0.1,
        help="Ending temperature for annealing",
    )

    # Parallel Tempering parameters
    parser.add_argument(
        "--pt-chains",
        type=int,
        default=7,
        help="Number of temperature chains for PT",
    )
    parser.add_argument(
        "--pt-swap-interval",
        type=int,
        default=10,
        help="Steps between replica exchanges for PT",
    )

    # PEM parameters
    parser.add_argument(
        "--pem-lr",
        type=float,
        default=0.1,
        help="Learning rate for PEM",
    )
    parser.add_argument(
        "--pem-resample-every",
        type=int,
        default=1,
        help="Constraint resample interval for PEM",
    )
    parser.add_argument(
        "--pem-noise-std",
        type=float,
        default=0.01,
        help="Noise standard deviation for PEM exploration",
    )
    parser.add_argument(
        "--pem-project-interval",
        type=int,
        default=1,
        help="Steps between discrete projection for PEM",
    )

    return parser


def add_quality_experiment_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add arguments specific to P1 quality experiments.

    Args:
        parser: Existing argument parser

    Returns:
        Parser with quality experiment arguments added
    """
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help="Steps between convergence checkpoints",
    )

    return parser


def add_skip_full_arg(
    parser: argparse.ArgumentParser,
    default: int,
    help_text: str | None = None,
) -> argparse.ArgumentParser:
    """Add the skip-full-above argument.

    Args:
        parser: Existing argument parser
        default: Default threshold value
        help_text: Custom help text (or use default)

    Returns:
        Parser with skip-full argument added
    """
    if help_text is None:
        help_text = f"Skip full evaluation above this threshold (default: {default})"

    parser.add_argument(
        "--skip-full-above",
        type=int,
        default=default,
        help=help_text,
    )

    return parser


def create_quality_experiment_parser(
    description: str,
    skip_full_default: int = 5000,
    skip_full_help: str | None = None,
) -> argparse.ArgumentParser:
    """Create a complete parser for P1 quality experiments.

    Args:
        description: Parser description
        skip_full_default: Default threshold for skipping full evaluation
        skip_full_help: Custom help text for skip-full argument

    Returns:
        Fully configured argument parser
    """
    parser = create_base_parser(description)
    add_sampler_args(parser)
    add_quality_experiment_args(parser)
    add_skip_full_arg(parser, skip_full_default, skip_full_help)
    return parser


def create_scaling_experiment_parser(
    description: str,
    skip_full_default: int = 24,
    skip_full_help: str | None = None,
) -> argparse.ArgumentParser:
    """Create a complete parser for P2 scaling experiments.

    Args:
        description: Parser description
        skip_full_default: Default threshold for skipping full evaluation
        skip_full_help: Custom help text for skip-full argument

    Returns:
        Fully configured argument parser
    """
    parser = create_base_parser(description)
    add_sampler_args(parser)
    add_skip_full_arg(parser, skip_full_default, skip_full_help)
    return parser


def get_common_config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Extract common configuration from parsed arguments.

    Args:
        args: Parsed argument namespace

    Returns:
        Dictionary with common config values
    """
    config = {
        "strategies": args.strategies,
        "n_particles": args.particles,
        "n_steps": args.steps,
        "n_runs": args.runs,
        "device": args.device,
        "seed": args.seed,
    }

    # Add sampler config if present
    if hasattr(args, "sampler"):
        config.update({
            "sampler": args.sampler,
            "t_start": getattr(args, "t_start", 2.0),
            "t_end": getattr(args, "t_end", 0.1),
            "pt_chains": getattr(args, "pt_chains", 7),
            "pt_swap_interval": getattr(args, "pt_swap_interval", 10),
            "pem_lr": getattr(args, "pem_lr", 0.1),
            "pem_resample_every": getattr(args, "pem_resample_every", 1),
            "pem_noise_std": getattr(args, "pem_noise_std", 0.01),
            "pem_project_interval": getattr(args, "pem_project_interval", 1),
        })

    # Add skip-full if present
    if hasattr(args, "skip_full_above"):
        config["skip_full_above"] = args.skip_full_above

    # Add checkpoint interval if present
    if hasattr(args, "checkpoint_interval"):
        config["checkpoint_interval"] = args.checkpoint_interval

    # Strategy scaling (optional overrides)
    if getattr(args, "strategy_scale_mode", None) is not None:
        config["strategy_scale_mode"] = args.strategy_scale_mode
    if getattr(args, "strategy_beta_ref", None) is not None:
        config["strategy_beta_ref"] = args.strategy_beta_ref
    if getattr(args, "strategy_eps", None) is not None:
        config["strategy_eps"] = args.strategy_eps
    if getattr(args, "strategy_sigma_sq_max", None) is not None:
        config["strategy_sigma_sq_max"] = args.strategy_sigma_sq_max
    if getattr(args, "strategy_alpha_margin", None) is not None:
        config["strategy_alpha_margin"] = args.strategy_alpha_margin
    if getattr(args, "strategy_min_bound", None) is not None:
        config["strategy_min_bound"] = args.strategy_min_bound

    return config
