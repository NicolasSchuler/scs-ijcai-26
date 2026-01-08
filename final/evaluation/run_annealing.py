#!/usr/bin/env python
"""
Run IJCAI-26 Experiments.

Supports three modes:
1. annealing: Compare exact annealing baseline vs SCS adaptive schedule
2. eps_loc: Compute epsilon_loc for H1/H2 hypothesis validation
3. subset_marginal: Measure marginal fidelity on canonical subsets S

Usage (annealing mode - default):
    # Run default configuration (all 4 instances, 4 beta_max, 20 seeds)
    PYTHONPATH=. python final/evaluation/run_annealing.py

    # Run specific instances
    PYTHONPATH=. python final/evaluation/run_annealing.py --instances gc-100 sat-100

    # Custom beta_max values and seeds
    PYTHONPATH=. python final/evaluation/run_annealing.py --beta-max 1 5 10 --seeds 10

Usage (eps_loc mode - H1/H2 validation):
    # Run epsilon_loc experiments (all small instances, H1+H2 betas)
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc

    # Specific instances and betas
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc \
        --instances gc-50 sat-40 --betas 2 5 10

    # Custom k/delta fractions
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc \
        --k-fractions 0.1 0.2 0.5 1.0

    # Run with contractive regime (Regime I) per-instance betas
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc --regime-i

    # Different spacing schemes for regime I:
    # - linear_alpha (default): uniform coverage in ᾱ space
    # - geometric_beta: geometric in β (more low-β samples)
    # - dense_critical: dense near ᾱ=1 (phase transition focus)
    # - all: combine all three schemes (~26 unique betas)
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc --regime-i --regime-i-spacing geometric_beta
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc --regime-i --regime-i-spacing dense_critical
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc --regime-i --regime-i-spacing all

    # Dry run to see computed regime I betas
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc --regime-i --dry-run

Usage (subset_marginal mode - local fidelity on subsets):
    # Run subset-marginal experiments
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode subset_marginal

    # Specific instances and betas
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode subset_marginal \\
        --instances gc-50 sudoku-9 --betas 2 5

    # Custom chain parameters
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode subset_marginal \\
        --sm-n-sweeps 500 --sm-n-samples 200

    # Run with contractive regime (Regime I) per-instance betas
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode subset_marginal --regime-i

    # Different spacing schemes for regime I
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode subset_marginal --regime-i --regime-i-spacing geometric_beta
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode subset_marginal --regime-i --regime-i-spacing dense_critical

    # Dry run to see computed regime I betas
    PYTHONPATH=. python final/evaluation/run_annealing.py --mode subset_marginal --regime-i --dry-run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .annealing_config import (
    ANNEALING_INSTANCES,
    DEFAULT_BETA_MAX_VALUES,
    DEFAULT_N_SEEDS,
    InstanceConfig,
)
from .annealing_runner import (
    load_results_jsonl,
    print_summary,
    run_annealing_comparison,
    run_annealing_with_configs,
)


def parse_custom_instance(spec: list[str]) -> InstanceConfig:
    """Parse a custom instance specification.

    Format: DOMAIN N [PARAM=VALUE ...]

    Examples:
        ['nqueens', '100'] -> InstanceConfig(domain='nqueens', n=100, ...)
        ['gc', '150', 'q=3', 'p=0.15'] -> InstanceConfig(domain='gc', n=150, params={'q': 3, 'p': 0.15})
        ['sat', '200', 'alpha=3.0'] -> InstanceConfig(domain='sat', n=200, params={'alpha': 3.0})

    Args:
        spec: List of strings from CLI [domain, n, param1=val1, ...]

    Returns:
        InstanceConfig object

    Raises:
        ValueError: If spec is invalid
    """
    if len(spec) < 2:
        raise ValueError(
            f"Custom instance requires at least DOMAIN and N, got: {spec}"
        )

    domain = spec[0].lower()
    valid_domains = {"nqueens", "sat", "gc", "sudoku"}
    if domain not in valid_domains:
        raise ValueError(
            f"Invalid domain '{domain}'. Valid: {valid_domains}"
        )

    try:
        n = int(spec[1])
    except ValueError:
        raise ValueError(f"N must be an integer, got: {spec[1]}")

    if n <= 0:
        raise ValueError(f"N must be positive, got: {n}")

    # Parse optional params
    params: dict = {}
    for param_spec in spec[2:]:
        if "=" not in param_spec:
            raise ValueError(
                f"Parameters must be KEY=VALUE format, got: {param_spec}"
            )
        key, value = param_spec.split("=", 1)
        # Try to parse as number
        try:
            if "." in value:
                params[key] = float(value)
            else:
                params[key] = int(value)
        except ValueError:
            params[key] = value  # Keep as string

    # Generate label
    label = f"{domain.upper()}-{n}"

    return InstanceConfig(domain=domain, n=n, label=label, params=params)


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        description="IJCAI-26 Experiments: Annealing or Epsilon_loc (H1/H2 validation)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (annealing mode):
  PYTHONPATH=. python final/evaluation/run_annealing.py
  PYTHONPATH=. python final/evaluation/run_annealing.py --instances gc-100 nq-50
  PYTHONPATH=. python final/evaluation/run_annealing.py --beta-max 2 5 --seeds 5

Examples (eps_loc mode):
  PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc
  PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc --instances gc-50 sat-40
  PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc --betas 2 5 10
  PYTHONPATH=. python final/evaluation/run_annealing.py --mode eps_loc --k-fractions 0.1 0.5 1.0
        """,
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        choices=["annealing", "eps_loc", "subset_marginal", "mc_sensitivity"],
        default="annealing",
        help=(
            "Experiment mode: annealing (default), eps_loc for H1/H2 validation, "
            "subset_marginal for local fidelity, or mc_sensitivity for MC integration sensitivity"
        ),
    )

    # Instance selection (will be validated based on mode)
    parser.add_argument(
        "--instances",
        nargs="+",
        default=None,  # Will be set based on mode
        metavar="INSTANCE",
        help="Instances to run. Available instances depend on mode.",
    )

    # Custom instance specification (annealing mode only)
    parser.add_argument(
        "--custom-instance",
        nargs="+",
        action="append",
        metavar="SPEC",
        dest="custom_instances",
        help=(
            "Custom instance: DOMAIN N [PARAM=VALUE ...]. "
            "Can be repeated. Examples: "
            "--custom-instance nqueens 100 "
            "--custom-instance gc 150 q=3 p=0.15 "
            "--custom-instance sat 200 alpha=3.0"
        ),
    )

    # Parameters
    parser.add_argument(
        "--beta-max",
        nargs="+",
        type=float,
        default=DEFAULT_BETA_MAX_VALUES,
        metavar="BETA",
        help=f"Beta_max values to test. Default: {DEFAULT_BETA_MAX_VALUES}",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_N_SEEDS,
        help=f"Number of random seeds per configuration. Default: {DEFAULT_N_SEEDS}",
    )

    # Execution
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Computation device. Default: cpu",
    )
    parser.add_argument(
        "--n-sweeps",
        type=int,
        default=300,
        help="Number of Gibbs sweeps per run. Default: 300",
    )
    parser.add_argument(
        "--n-particles",
        type=int,
        default=32,
        help="Number of parallel chains. Default: 32",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/final_annealing",
        help="Output directory for results. Default: results/final_annealing",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="anneal_raw.jsonl",
        help="Output JSONL filename. Default: anneal_raw.jsonl",
    )

    # Control
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip JIT warmup runs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration without running experiments",
    )
    parser.add_argument(
        "--summarize-only",
        type=str,
        metavar="JSONL_PATH",
        help="Only print summary of existing results file",
    )

    # ==========================================================================
    # Epsilon_loc mode specific arguments
    # ==========================================================================
    parser.add_argument(
        "--betas",
        nargs="+",
        type=float,
        default=None,  # Will use H1_BETAS + [H2_BETA] if not specified
        metavar="BETA",
        help="Beta values for eps_loc experiments. Default: H1 betas (1, 2, 10) + H2 beta (5) = [1, 2, 5, 10]",
    )
    parser.add_argument(
        "--k-fractions",
        nargs="+",
        type=float,
        default=None,  # Will use K_FRACTIONS if not specified
        metavar="FRAC",
        help="k/Δ fractions to sweep. Default: 20 values from 0.01 to 1.0 (see K_FRACTIONS)",
    )
    parser.add_argument(
        "--n-minibatches",
        type=int,
        default=100,
        help="Number of MC samples for P̃_i (R). Default: 100",
    )
    parser.add_argument(
        "--n-contexts",
        type=int,
        default=50,
        help="Number of reference contexts from Gibbs chain. Default: 50",
    )
    parser.add_argument(
        "--n-vars-per-context",
        type=int,
        default=10,
        help="Variables to sample per context. Default: 10",
    )
    parser.add_argument(
        "--eps-loc-seeds",
        type=int,
        default=None,  # Will use DEFAULT_N_SEEDS from eps_loc_config
        dest="eps_loc_seeds",
        help="Number of random seeds for eps_loc experiments. Default: 20",
    )
    parser.add_argument(
        "--regime-i",
        action="store_true",
        dest="regime_i",
        help=(
            "Use contractive regime (Regime I) beta values for eps_loc and subset_marginal experiments. "
            "Computes per-instance betas that produce ᾱ(β) < 1. "
            "This tests H1 where theory predicts bounded ε_loc / preserved marginals."
        ),
    )
    parser.add_argument(
        "--regime-i-spacing",
        type=str,
        choices=["linear_alpha", "geometric_beta", "dense_critical", "all"],
        default="linear_alpha",
        dest="regime_i_spacing",
        help=(
            "Spacing scheme for regime I betas. "
            "linear_alpha: uniform ᾱ coverage [0.1,...,0.95] (default). "
            "geometric_beta: geometric in β (more low-β samples). "
            "dense_critical: dense near ᾱ=1 [0.5,...,0.99]. "
            "all: combine all three schemes (30 unique betas)."
        ),
    )
    parser.add_argument(
        "--high-beta",
        action="store_true",
        dest="high_beta",
        help=(
            "Run high-beta stress test with extreme beta values [50, 100, 200, 500, 1000]. "
            "Tests whether SCS schedule maintains quality at extreme temperatures "
            "where exact_frac saturates at cap. Useful for validating asymptotic behavior. "
            "Mutually exclusive with --regime-i (opposite regimes)."
        ),
    )

    # ==========================================================================
    # Parallelization arguments (eps_loc and subset_marginal modes)
    # ==========================================================================
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        metavar="N",
        dest="n_workers",
        help=(
            "Number of parallel worker processes for eps_loc and subset_marginal modes. "
            "Default: 1 (sequential execution). "
            "Set to number of CPU cores for maximum parallelism on CPU-bound workloads."
        ),
    )

    # ==========================================================================
    # Subset-marginal mode specific arguments
    # ==========================================================================
    parser.add_argument(
        "--sm-n-sweeps",
        type=int,
        default=500,
        dest="sm_n_sweeps",
        help="Gibbs sweeps per chain for subset_marginal mode. Default: 500",
    )
    parser.add_argument(
        "--sm-n-burnin",
        type=int,
        default=100,
        dest="sm_n_burnin",
        help="Burn-in sweeps for subset_marginal mode. Default: 100",
    )
    parser.add_argument(
        "--sm-n-samples",
        type=int,
        default=200,
        dest="sm_n_samples",
        help="Post-burn-in samples for subset_marginal mode. Default: 200",
    )
    parser.add_argument(
        "--sm-sample-spacing",
        type=int,
        default=2,
        dest="sm_sample_spacing",
        help="Sweeps between samples for subset_marginal mode. Default: 2",
    )
    parser.add_argument(
        "--sm-max-subsets",
        type=int,
        default=10,
        dest="sm_max_subsets",
        help="Max subsets per instance for subset_marginal mode. Default: 10",
    )
    parser.add_argument(
        "--sm-seeds",
        type=int,
        default=5,
        dest="sm_seeds",
        help="Seeds per configuration for subset_marginal mode. Default: 5",
    )

    # ==========================================================================
    # MC Sensitivity mode specific arguments
    # ==========================================================================
    parser.add_argument(
        "--r-values",
        nargs="+",
        type=int,
        default=None,  # Will use DEFAULT_R_VALUES if not specified
        metavar="R",
        dest="r_values",
        help="R (n_minibatches) values to test for MC sensitivity. Default: [25, 50, 100, 200]",
    )
    parser.add_argument(
        "--mc-sens-contexts",
        type=int,
        default=20,
        dest="mc_sens_n_contexts",
        help="Number of cached contexts for MC sensitivity mode. Default: 20",
    )
    parser.add_argument(
        "--mc-sens-vars-per-context",
        type=int,
        default=5,
        dest="mc_sens_n_vars_per_context",
        help="Variables per context for MC sensitivity mode. Default: 5",
    )
    parser.add_argument(
        "--mc-sens-seeds",
        type=int,
        default=3,
        dest="mc_sens_eps_loc_seeds",
        help="Eps_loc seeds (variable selection) for MC sensitivity mode. Default: 3",
    )

    return parser


def print_config(args: argparse.Namespace) -> None:
    """Print experiment configuration (legacy, uses registry keys)."""
    configs = [ANNEALING_INSTANCES[k] for k in args.instances]
    print_config_with_instances(args, configs)


def print_config_with_instances(
    args: argparse.Namespace, configs: list[InstanceConfig]
) -> None:
    """Print experiment configuration with explicit instance configs."""
    print("=" * 60)
    print("ANNEALING EXPERIMENT CONFIGURATION")
    print("=" * 60)
    print(f"Instances: {', '.join(c.label for c in configs)}")
    print(f"Beta_max values: {args.beta_max}")
    print(f"Seeds per config: {args.seeds}")
    print(f"Device: {args.device}")
    print(f"Sweeps: {args.n_sweeps}")
    print(f"Particles: {args.n_particles}")
    # Compute actual output path (accounting for high-beta mode)
    output_file = args.output_file
    if args.output_file == "anneal_raw.jsonl" and getattr(args, "high_beta", False):
        output_file = "anneal_high_beta_raw.jsonl"
    print(f"Output: {Path(args.output_dir) / output_file}")
    print()

    # Calculate total runs
    n_instances = len(configs)
    n_betas = len(args.beta_max)
    n_schedules = 2  # exact + SCS
    total = n_instances * n_betas * args.seeds * n_schedules
    print(f"Total runs: {total}")
    print(f"  = {n_instances} instances × {n_betas} beta_max × {args.seeds} seeds × {n_schedules} schedules")
    print()

    # Print instance details
    print("Instance details:")
    for inst in configs:
        params_str = dict(inst.params) if inst.params else {}
        print(f"  {inst.label}: domain={inst.domain}, n={inst.n}, params={params_str}")
    print("=" * 60)


def main() -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Route based on mode
    if args.mode == "eps_loc":
        return _run_eps_loc_mode(args)
    elif args.mode == "subset_marginal":
        return _run_subset_marginal_mode(args)
    elif args.mode == "mc_sensitivity":
        return _run_mc_sensitivity_mode(args)
    else:
        return _run_annealing_mode(args)


def _run_annealing_mode(args: argparse.Namespace) -> int:
    """Run annealing experiments (original behavior)."""
    # Build list of InstanceConfig objects
    configs: list[InstanceConfig] = []

    # Add registry instances
    if args.instances is not None:
        unknown = set(args.instances) - set(ANNEALING_INSTANCES.keys())
        if unknown:
            print(f"Error: Unknown instances for annealing mode: {unknown}")
            print(f"Available: {list(ANNEALING_INSTANCES.keys())}")
            return 1
        configs.extend(ANNEALING_INSTANCES[k] for k in args.instances)

    # Parse and add custom instances
    if args.custom_instances:
        for spec in args.custom_instances:
            try:
                config = parse_custom_instance(spec)
                configs.append(config)
            except ValueError as e:
                print(f"Error parsing custom instance: {e}")
                return 1

    # Default to all registry instances if nothing specified
    if not configs:
        configs = list(ANNEALING_INSTANCES.values())

    # Store configs for print_config
    args._configs = configs

    # Validate mutual exclusion of --high-beta and --regime-i
    if args.high_beta and args.regime_i:
        print("Error: --high-beta and --regime-i are mutually exclusive.")
        print("  --high-beta tests non-contractive regime (ᾱ >> 1)")
        print("  --regime-i tests contractive regime (ᾱ < 1)")
        return 1

    # High-beta stress test mode (overrides default beta_max values)
    if args.high_beta:
        from .annealing_config import HIGH_BETA_BETA_MAX_VALUES, HIGH_BETA_N_SEEDS
        args.beta_max = HIGH_BETA_BETA_MAX_VALUES
        if args.seeds == DEFAULT_N_SEEDS:  # Only override if using default
            args.seeds = HIGH_BETA_N_SEEDS
        print(f"High-beta stress test mode: beta_max={args.beta_max}")

    # Validate CLI arguments
    if args.seeds < 1:
        print(f"Error: --seeds must be at least 1, got {args.seeds}")
        return 1
    if any(b <= 0 for b in args.beta_max):
        print(f"Error: --beta-max values must be positive, got {args.beta_max}")
        return 1
    if args.n_sweeps < 1:
        print(f"Error: --n-sweeps must be at least 1, got {args.n_sweeps}")
        return 1
    if args.n_particles < 1:
        print(f"Error: --n-particles must be at least 1, got {args.n_particles}")
        return 1

    # Handle summarize-only mode
    if args.summarize_only:
        filepath = Path(args.summarize_only)
        if not filepath.exists():
            print(f"Error: File not found: {filepath}")
            return 1
        results = load_results_jsonl(filepath)
        print_summary(results)
        return 0

    # Print configuration
    print_config_with_instances(args, configs)

    if args.dry_run:
        print("Dry run - not executing experiments.")
        return 0

    # Run experiments
    output_dir = Path(args.output_dir)
    if args.output_file == "anneal_raw.jsonl" and args.high_beta:
        output_path = output_dir / "anneal_high_beta_raw.jsonl"
    else:
        output_path = output_dir / args.output_file

    try:
        results = run_annealing_with_configs(
            configs=configs,
            beta_max_values=args.beta_max,
            n_seeds=args.seeds,
            device=args.device,
            output_path=output_path,
            warmup=not args.no_warmup,
            n_sweeps=args.n_sweeps,
            n_particles=args.n_particles,
            n_workers=args.n_workers,
        )
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
        print(f"Partial results saved to: {output_path}")
        return 130  # Standard exit code for SIGINT
    except Exception as e:
        print(f"Error during experiment execution: {e}")
        return 1

    # Print summary
    print_summary(results)

    print(f"\nResults saved to: {output_path}")
    return 0


def _run_eps_loc_mode(args: argparse.Namespace) -> int:
    """Run epsilon_loc experiments for H1/H2 validation."""
    from .eps_loc_config import (
        DEFAULT_N_CONTEXTS,
        DEFAULT_N_MINIBATCHES,
        DEFAULT_N_SEEDS,
        DEFAULT_N_VARS_PER_CONTEXT,
        EPSLOC_INSTANCES,
        H1_BETAS,
        H2_BETA,
        K_FRACTIONS,
        compute_regime_i_betas_for_instance,
    )
    from .eps_loc_runner import (
        load_eps_loc_results,
        print_eps_loc_summary,
        run_eps_loc_experiments,
    )

    # Set defaults for eps_loc mode
    if args.instances is None:
        args.instances = list(EPSLOC_INSTANCES.keys())

    # Validate instances
    unknown = set(args.instances) - set(EPSLOC_INSTANCES.keys())
    if unknown:
        print(f"Error: Unknown instances for eps_loc mode: {unknown}")
        print(f"Available: {list(EPSLOC_INSTANCES.keys())}")
        return 1

    # Validate mutual exclusion of --high-beta and --regime-i
    if args.high_beta and args.regime_i:
        print("Error: --high-beta and --regime-i are mutually exclusive.")
        print("  --high-beta tests non-contractive regime (ᾱ >> 1)")
        print("  --regime-i tests contractive regime (ᾱ < 1)")
        return 1

    # Compute per-instance betas for regime I if requested
    instance_betas: dict[str, list[float]] | None = None
    if args.regime_i:
        spacing = args.regime_i_spacing
        print(f"Computing per-instance contractive regime (ᾱ < 1) beta values...")
        print(f"  Spacing scheme: {spacing}")
        instance_betas = {}
        for inst_key in args.instances:
            try:
                if spacing == "all":
                    # Combine all three spacing schemes
                    all_betas = set()
                    for scheme in ["linear_alpha", "geometric_beta", "dense_critical"]:
                        betas_tuple = compute_regime_i_betas_for_instance(
                            inst_key, args.device, scheme
                        )
                        all_betas.update(betas_tuple)
                    # Sort for consistent ordering
                    instance_betas[inst_key] = sorted(all_betas)
                else:
                    betas_tuple = compute_regime_i_betas_for_instance(
                        inst_key, args.device, spacing
                    )
                    instance_betas[inst_key] = list(betas_tuple)
            except Exception as e:
                print(f"Warning: Could not compute regime I betas for {inst_key}: {e}")
                # Fall back to global betas for this instance
        print(f"Computed regime I betas for {len(instance_betas)} instances")

    # High-beta stress test mode (overrides default betas)
    if args.high_beta:
        from .eps_loc_config import (
            HIGH_BETA_K_FRACTIONS,
            HIGH_BETA_N_SEEDS,
            HIGH_BETA_VALUES,
        )
        args.betas = HIGH_BETA_VALUES
        if args.k_fractions is None:
            args.k_fractions = HIGH_BETA_K_FRACTIONS
        if args.eps_loc_seeds is None:
            args.eps_loc_seeds = HIGH_BETA_N_SEEDS
        print(f"High-beta stress test mode: betas={args.betas}")

    # Set default betas (H1 + H2) - only used when instance_betas is None
    if args.betas is None:
        args.betas = sorted(set(H1_BETAS + [H2_BETA]))

    # Set default seeds
    if args.eps_loc_seeds is None:
        args.eps_loc_seeds = DEFAULT_N_SEEDS

    # Set default k fractions
    if args.k_fractions is None:
        args.k_fractions = K_FRACTIONS

    # Validate parameters
    if any(b <= 0 for b in args.betas):
        print(f"Error: --betas values must be positive, got {args.betas}")
        return 1
    if any(k <= 0 or k > 1 for k in args.k_fractions):
        print(f"Error: --k-fractions must be in (0, 1], got {args.k_fractions}")
        return 1
    if args.n_minibatches < 1:
        print(f"Error: --n-minibatches must be at least 1, got {args.n_minibatches}")
        return 1
    if args.n_contexts < 1:
        print(f"Error: --n-contexts must be at least 1, got {args.n_contexts}")
        return 1
    if args.n_vars_per_context < 1:
        print(f"Error: --n-vars-per-context must be at least 1, got {args.n_vars_per_context}")
        return 1
    if args.eps_loc_seeds < 1:
        print(f"Error: --eps-loc-seeds must be at least 1, got {args.eps_loc_seeds}")
        return 1

    # Handle summarize-only mode
    if args.summarize_only:
        filepath = Path(args.summarize_only)
        if not filepath.exists():
            print(f"Error: File not found: {filepath}")
            return 1
        results = load_eps_loc_results(filepath)
        print_eps_loc_summary(results)
        return 0

    # Print configuration
    _print_eps_loc_config(args, EPSLOC_INSTANCES, instance_betas)

    if args.dry_run:
        print("Dry run - not executing experiments.")
        return 0

    # Set output file
    output_dir = Path(args.output_dir)
    if args.output_file == "anneal_raw.jsonl":
        # Use appropriate default if user didn't specify
        if args.high_beta:
            output_file = "eps_loc_high_beta_raw.jsonl"
        else:
            output_file = "eps_loc_raw.jsonl"
    else:
        output_file = args.output_file
    output_path = output_dir / output_file

    try:
        results = run_eps_loc_experiments(
            instances=args.instances,
            betas=args.betas,
            k_fractions=args.k_fractions,
            device=args.device,
            output_path=output_path,
            n_minibatches=args.n_minibatches,
            n_contexts=args.n_contexts,
            n_vars_per_context=args.n_vars_per_context,
            n_seeds=args.eps_loc_seeds,
            skip_completed=True,  # Always skip completed configs for incremental runs
            instance_betas=instance_betas,  # Per-instance betas for regime I
            n_workers=args.n_workers,
        )
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
        print(f"Partial results saved to: {output_path}")
        return 130
    except Exception as e:
        print(f"Error during experiment execution: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Print summary
    print_eps_loc_summary(results)

    print(f"\nResults saved to: {output_path}")
    return 0


def _print_eps_loc_config(
    args: argparse.Namespace,
    instances_registry: dict,
    instance_betas: dict[str, list[float]] | None = None,
) -> None:
    """Print epsilon_loc experiment configuration.

    Args:
        args: Parsed CLI arguments
        instances_registry: Dict mapping instance keys to EpsLocInstanceConfig
        instance_betas: Optional per-instance beta values (for regime I)
    """
    print("=" * 60)
    if instance_betas is not None:
        print("EPSILON_LOC EXPERIMENT CONFIGURATION (Regime I - Contractive)")
    else:
        print("EPSILON_LOC EXPERIMENT CONFIGURATION (H1/H2 Validation)")
    print("=" * 60)
    print(f"Instances: {', '.join(args.instances)}")

    if instance_betas is not None:
        spacing_desc = {
            "linear_alpha": "linear in ᾱ [0.1,...,0.95]",
            "geometric_beta": "geometric in β",
            "dense_critical": "dense near ᾱ=1 [0.5,...,0.99]",
            "all": "all schemes combined",
        }.get(args.regime_i_spacing, args.regime_i_spacing)
        print(f"Betas: Per-instance ({spacing_desc})")
    else:
        print(f"Betas: {args.betas}")

    print(f"k/Δ fractions: {args.k_fractions}")
    print(f"Seeds per config: {args.eps_loc_seeds}")
    print(f"Device: {args.device}")
    print(f"Workers: {args.n_workers}" + (" (parallel)" if args.n_workers > 1 else " (sequential)"))
    print(f"MC samples (R): {args.n_minibatches}")
    print(f"Contexts: {args.n_contexts}")
    print(f"Variables per context: {args.n_vars_per_context}")
    print()

    # Calculate total configurations
    n_instances = len(args.instances)
    n_k_fracs = len(args.k_fractions)
    n_seeds = args.eps_loc_seeds

    if instance_betas is not None:
        # Per-instance beta count
        total = sum(
            len(instance_betas.get(k, args.betas)) * n_k_fracs * n_seeds
            for k in args.instances
        )
        total_betas = sum(len(instance_betas.get(k, args.betas)) for k in args.instances)
        print(f"Total runs: {total}")
        print(f"  = Σ({total_betas} betas across {n_instances} instances) × {n_k_fracs} k/Δ × {n_seeds} seeds")
    else:
        n_betas = len(args.betas)
        total = n_instances * n_betas * n_k_fracs * n_seeds
        print(f"Total runs: {total}")
        print(f"  = {n_instances} instances × {n_betas} betas × {n_k_fracs} k/Δ fractions × {n_seeds} seeds")
    print()

    # Print instance details
    print("Instance details:")
    for key in args.instances:
        inst = instances_registry[key]
        params_str = dict(inst.params) if inst.params else {}
        print(f"  {inst.label}: domain={inst.domain}, n={inst.n}, params={params_str}")
        if instance_betas is not None and key in instance_betas:
            betas = instance_betas[key]
            # Show first 3 and last 3 betas if there are many
            if len(betas) > 6:
                beta_str = f"[{betas[0]:.6f}, {betas[1]:.6f}, {betas[2]:.6f}, ..., {betas[-2]:.6f}, {betas[-1]:.6f}]"
            else:
                beta_str = f"[{', '.join(f'{b:.6f}' for b in betas)}]"
            print(f"    Regime I betas ({len(betas)}): {beta_str}")
    print("=" * 60)


def _run_subset_marginal_mode(args: argparse.Namespace) -> int:
    """Run subset-marginal fidelity experiments."""
    from .eps_loc_config import (
        EPSLOC_INSTANCES,
        K_FRACTIONS,
        compute_regime_i_betas_for_instance,
    )
    from .subset_marginal_runner import (
        load_subset_marginal_results,
        print_subset_marginal_summary,
        run_subset_marginal_experiments,
    )

    # Set defaults for subset_marginal mode
    if args.instances is None:
        args.instances = list(EPSLOC_INSTANCES.keys())

    # Validate instances
    unknown = set(args.instances) - set(EPSLOC_INSTANCES.keys())
    if unknown:
        print(f"Error: Unknown instances for subset_marginal mode: {unknown}")
        print(f"Available: {list(EPSLOC_INSTANCES.keys())}")
        return 1

    # Compute per-instance betas for regime I if requested
    instance_betas: dict[str, list[float]] | None = None
    if args.regime_i:
        spacing = args.regime_i_spacing
        print(f"Computing per-instance contractive regime (ᾱ < 1) beta values...")
        print(f"  Spacing scheme: {spacing}")
        instance_betas = {}
        for inst_key in args.instances:
            try:
                if spacing == "all":
                    # Combine all three spacing schemes
                    all_betas: set[float] = set()
                    for scheme in ["linear_alpha", "geometric_beta", "dense_critical"]:
                        betas_tuple = compute_regime_i_betas_for_instance(
                            inst_key, args.device, scheme
                        )
                        all_betas.update(betas_tuple)
                    instance_betas[inst_key] = sorted(all_betas)
                else:
                    betas_tuple = compute_regime_i_betas_for_instance(
                        inst_key, args.device, spacing
                    )
                    instance_betas[inst_key] = list(betas_tuple)
            except Exception as e:
                print(f"Warning: Could not compute regime I betas for {inst_key}: {e}")
        print(f"Computed regime I betas for {len(instance_betas)} instances")

    # Set default betas (only used when instance_betas is None)
    if args.betas is None:
        args.betas = [2.0, 5.0, 10.0]

    # Set default k fractions (exclude k=1.0 since that's exact Gibbs)
    if args.k_fractions is None:
        args.k_fractions = [k for k in K_FRACTIONS if k < 1.0]

    # Validate parameters
    if any(b <= 0 for b in args.betas):
        print(f"Error: --betas values must be positive, got {args.betas}")
        return 1
    if any(k <= 0 or k > 1 for k in args.k_fractions):
        print(f"Error: --k-fractions must be in (0, 1], got {args.k_fractions}")
        return 1
    if args.sm_n_sweeps < 1:
        print(f"Error: --sm-n-sweeps must be at least 1, got {args.sm_n_sweeps}")
        return 1
    if args.sm_n_burnin < 0:
        print(f"Error: --sm-n-burnin must be non-negative, got {args.sm_n_burnin}")
        return 1
    if args.sm_n_samples < 1:
        print(f"Error: --sm-n-samples must be at least 1, got {args.sm_n_samples}")
        return 1
    if args.sm_sample_spacing < 1:
        print(f"Error: --sm-sample-spacing must be at least 1, got {args.sm_sample_spacing}")
        return 1
    if args.sm_max_subsets < 1:
        print(f"Error: --sm-max-subsets must be at least 1, got {args.sm_max_subsets}")
        return 1
    if args.sm_seeds < 1:
        print(f"Error: --sm-seeds must be at least 1, got {args.sm_seeds}")
        return 1

    # Handle summarize-only mode
    if args.summarize_only:
        filepath = Path(args.summarize_only)
        if not filepath.exists():
            print(f"Error: File not found: {filepath}")
            return 1
        results = load_subset_marginal_results(filepath)
        print_subset_marginal_summary(results)
        return 0

    # Print configuration
    _print_subset_marginal_config(args, EPSLOC_INSTANCES, instance_betas)

    if args.dry_run:
        print("Dry run - not executing experiments.")
        return 0

    # Set output file
    output_dir = Path(args.output_dir)
    if args.output_file == "anneal_raw.jsonl":
        output_file = "subset_marginal_raw.jsonl"
    else:
        output_file = args.output_file
    output_path = output_dir / output_file

    try:
        results = run_subset_marginal_experiments(
            instances=args.instances,
            betas=args.betas,
            k_fractions=args.k_fractions,
            device=args.device,
            output_path=output_path,
            n_sweeps=args.sm_n_sweeps,
            n_burnin=args.sm_n_burnin,
            n_samples=args.sm_n_samples,
            sample_spacing=args.sm_sample_spacing,
            n_seeds=args.sm_seeds,
            max_subsets_per_instance=args.sm_max_subsets,
            skip_completed=True,
            instance_betas=instance_betas,
            n_workers=args.n_workers,
        )
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
        print(f"Partial results saved to: {output_path}")
        return 130
    except Exception as e:
        print(f"Error during experiment execution: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Print summary
    print_subset_marginal_summary(results)

    print(f"\nResults saved to: {output_path}")
    return 0


def _print_subset_marginal_config(
    args: argparse.Namespace,
    instances_registry: dict,
    instance_betas: dict[str, list[float]] | None = None,
) -> None:
    """Print subset-marginal experiment configuration."""
    print("=" * 60)
    if instance_betas is not None:
        print("SUBSET-MARGINAL FIDELITY CONFIGURATION (Regime I - Contractive)")
    else:
        print("SUBSET-MARGINAL FIDELITY CONFIGURATION")
    print("=" * 60)
    print(f"Instances: {', '.join(args.instances)}")

    # Beta display
    if instance_betas is not None:
        spacing_desc = {
            "linear_alpha": "linear in ᾱ [0.1,...,0.95]",
            "geometric_beta": "geometric in β",
            "dense_critical": "dense near ᾱ=1 [0.5,...,0.99]",
            "all": "all schemes combined",
        }.get(args.regime_i_spacing, args.regime_i_spacing)
        print(f"Betas: Per-instance ({spacing_desc})")
    else:
        print(f"Betas: {args.betas}")

    print(f"k/Δ fractions: {args.k_fractions}")
    print(f"Seeds per config: {args.sm_seeds}")
    print(f"Device: {args.device}")
    print()
    print("Chain parameters:")
    print(f"  Sweeps: {args.sm_n_sweeps}")
    print(f"  Burn-in: {args.sm_n_burnin}")
    print(f"  Samples: {args.sm_n_samples}")
    print(f"  Sample spacing: {args.sm_sample_spacing}")
    print(f"  Max subsets: {args.sm_max_subsets}")
    print()
    print(f"Workers: {args.n_workers}" + (" (parallel)" if args.n_workers > 1 else " (sequential)"))
    print()

    # Calculate total configurations (approximate)
    n_instances = len(args.instances)
    n_k_fracs = len(args.k_fractions)
    n_seeds = args.sm_seeds
    n_subsets = args.sm_max_subsets  # Approximate

    if instance_betas is not None:
        # Per-instance beta count
        total_betas = sum(len(instance_betas.get(k, args.betas)) for k in args.instances)
        total = sum(
            len(instance_betas.get(k, args.betas)) * n_k_fracs * n_seeds * n_subsets
            for k in args.instances
        )
        print(f"Total runs (approx): {total}")
        print(f"  = Σ({total_betas} betas across {n_instances} instances) × {n_k_fracs} k/Δ × {n_seeds} seeds × ~{n_subsets} subsets")
    else:
        n_betas = len(args.betas)
        total = n_instances * n_betas * n_k_fracs * n_seeds * n_subsets
        print(f"Total runs (approx): {total}")
        print(f"  = {n_instances} instances × {n_betas} betas × {n_k_fracs} k/Δ × {n_seeds} seeds × ~{n_subsets} subsets")
    print()

    # Print instance details
    print("Instance details:")
    for key in args.instances:
        inst = instances_registry[key]
        params_str = dict(inst.params) if inst.params else {}
        print(f"  {inst.label}: domain={inst.domain}, n={inst.n}, params={params_str}")
        # Show per-instance betas if in regime I mode
        if instance_betas is not None and key in instance_betas:
            betas = instance_betas[key]
            if len(betas) > 6:
                beta_str = f"[{betas[0]:.6f}, {betas[1]:.6f}, ..., {betas[-2]:.6f}, {betas[-1]:.6f}]"
            else:
                beta_str = f"[{', '.join(f'{b:.6f}' for b in betas)}]"
            print(f"    Regime I betas ({len(betas)}): {beta_str}")
    print("=" * 60)


def _run_mc_sensitivity_mode(args: argparse.Namespace) -> int:
    """Run MC integration sensitivity experiments.

    Quantifies how sensitive eps_loc is to the Monte Carlo sample size R (n_minibatches).
    Addresses reviewer question: "Is R=100 enough? How large is the MC error in P̃_i?"
    """
    from .mc_sensitivity_config import (
        DEFAULT_MC_SENS_K_FRACTIONS,
        DEFAULT_R_VALUES,
        MC_SENS_INSTANCES,
    )
    from .mc_sensitivity_runner import (
        load_mc_sensitivity_results,
        print_mc_sensitivity_summary,
        run_mc_sensitivity_experiments,
    )

    # Set default instances if not specified
    if args.instances is None:
        args.instances = list(MC_SENS_INSTANCES.keys())

    # Validate instances
    unknown = set(args.instances) - set(MC_SENS_INSTANCES.keys())
    if unknown:
        print(f"Error: Unknown instances for mc_sensitivity mode: {unknown}")
        print(f"Available: {list(MC_SENS_INSTANCES.keys())}")
        return 1

    # Set defaults
    r_values = args.r_values if args.r_values else DEFAULT_R_VALUES
    k_fractions = args.k_fractions if args.k_fractions else DEFAULT_MC_SENS_K_FRACTIONS

    # Use global betas if specified, otherwise None to use per-instance betas
    betas = args.betas

    # Handle summarize-only mode
    if args.summarize_only:
        filepath = Path(args.summarize_only)
        if not filepath.exists():
            print(f"Error: File not found: {filepath}")
            return 1
        results = load_mc_sensitivity_results(filepath)
        print_mc_sensitivity_summary(results)
        return 0

    # Print configuration
    print("=" * 60)
    print("MC Sensitivity Experiment Configuration")
    print("=" * 60)
    print(f"Mode: mc_sensitivity (MC integration sensitivity)")
    print(f"Device: {args.device}")
    print(f"Output: {args.output_dir}/{args.output_file}")
    print(f"Workers: {args.n_workers}")
    print()
    print(f"Instances: {args.instances}")
    print(f"R values (n_minibatches): {r_values}")
    print(f"k fractions: {k_fractions}")
    print(f"Betas: {betas if betas else 'per-instance defaults'}")
    print(f"Contexts per (instance, beta): {args.mc_sens_n_contexts}")
    print(f"Variables per context: {args.mc_sens_n_vars_per_context}")
    print(f"Eps_loc seeds: {args.mc_sens_eps_loc_seeds}")
    print()

    n_instances = len(args.instances)
    n_r = len(r_values)
    n_k = len(k_fractions)
    n_seeds = args.mc_sens_eps_loc_seeds
    # Estimate betas per instance
    if betas:
        n_betas = len(betas)
    else:
        # Count per-instance betas
        n_betas = sum(len(MC_SENS_INSTANCES[k].betas) for k in args.instances)
    total = n_instances * n_betas * n_k * n_r * n_seeds if betas else n_betas * n_k * n_r * n_seeds
    print(f"Total configurations: ~{total}")
    print("=" * 60)

    if args.dry_run:
        print("Dry run - not executing experiments.")
        return 0

    # Construct output path
    output_path = Path(args.output_dir)
    if args.output_file == "anneal_raw.jsonl":  # default
        output_file = "eps_loc_mc_sensitivity_raw.jsonl"
    else:
        output_file = args.output_file
    output_path = output_path / output_file

    try:
        results = run_mc_sensitivity_experiments(
            instances=args.instances,
            betas=betas,
            k_fractions=k_fractions,
            r_values=r_values,
            device=args.device,
            output_path=output_path,
            n_contexts=args.mc_sens_n_contexts,
            n_vars_per_context=args.mc_sens_n_vars_per_context,
            eps_loc_seeds=args.mc_sens_eps_loc_seeds,
            skip_completed=True,
            n_workers=args.n_workers,
        )
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
        print(f"Partial results saved to: {output_path}")
        return 130
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Print summary
    print(f"\n{'='*60}")
    print(f"Complete! {len(results)} new results")
    print(f"Output: {output_path}")
    print_mc_sensitivity_summary(results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
