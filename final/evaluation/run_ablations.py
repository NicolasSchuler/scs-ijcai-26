#!/usr/bin/env python
"""Ablation studies for SCS sampling parameters.

Evaluates the effect of:
1. with_replacement (WR) vs without_replacement (WOR) minibatch sampling
2. shared vs per_candidate minibatch strategies

The parameters already exist in compute_integrated_conditional_distortion();
this script exposes them via CLI and records which mode was used.

Usage:
    # Run ablations on default representative subset
    PYTHONPATH=. python -m final.evaluation.run_ablations --device cuda

    # Specify instances and betas
    PYTHONPATH=. python -m final.evaluation.run_ablations \
        --instances gc-50 sat-40 \
        --betas 2.0 5.0 \
        --device cuda

    # Dry run to see configuration
    PYTHONPATH=. python -m final.evaluation.run_ablations --dry-run
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from final.domains import create_model_and_state, get_tau
from final.evaluation.eps_loc_config import (
    DEFAULT_N_BURNIN_SWEEPS,
    DEFAULT_N_SPACING_SWEEPS,
    EPSLOC_INSTANCES,
    EpsLocRunResult,
)
from final.evaluation.eps_loc_runner import (
    collect_reference_contexts,
    compute_eps_loc_for_config,
)
from shared.theory_metrics import (
    compute_dobrushin_proxy,
    compute_theoretical_replica_multiplier,
)


# =============================================================================
# Ablation Mode Definitions
# =============================================================================

ABLATION_MODES: dict[str, dict[str, Any]] = {
    "wor_shared": {"with_replacement": False, "minibatch_sharing": "shared"},
    "wr_shared": {"with_replacement": True, "minibatch_sharing": "shared"},
    "wor_per_candidate": {"with_replacement": False, "minibatch_sharing": "per_candidate"},
    "wr_per_candidate": {"with_replacement": True, "minibatch_sharing": "per_candidate"},
}


def parse_mode(mode: str) -> tuple[bool, str, str, str]:
    """Parse mode string into (with_replacement, minibatch_sharing, repl_mode, mb_mode).

    Args:
        mode: One of "wor_shared", "wr_shared", "wor_per_candidate", "wr_per_candidate"

    Returns:
        Tuple of (with_replacement, minibatch_sharing, replacement_mode, minibatch_mode)
    """
    params = ABLATION_MODES[mode]
    replacement_mode = "wr" if params["with_replacement"] else "wor"
    minibatch_mode = params["minibatch_sharing"]
    return (
        params["with_replacement"],
        params["minibatch_sharing"],
        replacement_mode,
        minibatch_mode,
    )


# =============================================================================
# Deduplication
# =============================================================================


def get_completed_ablation_configs(
    output_path: Path,
) -> set[tuple[str, float, float, int, str, str]]:
    """Load existing results and return set of completed configurations.

    Args:
        output_path: Path to JSONL results file

    Returns:
        Set of (instance_label, beta, k_fraction, seed, replacement_mode, minibatch_mode)
        tuples for completed configs. Returns empty set if file doesn't exist.
    """
    if not output_path.exists():
        return set()

    required_keys = ["instance_label", "beta", "k_fraction", "seed"]
    completed: set[tuple[str, float, float, int, str, str]] = set()
    try:
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    # Skip malformed records missing required keys
                    if not all(k in d for k in required_keys):
                        continue
                    config_key = (
                        d["instance_label"],
                        round(d["beta"], 10),
                        round(d["k_fraction"], 6),
                        d["seed"],
                        d.get("replacement_mode", "wor"),
                        d.get("minibatch_mode", "shared"),
                    )
                    completed.add(config_key)
    except (json.JSONDecodeError, OSError) as e:
        import warnings
        warnings.warn(f"Could not load completed configs from {output_path}: {e}")
        return set()

    return completed


# =============================================================================
# Main Runner
# =============================================================================


def run_ablation_experiments(
    instances: list[str],
    betas: list[float],
    k_fractions: list[float],
    modes: list[str],
    device: str,
    output_path: Path,
    n_minibatches: int = 50,
    n_contexts: int = 20,
    n_vars_per_context: int = 5,
    n_burnin_sweeps: int = DEFAULT_N_BURNIN_SWEEPS,
    n_spacing_sweeps: int = DEFAULT_N_SPACING_SWEEPS,
    n_seeds: int = 5,
    skip_completed: bool = True,
) -> list[EpsLocRunResult]:
    """Run ablation experiments across all mode combinations.

    For each (instance, beta, mode, k_fraction, seed):
        1. Create model and compute diagnostics
        2. Collect reference contexts via exact Gibbs
        3. Compute eps_loc with specified ablation mode
        4. Record result with mode fields

    Args:
        instances: Instance keys from EPSLOC_INSTANCES
        betas: Beta values to evaluate
        k_fractions: k/Δ fractions to sweep
        modes: Ablation modes to run (e.g., ["wor_shared", "wr_shared"])
        device: PyTorch device
        output_path: Path to output JSONL file
        n_minibatches: Monte Carlo samples for P̃_i
        n_contexts: Number of reference contexts
        n_vars_per_context: Variables to sample per context
        n_burnin_sweeps: Burn-in sweeps for Gibbs chain
        n_spacing_sweeps: Spacing between context samples
        n_seeds: Random seeds per configuration
        skip_completed: Skip already-completed configs

    Returns:
        List of EpsLocRunResult objects for all newly computed configs
    """
    # Validate inputs
    unknown = set(instances) - set(EPSLOC_INSTANCES.keys())
    if unknown:
        raise ValueError(
            f"Unknown instance keys: {unknown}. "
            f"Available: {list(EPSLOC_INSTANCES.keys())}"
        )

    unknown_modes = set(modes) - set(ABLATION_MODES.keys())
    if unknown_modes:
        raise ValueError(
            f"Unknown modes: {unknown_modes}. "
            f"Available: {list(ABLATION_MODES.keys())}"
        )

    # Load completed configurations
    completed_configs: set[tuple[str, float, float, int, str, str]] = set()
    if skip_completed:
        completed_configs = get_completed_ablation_configs(output_path)
        if completed_configs:
            print(f"Found {len(completed_configs)} already-completed configurations")

    # Compute total configs
    total_configs = (
        len(instances) * len(betas) * len(modes) * len(k_fractions) * n_seeds
    )

    results: list[EpsLocRunResult] = []
    completed = 0
    skipped = 0
    t_start = time.perf_counter()

    for inst_key in instances:
        inst = EPSLOC_INSTANCES[inst_key]

        print(f"\n{'='*60}")
        print(f"Instance: {inst.label} (domain={inst.domain}, n={inst.n})")
        print(f"{'='*60}")

        # Create model and compute diagnostics
        model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
            domain=inst.domain,
            n=inst.n,
            n_particles=1,
            device=device,
            **inst.params,
        )

        delta_max = int(degrees.max().item()) if degrees.numel() > 0 else 0
        tau = get_tau(inst.domain, inst.n, **inst.params)
        B = model.compute_constraint_overlap_matrix()
        degrees_list = degrees.cpu().tolist()
        allowed_vars = list(range(n_vars))

        print(f"  delta_max={delta_max}, tau={tau:.4f}")

        for beta in betas:
            alpha_bar = compute_dobrushin_proxy(B, beta)
            print(f"\n  beta={beta:.1f}, alpha_bar={alpha_bar:.3f}")

            # Collect reference contexts once per (instance, beta)
            print(f"  Collecting {n_contexts} reference contexts...")
            contexts = collect_reference_contexts(
                model=model,
                init_state=init_state.clone(),
                beta=beta,
                n_contexts=n_contexts,
                n_burnin_sweeps=n_burnin_sweeps,
                n_spacing_sweeps=n_spacing_sweeps,
                n_vars=n_vars,
                n_colors=n_colors,
                one_hot=one_hot,
                device=device,
            )
            print(f"  Collected {len(contexts)} contexts")

            for mode in modes:
                with_replacement, minibatch_sharing, repl_mode, mb_mode = parse_mode(
                    mode
                )

                for k_frac in k_fractions:
                    for seed_idx in range(n_seeds):
                        # Check if completed
                        config_key = (
                            inst.label,
                            round(beta, 10),
                            round(k_frac, 6),
                            seed_idx,
                            repl_mode,
                            mb_mode,
                        )
                        if config_key in completed_configs:
                            skipped += 1
                            completed += 1
                            continue

                        run_seed = seed_idx * 1000 + completed
                        torch.manual_seed(run_seed)
                        np.random.seed(run_seed)

                        # Compute eps_loc with ablation parameters
                        eps_results = compute_eps_loc_for_config(
                            model=model,
                            contexts=contexts,
                            beta=beta,
                            k_fraction=k_frac,
                            n_minibatches=n_minibatches,
                            n_vars_per_context=n_vars_per_context,
                            allowed_vars=allowed_vars,
                            degrees_list=degrees_list,
                            seed=run_seed,
                            with_replacement=with_replacement,
                            minibatch_sharing=minibatch_sharing,
                        )

                        # Compute throughput metrics
                        throughput = compute_theoretical_replica_multiplier(
                            degrees=degrees_list,
                            k_fraction=k_frac,
                        )

                        # Create result with mode fields
                        result = EpsLocRunResult(
                            instance_label=inst.label,
                            domain=inst.domain,
                            n=inst.n,
                            beta=beta,
                            k_fraction=k_frac,
                            seed=seed_idx,
                            eps_loc_mean=eps_results["eps_loc_mean"],
                            eps_loc_std=eps_results["eps_loc_std"],
                            eps_loc_p95=eps_results["eps_loc_p95"],
                            eps_loc_max=eps_results["eps_loc_max"],
                            sigma_i2_mean=eps_results["sigma_i2_mean"],
                            sigma_i2_max=eps_results["sigma_i2_max"],
                            delta_max=delta_max,
                            alpha_bar=alpha_bar,
                            tau=tau,
                            n_contexts=n_contexts,
                            n_variables_per_context=n_vars_per_context,
                            n_minibatches=n_minibatches,
                            replica_multiplier=throughput.replica_multiplier,
                            constraint_savings_ratio=throughput.constraint_savings_ratio,
                            throughput_gain_percent=throughput.throughput_gain_percent,
                            replacement_mode=repl_mode,
                            minibatch_mode=mb_mode,
                        )

                        # Save to JSONL
                        _append_jsonl(result, output_path)
                        results.append(result)

                        completed += 1
                        _print_progress(
                            completed,
                            total_configs,
                            inst.label,
                            beta,
                            k_frac,
                            seed_idx,
                            mode,
                            eps_results["eps_loc_mean"],
                            t_start,
                        )

    print(f"\n{'='*60}")
    print(f"Ablation experiments complete!")
    print(f"  Total: {completed}, New: {len(results)}, Skipped: {skipped}")
    print(f"  Output: {output_path}")
    print(f"{'='*60}")

    return results


def _append_jsonl(result: EpsLocRunResult, path: Path) -> None:
    """Append result to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_dict()) + "\n")


def _print_progress(
    current: int,
    total: int,
    instance_label: str,
    beta: float,
    k_fraction: float,
    seed: int,
    mode: str,
    eps_mean: float,
    start_time: float,
) -> None:
    """Display formatted progress update."""
    pct = 100 * current / total
    elapsed = time.perf_counter() - start_time

    if current > 0:
        avg_per_config = elapsed / current
        remaining = total - current
        eta = avg_per_config * remaining
        eta_str = _format_time(eta)
    else:
        eta_str = "?"

    print(
        f"  [{current:4d}/{total}] ({pct:5.1f}%) "
        f"{instance_label} β={beta:.0f} k/Δ={k_fraction:.2f} seed={seed} "
        f"mode={mode} | ε_loc={eps_mean:.4f} | "
        f"Elapsed: {_format_time(elapsed)} | ETA: {eta_str}"
    )


def _format_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS or MM:SS."""
    if seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins:02d}:{secs:02d}"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{mins:02d}:{secs:02d}"


# =============================================================================
# CLI
# =============================================================================


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for ablation experiments."""
    parser = argparse.ArgumentParser(
        description="Ablation studies for SCS sampling parameters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run with defaults (gc-50, sat-40; betas 2.0, 5.0)
    PYTHONPATH=. python -m final.evaluation.run_ablations --device cuda

    # Run specific modes only
    PYTHONPATH=. python -m final.evaluation.run_ablations \\
        --modes wor_shared wr_shared

    # Dry run
    PYTHONPATH=. python -m final.evaluation.run_ablations --dry-run
""",
    )

    # Instance selection
    parser.add_argument(
        "--instances",
        nargs="+",
        default=["gc-50", "sat-40"],
        choices=list(EPSLOC_INSTANCES.keys()),
        help="Instances to run ablations on. Default: gc-50 sat-40",
    )

    # Beta selection
    parser.add_argument(
        "--betas",
        nargs="+",
        type=float,
        default=[2.0, 5.0],
        help="Beta values for ablation. Default: 2.0 5.0",
    )

    # k/delta fractions
    parser.add_argument(
        "--k-fractions",
        nargs="+",
        type=float,
        default=[0.1, 0.3, 0.5, 1.0],
        help="k/delta fractions to test. Default: 0.1 0.3 0.5 1.0",
    )

    # Ablation modes
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(ABLATION_MODES.keys()),
        default=["wor_shared", "wr_shared", "wor_per_candidate"],
        help="Ablation mode combinations to run. Default: wor_shared wr_shared wor_per_candidate",
    )

    # Monte Carlo parameters
    parser.add_argument(
        "--n-minibatches",
        type=int,
        default=50,
        help="Monte Carlo samples for P̃_i. Default: 50",
    )
    parser.add_argument(
        "--n-contexts",
        type=int,
        default=20,
        help="Reference contexts from Gibbs chain. Default: 20",
    )
    parser.add_argument(
        "--n-vars-per-context",
        type=int,
        default=5,
        help="Variables to sample per context. Default: 5",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=5,
        help="Random seeds per configuration. Default: 5",
    )
    parser.add_argument(
        "--n-burnin-sweeps",
        type=int,
        default=DEFAULT_N_BURNIN_SWEEPS,
        help=f"Burn-in sweeps for Gibbs chain. Default: {DEFAULT_N_BURNIN_SWEEPS}",
    )
    parser.add_argument(
        "--n-spacing-sweeps",
        type=int,
        default=DEFAULT_N_SPACING_SWEEPS,
        help=f"Spacing between context samples. Default: {DEFAULT_N_SPACING_SWEEPS}",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/final_annealing",
        help="Output directory. Default: results/final_annealing",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="ablations_raw.jsonl",
        help="Output filename. Default: ablations_raw.jsonl",
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="PyTorch device. Default: cpu",
    )

    # Execution control
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration without running experiments",
    )
    parser.add_argument(
        "--no-skip-completed",
        action="store_true",
        help="Re-run completed configurations",
    )

    return parser


def main() -> int:
    """Main entry point for ablation experiments."""
    parser = create_parser()
    args = parser.parse_args()

    output_path = Path(args.output_dir) / args.output_file

    # Compute total configurations
    total_configs = (
        len(args.instances)
        * len(args.betas)
        * len(args.modes)
        * len(args.k_fractions)
        * args.n_seeds
    )

    print("=" * 60)
    print("ABLATION EXPERIMENTS")
    print("=" * 60)
    print(f"Instances: {args.instances}")
    print(f"Betas: {args.betas}")
    print(f"k/Δ fractions: {args.k_fractions}")
    print(f"Modes: {args.modes}")
    print(f"Seeds: {args.n_seeds}")
    print(f"Total configurations: {total_configs}")
    print(f"Output: {output_path}")
    print(f"Device: {args.device}")
    print("=" * 60)

    if args.dry_run:
        print("\n[DRY RUN] Would run the following configurations:")
        for inst in args.instances:
            for beta in args.betas:
                for mode in args.modes:
                    print(f"  {inst} @ β={beta:.1f}, mode={mode}")
        print(f"\nTotal: {total_configs} configurations")
        return 0

    results = run_ablation_experiments(
        instances=args.instances,
        betas=args.betas,
        k_fractions=args.k_fractions,
        modes=args.modes,
        device=args.device,
        output_path=output_path,
        n_minibatches=args.n_minibatches,
        n_contexts=args.n_contexts,
        n_vars_per_context=args.n_vars_per_context,
        n_burnin_sweeps=args.n_burnin_sweeps,
        n_spacing_sweeps=args.n_spacing_sweeps,
        n_seeds=args.n_seeds,
        skip_completed=not args.no_skip_completed,
    )

    print(f"\nCompleted {len(results)} new configurations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
