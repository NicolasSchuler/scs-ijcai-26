#!/usr/bin/env python3
"""
Smoke test for all domains with full statistical analysis.

Reports all statistical metrics including the new per-particle variance
quality parity check.

Usage:
    PYTHONPATH=. python scripts/smoke_test_statistical.py [--device cuda] [--seeds 20]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from final.evaluation.annealing_runner import run_annealing_with_configs
from final.evaluation.annealing_config import ANNEALING_INSTANCES
from final.evaluation.statistical_tests import (
    load_paired_violations,
    load_per_particle_violations,
    run_all_comparisons,
    compute_quality_parity,
)


def run_smoke_test(
    instances: list[str],
    beta_max_values: list[float],
    n_seeds: int,
    device: str,
    output_dir: Path,
) -> dict:
    """Run smoke test on specified instances."""
    all_results = {}

    for inst_key in instances:
        inst = ANNEALING_INSTANCES[inst_key]
        output_path = output_dir / f"smoke_{inst_key}.jsonl"
        if output_path.exists():
            output_path.unlink()

        print(f"Running {inst.label}...", flush=True)

        results = run_annealing_with_configs(
            configs=[inst],
            beta_max_values=beta_max_values,
            n_seeds=n_seeds,
            device=device,
            output_path=output_path,
            warmup=True,
            n_workers=1,
        )

        all_results[inst_key] = results
        print(f"  {inst.label} complete")

    return all_results


def analyze_results(all_results: dict, beta_max_values: list[float]) -> None:
    """Analyze and print results with all statistical metrics."""

    print()
    print("=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    print()
    print(f"{'Instance':<15} {'Beta':>6} {'Diff':>8} {'2σ':>8} {'Parity':>8} {'CI':>12} {'Wilcox-p':>10}")
    print("-" * 70)

    for inst_key, results in all_results.items():
        inst = ANNEALING_INSTANCES[inst_key]

        for beta_max in beta_max_values:
            scs_means, exact_means = load_paired_violations(results, inst.label, beta_max)
            scs_particles, exact_particles = load_per_particle_violations(results, inst.label, beta_max)

            if not scs_means:
                print(f"{inst.label:<15} {beta_max:>6.1f} No data")
                continue

            summary = run_all_comparisons(scs_means, exact_means, random_state=42)
            parity = compute_quality_parity(scs_particles, exact_particles)

            parity_str = "PASS" if parity.passes else "FAIL"
            ci_str = "contains 0" if summary.bootstrap_ci.contains_zero else "excludes 0"

            print(f"{inst.label:<15} {beta_max:>6.1f} {parity.mean_diff:>+8.2f} "
                  f"{parity.threshold_2sigma:>8.2f} {parity_str:>8} {ci_str:>12} "
                  f"{summary.wilcoxon.p_value:>10.4f}")

    print()
    print("=" * 70)
    print("DETAILED RESULTS")
    print("=" * 70)

    for inst_key, results in all_results.items():
        inst = ANNEALING_INSTANCES[inst_key]

        for beta_max in beta_max_values:
            print(f"\n{'='*50}")
            print(f"{inst.label} @ beta={beta_max}")
            print("=" * 50)

            scs_means, exact_means = load_paired_violations(results, inst.label, beta_max)
            scs_particles, exact_particles = load_per_particle_violations(results, inst.label, beta_max)

            if not scs_means:
                print("No data available")
                continue

            summary = run_all_comparisons(scs_means, exact_means, random_state=42)
            parity = compute_quality_parity(scs_particles, exact_particles)

            # Basic stats
            print(f"\nBasic Stats ({len(scs_means)} seeds × {parity.n_particles_per_seed} particles):")
            print(f"  SCS mean:   {np.mean(scs_means):.3f} (IQM: {summary.iqm_scs:.3f})")
            print(f"  Exact mean: {np.mean(exact_means):.3f} (IQM: {summary.iqm_exact:.3f})")
            print(f"  Difference: {summary.bootstrap_ci.observed_diff:+.3f}")

            # Quality Parity (new metric with per-particle variance)
            print(f"\nQuality Parity (per-particle variance):")
            print(f"  Per-particle std SCS:   {parity.pooled_std_scs:.3f}")
            print(f"  Per-particle std Exact: {parity.pooled_std_exact:.3f}")
            print(f"  2σ threshold:           {parity.threshold_2sigma:.3f}")
            print(f"  |diff| = {abs(parity.mean_diff):.3f} {'<=' if parity.passes else '>'} {parity.threshold_2sigma:.3f}")
            print(f"  RESULT: {'PASS ✓' if parity.passes else 'FAIL ✗'}")

            # Variance compression analysis
            std_means = np.std(scs_means, ddof=1)
            ratio = parity.pooled_std_scs / std_means if std_means > 0 else float('inf')
            print(f"\nVariance Compression Analysis:")
            print(f"  Std of seed means:    {std_means:.3f}")
            print(f"  Per-particle std:     {parity.pooled_std_scs:.3f}")
            print(f"  Compression ratio:    {ratio:.1f}x (expected ~√{parity.n_particles_per_seed}={np.sqrt(parity.n_particles_per_seed):.1f})")

            # Bootstrap CI
            print(f"\nBootstrap CI (95%):")
            print(f"  [{summary.bootstrap_ci.ci_lower:.3f}, {summary.bootstrap_ci.ci_upper:.3f}]")
            print(f"  Contains zero: {summary.bootstrap_ci.contains_zero}")

            # ROPE
            print(f"\nROPE (margin={summary.rope.rope_margin}):")
            print(f"  P(SCS better):   {summary.rope.p_scs_better:.3f}")
            print(f"  P(equivalent):   {summary.rope.p_equivalent:.3f}")
            print(f"  P(Exact better): {summary.rope.p_exact_better:.3f}")
            print(f"  Is equivalent:   {summary.rope.is_equivalent}")

            # Wilcoxon
            print(f"\nWilcoxon signed-rank:")
            print(f"  p-value:     {summary.wilcoxon.p_value:.4f}")
            print(f"  Effect size: {summary.wilcoxon.effect_size_r:.3f}")
            print(f"  Significant: {summary.wilcoxon.significant}")

            # Success rate
            print(f"\nSuccess Rate (threshold={summary.success_rate.threshold}):")
            print(f"  SCS:   {summary.success_rate.scs_rate:.1%} "
                  f"[{summary.success_rate.scs_ci[0]:.1%}, {summary.success_rate.scs_ci[1]:.1%}]")
            print(f"  Exact: {summary.success_rate.exact_rate:.1%} "
                  f"[{summary.success_rate.exact_ci[0]:.1%}, {summary.success_rate.exact_ci[1]:.1%}]")

            # Recommendation
            print(f"\nVerdict: {summary.recommendation}")


def main():
    parser = argparse.ArgumentParser(description="Smoke test for statistical analysis")
    parser.add_argument("--device", default="cpu", help="Device (cpu, cuda, mps)")
    parser.add_argument("--seeds", type=int, default=20, help="Number of seeds")
    parser.add_argument("--betas", type=float, nargs="+", default=[2.0, 5.0],
                        help="Beta values to test")
    parser.add_argument("--instances", nargs="+",
                        default=["gc-100", "sat-100", "sudoku-9", "nq-50"],
                        help="Instance keys to test")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/smoke_test"),
                        help="Output directory for results")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SMOKE TEST: Statistical Analysis with Per-Particle Variance")
    print("=" * 70)
    print(f"Device:    {args.device}")
    print(f"Seeds:     {args.seeds}")
    print(f"Betas:     {args.betas}")
    print(f"Instances: {args.instances}")
    print(f"Output:    {args.output_dir}")
    print()

    all_results = run_smoke_test(
        instances=args.instances,
        beta_max_values=args.betas,
        n_seeds=args.seeds,
        device=args.device,
        output_dir=args.output_dir,
    )

    analyze_results(all_results, args.betas)

    print("\n" + "=" * 70)
    print("SMOKE TEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
