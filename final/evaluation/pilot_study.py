#!/usr/bin/env python3
"""
Pilot Study: Find sweet spot parameters for hard SAT instances.

Goal: Find beta_max and n_sweeps where p_success ∈ [0.2, 0.8]
      so that TTS/TTT metrics are meaningful (not trivial or impossible).

Usage:
    PYTHONPATH=. python final/evaluation/pilot_study.py

Configuration options (edit below):
    - INSTANCE_KEY: Which hard instance to test
    - TARGET_VIOLATIONS: Success threshold (0 = exact solution, 1 = allow 1 violation)
    - N_SEEDS: Number of random seeds per configuration
    - N_PARTICLES: Number of parallel chains
    - BETA_MAX_VALUES: Beta values to sweep
    - N_SWEEPS_VALUES: Sweep counts to try
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

from final.test_harness import run_single_test
from final.evaluation.annealing_config import ANNEALING_INSTANCES
from final.domains import get_tau
from final.schedule import create_schedule_fn, create_exact_schedule


# =============================================================================
# CONFIGURATION - Edit these to explore different settings
# =============================================================================

# Instance to test (from ANNEALING_INSTANCES)
# Options: "sat-150-hard-4.26", "sat-150-hard-4.1", "sat-100-hard-4.26",
#          "gc-150-hard-4.03", "gc-100-hard-4.5"
INSTANCE_KEY = "sat-150-hard-4.26"

# Success target: violations <= TARGET_VIOLATIONS
# - 0.0 = must find exact solution (strict)
# - 1.0 = allow 1 violated clause (lenient)
TARGET_VIOLATIONS = 0.0

# Number of random seeds per configuration
N_SEEDS = 10

# Number of parallel particles/chains
N_PARTICLES = 32

# Parameter sweep ranges
BETA_MAX_VALUES = [10.0, 20.0, 50.0]
N_SWEEPS_VALUES = [500, 1000, 2000]


# =============================================================================
# PILOT STUDY IMPLEMENTATION
# =============================================================================

@dataclass
class PilotResult:
    """Result of one configuration in the pilot study."""
    n_sweeps: int
    beta_max: float
    p_scs: float
    p_exact: float
    mean_min_viol_scs: float
    mean_min_viol_exact: float
    checks_ratio: float

    @property
    def scs_in_sweet_spot(self) -> bool:
        return 0.2 <= self.p_scs <= 0.8

    @property
    def exact_in_sweet_spot(self) -> bool:
        return 0.2 <= self.p_exact <= 0.8


def run_pilot_study() -> list[PilotResult]:
    """Run the pilot study and return results."""

    if INSTANCE_KEY not in ANNEALING_INSTANCES:
        print(f"ERROR: Unknown instance '{INSTANCE_KEY}'")
        print(f"Available: {list(ANNEALING_INSTANCES.keys())}")
        sys.exit(1)

    instance = ANNEALING_INSTANCES[INSTANCE_KEY]
    domain_params = dict(instance.params)
    tau = get_tau(
        instance.domain,
        instance.n,
        instance_seed=instance.instance_seed,
        **domain_params,
    )

    print("=" * 80)
    print("PILOT STUDY: Finding Sweet Spot Parameters")
    print("=" * 80)
    print(f"Instance: {instance.label} ({INSTANCE_KEY})")
    print(f"Domain: {instance.domain}, n={instance.n}, params={domain_params}")
    print(f"Tau: {tau:.4f}")
    print(f"Target: violations <= {TARGET_VIOLATIONS}")
    print(f"Seeds: {N_SEEDS}, Particles: {N_PARTICLES}")
    print(f"Beta sweep: {BETA_MAX_VALUES}")
    print(f"Sweeps sweep: {N_SWEEPS_VALUES}")
    print("=" * 80)

    results: list[PilotResult] = []

    total_configs = len(N_SWEEPS_VALUES) * len(BETA_MAX_VALUES)
    config_num = 0

    for n_sweeps in N_SWEEPS_VALUES:
        for beta_max in BETA_MAX_VALUES:
            config_num += 1
            print(f"\n[{config_num}/{total_configs}] Testing: n_sweeps={n_sweeps}, beta_max={beta_max}")

            scs_schedule = create_schedule_fn(tau, beta_max)
            exact_schedule = create_exact_schedule()

            successes_scs = 0
            successes_exact = 0
            min_violations_scs: list[float] = []
            min_violations_exact: list[float] = []
            checks_scs: list[int] = []
            checks_exact: list[int] = []

            for seed in range(N_SEEDS):
                # Run SCS
                result_scs = run_single_test(
                    domain=instance.domain,
                    n=instance.n,
                    tau=tau,
                    beta_max=beta_max,
                    schedule_fn=scs_schedule,
                    n_sweeps=n_sweeps,
                    n_particles=N_PARTICLES,
                    seed=seed,
                    instance_seed=instance.instance_seed,
                    checkpoint_interval_sweeps=max(1, n_sweeps // 20),
                    **domain_params,
                )

                # Run Exact
                result_exact = run_single_test(
                    domain=instance.domain,
                    n=instance.n,
                    tau=tau,
                    beta_max=beta_max,
                    schedule_fn=exact_schedule,
                    n_sweeps=n_sweeps,
                    n_particles=N_PARTICLES,
                    seed=seed,
                    instance_seed=instance.instance_seed,
                    checkpoint_interval_sweeps=max(1, n_sweeps // 20),
                    **domain_params,
                )

                # Track best solution (min across particles)
                min_scs = min(result_scs.final_violations_per_particle)
                min_exact = min(result_exact.final_violations_per_particle)

                min_violations_scs.append(min_scs)
                min_violations_exact.append(min_exact)
                checks_scs.append(result_scs.total_constraint_checks)
                checks_exact.append(result_exact.total_constraint_checks)

                if min_scs <= TARGET_VIOLATIONS:
                    successes_scs += 1
                if min_exact <= TARGET_VIOLATIONS:
                    successes_exact += 1

                # Progress indicator
                print(f"  seed {seed}: SCS min={min_scs:.0f}, Exact min={min_exact:.0f}")

            # Compute statistics
            p_scs = successes_scs / N_SEEDS
            p_exact = successes_exact / N_SEEDS
            mean_v_scs = sum(min_violations_scs) / len(min_violations_scs)
            mean_v_exact = sum(min_violations_exact) / len(min_violations_exact)
            mean_checks_scs = sum(checks_scs) / len(checks_scs)
            mean_checks_exact = sum(checks_exact) / len(checks_exact)
            checks_ratio = mean_checks_scs / mean_checks_exact

            result = PilotResult(
                n_sweeps=n_sweeps,
                beta_max=beta_max,
                p_scs=p_scs,
                p_exact=p_exact,
                mean_min_viol_scs=mean_v_scs,
                mean_min_viol_exact=mean_v_exact,
                checks_ratio=checks_ratio,
            )
            results.append(result)

            # Summary for this config
            sweet_scs = "✓ SWEET" if result.scs_in_sweet_spot else ""
            sweet_exact = "✓ SWEET" if result.exact_in_sweet_spot else ""
            print(f"  => p_success: SCS={p_scs:.0%} {sweet_scs}, Exact={p_exact:.0%} {sweet_exact}")
            print(f"  => mean_min_viol: SCS={mean_v_scs:.2f}, Exact={mean_v_exact:.2f}")
            print(f"  => checks_ratio: {checks_ratio:.1%}")

    return results


def print_summary(results: list[PilotResult]) -> None:
    """Print summary table of pilot study results."""

    print("\n" + "=" * 80)
    print("PILOT STUDY SUMMARY")
    print("=" * 80)
    print(f"Target: violations <= {TARGET_VIOLATIONS}")
    print("-" * 80)
    print(f"{'sweeps':>6} {'β_max':>6} {'p_SCS':>10} {'p_Exact':>10} {'checks%':>8} {'min_v_SCS':>10} {'min_v_Exact':>11}")
    print("-" * 80)

    for r in results:
        s_scs = "SWEET" if r.scs_in_sweet_spot else ""
        s_exact = "SWEET" if r.exact_in_sweet_spot else ""
        print(
            f"{r.n_sweeps:>6} {r.beta_max:>6.0f} "
            f"{r.p_scs:>5.0%} {s_scs:<5} {r.p_exact:>5.0%} {s_exact:<5} "
            f"{r.checks_ratio:>7.1%} "
            f"{r.mean_min_viol_scs:>10.2f} {r.mean_min_viol_exact:>11.2f}"
        )

    # Find sweet spots
    sweet_scs = [r for r in results if r.scs_in_sweet_spot]
    sweet_exact = [r for r in results if r.exact_in_sweet_spot]

    print("-" * 80)
    print(f"\nSweet spot configurations (p_success in [0.2, 0.8]):")
    print(f"  SCS: {len(sweet_scs)} configs")
    print(f"  Exact: {len(sweet_exact)} configs")

    if sweet_scs:
        print("\nRecommended SCS configurations:")
        for r in sweet_scs:
            print(f"  sweeps={r.n_sweeps}, beta_max={r.beta_max}: p={r.p_scs:.0%}, checks={r.checks_ratio:.1%}")

    if sweet_exact:
        print("\nRecommended Exact configurations:")
        for r in sweet_exact:
            print(f"  sweeps={r.n_sweeps}, beta_max={r.beta_max}: p={r.p_exact:.0%}")

    if not sweet_scs and not sweet_exact:
        print("\n⚠ No sweet spot found!")
        print("Suggestions:")

        # Check if all succeeded (too easy)
        if all(r.p_scs >= 0.8 for r in results):
            print("  - All configs have p >= 80% (too easy)")
            print("  - Try: TARGET_VIOLATIONS = 0 (stricter target)")
            print("  - Or: Fewer particles, larger n, higher alpha")

        # Check if all failed (too hard)
        if all(r.p_scs <= 0.2 for r in results):
            print("  - All configs have p <= 20% (too hard)")
            print("  - Try: TARGET_VIOLATIONS = 1 (allow 1 violation)")
            print("  - Or: More sweeps, higher beta_max")

        # Find closest to 50%
        closest = min(results, key=lambda r: abs(r.p_scs - 0.5))
        print(f"\nClosest to 50%: sweeps={closest.n_sweeps}, beta_max={closest.beta_max}")
        print(f"  p_scs={closest.p_scs:.0%}, p_exact={closest.p_exact:.0%}")


def main() -> None:
    """Run pilot study and print results."""
    results = run_pilot_study()
    print_summary(results)


if __name__ == "__main__":
    main()
