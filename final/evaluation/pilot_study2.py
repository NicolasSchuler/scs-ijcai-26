#!/usr/bin/env python3
"""
Pilot Study 2: Find sweet-spot parameters for planted Graph Coloring instances.

Goal: Find beta_max and n_sweeps where p_success ∈ [0.2, 0.8]
      so that TTT/TTS metrics are meaningful (not trivial or impossible).

This complements pilot_study.py (SAT) with a second domain where
target=0 is always meaningful (planted instances are guaranteed q-colorable).

Important tuning note:
- With planted graphs, *dense* inter-class connectivity can make the instance
  extremely easy (even at low beta / few sweeps), because local energy signals
  are strong and greedy-like dynamics quickly recover a proper coloring.
- To obtain a non-degenerate sweet spot, prefer *sparser* planted graphs
  (avg degree ~ 3–8 for q=3) and then sweep beta_max / n_sweeps.

Usage:
    PYTHONPATH=. python final/evaluation/pilot_study2.py

Configuration options (edit below):
    - N, Q, EDGE_DENSITY: Planted GC instance parameters
    - TARGET_VIOLATIONS: Success threshold (0 = proper coloring)
    - N_SEEDS / N_PARTICLES: Monte Carlo runs per config
    - BETA_MAX_VALUES / N_SWEEPS_VALUES: parameter sweep ranges
"""

from __future__ import annotations

from dataclasses import dataclass

from final.constants import INSTANCE_SEED
from final.domains import get_tau
from final.schedule import create_exact_schedule, create_schedule_fn
from final.test_harness import run_single_test


# =============================================================================
# CONFIGURATION - Edit these to explore different settings
# =============================================================================

# Planted Graph Coloring parameters
# Tip: if everything solves with p_success=100%, increase N and/or reduce the compute budget
# (n_sweeps, beta_max, n_particles) to get into the sweet spot.
# For planted GC specifically, also try lowering EDGE_DENSITY to reduce avg degree.
N = 500
Q = 3
# Probability of edge between different planted classes.
# Note: overall edge probability is edge_density * (1 - 1/q).
#
# Practical heuristic: for q=3, expected avg_degree ≈ EDGE_DENSITY * (1 - 1/q) * (N-1)
# so EDGE_DENSITY ≈ target_avg_degree / ((2/3) * (N-1)).
# Example: N=500, target avg_degree≈4 => EDGE_DENSITY≈0.012.
EDGE_DENSITY = 0.01

# Success target: violations <= TARGET_VIOLATIONS (0 = proper coloring)
TARGET_VIOLATIONS = 0.0

# Number of random seeds per configuration
N_SEEDS = 10

# Number of parallel particles/chains
N_PARTICLES = 32

# Parameter sweep ranges
# Start with a small grid (runtime), then expand once you see the sweet spot.
BETA_MAX_VALUES = [2.0, 5.0, 10.0]
N_SWEEPS_VALUES = [50, 100, 200, 400]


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


def _instance_params() -> dict:
    return {"q": Q, "planted": True, "edge_density": EDGE_DENSITY}


def _print_instance_context() -> None:
    from graph_coloring.graph_generator import generate_planted_colorable

    params = _instance_params()
    graph = generate_planted_colorable(
        n=N,
        q=params["q"],
        edge_density=params["edge_density"],
        seed=INSTANCE_SEED,
    )
    avg_degree = 2 * graph.n_edges / graph.n_vertices if graph.n_vertices else 0.0
    print(f"Graph: |V|={graph.n_vertices}, |E|={graph.n_edges}, avg_degree={avg_degree:.1f}")


def run_pilot_study() -> list[PilotResult]:
    """Run the pilot study and return results."""
    domain = "gc"
    params = _instance_params()
    tau = get_tau(domain, N, **params)

    print("=" * 80)
    print("PILOT STUDY 2: Finding Sweet Spot Parameters (Planted Graph Coloring)")
    print("=" * 80)
    print(f"Instance: GC-planted (n={N}, q={Q}, edge_density={EDGE_DENSITY})")
    _print_instance_context()
    print(f"Domain: {domain}, params={params}")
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
            print(
                f"\n[{config_num}/{total_configs}] Testing: n_sweeps={n_sweeps}, beta_max={beta_max}"
            )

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
                    domain=domain,
                    n=N,
                    tau=tau,
                    beta_max=beta_max,
                    schedule_fn=scs_schedule,
                    n_sweeps=n_sweeps,
                    n_particles=N_PARTICLES,
                    seed=seed,
                    checkpoint_interval_sweeps=max(1, n_sweeps // 20),
                    **params,
                )

                # Run Exact
                result_exact = run_single_test(
                    domain=domain,
                    n=N,
                    tau=tau,
                    beta_max=beta_max,
                    schedule_fn=exact_schedule,
                    n_sweeps=n_sweeps,
                    n_particles=N_PARTICLES,
                    seed=seed,
                    checkpoint_interval_sweeps=max(1, n_sweeps // 20),
                    **params,
                )

                min_scs = min(result_scs.final_violations_per_particle)
                min_exact = min(result_exact.final_violations_per_particle)
                n_success_scs = sum(
                    1 for v in result_scs.final_violations_per_particle if v <= TARGET_VIOLATIONS
                )
                n_success_exact = sum(
                    1 for v in result_exact.final_violations_per_particle if v <= TARGET_VIOLATIONS
                )

                min_violations_scs.append(min_scs)
                min_violations_exact.append(min_exact)
                checks_scs.append(result_scs.total_constraint_checks)
                checks_exact.append(result_exact.total_constraint_checks)

                if min_scs <= TARGET_VIOLATIONS:
                    successes_scs += 1
                if min_exact <= TARGET_VIOLATIONS:
                    successes_exact += 1

                print(
                    f"  seed {seed}: "
                    f"SCS min={min_scs:.0f} (succ {n_success_scs}/{N_PARTICLES}), "
                    f"Exact min={min_exact:.0f} (succ {n_success_exact}/{N_PARTICLES})"
                )

            p_scs = successes_scs / N_SEEDS
            p_exact = successes_exact / N_SEEDS
            mean_v_scs = sum(min_violations_scs) / len(min_violations_scs)
            mean_v_exact = sum(min_violations_exact) / len(min_violations_exact)
            mean_checks_scs = sum(checks_scs) / len(checks_scs)
            mean_checks_exact = sum(checks_exact) / len(checks_exact)
            checks_ratio = mean_checks_scs / mean_checks_exact if mean_checks_exact > 0 else float("inf")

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

            sweet_scs = "✓ SWEET" if result.scs_in_sweet_spot else ""
            sweet_exact = "✓ SWEET" if result.exact_in_sweet_spot else ""
            print(f"  => p_success: SCS={p_scs:.0%} {sweet_scs}, Exact={p_exact:.0%} {sweet_exact}")
            print(f"  => mean_min_viol: SCS={mean_v_scs:.2f}, Exact={mean_v_exact:.2f}")
            print(f"  => checks_ratio: {checks_ratio:.1%}")

    return results


def print_summary(results: list[PilotResult]) -> None:
    """Print summary table of pilot study results."""
    print("\n" + "=" * 80)
    print("PILOT STUDY 2 SUMMARY (Planted Graph Coloring)")
    print("=" * 80)
    print(f"Target: violations <= {TARGET_VIOLATIONS}")
    print("-" * 80)
    print(
        f"{'sweeps':>6} {'β_max':>6} {'p_SCS':>10} {'p_Exact':>10} "
        f"{'checks%':>8} {'min_v_SCS':>10} {'min_v_Exact':>11}"
    )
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

    sweet_scs = [r for r in results if r.scs_in_sweet_spot]
    sweet_exact = [r for r in results if r.exact_in_sweet_spot]

    print("-" * 80)
    print("\nSweet spot configurations (p_success in [0.2, 0.8]):")
    print(f"  SCS: {len(sweet_scs)} configs")
    print(f"  Exact: {len(sweet_exact)} configs")

    if sweet_scs:
        print("\nRecommended SCS configurations:")
        for r in sweet_scs:
            print(
                f"  sweeps={r.n_sweeps}, beta_max={r.beta_max}: "
                f"p={r.p_scs:.0%}, checks={r.checks_ratio:.1%}"
            )

    if sweet_exact:
        print("\nRecommended Exact configurations:")
        for r in sweet_exact:
            print(f"  sweeps={r.n_sweeps}, beta_max={r.beta_max}: p={r.p_exact:.0%}")


def main() -> int:
    results = run_pilot_study()
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
