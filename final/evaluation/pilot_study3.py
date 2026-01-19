#!/usr/bin/env python3
"""
Pilot Study 3: Find sweet-spot parameters for Sudoku.

Goal: Find (givens_ratio, beta_max, n_sweeps) where p_success ∈ [0.2, 0.8]
      so that compute-aware metrics (TTT/TTS vs checks) are informative.

Important: Sudoku instances include "givens" (fixed cells). This pilot:
  - Initializes states with givens fixed
  - Skips updates for given cells (so givens remain enforced)

Usage:
    PYTHONPATH=. python final/evaluation/pilot_study3.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from final.constants import BETA_START, INSTANCE_SEED
from final.domains import get_tau
from final.schedule import create_exact_schedule, create_schedule_fn
from shared.experiment_utils import set_seed
from sudoku.benchmark_stochastic import init_random_sudoku
from sudoku.constraint_model import DirectSudokuModel
from sudoku.instance_generator import generate_sudoku


# =============================================================================
# CONFIGURATION - Edit these to explore different settings
# =============================================================================

# Sudoku parameters
# n=3 -> 9x9 (standard), n=4 -> 16x16 (much slower/heavier)
SUDOKU_N = 3

# Fraction of cells to keep as givens.
# Higher => fewer variables updated per sweep (often easier).
GIVENS_RATIO_VALUES = [0.15, 0.20, 0.25]

# Success target: violations <= TARGET_VIOLATIONS (0 = perfect solution)
TARGET_VIOLATIONS = 0.0

# Monte Carlo settings
N_SEEDS = 10
N_PARTICLES = 32

# Parameter sweeps (start small; expand once you see a sweet spot)
# NOTE: Sudoku often has a sharp transition in success between β_max≈2 (too hot)
# and β_max≈5 (often trivial with 32 particles). Use a finer β grid and smaller
# sweep budgets to find the sweet spot p_success ∈ [0.2, 0.8].
BETA_MAX_VALUES = [2.0, 3.0, 3.5, 4.0, 4.5, 5.0]
N_SWEEPS_VALUES = [20, 30, 40, 50, 75, 100]

# Checkpointing (only affects logging, not the final success criterion)
CHECKPOINT_DIVISOR = 20  # checkpoint every n_sweeps//div sweeps

# Device
DEVICE = "cpu"


# =============================================================================
# PILOT IMPLEMENTATION
# =============================================================================


@dataclass
class PilotResult:
    givens_ratio: float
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


def _get_allowed_cells(instance) -> list[int]:
    """Return linear cell indices that are NOT givens (allowed to update)."""
    grid_size = instance.grid_size
    allowed: list[int] = []
    for cell in range(instance.n_cells):
        r = cell // grid_size
        c = cell % grid_size
        if not bool(instance.givens_mask[r, c]):
            allowed.append(cell)
    return allowed


@torch.inference_mode()
def _run_single_sudoku_anneal(
    *,
    instance,
    tau: float,
    beta_max: float,
    schedule_fn,
    n_sweeps: int,
    n_particles: int,
    seed: int,
    device: str,
    checkpoint_interval_sweeps: int,
) -> tuple[list[float], int]:
    """
    Run annealing on a Sudoku instance, enforcing givens by skipping given cells.

    Returns:
        (final_violations_per_particle, total_constraint_checks)
    """
    if n_particles <= 0:
        raise ValueError(f"n_particles must be positive, got {n_particles}")
    if n_sweeps <= 0:
        raise ValueError(f"n_sweeps must be positive, got {n_sweeps}")

    set_seed(seed)

    model = DirectSudokuModel(instance=instance, device=device)
    model.reset_constraint_counter()

    state = init_random_sudoku(n_particles, instance, device=device)
    degrees = model.compute_variable_degrees().cpu().tolist()

    allowed_cells = _get_allowed_cells(instance)
    if not allowed_cells:
        raise ValueError("Sudoku instance has no free cells (all givens); nothing to optimize.")

    incident_cache = [model.get_incident_constraints(i) for i in range(instance.n_cells)]
    particle_idx = torch.arange(n_particles, device=device)

    # Import internal helper for one-hot Gibbs step (keeps logic consistent with final/test_harness.py).
    from final.test_harness import _gibbs_sample_onehot

    final_e: torch.Tensor | None = None
    for sweep in range(n_sweeps):
        t = 1.0 if n_sweeps <= 1 else sweep / (n_sweeps - 1)
        beta = BETA_START + t * (beta_max - BETA_START)

        # One full sweep over the *free* variables (givens skipped).
        perm = torch.randperm(len(allowed_cells), device="cpu").tolist()
        for j in perm:
            cell_idx = allowed_cells[j]
            delta_i = degrees[cell_idx]
            k = schedule_fn(t, delta_i)

            if k is None or delta_i == 0 or k >= delta_i:
                model.reset_sampling()
            else:
                k_actual = max(1, min(int(k), int(delta_i)))
                incident = incident_cache[cell_idx]
                if incident.numel() > 0 and k_actual < delta_i:
                    if k_actual == 1:
                        idx = torch.randint(0, delta_i, (1,), device=device)
                        sampled = incident[idx]
                    else:
                        perm_k = torch.randperm(delta_i, device=device)[:k_actual]
                        sampled = incident[perm_k]
                    model.sampled_indices = sampled
                    model.scale_factor = float(delta_i) / float(k_actual)
                    if hasattr(model, "set_incident_sampled_indices"):
                        model.set_incident_sampled_indices(sampled)
                else:
                    model.reset_sampling()

            local_e = model.compute_local_energy(state, cell_idx)
            start = cell_idx * instance.n_values
            _gibbs_sample_onehot(local_e, beta, state, start, instance.n_values, particle_idx)

        # Periodic evaluation (used for debugging; does not affect final return)
        if (sweep + 1) % checkpoint_interval_sweeps == 0 or sweep == n_sweeps - 1:
            model.reset_sampling()
            final_e = model.free_energy(state) / model.penalty_strength

    if final_e is None:
        raise RuntimeError("Internal error: final energy was not evaluated.")
    return final_e.cpu().tolist(), model.get_constraint_checks()


def _print_instance_context(instance, givens_ratio: float, tau: float) -> None:
    grid_size = instance.grid_size
    n_cells = instance.n_cells
    n_givens = instance.n_givens
    n_empty = n_cells - n_givens
    print(f"Instance: Sudoku-{grid_size}x{grid_size} (n={instance.n}, givens_ratio={givens_ratio})")
    print(f"Cells: {n_cells}, givens: {n_givens}, empty: {n_empty}")
    print(f"Tau: {tau:.4f}")


def run_pilot_study() -> list[PilotResult]:
    domain = "sudoku"
    tau = get_tau(domain, SUDOKU_N)

    print("=" * 80)
    print("PILOT STUDY 3: Finding Sweet Spot Parameters (Sudoku)")
    print("=" * 80)
    print(f"Domain: {domain}, n={SUDOKU_N}")
    print(f"Target: violations <= {TARGET_VIOLATIONS}")
    print(f"Seeds: {N_SEEDS}, Particles: {N_PARTICLES}, Device: {DEVICE}")
    print(f"Givens sweep: {GIVENS_RATIO_VALUES}")
    print(f"Beta sweep: {BETA_MAX_VALUES}")
    print(f"Sweeps sweep: {N_SWEEPS_VALUES}")
    print("=" * 80)

    results: list[PilotResult] = []
    total_configs = len(GIVENS_RATIO_VALUES) * len(N_SWEEPS_VALUES) * len(BETA_MAX_VALUES)
    config_num = 0

    for givens_ratio in GIVENS_RATIO_VALUES:
        instance = generate_sudoku(n=SUDOKU_N, givens_ratio=givens_ratio, seed=INSTANCE_SEED)
        _print_instance_context(instance, givens_ratio, tau)

        for n_sweeps in N_SWEEPS_VALUES:
            checkpoint_interval = max(1, n_sweeps // CHECKPOINT_DIVISOR)

            for beta_max in BETA_MAX_VALUES:
                config_num += 1
                print(
                    f"\n[{config_num}/{total_configs}] "
                    f"Testing: givens_ratio={givens_ratio}, n_sweeps={n_sweeps}, beta_max={beta_max}"
                )

                scs_schedule = create_schedule_fn(tau, beta_max)
                exact_schedule = create_exact_schedule()

                successes_scs = 0
                successes_exact = 0
                min_viol_scs: list[float] = []
                min_viol_exact: list[float] = []
                checks_scs: list[int] = []
                checks_exact: list[int] = []

                for seed in range(N_SEEDS):
                    t0 = time.perf_counter()
                    scs_viol_pp, scs_checks = _run_single_sudoku_anneal(
                        instance=instance,
                        tau=tau,
                        beta_max=beta_max,
                        schedule_fn=scs_schedule,
                        n_sweeps=n_sweeps,
                        n_particles=N_PARTICLES,
                        seed=seed,
                        device=DEVICE,
                        checkpoint_interval_sweeps=checkpoint_interval,
                    )
                    t_scs = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    exact_viol_pp, exact_checks = _run_single_sudoku_anneal(
                        instance=instance,
                        tau=tau,
                        beta_max=beta_max,
                        schedule_fn=exact_schedule,
                        n_sweeps=n_sweeps,
                        n_particles=N_PARTICLES,
                        seed=seed,
                        device=DEVICE,
                        checkpoint_interval_sweeps=checkpoint_interval,
                    )
                    t_exact = time.perf_counter() - t0

                    min_scs = min(scs_viol_pp)
                    min_exact = min(exact_viol_pp)
                    succ_scs = sum(1 for v in scs_viol_pp if v <= TARGET_VIOLATIONS)
                    succ_exact = sum(1 for v in exact_viol_pp if v <= TARGET_VIOLATIONS)

                    min_viol_scs.append(min_scs)
                    min_viol_exact.append(min_exact)
                    checks_scs.append(int(scs_checks))
                    checks_exact.append(int(exact_checks))

                    if min_scs <= TARGET_VIOLATIONS:
                        successes_scs += 1
                    if min_exact <= TARGET_VIOLATIONS:
                        successes_exact += 1

                    print(
                        f"  seed {seed}: "
                        f"SCS min={min_scs:.0f} (succ {succ_scs}/{N_PARTICLES}, {t_scs:.2f}s), "
                        f"Exact min={min_exact:.0f} (succ {succ_exact}/{N_PARTICLES}, {t_exact:.2f}s)"
                    )

                p_scs = successes_scs / N_SEEDS
                p_exact = successes_exact / N_SEEDS
                mean_min_scs = sum(min_viol_scs) / len(min_viol_scs)
                mean_min_exact = sum(min_viol_exact) / len(min_viol_exact)
                mean_checks_scs = sum(checks_scs) / len(checks_scs)
                mean_checks_exact = sum(checks_exact) / len(checks_exact)
                checks_ratio = (
                    mean_checks_scs / mean_checks_exact if mean_checks_exact > 0 else float("inf")
                )

                r = PilotResult(
                    givens_ratio=givens_ratio,
                    n_sweeps=n_sweeps,
                    beta_max=beta_max,
                    p_scs=p_scs,
                    p_exact=p_exact,
                    mean_min_viol_scs=mean_min_scs,
                    mean_min_viol_exact=mean_min_exact,
                    checks_ratio=checks_ratio,
                )
                results.append(r)

                sweet_scs = "✓ SWEET" if r.scs_in_sweet_spot else ""
                sweet_exact = "✓ SWEET" if r.exact_in_sweet_spot else ""
                print(f"  => p_success: SCS={p_scs:.0%} {sweet_scs}, Exact={p_exact:.0%} {sweet_exact}")
                print(f"  => mean_min_viol: SCS={mean_min_scs:.2f}, Exact={mean_min_exact:.2f}")
                print(f"  => checks_ratio: {checks_ratio:.1%}")

    return results


def print_summary(results: list[PilotResult]) -> None:
    print("\n" + "=" * 80)
    print("PILOT STUDY 3 SUMMARY (Sudoku)")
    print("=" * 80)
    print(f"Target: violations <= {TARGET_VIOLATIONS}")
    print("-" * 80)
    print(
        f"{'givens':>6} {'sweeps':>6} {'β_max':>6} "
        f"{'p_SCS':>10} {'p_Exact':>10} {'checks%':>8} "
        f"{'min_v_SCS':>10} {'min_v_Exact':>11}"
    )
    print("-" * 80)

    for r in results:
        s_scs = "SWEET" if r.scs_in_sweet_spot else ""
        s_exact = "SWEET" if r.exact_in_sweet_spot else ""
        print(
            f"{r.givens_ratio:>6.2f} {r.n_sweeps:>6} {r.beta_max:>6.1f} "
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
                f"  givens={r.givens_ratio:.2f}, sweeps={r.n_sweeps}, beta_max={r.beta_max}: "
                f"p={r.p_scs:.0%}, checks={r.checks_ratio:.1%}"
            )

    if sweet_exact:
        print("\nRecommended Exact configurations:")
        for r in sweet_exact:
            print(
                f"  givens={r.givens_ratio:.2f}, sweeps={r.n_sweeps}, beta_max={r.beta_max}: "
                f"p={r.p_exact:.0%}"
            )


def main() -> int:
    results = run_pilot_study()
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
