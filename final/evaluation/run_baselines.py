#!/usr/bin/env python
"""
Run Baseline Schedule Comparison Experiments for IJCAI-26 Supplementary.

Compares baseline schedule types:
1. exact: Always evaluate all constraints (k = delta)
2. scs: Bang-bang adaptive schedule (paper's method)
3. scs-front: Front-loaded control with same exact fraction as SCS (exact early -> stochastic late)
4. const-avgk: Time-constant control matched to SCS's average per-update k
5. always-k1: Always evaluate 1 constraint (k = 1)
6. const-5%: Constant 5% of constraints (k = 0.05 * delta)
7. const-10%: Constant 10% of constraints (k = 0.10 * delta)
8. beta-squared: Smooth ramp reaching exact at the end (k = ceil(delta * (beta_t / beta_max)^2))

Usage:
    # Run default configuration (all instances, all schedules, 20 seeds)
    PYTHONPATH=. python final/evaluation/run_baselines.py

    # Specific instances
    PYTHONPATH=. python final/evaluation/run_baselines.py --instances gc-100 sat-100

    # Specific schedules only
    PYTHONPATH=. python final/evaluation/run_baselines.py --schedules exact scs always-k1

    # Custom beta_max values and seeds
    PYTHONPATH=. python final/evaluation/run_baselines.py --beta-max 1 5 10 --seeds 10

    # Dry run to see configuration
    PYTHONPATH=. python final/evaluation/run_baselines.py --dry-run

    # Summarize existing results only
    PYTHONPATH=. python final/evaluation/run_baselines.py --summarize-only
"""
from __future__ import annotations

import argparse
import fcntl
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from final.constants import N_PARTICLES, N_SWEEPS
from final.domains import get_tau
from final.schedule import BASELINE_SCHEDULE_TYPES, create_baseline_schedule
from final.test_harness import run_single_test

from .annealing_config import (
    ANNEALING_INSTANCES,
    AnnealingRunResult,
    DEFAULT_BETA_MAX_VALUES,
    DEFAULT_N_SEEDS,
    InstanceConfig,
)


# =============================================================================
# PARALLELIZATION INFRASTRUCTURE
# =============================================================================


@dataclass(frozen=True)
class _BaselineTask:
    """Immutable task definition for parallel baseline workers.

    All fields are immutable/hashable for safe multiprocessing:
    - inst_params stored as tuple of tuples (frozen dict representation)
    - run_seed pre-computed for deterministic execution
    """

    instance_label: str
    domain: str
    n: int
    inst_params: tuple[tuple[str, Any], ...]  # frozen dict for hashing
    beta_max: float
    seed: int
    schedule_type: str
    run_seed: int  # pre-computed deterministic seed
    tau: float


def _compute_deterministic_seed(seed: int, beta_max: float) -> int:
    """Compute reproducible seed from task identity.

    Uses counter-based seeding for backwards compatibility with eps_loc_runner:
    seed = seed * 10000 + int(beta_max * 100)

    This ensures the same (seed, beta_max) always produces the same random seed,
    regardless of parallelization order.
    """
    return seed * 10000 + int(beta_max * 100)


# =============================================================================
# DEFAULT OUTPUT PATH
# =============================================================================

DEFAULT_OUTPUT_DIR = Path("results/final_annealing")
DEFAULT_OUTPUT_FILE = "baselines_raw.jsonl"


# =============================================================================
# CORE RUNNER
# =============================================================================


def run_baseline_comparison(
    instances: list[str],
    schedule_types: list[str],
    beta_max_values: list[float],
    n_seeds: int,
    device: str,
    output_path: Path,
    warmup: bool = True,
    n_sweeps: int = N_SWEEPS,
    n_particles: int = N_PARTICLES,
    progress_callback: Callable[[str], None] | None = None,
    n_workers: int = 1,
) -> list[AnnealingRunResult]:
    """
    Run baseline schedule comparison experiments.

    Parameters:
        instances: List of instance keys from ANNEALING_INSTANCES
        schedule_types: List of schedule types to compare
        beta_max_values: List of beta_max values to test
        n_seeds: Number of random seeds per configuration
        device: PyTorch device ("cpu", "cuda", "mps")
        output_path: Path to JSONL output file
        warmup: Whether to run JIT warmup
        n_sweeps: Number of Gibbs sweeps per run
        n_particles: Number of parallel chains
        progress_callback: Optional callback for progress messages
        n_workers: Number of parallel workers. Default 1 (sequential).
            Set to number of CPU cores for maximum parallelism.

    Returns:
        List of all run results.
    """
    # Validate instance keys
    unknown = set(instances) - set(ANNEALING_INSTANCES.keys())
    if unknown:
        raise ValueError(
            f"Unknown instance keys: {unknown}. "
            f"Available: {list(ANNEALING_INSTANCES.keys())}"
        )

    # Validate schedule types
    unknown_schedules = set(schedule_types) - set(BASELINE_SCHEDULE_TYPES)
    if unknown_schedules:
        raise ValueError(
            f"Unknown schedule types: {unknown_schedules}. "
            f"Available: {BASELINE_SCHEDULE_TYPES}"
        )

    configs = [ANNEALING_INSTANCES[k] for k in instances]

    return run_baselines_with_configs(
        configs=configs,
        schedule_types=schedule_types,
        beta_max_values=beta_max_values,
        n_seeds=n_seeds,
        device=device,
        output_path=output_path,
        warmup=warmup,
        n_sweeps=n_sweeps,
        n_particles=n_particles,
        progress_callback=progress_callback,
        n_workers=n_workers,
    )


def run_baselines_with_configs(
    configs: list[InstanceConfig],
    schedule_types: list[str],
    beta_max_values: list[float],
    n_seeds: int,
    device: str,
    output_path: Path,
    warmup: bool = True,
    n_sweeps: int = N_SWEEPS,
    n_particles: int = N_PARTICLES,
    progress_callback: Callable[[str], None] | None = None,
    n_workers: int = 1,
) -> list[AnnealingRunResult]:
    """
    Run baseline comparison with explicit InstanceConfig objects.

    Lower-level API that accepts InstanceConfig objects directly instead of
    instance keys. Useful for custom instances not in ANNEALING_INSTANCES.

    Parameters:
        configs: List of InstanceConfig objects defining problem instances
        schedule_types: List of schedule types to compare (from BASELINE_SCHEDULE_TYPES)
        beta_max_values: List of beta_max values to test
        n_seeds: Number of random seeds per configuration
        device: PyTorch device ("cpu", "cuda", "mps")
        output_path: Path to JSONL output file (supports resumption)
        warmup: Whether to run JIT warmup (default: True)
        n_sweeps: Number of Gibbs sweeps per run (default: N_SWEEPS)
        n_particles: Number of parallel chains (default: N_PARTICLES)
        progress_callback: Optional callback for progress messages
        n_workers: Number of parallel workers. Default 1 (sequential).
            Set to number of CPU cores for maximum parallelism.

    Returns:
        List of AnnealingRunResult for newly completed runs (excludes resumed runs).
    """
    def log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    # Load completed runs ONCE at startup (passed immutably to avoid race)
    completed = _get_completed_runs(output_path)
    if completed:
        log(f"Resuming: found {len(completed)} completed runs in {output_path}")

    # Calculate total runs
    total_runs = len(configs) * len(schedule_types) * len(beta_max_values) * n_seeds
    log(f"Total configurations: {total_runs}")
    log(f"  Instances: {[c.label for c in configs]}")
    log(f"  Schedules: {schedule_types}")
    log(f"  Beta_max values: {beta_max_values}")
    log(f"  Seeds: {n_seeds}")
    if n_workers > 1:
        log(f"  Workers: {n_workers} (parallel)")
    else:
        log(f"  Workers: 1 (sequential)")

    # Warmup (always in main process before spawning workers)
    if warmup:
        log("Running JIT warmup...")
        _run_warmup(configs, device, n_particles)
        log("Warmup complete.")

    results: list[AnnealingRunResult] = []
    run_idx = 0
    t_start = time.time()

    # Create executor once outside all loops (hoisted for efficiency)
    executor = None
    if n_workers > 1:
        mp_context = mp.get_context("fork")
        executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_context)

    try:
        for inst in configs:
            tau = get_tau(inst.domain, inst.n, **inst.params)
            log(f"\n=== {inst.label} (tau={tau:.3f}) ===")

            # Build task list for this instance (filtering completed)
            tasks: list[_BaselineTask] = []
            for beta_max in beta_max_values:
                for schedule_type in schedule_types:
                    for seed in range(n_seeds):
                        key = (inst.label, beta_max, seed, schedule_type)
                        if key in completed:
                            run_idx += 1
                            continue

                        run_seed = _compute_deterministic_seed(seed, beta_max)
                        tasks.append(_BaselineTask(
                            instance_label=inst.label,
                            domain=inst.domain,
                            n=inst.n,
                            inst_params=tuple(inst.params.items()),
                            beta_max=beta_max,
                            seed=seed,
                            schedule_type=schedule_type,
                            run_seed=run_seed,
                            tau=tau,
                        ))

            if not tasks:
                log(f"  All configurations already completed")
                continue

            log(f"  Processing {len(tasks)} pending tasks")

            # Execute tasks
            if executor is not None:
                # Parallel execution
                futures = {
                    executor.submit(
                        _baseline_worker, task, n_sweeps, n_particles, device
                    ): task
                    for task in tasks
                }
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        result = future.result()
                        _append_jsonl_locked(result, output_path)
                        results.append(result)
                        run_idx += 1
                        _print_progress(
                            run_idx, total_runs, task.instance_label,
                            task.beta_max, task.schedule_type, t_start
                        )
                    except Exception as e:
                        log(f"ERROR: {task.instance_label} {task.schedule_type} "
                            f"beta={task.beta_max} seed={task.seed}: {e}")
            else:
                # Sequential execution (original behavior)
                for task in tasks:
                    result = _run_single(
                        inst, task.beta_max, task.seed, task.schedule_type,
                        tau, device, n_sweeps, n_particles
                    )
                    _append_jsonl(result, output_path)
                    results.append(result)
                    run_idx += 1
                    _print_progress(
                        run_idx, total_runs, inst.label,
                        task.beta_max, task.schedule_type, t_start
                    )

    except KeyboardInterrupt:
        log("\n  Interrupted! Shutting down workers gracefully...")
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    return results


def _run_single(
    inst: InstanceConfig,
    beta_max: float,
    seed: int,
    schedule_type: str,
    tau: float,
    device: str,
    n_sweeps: int = N_SWEEPS,
    n_particles: int = N_PARTICLES,
) -> AnnealingRunResult:
    """Run single test and return result."""
    schedule_fn, t_switch = create_baseline_schedule(
        schedule_type=schedule_type,
        tau=tau,
        beta_max=beta_max,
    )

    violations, checks, time_sec, time_constraint_sec = run_single_test(
        domain=inst.domain,
        n=inst.n,
        tau=tau,
        beta_max=beta_max,
        schedule_fn=schedule_fn,
        n_sweeps=n_sweeps,
        n_particles=n_particles,
        device=device,
        seed=seed,
        **inst.params,
    )

    return AnnealingRunResult(
        instance_label=inst.label,
        domain=inst.domain,
        n=inst.n,
        beta_max=beta_max,
        seed=seed,
        schedule_type=schedule_type,
        final_violations=violations,
        total_constraint_checks=checks,
        time_sec=time_sec,
        time_constraint_checks_sec=time_constraint_sec,
        tau=tau,
        t_switch=t_switch,
    )


def _append_jsonl(result: AnnealingRunResult, path: Path) -> None:
    """Append result to JSONL file (streaming writes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_dict()) + "\n")


def _append_jsonl_locked(result: AnnealingRunResult, path: Path) -> None:
    """Append result to JSONL with file locking for multi-process safety.

    Uses fcntl.flock for POSIX-compatible exclusive locking. This ensures
    concurrent worker processes don't corrupt the output file.

    Note: fcntl.flock is POSIX-only (Linux, macOS). Windows is not supported.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(json.dumps(result.to_dict()) + "\n")
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _baseline_worker(
    task: _BaselineTask,
    n_sweeps: int,
    n_particles: int,
    device: str,
) -> AnnealingRunResult:
    """Worker function for parallel baseline execution.

    Each worker creates its own model instance via run_single_test() to avoid
    shared state issues in multiprocessing. Seeds are set deterministically
    based on task.run_seed for reproducibility.

    Args:
        task: Immutable task specification
        n_sweeps: Number of Gibbs sweeps per run
        n_particles: Number of parallel chains
        device: PyTorch device string

    Returns:
        AnnealingRunResult with computed metrics
    """
    # Set deterministic seeds for reproducibility
    torch.manual_seed(task.run_seed)
    np.random.seed(task.run_seed)

    # Create schedule for this configuration
    schedule_fn, t_switch = create_baseline_schedule(
        schedule_type=task.schedule_type,
        tau=task.tau,
        beta_max=task.beta_max,
    )

    # Run the test (creates its own model instance internally)
    violations, checks, time_sec, time_constraint_sec = run_single_test(
        domain=task.domain,
        n=task.n,
        tau=task.tau,
        beta_max=task.beta_max,
        schedule_fn=schedule_fn,
        n_sweeps=n_sweeps,
        n_particles=n_particles,
        device=device,
        seed=task.seed,
        **dict(task.inst_params),
    )

    return AnnealingRunResult(
        instance_label=task.instance_label,
        domain=task.domain,
        n=task.n,
        beta_max=task.beta_max,
        seed=task.seed,
        schedule_type=task.schedule_type,
        final_violations=violations,
        total_constraint_checks=checks,
        time_sec=time_sec,
        time_constraint_checks_sec=time_constraint_sec,
        tau=task.tau,
        t_switch=t_switch,
    )


def _get_completed_runs(path: Path) -> set[tuple]:
    """Get set of already-completed runs for resumability."""
    if not path.exists():
        return set()
    completed = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                completed.add(
                    (d["instance_label"], d["beta_max"], d["seed"], d["schedule_type"])
                )
    return completed


def _print_progress(
    run_idx: int,
    total: int,
    instance: str,
    beta_max: float,
    schedule: str,
    t_start: float,
) -> None:
    """Print progress with ETA."""
    elapsed = time.time() - t_start
    if run_idx > 0:
        eta = elapsed * (total - run_idx) / run_idx
        eta_str = f"ETA: {eta / 60:.1f}m"
    else:
        eta_str = "ETA: --"
    print(
        f"    [{run_idx}/{total}] {instance} beta={beta_max:.1f} {schedule} | {eta_str}",
        flush=True,
    )


def _run_warmup(configs: list[InstanceConfig], device: str, n_particles: int) -> None:
    """Run warmup to trigger JIT compilation."""
    from final.schedule import create_schedule_fn

    for inst in configs:
        tau = get_tau(inst.domain, inst.n, **inst.params)
        schedule_fn = create_schedule_fn(tau, 10.0)

        _ = run_single_test(
            domain=inst.domain,
            n=inst.n,
            tau=tau,
            beta_max=10.0,
            schedule_fn=schedule_fn,
            n_sweeps=10,
            n_particles=min(4, n_particles),
            device=device,
            seed=0,
            **inst.params,
        )


# =============================================================================
# SUMMARY
# =============================================================================


def load_results_jsonl(filepath: Path) -> list[AnnealingRunResult]:
    """Load all results from JSONL file."""
    results = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                results.append(AnnealingRunResult(**d))
    return results


def print_summary(results: list[AnnealingRunResult]) -> None:
    """Print summary statistics for baseline comparison."""
    import pandas as pd

    if not results:
        print("No results to summarize.")
        return

    df = pd.DataFrame([r.to_dict() for r in results])

    print("\n" + "=" * 70)
    print("BASELINE COMPARISON SUMMARY")
    print("=" * 70)

    # Group by instance and schedule
    summary = (
        df.groupby(["instance_label", "schedule_type", "beta_max"])
        .agg(
            mean_violations=("final_violations", "mean"),
            std_violations=("final_violations", "std"),
            mean_checks=("total_constraint_checks", "mean"),
            n_runs=("seed", "count"),
        )
        .reset_index()
    )

    # Compute relative metrics vs exact baseline
    exact_baseline = summary[summary["schedule_type"] == "exact"].copy()
    exact_baseline = exact_baseline.rename(columns={
        "mean_violations": "exact_violations",
        "mean_checks": "exact_checks",
    })
    exact_baseline = exact_baseline[["instance_label", "beta_max", "exact_violations", "exact_checks"]]

    merged = summary.merge(exact_baseline, on=["instance_label", "beta_max"], how="left")
    merged["violations_ratio"] = merged["mean_violations"] / merged["exact_violations"].clip(lower=0.5)
    merged["check_savings"] = 1.0 - merged["mean_checks"] / merged["exact_checks"]

    print("\nPer-schedule summary (averaged over seeds):")
    print("-" * 70)

    for schedule in BASELINE_SCHEDULE_TYPES:
        sched_data = merged[merged["schedule_type"] == schedule]
        if sched_data.empty:
            continue

        mean_vr = sched_data["violations_ratio"].mean()
        mean_savings = sched_data["check_savings"].mean()
        print(f"{schedule:15s}: VR={mean_vr:.3f}, Savings={mean_savings*100:.1f}%")

    print("-" * 70)
    print(f"Total runs: {len(results)}")
    print(f"Unique (instance, schedule, beta_max): {len(summary)}")


# =============================================================================
# CLI
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Run baseline schedule comparison experiments for IJCAI-26 supplementary.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Instance selection
    parser.add_argument(
        "--instances",
        nargs="+",
        default=list(ANNEALING_INSTANCES.keys()),
        help=f"Instance keys to run (default: all). Available: {list(ANNEALING_INSTANCES.keys())}",
    )

    # Schedule selection
    parser.add_argument(
        "--schedules",
        nargs="+",
        default=BASELINE_SCHEDULE_TYPES,
        help=f"Schedule types to compare (default: all). Available: {BASELINE_SCHEDULE_TYPES}",
    )

    # Beta and seeds
    parser.add_argument(
        "--beta-max",
        nargs="+",
        type=float,
        default=DEFAULT_BETA_MAX_VALUES,
        help=f"Beta_max values (default: {DEFAULT_BETA_MAX_VALUES})",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=DEFAULT_N_SEEDS,
        help=f"Number of seeds per configuration (default: {DEFAULT_N_SEEDS})",
    )

    # Hardware
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="PyTorch device (default: cpu)",
    )

    # Experiment parameters
    parser.add_argument(
        "--n-sweeps",
        type=int,
        default=N_SWEEPS,
        help=f"Number of Gibbs sweeps per run (default: {N_SWEEPS})",
    )
    parser.add_argument(
        "--n-particles",
        type=int,
        default=N_PARTICLES,
        help=f"Number of parallel chains (default: {N_PARTICLES})",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--output-file",
        default=DEFAULT_OUTPUT_FILE,
        help=f"Output JSONL filename (default: {DEFAULT_OUTPUT_FILE})",
    )

    # Modes
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip JIT warmup",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration without running experiments",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Only summarize existing results (no new runs)",
    )

    # Parallelization
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        metavar="N",
        help="Number of parallel workers (default: 1 for sequential execution)",
    )

    args = parser.parse_args()

    output_path = args.output_dir / args.output_file

    # Calculate total runs
    total = len(args.instances) * len(args.schedules) * len(args.beta_max) * args.seeds

    print("=" * 60)
    print("BASELINE SCHEDULE COMPARISON")
    print("=" * 60)
    print(f"Instances: {args.instances}")
    print(f"Schedules: {args.schedules}")
    print(f"Beta_max values: {args.beta_max}")
    print(f"Seeds: {args.seeds}")
    print(f"Total configurations: {total}")
    print(f"Output: {output_path}")
    print(f"Device: {args.device}")
    if args.n_workers > 1:
        print(f"Workers: {args.n_workers} (parallel)")
    else:
        print(f"Workers: 1 (sequential)")
    print("=" * 60)

    if args.dry_run:
        print("\n[DRY RUN] Would run experiments with above configuration.")
        return 0

    if args.summarize_only:
        if not output_path.exists():
            print(f"ERROR: Output file not found: {output_path}")
            return 1
        results = load_results_jsonl(output_path)
        print_summary(results)
        return 0

    # Run experiments
    results = run_baseline_comparison(
        instances=args.instances,
        schedule_types=args.schedules,
        beta_max_values=args.beta_max,
        n_seeds=args.seeds,
        device=args.device,
        output_path=output_path,
        warmup=not args.no_warmup,
        n_sweeps=args.n_sweeps,
        n_particles=args.n_particles,
        n_workers=args.n_workers,
    )

    print("\n" + "=" * 60)
    print("EXPERIMENTS COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {output_path}")
    print(f"Total new runs: {len(results)}")

    # Print summary
    all_results = load_results_jsonl(output_path)
    print_summary(all_results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
