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
import hashlib
import itertools
import json
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, cast

from final._types import BaselineScheduleType, DomainType

import numpy as np
import torch

from final.constants import N_PARTICLES, N_SWEEPS, SIGMA_MULTIPLIER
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
from .cli_common import (
    add_beta_max_args,
    add_checkpoint_args,
    add_control_flags,
    add_device_args,
    add_execution_args,
    add_output_args,
    add_seeds_arg,
)
from .parallel_io import (
    append_to_task_file,
    make_run_id,
    merge_task_files,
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
    domain: DomainType
    n: int
    inst_params: tuple[tuple[str, Any], ...]  # frozen dict for hashing
    beta_max: float
    seed: int
    schedule_type: BaselineScheduleType
    run_seed: int  # pre-computed deterministic seed
    tau: float
    task_id: int  # Per-task ID for temp file naming
    instance_seed: int | None = None  # Instance generation seed (E5 multi-instance)


def _compute_deterministic_seed(seed: int, beta_max: float) -> int:
    """Compute a collision-resistant deterministic seed from task identity.

    We avoid int(beta_max*100) because callers may provide densely spaced beta_max
    values (<0.01 apart), which would collide.

    Note: we intentionally do *not* include schedule_type so different schedules
    are compared under identical RNG streams.
    """
    key = f"baselines|seed={seed}|beta_max_hex={float(beta_max).hex()}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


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
    checkpoint_interval_sweeps: int = 50,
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
        checkpoint_interval_sweeps: Sweeps between checkpoint records for
            compute-aware metrics (TTT, TTS, AUC).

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

    configs = [
        InstanceConfig(
            domain=ANNEALING_INSTANCES[k].domain,
            n=ANNEALING_INSTANCES[k].n,
            label=ANNEALING_INSTANCES[k].label,
            key=k,
            params=ANNEALING_INSTANCES[k].params,
            instance_seed=ANNEALING_INSTANCES[k].instance_seed,
        )
        for k in instances
    ]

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
        checkpoint_interval_sweeps=checkpoint_interval_sweeps,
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
    checkpoint_interval_sweeps: int = 50,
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
    workers_desc = f"{n_workers} (parallel)" if n_workers > 1 else "1 (sequential)"
    log(f"  Workers: {workers_desc}")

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
        mp_context = mp.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_context)

    try:
        for inst in configs:
            tau = get_tau(
                inst.domain,
                inst.n,
                instance_seed=inst.instance_seed,
                **inst.params,
            )
            log(f"\n=== {inst.label} (tau={tau:.3f}) ===")

            # Build task list for this instance (filtering completed)
            tasks: list[_BaselineTask] = []
            task_id = 0  # Per-instance task ID for temp file naming
            for beta_max in beta_max_values:
                for schedule_type in schedule_types:
                    for seed in range(n_seeds):
                        key = (
                            inst.label,
                            beta_max,
                            seed,
                            schedule_type,
                            inst.instance_seed,
                        )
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
                            schedule_type=cast(BaselineScheduleType, schedule_type),
                            run_seed=run_seed,
                            tau=tau,
                            instance_seed=inst.instance_seed,
                            task_id=task_id,
                        ))
                        task_id += 1

            if not tasks:
                log(f"  All configurations already completed")
                continue

            log(f"  Processing {len(tasks)} pending tasks")

            # Execute tasks
            if executor is not None:
                # Parallel execution: workers write to per-task temp files
                chunksize = 4
                n_tasks_for_instance = len(tasks)
                run_id = make_run_id()
                try:
                    for task, result, err in executor.map(
                        _baseline_worker_safe,
                        tasks,
                        itertools.repeat(n_sweeps),
                        itertools.repeat(n_particles),
                        itertools.repeat(device),
                        itertools.repeat(output_path),
                        itertools.repeat(run_id),
                        itertools.repeat(checkpoint_interval_sweeps),
                        chunksize=chunksize,
                    ):
                        if err is None and result is not None:
                            # Result already written to temp file by worker
                            results.append(result)
                            run_idx += 1
                            _print_progress(
                                run_idx,
                                total_runs,
                                task.instance_label,
                                task.beta_max,
                                task.schedule_type,
                                t_start,
                            )
                        else:
                            log(
                                f"ERROR: {task.instance_label} {task.schedule_type} "
                                f"beta={task.beta_max} seed={task.seed}: {err}"
                            )
                            run_idx += 1
                except KeyboardInterrupt:
                    executor.shutdown(wait=False, cancel_futures=True)
                    executor.shutdown(wait=True)
                    lines_merged = merge_task_files(
                        output_path, n_tasks=n_tasks_for_instance, run_id=run_id
                    )
                    log(f"  Merged {lines_merged} results from temp files (interrupt)")
                    raise
                else:
                    # Merge temp files into final output
                    lines_merged = merge_task_files(
                        output_path, n_tasks=n_tasks_for_instance, run_id=run_id
                    )
                    log(f"  Merged {lines_merged} results from temp files")
            else:
                # Sequential execution (original behavior)
                for task in tasks:
                    result = _run_single(
                        inst, task.beta_max, task.seed, task.schedule_type,
                        tau, device, n_sweeps, n_particles, checkpoint_interval_sweeps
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
    checkpoint_interval_sweeps: int = 50,
) -> AnnealingRunResult:
    """Run single test and return result."""
    schedule_fn, t_switch = create_baseline_schedule(
        schedule_type=schedule_type,
        tau=tau,
        beta_max=beta_max,
    )

    result = run_single_test(
        domain=inst.domain,
        n=inst.n,
        tau=tau,
        beta_max=beta_max,
        schedule_fn=schedule_fn,
        n_sweeps=n_sweeps,
        n_particles=n_particles,
        checkpoint_interval_sweeps=checkpoint_interval_sweeps,
        device=device,
        seed=seed,
        instance_seed=inst.instance_seed,
        **inst.params,
    )

    # Convert CheckpointRecord objects to dicts for JSON serialization
    checkpoints_dicts = None
    if result.checkpoints is not None:
        checkpoints_dicts = [asdict(cp) for cp in result.checkpoints]

    return AnnealingRunResult(
        instance_label=inst.label,
        instance_key=inst.key,
        instance_seed=inst.instance_seed,
        domain=inst.domain,
        n=inst.n,
        beta_max=beta_max,
        seed=seed,
        schedule_type=schedule_type,
        final_violations=result.final_violations_mean,
        final_violations_per_particle=result.final_violations_per_particle,
        total_constraint_checks=result.total_constraint_checks,
        time_sec=result.time_sec,
        time_constraint_checks_sec=result.time_constraint_sec,
        tau=tau,
        t_switch=t_switch,
        checkpoints=checkpoints_dicts,
    )


def _append_jsonl(result: AnnealingRunResult, path: Path) -> None:
    """Append result to JSONL file (streaming writes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_dict()) + "\n")


def _baseline_worker(
    task: _BaselineTask,
    n_sweeps: int,
    n_particles: int,
    device: str,
    checkpoint_interval_sweeps: int = 50,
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
        checkpoint_interval_sweeps: Sweeps between checkpoint records

    Returns:
        AnnealingRunResult with computed metrics
    """
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
    except Exception:
        pass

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
    result = run_single_test(
        domain=task.domain,
        n=task.n,
        tau=task.tau,
        beta_max=task.beta_max,
        schedule_fn=schedule_fn,
        n_sweeps=n_sweeps,
        n_particles=n_particles,
        checkpoint_interval_sweeps=checkpoint_interval_sweeps,
        device=device,
        seed=task.seed,
        instance_seed=task.instance_seed,
        **dict(task.inst_params),
    )

    # Convert CheckpointRecord objects to dicts for JSON serialization
    checkpoints_dicts = None
    if result.checkpoints is not None:
        checkpoints_dicts = [asdict(cp) for cp in result.checkpoints]

    return AnnealingRunResult(
        instance_label=task.instance_label,
        instance_seed=task.instance_seed,
        domain=task.domain,
        n=task.n,
        beta_max=task.beta_max,
        seed=task.seed,
        schedule_type=task.schedule_type,
        final_violations=result.final_violations_mean,
        final_violations_per_particle=result.final_violations_per_particle,
        total_constraint_checks=result.total_constraint_checks,
        time_sec=result.time_sec,
        time_constraint_checks_sec=result.time_constraint_sec,
        tau=task.tau,
        t_switch=t_switch,
        checkpoints=checkpoints_dicts,
    )


def _baseline_worker_safe(
    task: _BaselineTask,
    n_sweeps: int,
    n_particles: int,
    device: str,
    output_path: Path,
    run_id: str,
    checkpoint_interval_sweeps: int = 50,
) -> tuple[_BaselineTask, AnnealingRunResult | None, str | None]:
    """Safe wrapper for executor.map() so one failure doesn't abort the whole run.

    Each task writes to its own temp file (output_path.run{run_id}.task{task_id}.tmp),
    eliminating lock contention when running with many workers.
    """
    try:
        result = _baseline_worker(
            task, n_sweeps, n_particles, device, checkpoint_interval_sweeps
        )
        # Write to task-specific temp file (no locking needed)
        append_to_task_file(result, output_path, task.task_id, run_id=run_id)
        return task, result, None
    except Exception:
        return task, None, traceback.format_exc()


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
                    (
                        d["instance_label"],
                        d["beta_max"],
                        d["seed"],
                        d["schedule_type"],
                        d.get("instance_seed"),
                    )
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
        tau = get_tau(
            inst.domain,
            inst.n,
            instance_seed=inst.instance_seed,
            **inst.params,
        )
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
            instance_seed=inst.instance_seed,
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
    """Print summary statistics for baseline comparison with variance-based quality parity.

    Quality parity criterion: |Δ| <= 2σ (schedule within noise band of exact Gibbs).
    """
    import pandas as pd
    from collections import defaultdict

    if not results:
        print("No results to summarize.")
        return

    df = pd.DataFrame([r.to_dict() for r in results])

    print("\n" + "=" * 80)
    print("BASELINE COMPARISON SUMMARY (Variance-Based Quality Parity)")
    print("=" * 80)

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

    # Compute exact baseline stats with per-particle variance
    exact_baseline = summary[summary["schedule_type"] == "exact"].copy()
    exact_baseline = exact_baseline.rename(  # type: ignore[call-overload]
        columns={
            "mean_violations": "exact_violations",
            "mean_checks": "exact_checks",
        }
    )

    # Compute pooled std from exact per-particle data for each (instance, beta)
    exact_pooled_values: dict[tuple[str, float], list[float]] = {}
    for r in results:
        if r.schedule_type == "exact":
            key = (r.instance_label, r.beta_max)
            if key not in exact_pooled_values:
                exact_pooled_values[key] = []
            if r.final_violations_per_particle is not None:
                exact_pooled_values[key].extend(r.final_violations_per_particle)
            else:
                exact_pooled_values[key].append(r.final_violations)

    # Convert collected values to pooled std
    exact_pooled_std: dict[tuple[str, float], float] = {}
    for key, values in exact_pooled_values.items():
        if len(values) >= 2:
            exact_pooled_std[key] = float(np.std(values, ddof=1))
        else:
            exact_pooled_std[key] = 0.0

    # Add pooled std to exact baseline DataFrame
    exact_baseline["exact_pooled_std"] = exact_baseline.apply(
        lambda row: exact_pooled_std.get((row["instance_label"], row["beta_max"]), 0.0),
        axis=1,
    )
    exact_baseline = exact_baseline[["instance_label", "beta_max", "exact_violations", "exact_checks", "exact_pooled_std"]]

    merged = summary.merge(exact_baseline, on=["instance_label", "beta_max"], how="left")

    # Variance-based quality parity metrics
    merged["quality_margin"] = merged["mean_violations"] - merged["exact_violations"]
    merged["threshold"] = SIGMA_MULTIPLIER * merged["exact_pooled_std"]
    merged["passes"] = merged["quality_margin"].abs() <= merged["threshold"]
    merged["check_savings"] = 1.0 - merged["mean_checks"] / merged["exact_checks"]

    print("\nPer-schedule summary (averaged over seeds):")
    print("-" * 80)
    print(f"{'Schedule':<15s} {'Δ (margin)':>12s} {'±threshold':>12s} {'Savings':>10s} {'Pass%':>8s}")
    print("-" * 80)

    for schedule in BASELINE_SCHEDULE_TYPES:
        sched_data = merged[merged["schedule_type"] == schedule]
        if sched_data.empty:
            continue

        mean_margin = sched_data["quality_margin"].mean()
        mean_threshold = sched_data["threshold"].mean()
        mean_savings = sched_data["check_savings"].mean()
        pass_rate = sched_data["passes"].mean() * 100

        margin_str = f"{mean_margin:+.3f}"
        threshold_str = f"±{mean_threshold:.3f}"
        print(f"{schedule:<15s} {margin_str:>12s} {threshold_str:>12s} {mean_savings*100:>9.1f}% {pass_rate:>7.0f}%")

    print("-" * 80)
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

    # Instance selection (script-specific)
    parser.add_argument(
        "--instances",
        nargs="+",
        default=list(ANNEALING_INSTANCES.keys()),
        help=f"Instance keys to run (default: all). Available: {list(ANNEALING_INSTANCES.keys())}",
    )

    # Schedule selection (script-specific)
    # Escape % in schedule names (e.g., "const-5%") for argparse help formatting
    schedules_str = str(BASELINE_SCHEDULE_TYPES).replace("%", "%%")
    parser.add_argument(
        "--schedules",
        nargs="+",
        default=BASELINE_SCHEDULE_TYPES,
        help=f"Schedule types to compare (default: all). Available: {schedules_str}",
    )

    # Shared arguments from cli_common
    add_beta_max_args(parser, default_values=DEFAULT_BETA_MAX_VALUES)
    add_seeds_arg(parser, default=DEFAULT_N_SEEDS)
    add_device_args(parser)
    add_execution_args(parser, default_sweeps=N_SWEEPS, default_particles=N_PARTICLES)
    add_checkpoint_args(parser, default_interval=50)
    add_output_args(parser, default_file=DEFAULT_OUTPUT_FILE, default_dir=DEFAULT_OUTPUT_DIR)
    add_control_flags(parser)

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
    workers_desc = f"{args.n_workers} (parallel)" if args.n_workers > 1 else "1 (sequential)"
    print(f"Workers: {workers_desc}")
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
        checkpoint_interval_sweeps=args.checkpoint_interval_sweeps,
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
