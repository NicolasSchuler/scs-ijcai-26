"""
Annealing Experiment Runner for IJCAI-26.

Core execution logic for comparing exact vs SCS annealing schedules.
"""
from __future__ import annotations

import fcntl
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import torch

from final.constants import N_PARTICLES, N_SWEEPS
from final.domains import get_tau
from final.schedule import ScheduleParams, create_schedule_fn
from final.test_harness import run_single_test

from .annealing_config import (
    ANNEALING_INSTANCES,
    AnnealingRunResult,
    InstanceConfig,
)


# =============================================================================
# Parallelization Support
# =============================================================================


@dataclass(frozen=True)
class _AnnealingTask:
    """Immutable task definition for parallel workers."""

    # Instance identification
    instance_label: str
    domain: str
    n: int
    inst_params: tuple[tuple[str, Any], ...]  # Frozen dict as tuples

    # Task parameters
    beta_max: float
    seed: int
    schedule_type: Literal["exact", "scs"]
    tau: float

    # Run parameters
    n_sweeps: int
    n_particles: int


def _annealing_worker(
    task: _AnnealingTask,
    device: str,
) -> AnnealingRunResult:
    """Worker function for parallel execution.

    Reconstructs InstanceConfig and delegates to _run_single().
    """
    # Reconstruct InstanceConfig from task fields
    inst = InstanceConfig(
        domain=task.domain,
        n=task.n,
        label=task.instance_label,
        params=dict(task.inst_params),
    )

    # _run_single() handles seeding, schedule creation, and result building
    return _run_single(
        inst=inst,
        beta_max=task.beta_max,
        seed=task.seed,
        schedule_type=task.schedule_type,
        tau=task.tau,
        device=device,
        n_sweeps=task.n_sweeps,
        n_particles=task.n_particles,
    )


def _append_result_locked(result: AnnealingRunResult, path: Path) -> None:
    """Append result to JSONL with file locking for multi-process safety.

    Uses fcntl.flock() for advisory locking (POSIX systems).
    Includes os.fsync() for durability guarantees on crash.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(json.dumps(result.to_dict()) + "\n")
            f.flush()
            os.fsync(f.fileno())  # Ensure data is written to disk
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


# =============================================================================
# Public API
# =============================================================================


def run_annealing_comparison(
    instances: list[str],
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
    Run full annealing experiment with progress tracking.

    Compares exact annealing (k=delta always) vs SCS adaptive schedule.

    Parameters:
        instances: List of instance keys from ANNEALING_INSTANCES
        beta_max_values: List of beta_max values to test
        n_seeds: Number of random seeds per configuration
        device: PyTorch device ("cpu", "cuda", "mps")
        output_path: Path to JSONL output file
        warmup: Whether to run JIT warmup
        n_sweeps: Number of Gibbs sweeps per run
        n_particles: Number of parallel chains
        progress_callback: Optional callback for progress messages
        n_workers: Number of parallel worker processes. Default 1 (sequential).

    Returns:
        List of all run results (exact + SCS)

    Raises:
        ValueError: If any instance key is not found in ANNEALING_INSTANCES.
    """
    # Validate instance keys
    unknown = set(instances) - set(ANNEALING_INSTANCES.keys())
    if unknown:
        raise ValueError(
            f"Unknown instance keys: {unknown}. "
            f"Available: {list(ANNEALING_INSTANCES.keys())}"
        )

    configs = [ANNEALING_INSTANCES[k] for k in instances]

    return run_annealing_with_configs(
        configs=configs,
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


def run_annealing_with_configs(
    configs: list[InstanceConfig],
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
    Run annealing experiment with explicit InstanceConfig objects.

    This is the core implementation that accepts InstanceConfig objects directly,
    allowing for custom instances beyond the registry.

    Parameters:
        configs: List of InstanceConfig objects
        beta_max_values: List of beta_max values to test
        n_seeds: Number of random seeds per configuration
        device: PyTorch device ("cpu", "cuda", "mps")
        output_path: Path to JSONL output file
        warmup: Whether to run JIT warmup
        n_sweeps: Number of Gibbs sweeps per run
        n_particles: Number of parallel chains
        progress_callback: Optional callback for progress messages
        n_workers: Number of parallel worker processes. Default 1 (sequential).
            When > 1, tasks are distributed across workers using ProcessPoolExecutor.

    Returns:
        List of all run results (exact + SCS)
    """
    total_runs = len(configs) * len(beta_max_values) * n_seeds * 2
    completed = _get_completed_runs(output_path)

    def log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    results: list[AnnealingRunResult] = []
    run_idx = 0
    t_start = time.perf_counter()

    # Optional warmup for JIT
    if warmup:
        log("Running JIT warmup...")
        _run_warmup(configs, device, n_particles)
        log("Warmup complete.")

    # GPU memory warning for parallel execution
    if n_workers > 1 and device == "cuda":
        log(
            "WARNING: Using multiple workers with CUDA. Each worker creates its own "
            "model on GPU, which may exhaust GPU memory. Consider using --device cpu "
            "or --n-workers 1 if you encounter memory issues."
        )

    # Create executor once (hoisted outside loops to avoid ~150ms overhead)
    executor = None
    if n_workers > 1:
        mp_context = mp.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_context)

    try:
        for inst in configs:
            log(f"\n{'='*60}")
            log(f"Instance: {inst.label} (domain={inst.domain}, n={inst.n})")
            log(f"{'='*60}")

            tau = get_tau(inst.domain, inst.n, **inst.params)
            log(f"Computed tau = {tau:.4f}")

            # Build task list for this instance (all betas × seeds × schedule_types)
            tasks: list[_AnnealingTask] = []
            skipped = 0
            for beta_max in beta_max_values:
                for seed in range(n_seeds):
                    for schedule_type in ["exact", "scs"]:
                        key = (inst.label, beta_max, seed, schedule_type)
                        if key in completed:
                            skipped += 1
                            run_idx += 1
                            continue

                        tasks.append(
                            _AnnealingTask(
                                instance_label=inst.label,
                                domain=inst.domain,
                                n=inst.n,
                                inst_params=tuple(inst.params.items()),
                                beta_max=beta_max,
                                seed=seed,
                                schedule_type=schedule_type,
                                tau=tau,
                                n_sweeps=n_sweeps,
                                n_particles=n_particles,
                            )
                        )

            if not tasks:
                log(f"  All {skipped} configs already completed")
                continue

            log(
                f"  Processing {len(tasks)} tasks"
                + (f" ({skipped} skipped)" if skipped else "")
            )

            # Execute tasks (parallel or sequential)
            if executor is not None:
                # Parallel execution
                futures = {
                    executor.submit(_annealing_worker, task, device): task
                    for task in tasks
                }
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        result = future.result()
                        _append_result_locked(result, output_path)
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
                    except Exception as e:
                        log(
                            f"ERROR: {task.instance_label} β={task.beta_max} "
                            f"seed={task.seed} {task.schedule_type}: {e}"
                        )
                        run_idx += 1
            else:
                # Sequential execution (preserve existing behavior)
                for task in tasks:
                    inst_config = InstanceConfig(
                        domain=task.domain,
                        n=task.n,
                        label=task.instance_label,
                        params=dict(task.inst_params),
                    )
                    result = _run_single(
                        inst_config,
                        task.beta_max,
                        task.seed,
                        task.schedule_type,
                        task.tau,
                        device,
                        n_sweeps,
                        n_particles,
                    )
                    _append_jsonl(result, output_path)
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
    schedule_type: Literal["exact", "scs"],
    tau: float,
    device: str,
    n_sweeps: int = N_SWEEPS,
    n_particles: int = N_PARTICLES,
) -> AnnealingRunResult:
    """Run single test and return result."""
    if schedule_type == "exact":
        schedule_fn = lambda t, delta: delta
        t_switch = None
    else:
        schedule_fn = create_schedule_fn(tau, beta_max)
        t_switch = ScheduleParams(tau, beta_max).t_switch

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


def load_results_jsonl(filepath: Path) -> list[AnnealingRunResult]:
    """Load all results from JSONL file.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    results = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                results.append(AnnealingRunResult(**d))
    return results


def _run_warmup(configs: list[InstanceConfig], device: str, n_particles: int) -> None:
    """Run warmup to trigger JIT compilation."""
    exact_fn = lambda t, delta: delta  # Defined outside loop for clarity

    for inst in configs:
        tau = get_tau(inst.domain, inst.n, **inst.params)

        # Short run to trigger compilation
        _ = run_single_test(
            domain=inst.domain,
            n=inst.n,
            tau=tau,
            beta_max=1.0,
            schedule_fn=exact_fn,
            n_sweeps=10,
            n_particles=min(4, n_particles),
            device=device,
            seed=0,
            **inst.params,
        )

        # Clear CUDA cache if applicable
        if device == "cuda":
            torch.cuda.empty_cache()


def _print_progress(
    current_run: int,
    total_runs: int,
    instance_label: str,
    beta_max: float,
    schedule_type: str,
    start_time: float,
) -> None:
    """Display formatted progress update."""
    pct = 100 * current_run / total_runs
    elapsed = time.perf_counter() - start_time

    if current_run > 0:
        avg_per_run = elapsed / current_run
        remaining_runs = total_runs - current_run
        eta = avg_per_run * remaining_runs
        eta_str = _format_time(eta)
    else:
        eta_str = "?"

    print(
        f"  [{current_run:4d}/{total_runs}] ({pct:5.1f}%) "
        f"{instance_label} beta={beta_max:.0f} {schedule_type:5s} | "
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


def print_summary(results: list[AnnealingRunResult]) -> None:
    """Print summary statistics for experiment results."""
    if not results:
        print("No results to summarize.")
        return

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    # Group by (instance_label, beta_max, schedule_type)
    from collections import defaultdict

    groups: dict[tuple, list[AnnealingRunResult]] = defaultdict(list)
    for r in results:
        key = (r.instance_label, r.beta_max, r.schedule_type)
        groups[key].append(r)

    # Print header
    print(
        f"{'Instance':<12} {'Beta':>6} {'Type':>6} {'Seeds':>6} "
        f"{'Viol_mean':>10} {'Viol_std':>10} {'Checks_mean':>12} {'Time_mean':>10}"
    )
    print("-" * 84)

    for (label, beta, stype), runs in sorted(groups.items()):
        n_runs = len(runs)
        viols = [r.final_violations for r in runs]
        checks = [r.total_constraint_checks for r in runs]
        times = [r.time_sec for r in runs]

        mean_v = sum(viols) / n_runs
        std_v = (sum((v - mean_v) ** 2 for v in viols) / n_runs) ** 0.5
        mean_c = sum(checks) / n_runs
        mean_t = sum(times) / n_runs

        print(
            f"{label:<12} {beta:>6.1f} {stype:>6} {n_runs:>6} "
            f"{mean_v:>10.2f} {std_v:>10.2f} {mean_c:>12.0f} {mean_t:>10.2f}s"
        )

    # Compute quality/cost ratios (SCS vs exact)
    print("\n" + "=" * 70)
    print("QUALITY/COST RATIOS (SCS vs Exact)")
    print("=" * 70)
    print(
        f"{'Instance':<12} {'Beta':>6} {'Quality':>10} {'Cost':>10} {'Pass':>6}"
    )
    print("-" * 50)

    instances = sorted(set(r.instance_label for r in results))
    betas = sorted(set(r.beta_max for r in results))

    for label in instances:
        for beta in betas:
            exact_runs = [
                r
                for r in results
                if r.instance_label == label
                and r.beta_max == beta
                and r.schedule_type == "exact"
            ]
            scs_runs = [
                r
                for r in results
                if r.instance_label == label
                and r.beta_max == beta
                and r.schedule_type == "scs"
            ]

            if not exact_runs or not scs_runs:
                continue

            exact_mean_v = sum(r.final_violations for r in exact_runs) / len(exact_runs)
            exact_mean_c = sum(r.total_constraint_checks for r in exact_runs) / len(
                exact_runs
            )
            scs_mean_v = sum(r.final_violations for r in scs_runs) / len(scs_runs)
            scs_mean_c = sum(r.total_constraint_checks for r in scs_runs) / len(scs_runs)

            # Handle edge cases for quality ratio:
            # - Both 0: ratio = 1.0 (equally perfect - ideal outcome)
            # - Exact 0, SCS > 0: ratio = inf (SCS worse than perfect exact)
            # - Exact > 0: ratio = scs/exact (normal comparison)
            if exact_mean_v > 0:
                q_ratio = scs_mean_v / exact_mean_v
            elif scs_mean_v == 0:
                q_ratio = 1.0  # Both achieve zero violations - equally perfect
            else:
                q_ratio = float("inf")  # Exact perfect but SCS has violations
            c_ratio = scs_mean_c / exact_mean_c if exact_mean_c > 0 else 0.0

            passed = q_ratio <= 1.05
            status = "Y" if passed else "N"

            print(
                f"{label:<12} {beta:>6.1f} {q_ratio:>9.3f}x {c_ratio:>9.3f}x {status:>6}"
            )
