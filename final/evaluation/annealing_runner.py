"""
Annealing Experiment Runner for IJCAI-26.

Core execution logic for comparing exact vs SCS annealing schedules.
"""
from __future__ import annotations

import itertools
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import torch

from final._types import DomainType, ScheduleType
from final.constants import N_PARTICLES, N_SWEEPS, SIGMA_MULTIPLIER
from final.domains import get_tau
from final.schedule import ScheduleParams, create_schedule_fn
from final.test_harness import run_single_test

from .annealing_config import (
    ANNEALING_INSTANCES,
    AnnealingRunResult,
    InstanceConfig,
)
from .parallel_io import (
    append_to_task_file,
    make_run_id,
    merge_task_files,
)


# =============================================================================
# Parallelization Support
# =============================================================================


@dataclass(frozen=True)
class _AnnealingTask:
    """Immutable task definition for parallel workers."""

    # Instance identification
    instance_label: str
    domain: DomainType
    n: int
    inst_params: tuple[tuple[str, Any], ...]  # Frozen dict as tuples

    # Task parameters
    beta_max: float
    seed: int  # Sampling seed (MCMC randomness)
    schedule_type: Literal["exact", "scs"]
    tau: float

    # Run parameters
    n_sweeps: int
    n_particles: int
    task_id: int  # Parallel I/O: unique task identifier for per-task temp files

    # Optional parameters
    checkpoint_interval_sweeps: int = 50
    instance_seed: int | None = None  # Instance generation seed (E5 multi-instance)


def _annealing_worker(
    task: _AnnealingTask,
    device: str,
) -> AnnealingRunResult:
    """Worker function for parallel execution.

    Reconstructs InstanceConfig and delegates to _run_single().
    """
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
    except Exception:
        pass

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
        checkpoint_interval_sweeps=task.checkpoint_interval_sweeps,
        instance_seed=task.instance_seed,
    )


def _annealing_worker_safe(
    task: _AnnealingTask,
    device: str,
    output_path: Path,
    run_id: str,
) -> tuple[_AnnealingTask, AnnealingRunResult | None, str | None]:
    """Safe wrapper for executor.map() so one failure doesn't abort the whole run.

    Each task writes to its own temp file (output_path.run{run_id}.task{task_id}.tmp),
    eliminating lock contention when running with many workers.
    """
    try:
        result = _annealing_worker(task, device)
        # Write to task-specific temp file (no locking needed)
        append_to_task_file(result, output_path, task.task_id, run_id=run_id)
        return task, result, None
    except Exception:
        return task, None, traceback.format_exc()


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
    schedule_types: list[ScheduleType] | None = None,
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
        schedule_types=schedule_types,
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
    checkpoint_interval_sweeps: int = 50,
    schedule_types: list[ScheduleType] | None = None,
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
    if schedule_types is None:
        schedule_types = ["exact", "scs"]
    else:
        unknown = set(schedule_types) - {"exact", "scs"}
        if unknown:
            raise ValueError(f"Unknown schedule types: {sorted(unknown)}")

    total_runs = len(configs) * len(beta_max_values) * n_seeds * len(schedule_types)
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
        try:
            executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_context)
        except (PermissionError, NotImplementedError, OSError) as e:
            log(
                "WARNING: Failed to create ProcessPoolExecutor; "
                f"falling back to sequential execution. Error: {e}"
            )
            executor = None

    try:
        for inst in configs:
            log(f"\n{'='*60}")
            log(f"Instance: {inst.label} (domain={inst.domain}, n={inst.n})")
            log(f"{'='*60}")

            tau = get_tau(
                inst.domain,
                inst.n,
                instance_seed=inst.instance_seed,
                **inst.params,
            )
            log(f"Computed tau = {tau:.4f}")

            # Build task list for this instance (all betas × seeds × schedule_types)
            tasks: list[_AnnealingTask] = []
            skipped = 0
            task_id = 0  # Per-instance task ID for temp file naming
            for beta_max in beta_max_values:
                for seed in range(n_seeds):
                    for schedule_type in schedule_types:
                        key = (
                            inst.label,
                            beta_max,
                            seed,
                            schedule_type,
                            inst.instance_seed,
                        )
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
                                checkpoint_interval_sweeps=checkpoint_interval_sweeps,
                                instance_seed=inst.instance_seed,
                                task_id=task_id,
                            )
                        )
                        task_id += 1

            if not tasks:
                log(f"  All {skipped} configs already completed")
                continue

            log(
                f"  Processing {len(tasks)} tasks"
                + (f" ({skipped} skipped)" if skipped else "")
            )

            # Execute tasks (parallel or sequential)
            if executor is not None:
                # Parallel execution: workers write to per-task temp files
                chunksize = 4
                n_tasks_for_instance = len(tasks)
                run_id = make_run_id()
                try:
                    for task, result, err in executor.map(
                        _annealing_worker_safe,
                        tasks,
                        itertools.repeat(device),
                        itertools.repeat(output_path),
                        itertools.repeat(run_id),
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
                                f"ERROR: {task.instance_label} β={task.beta_max} "
                                f"seed={task.seed} {task.schedule_type}: {err}"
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
                    # Merge temp files into final output after this instance's tasks
                    lines_merged = merge_task_files(
                        output_path, n_tasks=n_tasks_for_instance, run_id=run_id
                    )
                    log(f"  Merged {lines_merged} results from temp files")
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
                        checkpoint_interval_sweeps=task.checkpoint_interval_sweeps,
                        instance_seed=task.instance_seed,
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
    checkpoint_interval_sweeps: int = 50,
    instance_seed: int | None = None,
) -> AnnealingRunResult:
    """Run single test and return result."""
    if schedule_type == "exact":
        schedule_fn = lambda t, delta: delta
        t_switch = None
    else:
        schedule_fn = create_schedule_fn(tau, beta_max)
        t_switch = ScheduleParams(tau, beta_max).t_switch

    # Use instance_seed from task, or fall back to InstanceConfig.instance_seed
    effective_instance_seed = instance_seed if instance_seed is not None else inst.instance_seed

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
        instance_seed=effective_instance_seed,
        **inst.params,
    )

    # Convert CheckpointRecord objects to dicts for JSON serialization
    checkpoints_dicts = None
    if result.checkpoints is not None:
        checkpoints_dicts = [asdict(cp) for cp in result.checkpoints]

    return AnnealingRunResult(
        instance_label=inst.label,
        instance_key=inst.key,
        instance_seed=effective_instance_seed,
        domain=inst.domain,
        n=inst.n,
        beta_max=beta_max,
        seed=seed,
        schedule_type=schedule_type,
        final_violations=result.final_violations_mean,
        total_constraint_checks=result.total_constraint_checks,
        time_sec=result.time_sec,
        time_constraint_checks_sec=result.time_constraint_sec,
        tau=tau,
        t_switch=t_switch,
        final_violations_std=result.final_violations_std,
        final_violations_per_particle=result.final_violations_per_particle,
        trajectory_means=result.trajectory_means,
        trajectory_stds=result.trajectory_stds,
        checkpoints=checkpoints_dicts,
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
                    (
                        d["instance_label"],
                        d["beta_max"],
                        d["seed"],
                        d["schedule_type"],
                        d.get("instance_seed"),
                    )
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
        tau = get_tau(
            inst.domain,
            inst.n,
            instance_seed=inst.instance_seed,
            **inst.params,
        )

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
            instance_seed=inst.instance_seed,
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

    # Group by (instance_label, instance_seed, beta_max, schedule_type)
    from collections import defaultdict

    groups: dict[tuple, list[AnnealingRunResult]] = defaultdict(list)
    for r in results:
        key = (r.instance_label, r.instance_seed, r.beta_max, r.schedule_type)
        groups[key].append(r)

    # Print header
    print(
        f"{'Instance':<18} {'ISeed':>6} {'Beta':>6} {'Type':>6} {'Runs':>6} "
        f"{'Viol_mean':>10} {'Viol_std':>10} {'Checks_mean':>12} {'Time_mean':>10}"
    )
    print("-" * 96)

    def _sort_key(item: tuple[tuple, list[AnnealingRunResult]]) -> tuple:
        (label, inst_seed, beta, stype), _runs = item
        seed_sort = -1 if inst_seed is None else int(inst_seed)
        return (label, seed_sort, beta, stype)

    for (label, inst_seed, beta, stype), runs in sorted(groups.items(), key=_sort_key):
        n_runs = len(runs)
        viols = [r.final_violations for r in runs]
        checks = [r.total_constraint_checks for r in runs]
        times = [r.time_sec for r in runs]

        mean_v = sum(viols) / n_runs
        std_v = (sum((v - mean_v) ** 2 for v in viols) / n_runs) ** 0.5
        mean_c = sum(checks) / n_runs
        mean_t = sum(times) / n_runs

        inst_seed_str = str(inst_seed) if inst_seed is not None else "-"
        print(
            f"{label:<18} {inst_seed_str:>6} {beta:>6.1f} {stype:>6} {n_runs:>6} "
            f"{mean_v:>10.2f} {std_v:>10.2f} {mean_c:>12.0f} {mean_t:>10.2f}s"
        )

    # Compute variance-based quality parity (SCS vs exact)
    # Pass criterion: |Δ| <= 2σ_exact (SCS within noise band of exact Gibbs)
    print("\n" + "=" * 80)
    print("QUALITY PARITY (Variance-Based: |Δ| <= 2σ)")
    print("=" * 80)
    print(
        f"{'Instance':<18} {'ISeed':>6} {'Beta':>6} {'Δ (margin)':>12} {'2σ (thresh)':>12} {'Cost':>8} {'Pass':>6}"
    )
    print("-" * 78)

    instance_pairs = sorted(
        set((r.instance_label, r.instance_seed) for r in results),
        key=lambda x: (x[0], -1 if x[1] is None else int(x[1])),
    )
    betas = sorted(set(r.beta_max for r in results))

    for label, inst_seed in instance_pairs:
        for beta in betas:
            exact_runs = [
                r
                for r in results
                if r.instance_label == label
                and r.instance_seed == inst_seed
                and r.beta_max == beta
                and r.schedule_type == "exact"
            ]
            scs_runs = [
                r
                for r in results
                if r.instance_label == label
                and r.instance_seed == inst_seed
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

            # Compute pooled std from exact per-particle data
            exact_per_particle = []
            for r in exact_runs:
                if r.final_violations_per_particle is not None:
                    exact_per_particle.extend(r.final_violations_per_particle)
                else:
                    # Fallback: use mean if per-particle not available
                    exact_per_particle.append(r.final_violations)

            if len(exact_per_particle) >= 2:
                import numpy as np
                exact_std = float(np.std(exact_per_particle, ddof=1))
            else:
                exact_std = 0.0

            # Variance-based quality parity
            quality_margin = scs_mean_v - exact_mean_v
            threshold_2sigma = SIGMA_MULTIPLIER * exact_std
            passed = abs(quality_margin) <= threshold_2sigma

            # Cost ratio (unchanged)
            c_ratio = scs_mean_c / exact_mean_c if exact_mean_c > 0 else 0.0

            status = "Y" if passed else "N"
            margin_str = f"{quality_margin:+.3f}"
            threshold_str = f"±{threshold_2sigma:.3f}"
            inst_seed_str = str(inst_seed) if inst_seed is not None else "-"

            print(
                f"{label:<18} {inst_seed_str:>6} {beta:>6.1f} {margin_str:>12} {threshold_str:>12} {c_ratio:>7.2f}x {status:>6}"
            )
