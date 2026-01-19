#!/usr/bin/env python
"""
Run Schedule Parameter Sensitivity Analysis for IJCAI-26 Supplementary.

Varies schedule parameters (B and f_min) to show compute-quality tradeoff stability.

Parameters varied:
- B: Base coefficient (default 0.045) - controls how quickly exact_frac grows with beta_max
- f_min (FLOOR): Minimum exact fraction (default 0.20) - floor for exact phase allocation

Usage:
    # Run default sensitivity analysis (both B and f_min)
    PYTHONPATH=. python final/evaluation/run_sensitivity.py

    # Vary only B parameter
    PYTHONPATH=. python final/evaluation/run_sensitivity.py --param B

    # Vary only f_min parameter
    PYTHONPATH=. python final/evaluation/run_sensitivity.py --param f_min

    # Custom parameter values
    PYTHONPATH=. python final/evaluation/run_sensitivity.py --param B --values 0.03 0.045 0.06 0.075

    # Specific instances
    PYTHONPATH=. python final/evaluation/run_sensitivity.py --instances gc-100 sat-100

    # Dry run to see configuration
    PYTHONPATH=. python final/evaluation/run_sensitivity.py --dry-run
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
from typing import Any, Callable

from .parallel_io import (
    append_to_task_file,
    make_run_id,
    merge_task_files,
)

import numpy as np
import torch

from final.constants import (
    N_PARTICLES,
    N_SWEEPS,
    BETA_START,
    C,
    E,
    B as DEFAULT_B,
    CAP_MIN,
    FLOOR as DEFAULT_FLOOR,
    BETA_CLIP_FACTOR,
)
from final.domains import get_tau
from final.test_harness import run_single_test

from .annealing_config import (
    ANNEALING_INSTANCES,
    DEFAULT_BETA_MAX_VALUES,
    DEFAULT_N_SEEDS,
    InstanceConfig,
    SensitivityRunResult,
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


# =============================================================================
# PARALLELIZATION INFRASTRUCTURE
# =============================================================================


@dataclass(frozen=True)
class _SensitivityTask:
    """Immutable task definition for parallel sensitivity workers.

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
    run_seed: int  # pre-computed deterministic seed
    param_name: str  # "B" or "f_min"
    param_value: float
    tau: float
    task_id: int  # Per-task ID for temp file naming
    instance_seed: int | None = None  # Instance generation seed (E5 multi-instance)


def _compute_deterministic_seed(seed: int, beta_max: float) -> int:
    """Compute a collision-resistant deterministic seed from task identity."""
    key = f"sensitivity|seed={seed}|beta_max_hex={float(beta_max).hex()}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _sensitivity_worker(
    task: _SensitivityTask,
    n_sweeps: int,
    n_particles: int,
    device: str,
    checkpoint_interval_sweeps: int = 50,
) -> SensitivityRunResult:
    """Worker function for parallel sensitivity analysis execution.

    Runs in a subprocess. Each worker:
    1. Sets deterministic RNG seeds from pre-computed run_seed
    2. Creates schedule function (lambdas are not serializable, must create here)
    3. Runs test via run_single_test (creates fresh model instance)
    4. Returns result
    """
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
    except Exception:
        pass

    # Deterministic seeding for reproducibility
    torch.manual_seed(task.run_seed)
    np.random.seed(task.run_seed)

    # Create schedule with the varied parameter
    if task.param_name == "B":
        schedule_fn, t_switch = create_sensitivity_schedule_fn(
            tau=task.tau, beta_max=task.beta_max, B_override=task.param_value
        )
    else:  # f_min
        schedule_fn, t_switch = create_sensitivity_schedule_fn(
            tau=task.tau, beta_max=task.beta_max, floor_override=task.param_value
        )

    # Run the actual test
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

    return SensitivityRunResult(
        instance_label=task.instance_label,
        instance_seed=task.instance_seed,
        domain=task.domain,
        n=task.n,
        beta_max=task.beta_max,
        seed=task.seed,
        schedule_type="scs",
        final_violations=result.final_violations_mean,
        total_constraint_checks=result.total_constraint_checks,
        time_sec=result.time_sec,
        time_constraint_checks_sec=result.time_constraint_sec,
        tau=task.tau,
        t_switch=t_switch,
        param_name=task.param_name,
        param_value=task.param_value,
        final_violations_std=result.final_violations_std,
        final_violations_per_particle=result.final_violations_per_particle,
        checkpoints=checkpoints_dicts,
    )


def _sensitivity_worker_safe(
    task: _SensitivityTask,
    n_sweeps: int,
    n_particles: int,
    device: str,
    output_path: Path,
    run_id: str,
    checkpoint_interval_sweeps: int = 50,
) -> tuple[_SensitivityTask, SensitivityRunResult | None, str | None]:
    """Safe wrapper for executor.map() so one failure doesn't abort the whole run."""
    try:
        result = _sensitivity_worker(
            task, n_sweeps, n_particles, device, checkpoint_interval_sweeps
        )
        append_to_task_file(result, output_path, task.task_id, run_id=run_id)
        return task, result, None
    except Exception:
        return task, None, traceback.format_exc()


# =============================================================================
# DEFAULT CONFIGURATION
# =============================================================================

DEFAULT_OUTPUT_DIR = Path("results/final_annealing")
DEFAULT_OUTPUT_FILE = "sensitivity_raw.jsonl"

# Sensitivity analysis parameter values (±30% around defaults)
DEFAULT_B_VALUES = [0.030, 0.045, 0.060]  # Default B=0.045
DEFAULT_FLOOR_VALUES = [0.15, 0.20, 0.25]  # Default FLOOR=0.20


# =============================================================================
# CUSTOM SCHEDULE WITH VARIED PARAMETERS
# =============================================================================


def create_sensitivity_schedule_fn(
    tau: float,
    beta_max: float,
    B_override: float | None = None,
    floor_override: float | None = None,
) -> tuple[Callable[[float, int], int], float]:
    """
    Create bang-bang schedule with optionally overridden B or FLOOR.

    Returns:
        Tuple of (schedule_fn, t_switch)
    """
    # Use overrides or defaults
    B_val = B_override if B_override is not None else DEFAULT_B
    floor_val = floor_override if floor_override is not None else DEFAULT_FLOOR

    # Compute schedule parameters (same formulas as schedule.py)
    beta_safe = C * tau

    # cap = cap_min + (1 - cap_min) * (1 - tau)
    cap = CAP_MIN + (1 - CAP_MIN) * (1 - tau)
    cap = max(0.10, min(0.95, cap))

    # exact_frac = B * (beta_max / beta_safe)^E
    ratio = beta_max / beta_safe if beta_safe > 0 else float("inf")
    raw_frac = B_val * (ratio ** E)

    # Clamp to [floor, cap]
    exact_frac = max(floor_val, min(cap, raw_frac))
    t_switch = 1.0 - exact_frac

    def schedule_fn(t: float, delta: int) -> int:
        if delta <= 1:
            return delta
        return 1 if t < t_switch else delta

    return schedule_fn, t_switch


# =============================================================================
# CORE RUNNER
# =============================================================================


def run_sensitivity_analysis(
    instances: list[str],
    param_name: str,
    param_values: list[float],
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
) -> list[SensitivityRunResult]:
    """
    Run sensitivity analysis for a single parameter.

    Parameters:
        instances: List of instance keys from ANNEALING_INSTANCES
        param_name: Parameter to vary ("B" or "f_min")
        param_values: Values to test for the parameter
        beta_max_values: List of beta_max values to test
        n_seeds: Number of random seeds per configuration
        device: PyTorch device
        output_path: Path to JSONL output file
        warmup: Whether to run JIT warmup
        n_sweeps: Number of Gibbs sweeps per run
        n_particles: Number of parallel chains
        progress_callback: Optional callback for progress messages
        n_workers: Number of parallel workers (default: 1 for sequential)
        checkpoint_interval_sweeps: Sweeps between checkpoint records for
            compute-aware metrics (TTT, TTS, AUC).

    Returns:
        List of all run results.
    """
    # Validate
    if param_name not in ("B", "f_min"):
        raise ValueError(f"param_name must be 'B' or 'f_min', got: {param_name}")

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

    return run_sensitivity_with_configs(
        configs=configs,
        param_name=param_name,
        param_values=param_values,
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


def run_sensitivity_with_configs(
    configs: list[InstanceConfig],
    param_name: str,
    param_values: list[float],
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
) -> list[SensitivityRunResult]:
    """
    Run sensitivity analysis with explicit InstanceConfig objects.

    Lower-level API that accepts InstanceConfig objects directly instead of
    instance keys. Useful for custom instances not in ANNEALING_INSTANCES.

    Parameters:
        configs: List of InstanceConfig objects defining problem instances
        param_name: Parameter to vary ("B" or "f_min")
        param_values: Values to test for the parameter
        beta_max_values: List of beta_max values to test
        n_seeds: Number of random seeds per configuration
        device: PyTorch device ("cpu", "cuda", "mps")
        output_path: Path to JSONL output file (supports resumption)
        warmup: Whether to run JIT warmup (default: True)
        n_sweeps: Number of Gibbs sweeps per run (default: N_SWEEPS)
        n_particles: Number of parallel chains (default: N_PARTICLES)
        progress_callback: Optional callback for progress messages
        n_workers: Number of parallel workers (default: 1 for sequential)

    Returns:
        List of SensitivityRunResult for newly completed runs (excludes resumed runs).
    """

    def log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    # Load completed runs for resumability (done once, before any execution)
    completed = _get_completed_runs(output_path)
    if completed:
        log(f"Resuming: found {len(completed)} completed runs in {output_path}")

    # Calculate total
    total_runs = len(configs) * len(param_values) * len(beta_max_values) * n_seeds
    log(f"Total configurations: {total_runs}")
    log(f"  Instances: {[c.label for c in configs]}")
    log(f"  Parameter: {param_name} -> {param_values}")
    log(f"  Beta_max values: {beta_max_values}")
    log(f"  Seeds: {n_seeds}")
    workers_desc = f"{n_workers} (parallel)" if n_workers > 1 else "1 (sequential)"
    log(f"  Workers: {workers_desc}")

    # Warmup
    if warmup:
        log("Running JIT warmup...")
        _run_warmup(configs, device, n_particles)
        log("Warmup complete.")

    results: list[SensitivityRunResult] = []
    run_idx = 0
    t_start = time.time()

    # Create executor once outside loops (hoisted) to avoid ~150ms overhead per iteration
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

            # Build task list for this instance
            tasks: list[_SensitivityTask] = []
            task_id = 0
            for param_val in param_values:
                for beta_max in beta_max_values:
                    for seed in range(n_seeds):
                        key = (
                            inst.label,
                            inst.instance_seed,
                            param_name,
                            param_val,
                            beta_max,
                            seed,
                        )
                        if key in completed:
                            run_idx += 1
                            continue

                        run_seed = _compute_deterministic_seed(seed, beta_max)
                        task = _SensitivityTask(
                            instance_label=inst.label,
                            domain=inst.domain,
                            n=inst.n,
                            inst_params=tuple(sorted(inst.params.items())),
                            beta_max=beta_max,
                            seed=seed,
                            run_seed=run_seed,
                            param_name=param_name,
                            param_value=param_val,
                            tau=tau,
                            instance_seed=inst.instance_seed,
                            task_id=task_id,
                        )
                        tasks.append(task)
                        task_id += 1

            if not tasks:
                log(f"  All runs for {inst.label} already complete, skipping.")
                continue

            log(f"  {len(tasks)} tasks to run")

            if executor is not None:
                # Parallel execution
                n_tasks_for_instance = len(tasks)
                run_id = make_run_id()
                chunksize = 4
                try:
                    for task, result, err in executor.map(
                        _sensitivity_worker_safe,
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
                            results.append(result)
                            run_idx += 1
                            _print_progress(
                                run_idx,
                                total_runs,
                                task.instance_label,
                                task.beta_max,
                                task.param_name,
                                task.param_value,
                                t_start,
                            )
                        else:
                            log(
                                f"ERROR: {task.instance_label} {task.param_name}={task.param_value} "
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
                        inst=inst,
                        beta_max=task.beta_max,
                        seed=task.seed,
                        param_name=param_name,
                        param_value=task.param_value,
                        tau=tau,
                        device=device,
                        n_sweeps=n_sweeps,
                        n_particles=n_particles,
                        checkpoint_interval_sweeps=checkpoint_interval_sweeps,
                    )
                    _append_jsonl(result, output_path)
                    results.append(result)
                    run_idx += 1
                    _print_progress(
                        run_idx,
                        total_runs,
                        inst.label,
                        task.beta_max,
                        param_name,
                        task.param_value,
                        t_start,
                    )

    except KeyboardInterrupt:
        log("\nInterrupted! Shutting down workers...")
        if executor:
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
    param_name: str,
    param_value: float,
    tau: float,
    device: str,
    n_sweeps: int = N_SWEEPS,
    n_particles: int = N_PARTICLES,
    checkpoint_interval_sweeps: int = 50,
) -> SensitivityRunResult:
    """Run single sensitivity test."""
    # Create schedule with varied parameter
    if param_name == "B":
        schedule_fn, t_switch = create_sensitivity_schedule_fn(
            tau=tau, beta_max=beta_max, B_override=param_value
        )
    else:  # f_min
        schedule_fn, t_switch = create_sensitivity_schedule_fn(
            tau=tau, beta_max=beta_max, floor_override=param_value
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

    return SensitivityRunResult(
        instance_label=inst.label,
        instance_seed=inst.instance_seed,
        domain=inst.domain,
        n=inst.n,
        beta_max=beta_max,
        seed=seed,
        schedule_type="scs",
        final_violations=result.final_violations_mean,
        total_constraint_checks=result.total_constraint_checks,
        time_sec=result.time_sec,
        time_constraint_checks_sec=result.time_constraint_sec,
        tau=tau,
        t_switch=t_switch,
        param_name=param_name,
        param_value=param_value,
        final_violations_std=result.final_violations_std,
        final_violations_per_particle=result.final_violations_per_particle,
        checkpoints=checkpoints_dicts,
    )


def _append_jsonl(result: SensitivityRunResult, path: Path) -> None:
    """Append result to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_dict()) + "\n")


def _get_completed_runs(path: Path) -> set[tuple]:
    """Get completed runs for resumability."""
    if not path.exists():
        return set()
    completed = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                completed.add((
                    d["instance_label"],
                    d.get("instance_seed"),
                    d["param_name"],
                    d["param_value"],
                    d["beta_max"],
                    d["seed"],
                ))
    return completed


def _print_progress(
    run_idx: int,
    total: int,
    instance: str,
    beta_max: float,
    param_name: str,
    param_val: float,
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
        f"    [{run_idx}/{total}] {instance} beta={beta_max:.1f} {param_name}={param_val:.4f} | {eta_str}",
        flush=True,
    )


def _run_warmup(configs: list[InstanceConfig], device: str, n_particles: int) -> None:
    """Run warmup to trigger JIT compilation."""
    for inst in configs:
        tau = get_tau(
            inst.domain,
            inst.n,
            instance_seed=inst.instance_seed,
            **inst.params,
        )
        schedule_fn, _ = create_sensitivity_schedule_fn(tau, 10.0)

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


def load_results_jsonl(filepath: Path) -> list[SensitivityRunResult]:
    """Load all results from JSONL file."""
    results = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                results.append(SensitivityRunResult(**d))
    return results


def print_summary(results: list[SensitivityRunResult]) -> None:
    """Print summary statistics."""
    import pandas as pd

    if not results:
        print("No results to summarize.")
        return

    df = pd.DataFrame([r.to_dict() for r in results])

    print("\n" + "=" * 70)
    print("SENSITIVITY ANALYSIS SUMMARY")
    print("=" * 70)

    for param_name in df["param_name"].unique():
        param_df = df[df["param_name"] == param_name]
        print(f"\n--- Parameter: {param_name} ---")

        summary = (
            param_df.groupby(["instance_label", "param_value", "beta_max"])
            .agg(
                mean_violations=("final_violations", "mean"),
                std_violations=("final_violations", "std"),
                mean_checks=("total_constraint_checks", "mean"),
                mean_t_switch=("t_switch", "mean"),
                n_runs=("seed", "count"),
            )
            .reset_index()
        )

        # Show how t_switch changes with parameter
        pivot = summary.pivot_table(
            index=["instance_label", "beta_max"],
            columns="param_value",
            values="mean_t_switch",
        )
        print("\nt_switch by parameter value:")
        print(pivot.round(3).to_string())

    print("\n" + "-" * 70)
    print(f"Total runs: {len(results)}")


# =============================================================================
# CLI
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Run schedule parameter sensitivity analysis for IJCAI-26 supplementary.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Parameter selection (script-specific)
    parser.add_argument(
        "--param",
        choices=["B", "f_min", "both"],
        default="both",
        help="Parameter to vary (default: both)",
    )
    parser.add_argument(
        "--values",
        nargs="+",
        type=float,
        default=None,
        help="Custom parameter values (only used with --param B or --param f_min)",
    )

    # Instance selection (script-specific)
    parser.add_argument(
        "--instances",
        nargs="+",
        default=list(ANNEALING_INSTANCES.keys()),
        help=f"Instance keys (default: all). Available: {list(ANNEALING_INSTANCES.keys())}",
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

    # Determine which parameters and values to use
    params_to_run = []
    if args.param == "B":
        values = args.values if args.values else DEFAULT_B_VALUES
        params_to_run.append(("B", values))
    elif args.param == "f_min":
        values = args.values if args.values else DEFAULT_FLOOR_VALUES
        params_to_run.append(("f_min", values))
    else:  # both
        params_to_run.append(("B", DEFAULT_B_VALUES))
        params_to_run.append(("f_min", DEFAULT_FLOOR_VALUES))

    # Calculate total
    total = sum(
        len(args.instances) * len(vals) * len(args.beta_max) * args.seeds
        for _, vals in params_to_run
    )

    print("=" * 60)
    print("SENSITIVITY ANALYSIS")
    print("=" * 60)
    print(f"Instances: {args.instances}")
    for pname, pvals in params_to_run:
        print(f"Parameter {pname}: {pvals}")
    print(f"Beta_max values: {args.beta_max}")
    print(f"Seeds: {args.seeds}")
    print(f"Total configurations: {total}")
    print(f"Output: {output_path}")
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
    all_results = []
    for param_name, param_values in params_to_run:
        print(f"\n{'='*60}")
        print(f"Running sensitivity for {param_name}")
        print("=" * 60)

        results = run_sensitivity_analysis(
            instances=args.instances,
            param_name=param_name,
            param_values=param_values,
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
        all_results.extend(results)

    print("\n" + "=" * 60)
    print("EXPERIMENTS COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {output_path}")
    print(f"Total new runs: {len(all_results)}")

    # Print summary
    results = load_results_jsonl(output_path)
    print_summary(results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
