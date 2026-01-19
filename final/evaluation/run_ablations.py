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
import hashlib
import io
import itertools
import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .parallel_io import (
    append_to_task_file,
    make_run_id,
    merge_task_files,
)

import numpy as np
import torch

from final.domains import create_model_and_state, get_tau
from final.evaluation.cli_common import (
    add_device_args,
    add_output_args,
    add_seeds_arg,
)
from final.evaluation.eps_loc_config import (
    DEFAULT_N_BURNIN_SWEEPS,
    DEFAULT_N_CONTEXTS,
    DEFAULT_N_MINIBATCHES,
    DEFAULT_N_SPACING_SWEEPS,
    DEFAULT_N_VARS_PER_CONTEXT,
    EPSLOC_INSTANCES,
    EpsLocRunResult,
)
from final.evaluation.eps_loc_runner import (
    _collect_contexts_worker_safe,
    _ContextCollectionTask,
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

# Ablation-specific k/Δ fractions (subset of K_FRACTIONS for faster runs)
# Covers key regimes: very stochastic (0.1), moderate (0.3, 0.5), exact (1.0)
ABLATION_K_FRACTIONS: list[float] = [0.1, 0.3, 0.5, 1.0]

# Ablation-specific beta values covering low to high temperature regimes
# 1.0 (high temp), 2.0 (moderate), 5.0 (H2 benchmark), 10.0 (low temp)
ABLATION_BETAS: list[float] = [1.0, 2.0, 5.0, 10.0]


# =============================================================================
# Parallelization Support
# =============================================================================


@dataclass(frozen=True)
class _AblationTask:
    """Immutable task definition for parallel ablation workers.

    Extends _EpsLocTask concept with ablation-specific mode parameters.
    """

    # Instance identification
    instance_label: str
    domain: str
    n: int
    inst_params: tuple[tuple[str, Any], ...]  # dict as frozen tuples for hashing

    # Task parameters
    beta: float
    k_fraction: float
    seed_idx: int
    run_seed: int  # Pre-computed deterministic seed

    # Pre-computed instance diagnostics
    delta_max: int
    alpha_bar: float
    tau: float
    degrees_list: tuple[float, ...]

    # Throughput metrics (pre-computed per k_fraction)
    replica_multiplier: float
    constraint_savings_ratio: float
    throughput_gain_percent: float

    # Monte Carlo parameters
    n_minibatches: int
    n_contexts: int
    n_vars_per_context: int

    # Ablation-specific parameters
    with_replacement: bool
    minibatch_sharing: str  # "shared" or "per_candidate"
    replacement_mode: str  # "wr" or "wor" (for result recording)
    minibatch_mode: str  # "shared" or "per_candidate" (for result recording)
    task_id: int  # Per-task ID for temp file naming


def _compute_deterministic_seed(
    seed_idx: int,
    beta: float,
    mode: str,
) -> int:
    """Compute reproducible seed from task identity using hashlib.

    Unlike eps_loc_runner's counter-based approach, ablations need to
    incorporate the mode into the seed to ensure different seeds across
    modes while maintaining reproducibility.

    Uses hashlib.sha256 for deterministic hashing across Python sessions.
    """
    key = f"ablation|{seed_idx}|{beta:.10f}|{mode}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _ablation_worker(
    task: _AblationTask,
    contexts_bytes: bytes,
    device: str,
) -> EpsLocRunResult:
    """Worker function for parallel ablation execution.

    Each worker creates its own model instance to avoid shared state issues.
    Contexts are deserialized from bytes (torch.save format).
    """
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
    except Exception:
        pass

    # Deserialize contexts (torch.save/load is safe for internal IPC)
    buffer = io.BytesIO(contexts_bytes)
    contexts = torch.load(buffer, weights_only=True)
    contexts = [c.to(device) for c in contexts]

    # Create fresh model (each worker needs own instance - models have mutable state)
    model, _, _, _, _, _ = create_model_and_state(
        domain=task.domain,
        n=task.n,
        n_particles=1,
        device=device,
        **dict(task.inst_params),
    )

    # Set deterministic seeds for reproducibility
    torch.manual_seed(task.run_seed)
    np.random.seed(task.run_seed)

    # Compute eps_loc with ablation parameters
    eps_results = compute_eps_loc_for_config(
        model=model,
        contexts=contexts,
        beta=task.beta,
        k_fraction=task.k_fraction,
        n_minibatches=task.n_minibatches,
        n_vars_per_context=task.n_vars_per_context,
        allowed_vars=list(range(len(task.degrees_list))),
        degrees_list=list(task.degrees_list),
        seed=task.run_seed,
        with_replacement=task.with_replacement,
        minibatch_sharing=task.minibatch_sharing,
    )

    return EpsLocRunResult(
        instance_label=task.instance_label,
        domain=task.domain,
        n=task.n,
        beta=task.beta,
        k_fraction=task.k_fraction,
        seed=task.seed_idx,
        eps_loc_mean=eps_results["eps_loc_mean"],
        eps_loc_std=eps_results["eps_loc_std"],
        eps_loc_p95=eps_results["eps_loc_p95"],
        eps_loc_max=eps_results["eps_loc_max"],
        sigma_i2_mean=eps_results["sigma_i2_mean"],
        sigma_i2_max=eps_results["sigma_i2_max"],
        delta_max=task.delta_max,
        alpha_bar=task.alpha_bar,
        tau=task.tau,
        n_contexts=task.n_contexts,
        n_variables_per_context=task.n_vars_per_context,
        n_minibatches=task.n_minibatches,
        replica_multiplier=task.replica_multiplier,
        constraint_savings_ratio=task.constraint_savings_ratio,
        throughput_gain_percent=task.throughput_gain_percent,
        replacement_mode=task.replacement_mode,
        minibatch_mode=task.minibatch_mode,
    )


def _ablation_worker_safe(
    task: _AblationTask,
    contexts_bytes: bytes,
    device: str,
    output_path: Path,
    run_id: str,
) -> tuple[_AblationTask, EpsLocRunResult | None, str | None]:
    """Safe wrapper for executor.map() so one failure doesn't abort the whole run."""
    try:
        result = _ablation_worker(task, contexts_bytes, device)
        append_to_task_file(result, output_path, task.task_id, run_id=run_id)
        return task, result, None
    except Exception:
        return task, None, traceback.format_exc()


def _append_jsonl(result: EpsLocRunResult, path: Path) -> None:
    """Append result to JSONL file (sequential execution only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_dict()) + "\n")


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
    n_minibatches: int = DEFAULT_N_MINIBATCHES,
    n_contexts: int = DEFAULT_N_CONTEXTS,
    n_vars_per_context: int = DEFAULT_N_VARS_PER_CONTEXT,
    n_burnin_sweeps: int = DEFAULT_N_BURNIN_SWEEPS,
    n_spacing_sweeps: int = DEFAULT_N_SPACING_SWEEPS,
    n_seeds: int = 5,
    skip_completed: bool = True,
    n_workers: int = 1,
    parallel_context_collection: bool = True,
) -> list[EpsLocRunResult]:
    """Run ablation experiments across all mode combinations.

    Algorithm (with parallel_context_collection=True and n_workers > 1):
    Phase 1: Build context collection tasks
       For each (instance, beta): create _ContextCollectionTask with diagnostics
       Cache instance diagnostics (B matrix, delta_max, tau)
    Phase 2: Parallel context collection
       ProcessPoolExecutor collects all contexts in parallel
       Cache contexts in contexts_cache dict
    Phase 3: Parallel eps_loc tasks
       For each (instance, beta, mode, k_frac, seed): create _AblationTask
       Parallel execution with mode parameters passed to worker

    Algorithm (sequential, n_workers=1):
       Original nested loop behavior preserved for debugging/single-core systems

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
        n_workers: Number of parallel workers. Default 1 (sequential).
        parallel_context_collection: If True and n_workers > 1, collect contexts
            for all (instance, beta) pairs in parallel before processing eps_loc tasks.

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
    failed_count = 0
    t_start = time.perf_counter()

    def log(msg: str) -> None:
        """Log progress message (print wrapper for consistency with other runners)."""
        print(msg)

    # Create executor once (hoisted for performance)
    executor = None
    if n_workers > 1:
        mp_context = mp.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_context)

    # Caches for parallel execution
    contexts_cache: dict[tuple[str, float], tuple[bytes, dict]] = {}
    instance_diag_cache: dict[str, dict] = {}

    try:
        # =====================================================================
        # Phase 1 & 2: Parallel Context Collection (if enabled)
        # =====================================================================
        if executor is not None and parallel_context_collection:
            print("\n" + "=" * 60)
            print("PHASE 1: Building context collection tasks...")
            print("=" * 60)

            context_tasks: list[_ContextCollectionTask] = []

            for inst_key in instances:
                inst = EPSLOC_INSTANCES[inst_key]

                # Create model temporarily to get diagnostics
                model, _, degrees, n_vars, _, _ = create_model_and_state(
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

                # Cache instance-level diagnostics
                instance_diag_cache[inst.label] = {
                    "delta_max": delta_max,
                    "tau": tau,
                    "degrees_list": degrees_list,
                    "n_vars": n_vars,
                    "B": B,
                }

                for beta in betas:
                    alpha_bar = compute_dobrushin_proxy(B, beta)
                    context_key = f"{inst.label}|{beta:.10f}"
                    context_seed = int(hashlib.sha256(context_key.encode()).hexdigest()[:8], 16)

                    context_tasks.append(
                        _ContextCollectionTask(
                            instance_label=inst.label,
                            domain=inst.domain,
                            n=inst.n,
                            inst_params=tuple(inst.params.items()),
                            beta=beta,
                            context_seed=context_seed,
                            n_contexts=n_contexts,
                            n_burnin_sweeps=n_burnin_sweeps,
                            n_spacing_sweeps=n_spacing_sweeps,
                            delta_max=delta_max,
                            alpha_bar=alpha_bar,
                            tau=tau,
                            degrees_list=tuple(degrees_list),
                        )
                    )

            print(f"  Built {len(context_tasks)} context collection tasks")

            print("\nPHASE 2: Collecting contexts in parallel...")
            for i, (task, contexts_bytes, err) in enumerate(
                executor.map(
                    _collect_contexts_worker_safe,
                    context_tasks,
                    itertools.repeat(device),
                    chunksize=1,
                )
            ):
                if err is None and contexts_bytes is not None:
                    cache_key = (task.instance_label, round(task.beta, 10))
                    contexts_cache[cache_key] = (
                        contexts_bytes,
                        {
                            "delta_max": task.delta_max,
                            "alpha_bar": task.alpha_bar,
                            "tau": task.tau,
                            "degrees_list": task.degrees_list,
                        },
                    )
                    print(
                        f"  [{i + 1}/{len(context_tasks)}] Collected contexts for "
                        f"{task.instance_label} β={task.beta:.6g}"
                    )
                else:
                    print(
                        f"ERROR collecting contexts for {task.instance_label} "
                        f"β={task.beta}: {err}"
                    )

            print(f"\nContext collection complete: {len(contexts_cache)} cached")
            print("=" * 60)

        # =====================================================================
        # Phase 3: Process ablation tasks
        # =====================================================================
        for inst_key in instances:
            inst = EPSLOC_INSTANCES[inst_key]

            print(f"\n{'='*60}")
            print(f"Instance: {inst.label} (domain={inst.domain}, n={inst.n})")
            print(f"{'='*60}")

            # Get diagnostics (from cache or compute)
            if inst.label in instance_diag_cache:
                cached_diag = instance_diag_cache[inst.label]
                delta_max = cached_diag["delta_max"]
                tau = cached_diag["tau"]
                degrees_list = cached_diag["degrees_list"]
                n_vars = cached_diag["n_vars"]
                B = cached_diag["B"]
                print(f"  delta_max={delta_max}, tau={tau:.4f} (from cache)")

                # Model only needed for sequential mode
                model = None
                init_state = None
                n_colors = None
                one_hot = None
                if executor is None:
                    model, init_state, _, _, n_colors, one_hot = create_model_and_state(
                        domain=inst.domain,
                        n=inst.n,
                        n_particles=1,
                        device=device,
                        **inst.params,
                    )
            else:
                # No cached diagnostics: either sequential mode or cache miss in parallel mode
                # Compute all instance-level properties from scratch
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
                print(f"  delta_max={delta_max}, tau={tau:.4f}")

            allowed_vars = list(range(n_vars))
            throughput_by_k_frac = {
                k_frac: compute_theoretical_replica_multiplier(
                    degrees=degrees_list, k_fraction=k_frac
                )
                for k_frac in k_fractions
            }

            for beta in betas:
                cache_key = (inst.label, round(beta, 10))
                if cache_key in contexts_cache:
                    _, cached_beta_diag = contexts_cache[cache_key]
                    alpha_bar = cached_beta_diag["alpha_bar"]
                else:
                    alpha_bar = compute_dobrushin_proxy(B, beta)
                print(f"\n  β={beta:.1f}, α_bar={alpha_bar:.3f}")

                # Get or collect contexts
                # Track whether we already have serialized bytes to avoid round-trip
                contexts_bytes_for_workers: bytes | None = None
                if cache_key in contexts_cache:
                    contexts_bytes_for_workers, _ = contexts_cache[cache_key]
                    buffer = io.BytesIO(contexts_bytes_for_workers)
                    contexts = torch.load(buffer, weights_only=True)
                    contexts = [c.to(device) for c in contexts]
                    print(f"  Using {len(contexts)} cached contexts")
                else:
                    # Sequential fallback - collect fresh contexts
                    # This path requires model, init_state, n_colors, one_hot to be set
                    assert model is not None, "Model required for sequential context collection"
                    assert init_state is not None, "init_state required for sequential context collection"
                    assert n_colors is not None, "n_colors required for sequential context collection"
                    assert one_hot is not None, "one_hot required for sequential context collection"

                    context_key_str = f"{inst.label}|{beta:.10f}"
                    context_seed = int(hashlib.sha256(context_key_str.encode()).hexdigest()[:8], 16)
                    torch.manual_seed(context_seed)
                    np.random.seed(context_seed)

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

                # Build task list for all (mode, k_frac, seed) combinations
                tasks: list[_AblationTask] = []
                task_id = 0
                for mode in modes:
                    with_replacement, minibatch_sharing, repl_mode, mb_mode = parse_mode(mode)

                    for k_frac in k_fractions:
                        throughput = throughput_by_k_frac[k_frac]

                        for seed_idx in range(n_seeds):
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

                            run_seed = _compute_deterministic_seed(seed_idx, beta, mode)

                            tasks.append(
                                _AblationTask(
                                    instance_label=inst.label,
                                    domain=inst.domain,
                                    n=inst.n,
                                    inst_params=tuple(inst.params.items()),
                                    beta=beta,
                                    k_fraction=k_frac,
                                    seed_idx=seed_idx,
                                    run_seed=run_seed,
                                    delta_max=delta_max,
                                    alpha_bar=alpha_bar,
                                    tau=tau,
                                    degrees_list=tuple(degrees_list),
                                    replica_multiplier=throughput.replica_multiplier,
                                    constraint_savings_ratio=throughput.constraint_savings_ratio,
                                    throughput_gain_percent=throughput.throughput_gain_percent,
                                    n_minibatches=n_minibatches,
                                    n_contexts=n_contexts,
                                    n_vars_per_context=n_vars_per_context,
                                    with_replacement=with_replacement,
                                    minibatch_sharing=minibatch_sharing,
                                    replacement_mode=repl_mode,
                                    minibatch_mode=mb_mode,
                                    task_id=task_id,
                                )
                            )
                            task_id += 1

                if not tasks:
                    n_expected = len(modes) * len(k_fractions) * n_seeds
                    print(f"  All {n_expected} configs already completed")
                    continue

                print(f"  Processing {len(tasks)} tasks ({skipped} skipped so far)")

                # Execute tasks (parallel or sequential)
                if executor is not None:
                    # Use cached serialized bytes if available, otherwise serialize
                    if contexts_bytes_for_workers is None:
                        contexts_cpu = [c.cpu() for c in contexts]
                        buffer = io.BytesIO()
                        torch.save(contexts_cpu, buffer, _use_new_zipfile_serialization=True)
                        contexts_bytes_for_workers = buffer.getvalue()

                    # Parallel execution
                    n_tasks_for_beta = len(tasks)
                    run_id = make_run_id()
                    try:
                        for task, result, err in executor.map(
                            _ablation_worker_safe,
                            tasks,
                            itertools.repeat(contexts_bytes_for_workers),
                            itertools.repeat(device),
                            itertools.repeat(output_path),
                            itertools.repeat(run_id),
                            chunksize=4,
                        ):
                            if err is None and result is not None:
                                results.append(result)
                                completed += 1
                                _print_progress(
                                    completed,
                                    total_configs,
                                    task.instance_label,
                                    task.beta,
                                    task.k_fraction,
                                    task.seed_idx,
                                    f"{task.replacement_mode}_{task.minibatch_mode}",
                                    result.eps_loc_mean,
                                    t_start,
                                )
                            else:
                                failed_count += 1
                                print(
                                    f"ERROR: Task {task.instance_label} "
                                    f"mode={task.replacement_mode}_{task.minibatch_mode} "
                                    f"k={task.k_fraction} seed={task.seed_idx}: {err}"
                                )
                    except KeyboardInterrupt:
                        executor.shutdown(wait=False, cancel_futures=True)
                        executor.shutdown(wait=True)
                        lines_merged = merge_task_files(
                            output_path, n_tasks=n_tasks_for_beta, run_id=run_id
                        )
                        log(f"  Merged {lines_merged} results from temp files (interrupt)")
                        raise
                    else:
                        # Merge temp files into final output
                        lines_merged = merge_task_files(
                            output_path, n_tasks=n_tasks_for_beta, run_id=run_id
                        )
                        log(f"  Merged {lines_merged} results from temp files")
                else:
                    # Sequential execution (original behavior)
                    for task in tasks:
                        torch.manual_seed(task.run_seed)
                        np.random.seed(task.run_seed)

                        eps_results = compute_eps_loc_for_config(
                            model=model,
                            contexts=contexts,
                            beta=task.beta,
                            k_fraction=task.k_fraction,
                            n_minibatches=task.n_minibatches,
                            n_vars_per_context=task.n_vars_per_context,
                            allowed_vars=allowed_vars,
                            degrees_list=degrees_list,
                            seed=task.run_seed,
                            with_replacement=task.with_replacement,
                            minibatch_sharing=task.minibatch_sharing,
                        )

                        result = EpsLocRunResult(
                            instance_label=task.instance_label,
                            domain=task.domain,
                            n=task.n,
                            beta=task.beta,
                            k_fraction=task.k_fraction,
                            seed=task.seed_idx,
                            eps_loc_mean=eps_results["eps_loc_mean"],
                            eps_loc_std=eps_results["eps_loc_std"],
                            eps_loc_p95=eps_results["eps_loc_p95"],
                            eps_loc_max=eps_results["eps_loc_max"],
                            sigma_i2_mean=eps_results["sigma_i2_mean"],
                            sigma_i2_max=eps_results["sigma_i2_max"],
                            delta_max=task.delta_max,
                            alpha_bar=task.alpha_bar,
                            tau=task.tau,
                            n_contexts=task.n_contexts,
                            n_variables_per_context=task.n_vars_per_context,
                            n_minibatches=task.n_minibatches,
                            replica_multiplier=task.replica_multiplier,
                            constraint_savings_ratio=task.constraint_savings_ratio,
                            throughput_gain_percent=task.throughput_gain_percent,
                            replacement_mode=task.replacement_mode,
                            minibatch_mode=task.minibatch_mode,
                        )

                        _append_jsonl(result, output_path)
                        results.append(result)

                        completed += 1
                        _print_progress(
                            completed,
                            total_configs,
                            task.instance_label,
                            task.beta,
                            task.k_fraction,
                            task.seed_idx,
                            f"{task.replacement_mode}_{task.minibatch_mode}",
                            eps_results["eps_loc_mean"],
                            t_start,
                        )

    except KeyboardInterrupt:
        print("\n  Interrupted! Shutting down workers gracefully...")
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    print(f"\n{'='*60}")
    print("Ablation experiments complete!")
    print(f"  Total: {completed}, New: {len(results)}, Skipped: {skipped}")
    if failed_count > 0:
        print(f"  Failed: {failed_count}")
    print(f"  Output: {output_path}")
    print(f"{'='*60}")

    return results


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
    pct = 100 * current / total if total > 0 else 0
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
    # Run with defaults (all 5 instances, all 4 modes)
    PYTHONPATH=. python -m final.evaluation.run_ablations --device cuda

    # Run specific modes only
    PYTHONPATH=. python -m final.evaluation.run_ablations \\
        --modes wor_shared wr_shared

    # Parallel execution with 4 workers
    PYTHONPATH=. python -m final.evaluation.run_ablations --n-workers 4 --device cuda

    # Dry run
    PYTHONPATH=. python -m final.evaluation.run_ablations --dry-run
""",
    )

    # Instance selection
    parser.add_argument(
        "--instances",
        nargs="+",
        default=list(EPSLOC_INSTANCES.keys()),
        choices=list(EPSLOC_INSTANCES.keys()),
        help=f"Instances to run ablations on. Default: all {len(EPSLOC_INSTANCES)} instances",
    )

    # Beta selection
    parser.add_argument(
        "--betas",
        nargs="+",
        type=float,
        default=ABLATION_BETAS,
        help=f"Beta values for ablation. Default: {ABLATION_BETAS}",
    )

    # k/delta fractions
    parser.add_argument(
        "--k-fractions",
        nargs="+",
        type=float,
        default=ABLATION_K_FRACTIONS,
        help=f"k/delta fractions to test. Default: {ABLATION_K_FRACTIONS}",
    )

    # Ablation modes
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(ABLATION_MODES.keys()),
        default=list(ABLATION_MODES.keys()),
        help=f"Ablation mode combinations to run. Default: all {len(ABLATION_MODES)} modes",
    )

    # Monte Carlo parameters
    parser.add_argument(
        "--n-minibatches",
        type=int,
        default=DEFAULT_N_MINIBATCHES,
        help=f"Monte Carlo samples for P̃_i. Default: {DEFAULT_N_MINIBATCHES}",
    )
    parser.add_argument(
        "--n-contexts",
        type=int,
        default=DEFAULT_N_CONTEXTS,
        help=f"Reference contexts from Gibbs chain. Default: {DEFAULT_N_CONTEXTS}",
    )
    parser.add_argument(
        "--n-vars-per-context",
        type=int,
        default=DEFAULT_N_VARS_PER_CONTEXT,
        help=f"Variables to sample per context. Default: {DEFAULT_N_VARS_PER_CONTEXT}",
    )
    # Shared arguments from cli_common
    add_seeds_arg(parser, default=25)

    # Gibbs chain parameters (script-specific)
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

    # Shared arguments from cli_common
    add_output_args(parser, default_file="ablations_raw.jsonl")
    add_device_args(parser)

    # Execution control (script-specific)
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
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Only summarize existing results (no new runs)",
    )

    # Parallelization arguments
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        metavar="N",
        help="Number of parallel workers. Default: 1 (sequential)",
    )
    parser.add_argument(
        "--no-parallel-context-collection",
        action="store_true",
        help="Disable parallel context collection (collect sequentially per beta)",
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
        * args.seeds
    )

    print("=" * 60)
    print("ABLATION EXPERIMENTS")
    print("=" * 60)
    print(f"Instances: {args.instances}")
    print(f"Betas: {args.betas}")
    print(f"k/Δ fractions: {args.k_fractions}")
    print(f"Modes: {args.modes}")
    print(f"Seeds: {args.seeds}")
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

    if args.summarize_only:
        if not output_path.exists():
            print(f"ERROR: Output file not found: {output_path}")
            return 1
        # Load and print summary
        from final.evaluation.eps_loc_runner import load_eps_loc_results

        results = load_eps_loc_results(output_path)
        print(f"\nLoaded {len(results)} results from {output_path}")

        if results:
            # Group by mode and print stats
            import pandas as pd

            df = pd.DataFrame([vars(r) for r in results])
            print("\nAblation Summary by Mode:")
            print("-" * 60)
            if "replacement_mode" in df.columns and "minibatch_mode" in df.columns:
                summary = (
                    df.groupby(["replacement_mode", "minibatch_mode"])
                    .agg(
                        mean_eps_loc=("eps_loc_mean", "mean"),
                        std_eps_loc=("eps_loc_mean", "std"),
                        n_configs=("seed", "count"),
                    )
                    .reset_index()
                )
                print(summary.to_string(index=False))
            else:
                # Fallback for simpler result format
                print(f"Total results: {len(results)}")
                print(f"Mean eps_loc: {df['eps_loc_mean'].mean():.4f}")
                print(f"Std eps_loc: {df['eps_loc_mean'].std():.4f}")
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
        n_seeds=args.seeds,
        skip_completed=not args.no_skip_completed,
        n_workers=args.n_workers,
        parallel_context_collection=not args.no_parallel_context_collection,
    )

    print(f"\nCompleted {len(results)} new configurations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
