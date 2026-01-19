"""MC integration sensitivity experiment runner.

This module implements experiments to quantify how sensitive epsilon_loc is
to the Monte Carlo sample size R (n_minibatches). The key insight is that we
cache contexts ONCE per (instance, beta) and recompute epsilon_loc for all
R values using the SAME cached contexts, isolating MC error from context
selection variance.

Addresses reviewer question: "Is R=100 enough? How large is the MC error in P̃_i?"
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import multiprocessing as mp
import time
import traceback
from collections.abc import Callable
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
from shared.theory_metrics import (
    compute_dobrushin_proxy,
    compute_integrated_conditional_distortion_tensors,
)

from .eps_loc_runner import collect_reference_contexts
from .annealing_config import ANNEALING_INSTANCES, InstanceConfig
from .mc_sensitivity_config import (
    DEFAULT_MC_SENS_EPS_LOC_SEEDS,
    DEFAULT_MC_SENS_K_FRACTIONS,
    DEFAULT_MC_SENS_N_BURNIN_SWEEPS,
    DEFAULT_MC_SENS_N_CONTEXTS,
    DEFAULT_MC_SENS_N_SPACING_SWEEPS,
    DEFAULT_MC_SENS_N_VARS_PER_CONTEXT,
    DEFAULT_R_VALUES,
    MCSensitivityRunResult,
)


# =============================================================================
# Context Caching
# =============================================================================


@dataclass(frozen=True)
class CachedContextBundle:
    """Cached contexts for a single (instance, beta) combination.

    These are generated ONCE and reused for all R values to isolate MC error.
    The cache_hash uniquely identifies this set of contexts.
    """

    instance_label: str
    beta: float
    contexts_bytes: bytes  # Serialized list of context tensors (torch.save format)
    cache_hash: str  # Hash for identification
    n_contexts: int
    seed: int  # Seed used to generate these contexts


def _compute_context_cache_seed(
    instance_label: str,
    beta: float,
    instance_seed: int | None = None,
) -> int:
    """Compute deterministic seed for context caching.

    Uses hashlib for cross-session reproducibility (Python's hash() is randomized).
    This ensures the same (instance, beta) always produces the same contexts.
    """
    if instance_seed is None:
        key = f"mc_sens_context|{instance_label}|{beta:.10f}"
    else:
        key = f"mc_sens_context|{instance_label}|{beta:.10f}|instance_seed={instance_seed}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _compute_context_cache_hash(
    instance_label: str,
    beta: float,
    seed: int,
    instance_seed: int | None = None,
) -> str:
    """Compute unique hash identifying a context cache.

    This hash is stored in results to verify that the same contexts were used
    for all R values in a comparison.
    """
    if instance_seed is None:
        key = f"cache|{instance_label}|{beta:.10f}|{seed}"
    else:
        key = f"cache|{instance_label}|{beta:.10f}|{seed}|instance_seed={instance_seed}"
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def cache_contexts_for_config(
    model: Any,
    init_state: torch.Tensor,
    instance_label: str,
    beta: float,
    n_contexts: int,
    n_burnin_sweeps: int,
    n_spacing_sweeps: int,
    n_vars: int,
    n_colors: int,
    one_hot: bool,
    device: str,
    seed: int,
    instance_seed: int | None = None,
) -> CachedContextBundle:
    """Generate and cache contexts for a single (instance, beta) pair.

    Uses deterministic seeding so the same contexts are generated for
    reproducibility. The cache_hash is computed from (instance_label, beta, seed)
    for identification in results.

    Returns:
        CachedContextBundle with serialized contexts and metadata.
    """
    # Set seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Collect reference contexts via exact Gibbs
    contexts = collect_reference_contexts(
        model=model,
        init_state=init_state,
        beta=beta,
        n_contexts=n_contexts,
        n_burnin_sweeps=n_burnin_sweeps,
        n_spacing_sweeps=n_spacing_sweeps,
        n_vars=n_vars,
        n_colors=n_colors,
        one_hot=one_hot,
        device=device,
    )

    # Serialize contexts for passing to workers
    contexts_cpu = [c.cpu() for c in contexts]
    buffer = io.BytesIO()
    torch.save(contexts_cpu, buffer, _use_new_zipfile_serialization=True)
    contexts_bytes = buffer.getvalue()

    cache_hash = _compute_context_cache_hash(
        instance_label,
        beta,
        seed,
        instance_seed=instance_seed,
    )

    return CachedContextBundle(
        instance_label=instance_label,
        beta=beta,
        contexts_bytes=contexts_bytes,
        cache_hash=cache_hash,
        n_contexts=len(contexts),
        seed=seed,
    )


# =============================================================================
# Parallelization Support
# =============================================================================


@dataclass(frozen=True)
class _MCSensitivityTask:
    """Immutable task definition for parallel MC sensitivity workers.

    Key difference from _EpsLocTask: includes context_cache_hash to verify
    that all R values for a (instance, beta) use the same cached contexts.
    """

    # Instance identification
    instance_label: str
    domain: str
    n: int
    inst_params: tuple[tuple[str, Any], ...]  # dict as frozen tuples for hashing

    # Task parameters
    beta: float
    k_fraction: float
    n_minibatches: int  # R value for this task
    seed: int  # Context cache seed
    eps_loc_seed: int  # Variable selection seed
    run_seed: int  # Pre-computed deterministic seed

    # Pre-computed instance diagnostics
    delta_max: int
    alpha_bar: float
    tau: float
    degrees_list: tuple[float, ...]

    # Context cache identifier
    context_cache_hash: str

    # MC parameters
    n_contexts: int
    n_vars_per_context: int
    task_id: int  # Per-task ID for temp file naming

    # Optional (default must come last)
    instance_seed: int | None = None  # Instance generation seed (E5 multi-instance)


def _compute_mc_sens_run_seed(eps_loc_seed: int, beta: float, r: int) -> int:
    """Collision-resistant deterministic seed for variable selection/minibatches.

    Regime-I mode can generate densely spaced betas, so we avoid int(beta*100).
    """
    key = f"mc_sens|eps_loc_seed={eps_loc_seed}|beta_hex={float(beta).hex()}|r={r}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _mc_sensitivity_worker(
    task: _MCSensitivityTask,
    contexts_bytes: bytes,
    device: str,
) -> MCSensitivityRunResult:
    """Worker function for parallel MC sensitivity execution.

    Each worker:
    1. Deserializes the cached contexts
    2. Creates its own model instance (required for multiprocessing)
    3. Sets deterministic seeds for variable selection
    4. Computes eps_loc using the cached contexts and the specific R value
    5. Returns result

    This isolates MC error because:
    - Same contexts used for all R values (via contexts_bytes)
    - Same variable indices selected (via eps_loc_seed in run_seed)
    - Only difference is n_minibatches (R) in compute_integrated_conditional_distortion
    """
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
    except Exception:
        pass

    # Deserialize contexts
    buffer = io.BytesIO(contexts_bytes)
    contexts = torch.load(buffer, weights_only=True)
    contexts = [c.to(device) for c in contexts]

    # Create fresh model (each worker needs own instance - models have mutable state)
    model, _, _, _, _, _ = create_model_and_state(
        domain=task.domain,
        n=task.n,
        n_particles=1,
        device=device,
        instance_seed=task.instance_seed,
        **dict(task.inst_params),
    )

    # Set deterministic seeds for reproducibility
    torch.manual_seed(task.run_seed)
    np.random.seed(task.run_seed)

    # Compute eps_loc for this task
    eps_results = _compute_eps_loc_with_r(
        model=model,
        contexts=contexts,
        beta=task.beta,
        k_fraction=task.k_fraction,
        n_minibatches=task.n_minibatches,
        n_vars_per_context=task.n_vars_per_context,
        degrees_list=list(task.degrees_list),
        seed=task.run_seed,
    )

    return MCSensitivityRunResult(
        instance_label=task.instance_label,
        domain=task.domain,
        n=task.n,
        beta=task.beta,
        k_fraction=task.k_fraction,
        n_minibatches=task.n_minibatches,
        seed=task.seed,
        eps_loc_seed=task.eps_loc_seed,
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
        context_cache_hash=task.context_cache_hash,
        instance_seed=task.instance_seed,
    )


def _mc_sensitivity_worker_safe(
    task: _MCSensitivityTask,
    contexts_bytes: bytes,
    device: str,
    output_path: Path,
    run_id: str,
) -> tuple[_MCSensitivityTask, MCSensitivityRunResult | None, str | None]:
    """Safe wrapper for executor.map() so one failure doesn't abort the whole run."""
    try:
        result = _mc_sensitivity_worker(task, contexts_bytes, device)
        append_to_task_file(result, output_path, task.task_id, run_id=run_id)
        return task, result, None
    except Exception:
        return task, None, traceback.format_exc()


def _compute_eps_loc_with_r(
    model: Any,
    contexts: list[torch.Tensor],
    beta: float,
    k_fraction: float,
    n_minibatches: int,
    n_vars_per_context: int,
    degrees_list: list[float],
    seed: int,
) -> dict[str, float]:
    """Compute epsilon_loc statistics for a specific R (n_minibatches) value.

    Similar to compute_eps_loc_for_config but tailored for MC sensitivity.
    The n_minibatches parameter is passed through to the core computation.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_vars = len(degrees_list)
    allowed_vars = list(range(n_vars))

    eps_values: list[torch.Tensor] = []
    sigma_values: list[torch.Tensor] = []

    with torch.inference_mode():
        for context in contexts:
            # Sample random variables for this context
            n_sample = min(n_vars_per_context, len(allowed_vars))
            sampled_vars = np.random.choice(allowed_vars, size=n_sample, replace=False)

            for var_idx in sampled_vars:
                delta_i = int(degrees_list[var_idx])

                # Skip variables with no incident constraints
                if delta_i == 0:
                    continue

                # Compute k from fraction
                if k_fraction >= 1.0:
                    k = delta_i  # Exact evaluation
                else:
                    k = max(1, int(k_fraction * delta_i))

                # Compute epsilon_loc with the specific n_minibatches (R)
                tv, sigma_i_sq = compute_integrated_conditional_distortion_tensors(
                    model=model,
                    state=context,
                    vertex_idx=var_idx,
                    beta=beta,
                    k=k,
                    with_replacement=False,
                    n_minibatches=n_minibatches,  # R value being tested
                    minibatch_sharing="shared",
                )
                eps_values.append(tv)
                sigma_values.append(sigma_i_sq)

    # Aggregate statistics
    if not eps_values:
        return {
            "eps_loc_mean": 0.0,
            "eps_loc_std": 0.0,
            "eps_loc_p95": 0.0,
            "eps_loc_max": 0.0,
            "sigma_i2_mean": 0.0,
            "sigma_i2_max": 0.0,
        }

    eps_arr = torch.stack(eps_values).double().cpu().numpy()
    sigma_arr = torch.stack(sigma_values).double().cpu().numpy()

    return {
        "eps_loc_mean": float(np.mean(eps_arr)),
        "eps_loc_std": float(np.std(eps_arr)),
        "eps_loc_p95": float(np.percentile(eps_arr, 95)),
        "eps_loc_max": float(np.max(eps_arr)),
        "sigma_i2_mean": float(np.mean(sigma_arr)),
        "sigma_i2_max": float(np.max(sigma_arr)),
    }


# =============================================================================
# File I/O
# =============================================================================


def _append_jsonl(result: MCSensitivityRunResult, path: Path) -> None:
    """Append result to JSONL file (sequential execution only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_dict()) + "\n")


def get_completed_mc_sens_configs(
    output_path: Path,
) -> set[tuple[str, int | None, float, float, int, int]]:
    """Load existing results and return set of completed configurations.

    Returns:
        Set of (instance_label, instance_seed, beta, k_fraction, n_minibatches, eps_loc_seed) tuples.
    """
    if not output_path.exists():
        return set()

    try:
        completed: set[tuple[str, int | None, float, float, int, int]] = set()
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                completed.add((
                    d["instance_label"],
                    d.get("instance_seed"),
                    round(d["beta"], 10),
                    round(d["k_fraction"], 6),
                    d["n_minibatches"],
                    d["eps_loc_seed"],
                ))
        return completed
    except Exception:
        return set()


def load_mc_sensitivity_results(filepath: Path) -> list[MCSensitivityRunResult]:
    """Load all results from JSONL file."""
    results = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                results.append(MCSensitivityRunResult(**d))
    return results


# =============================================================================
# Progress Tracking
# =============================================================================


def _print_progress(
    current: int,
    total: int,
    instance: str,
    beta: float,
    k_frac: float,
    r: int,
    eps_loc_seed: int,
    eps_mean: float,
    t_start: float,
) -> None:
    """Print progress with ETA."""
    elapsed = time.perf_counter() - t_start
    if current > 0:
        eta = elapsed * (total - current) / current
        eta_str = f"ETA: {eta / 60:.1f}m"
    else:
        eta_str = "ETA: --"

    pct = 100 * current / total if total > 0 else 0
    print(
        f"  [{current}/{total}] ({pct:.1f}%) {instance} "
        f"beta={beta:.2f} k={k_frac:.3f} R={r} seed={eps_loc_seed} "
        f"eps_mean={eps_mean:.4f} | {eta_str}",
        flush=True,
    )


# =============================================================================
# Main Runner
# =============================================================================


def run_mc_sensitivity_experiments(
    instances: list[str],
    betas: list[float] | None = None,
    k_fractions: list[float] | None = None,
    r_values: list[int] | None = None,
    device: str = "cpu",
    output_path: Path | None = None,
    n_contexts: int = DEFAULT_MC_SENS_N_CONTEXTS,
    n_vars_per_context: int = DEFAULT_MC_SENS_N_VARS_PER_CONTEXT,
    eps_loc_seeds: int = DEFAULT_MC_SENS_EPS_LOC_SEEDS,
    n_burnin_sweeps: int = DEFAULT_MC_SENS_N_BURNIN_SWEEPS,
    n_spacing_sweeps: int = DEFAULT_MC_SENS_N_SPACING_SWEEPS,
    progress_callback: Callable[[str], None] | None = None,
    skip_completed: bool = True,
    n_workers: int = 1,
) -> list[MCSensitivityRunResult]:
    """Run MC sensitivity experiments to measure R-dependence of eps_loc.

    Algorithm:
    1. For each instance:
       a. Create model and compute diagnostics
       b. For each beta:
          i. Generate and cache contexts ONCE using deterministic seed
          ii. Build task list: all (k_fraction, R, eps_loc_seed) combinations
              - All tasks share the SAME cached contexts
          iii. Execute tasks (parallel or sequential)
          iv. Write results to JSONL

    Parameters:
        instances: List of instance keys from ANNEALING_INSTANCES
        betas: List of beta values (required)
        k_fractions: List of k/Δ fractions to sweep (default: DEFAULT_MC_SENS_K_FRACTIONS)
        r_values: List of R (n_minibatches) values to test (default: DEFAULT_R_VALUES)
        device: PyTorch device ("cpu", "cuda", "mps")
        output_path: Path to JSONL output file (default: auto-generated)
        n_contexts: Number of reference contexts (cached)
        n_vars_per_context: Variables to sample per context
        eps_loc_seeds: Number of variable selection seeds
        n_burnin_sweeps: Burn-in sweeps for context collection
        n_spacing_sweeps: Spacing between contexts
        progress_callback: Optional callback for progress messages
        skip_completed: If True, skip configurations that already exist
        n_workers: Number of parallel workers (default: 1 for sequential)

    Returns:
        List of MCSensitivityRunResult for all newly computed configurations
    """
    # Set defaults
    if k_fractions is None:
        k_fractions = DEFAULT_MC_SENS_K_FRACTIONS
    if r_values is None:
        r_values = DEFAULT_R_VALUES
    if output_path is None:
        output_path = Path("results/final_annealing/eps_loc_mc_sensitivity_raw.jsonl")

    # Validate instance keys (use same instances as annealing)
    unknown = set(instances) - set(ANNEALING_INSTANCES.keys())
    if unknown:
        raise ValueError(
            f"Unknown instance keys: {unknown}. "
            f"Available: {list(ANNEALING_INSTANCES.keys())}"
        )

    # Require betas to be specified (no per-instance defaults)
    if betas is None:
        raise ValueError("betas must be specified for mc_sensitivity mode")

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

    def log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    # Load completed configurations for deduplication
    completed_configs: set[tuple[str, int | None, float, float, int, int]] = set()
    if skip_completed:
        completed_configs = get_completed_mc_sens_configs(output_path)
        if completed_configs:
            log(f"Found {len(completed_configs)} already-completed configurations")

    # Compute total configurations
    total_configs = len(configs) * len(betas) * len(k_fractions) * len(r_values) * eps_loc_seeds

    log(f"\nTotal configurations: {total_configs}")
    log(f"R values to test: {r_values}")
    log(f"k fractions: {k_fractions}")

    results: list[MCSensitivityRunResult] = []
    completed = 0
    skipped = 0
    t_start = time.perf_counter()

    # Create executor once (hoist outside loops to avoid overhead)
    executor = None
    if n_workers > 1:
        mp_context = mp.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_context)

    try:
        for inst_key, inst in zip(instances, configs):
            log(f"\n{'='*60}")
            log(f"Instance: {inst.label} (domain={inst.domain}, n={inst.n})")
            log(f"{'='*60}")

            # Create model and compute diagnostics
            model, init_state, degrees, n_vars, n_colors, one_hot = create_model_and_state(
                domain=inst.domain,
                n=inst.n,
                n_particles=1,
                device=device,
                instance_seed=inst.instance_seed,
                **inst.params,
            )

            delta_max = int(degrees.max().item()) if degrees.numel() > 0 else 0
            tau = get_tau(
                inst.domain,
                inst.n,
                instance_seed=inst.instance_seed,
                **inst.params,
            )
            B = model.compute_constraint_overlap_matrix()
            degrees_list = degrees.cpu().tolist()

            log(f"  delta_max={delta_max}, tau={tau:.4f}")

            for beta in betas:
                alpha_bar = compute_dobrushin_proxy(B, beta)
                log(f"\n  beta={beta:.4f}, alpha_bar={alpha_bar:.3f}")

                # Step 1: Cache contexts ONCE for this (instance, beta)
                context_seed = _compute_context_cache_seed(
                    inst.label,
                    beta,
                    instance_seed=inst.instance_seed,
                )
                log(f"  Caching {n_contexts} contexts (seed={context_seed})...")

                context_bundle = cache_contexts_for_config(
                    model=model,
                    init_state=init_state,
                    instance_label=inst.label,
                    beta=beta,
                    instance_seed=inst.instance_seed,
                    n_contexts=n_contexts,
                    n_burnin_sweeps=n_burnin_sweeps,
                    n_spacing_sweeps=n_spacing_sweeps,
                    n_vars=n_vars,
                    n_colors=n_colors,
                    one_hot=one_hot,
                    device=device,
                    seed=context_seed,
                )
                log(f"  Cached {context_bundle.n_contexts} contexts (hash={context_bundle.cache_hash})")

                # Step 2: Build task list for all (k_fraction, R, eps_loc_seed) combinations
                tasks: list[_MCSensitivityTask] = []
                task_id = 0
                for k_frac in k_fractions:
                    for r in r_values:
                        for eps_loc_seed in range(eps_loc_seeds):
                            config_key = (
                                inst.label,
                                inst.instance_seed,
                                round(beta, 10),
                                round(k_frac, 6),
                                r,
                                eps_loc_seed,
                            )
                            if config_key in completed_configs:
                                skipped += 1
                                completed += 1
                                continue

                            run_seed = _compute_mc_sens_run_seed(eps_loc_seed, beta, r)

                            tasks.append(
                                _MCSensitivityTask(
                                    instance_label=inst.label,
                                    domain=inst.domain,
                                    n=inst.n,
                                    inst_params=tuple(inst.params.items()),
                                    instance_seed=inst.instance_seed,
                                    beta=beta,
                                    k_fraction=k_frac,
                                    n_minibatches=r,
                                    seed=context_seed,
                                    eps_loc_seed=eps_loc_seed,
                                    run_seed=run_seed,
                                    delta_max=delta_max,
                                    alpha_bar=alpha_bar,
                                    tau=tau,
                                    degrees_list=tuple(degrees_list),
                                    context_cache_hash=context_bundle.cache_hash,
                                    n_contexts=context_bundle.n_contexts,
                                    n_vars_per_context=n_vars_per_context,
                                    task_id=task_id,
                                )
                            )
                            task_id += 1

                if not tasks:
                    log(f"  All configs already completed ({skipped} skipped)")
                    continue

                log(f"  Processing {len(tasks)} tasks ({skipped} already completed)")

                # Step 3: Execute tasks
                if executor is not None:
                    # Parallel execution
                    n_tasks_for_beta = len(tasks)
                    run_id = make_run_id()
                    chunksize = 4
                    try:
                        for task, result, err in executor.map(
                            _mc_sensitivity_worker_safe,
                            tasks,
                            itertools.repeat(context_bundle.contexts_bytes),
                            itertools.repeat(device),
                            itertools.repeat(output_path),
                            itertools.repeat(run_id),
                            chunksize=chunksize,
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
                                    task.n_minibatches,
                                    task.eps_loc_seed,
                                    result.eps_loc_mean,
                                    t_start,
                                )
                            else:
                                log(
                                    f"ERROR: {task.instance_label} k={task.k_fraction} "
                                    f"R={task.n_minibatches}: {err}"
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
                    # Sequential execution
                    # Deserialize contexts once for this (instance, beta)
                    buffer = io.BytesIO(context_bundle.contexts_bytes)
                    contexts = torch.load(buffer, weights_only=True)
                    contexts = [c.to(device) for c in contexts]

                    for task in tasks:
                        torch.manual_seed(task.run_seed)
                        np.random.seed(task.run_seed)

                        eps_results = _compute_eps_loc_with_r(
                            model=model,
                            contexts=contexts,
                            beta=task.beta,
                            k_fraction=task.k_fraction,
                            n_minibatches=task.n_minibatches,
                            n_vars_per_context=task.n_vars_per_context,
                            degrees_list=degrees_list,
                            seed=task.run_seed,
                        )

                        result = MCSensitivityRunResult(
                            instance_label=task.instance_label,
                            domain=task.domain,
                            n=task.n,
                            beta=task.beta,
                            k_fraction=task.k_fraction,
                            n_minibatches=task.n_minibatches,
                            seed=task.seed,
                            eps_loc_seed=task.eps_loc_seed,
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
                            context_cache_hash=task.context_cache_hash,
                            instance_seed=task.instance_seed,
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
                            task.n_minibatches,
                            task.eps_loc_seed,
                            eps_results["eps_loc_mean"],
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

    elapsed = time.perf_counter() - t_start
    log(f"\n{'='*60}")
    log(f"Complete! {len(results)} results in {elapsed/60:.1f} minutes")
    log(f"Output: {output_path}")

    return results


def print_mc_sensitivity_summary(results: list[MCSensitivityRunResult]) -> None:
    """Print summary of MC sensitivity results."""
    if not results:
        print("No results to summarize")
        return

    # Group by R value
    by_r: dict[int, list[MCSensitivityRunResult]] = {}
    for r in results:
        if r.n_minibatches not in by_r:
            by_r[r.n_minibatches] = []
        by_r[r.n_minibatches].append(r)

    print("\nMC Sensitivity Summary")
    print("=" * 60)
    print(f"{'R':>6} | {'n_results':>10} | {'eps_p95_mean':>12} | {'eps_p95_std':>12}")
    print("-" * 60)

    for r in sorted(by_r.keys()):
        r_results = by_r[r]
        eps_p95_values = [x.eps_loc_p95 for x in r_results]
        mean_p95 = np.mean(eps_p95_values)
        std_p95 = np.std(eps_p95_values)
        print(f"{r:>6} | {len(r_results):>10} | {mean_p95:>12.4f} | {std_p95:>12.4f}")

    print("=" * 60)
