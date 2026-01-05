"""Epsilon_loc experiment runner for H1/H2 validation.

This module implements the core computation logic for measuring local
conditional distortion ε_loc(i; x_{-i}) = ||P̃_i - P_i||_TV.

The metric validates two hypotheses from the paper:
- H1: ᾱ(β) < 1 predicts when SCS preserves sampling fidelity
- H2: Redundancy proxies (σ_i²) predict how quickly fidelity improves with k
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import multiprocessing as mp
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from final.domains import create_model_and_state, get_tau
from shared.theory_metrics import (
    compute_dobrushin_proxy,
    compute_integrated_conditional_distortion_tensors,
    compute_theoretical_replica_multiplier,
)

from .eps_loc_config import (
    DEFAULT_N_BURNIN_SWEEPS,
    DEFAULT_N_CONTEXTS,
    DEFAULT_N_MINIBATCHES,
    DEFAULT_N_SEEDS,
    DEFAULT_N_SPACING_SWEEPS,
    DEFAULT_N_VARS_PER_CONTEXT,
    EPSLOC_INSTANCES,
    EpsLocInstanceConfig,
    EpsLocRunResult,
)


# =============================================================================
# Parallelization Support
# =============================================================================


def _compute_deterministic_seed(
    seed_idx: int,
    beta: float,
) -> int:
    """Compute reproducible seed from task identity using counter-based approach.

    Uses the original counter-based seeding strategy for backwards compatibility:
    seed = seed_idx * 10000 + int(beta * 100)

    This ensures the same (seed_idx, beta) always produces the same random seed,
    regardless of parallelization order.
    """
    return seed_idx * 10000 + int(beta * 100)


@dataclass(frozen=True)
class _EpsLocTask:
    """Immutable task definition for parallel workers."""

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


def get_completed_configs(output_path: Path) -> set[tuple[str, float, float, int]]:
    """Load existing results and return set of completed configurations.

    This function supports deduplication by identifying (instance_label, beta,
    k_fraction, seed) tuples that have already been computed.

    Args:
        output_path: Path to JSONL results file

    Returns:
        Set of (instance_label, beta, k_fraction, seed) tuples for completed configs.
        Returns empty set if file doesn't exist.
    """
    if not output_path.exists():
        return set()

    try:
        completed: set[tuple[str, float, float, int]] = set()
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                r = EpsLocRunResult(**d)
                completed.add(
                    (r.instance_label, round(r.beta, 10), round(r.k_fraction, 6), r.seed)
                )
        return completed
    except Exception:
        # If file is corrupted or unreadable, return empty set
        return set()


def run_eps_loc_experiments(
    instances: list[str],
    betas: list[float],
    k_fractions: list[float],
    device: str,
    output_path: Path,
    n_minibatches: int = DEFAULT_N_MINIBATCHES,
    n_contexts: int = DEFAULT_N_CONTEXTS,
    n_vars_per_context: int = DEFAULT_N_VARS_PER_CONTEXT,
    n_burnin_sweeps: int = DEFAULT_N_BURNIN_SWEEPS,
    n_spacing_sweeps: int = DEFAULT_N_SPACING_SWEEPS,
    n_seeds: int = DEFAULT_N_SEEDS,
    progress_callback: Callable[[str], None] | None = None,
    skip_completed: bool = True,
    instance_betas: dict[str, list[float]] | None = None,
    n_workers: int = 1,
) -> list[EpsLocRunResult]:
    """Run full epsilon_loc experiment for H1/H2 validation.

    Algorithm:
    1. For each instance:
       a. Create model and initial state
       b. Compute diagnostics (delta_max, B matrix, tau)
       c. For each beta (from instance_betas if provided, else global betas):
          i. Collect n_contexts reference states via exact Gibbs
          ii. For each k_fraction:
              - For each seed:
                  - Skip if already completed (when skip_completed=True)
                  - For each context, sample n_vars_per_context variables
                  - For each (context, var_idx):
                      k = max(1, int(k_fraction * delta_i))
                      eps = compute_integrated_conditional_distortion(...)
                  - Aggregate: mean, std, p95, max
                  - Record EpsLocRunResult with alpha_bar(beta)

    Parameters:
        instances: List of instance keys from EPSLOC_INSTANCES
        betas: List of beta values to evaluate (used when instance_betas is None)
        k_fractions: List of k/Δ fractions to sweep
        device: PyTorch device ("cpu", "cuda", "mps")
        output_path: Path to JSONL output file
        n_minibatches: R - Monte Carlo samples for P̃_i
        n_contexts: Number of reference contexts from Gibbs chain
        n_vars_per_context: Variables to sample per context
        n_burnin_sweeps: Burn-in sweeps before collecting contexts
        n_spacing_sweeps: Sweeps between context samples
        n_seeds: Number of random seeds for statistical significance
        progress_callback: Optional callback for progress messages
        skip_completed: If True, skip configurations that already exist in output_path.
            This enables incremental runs without re-computing existing results.
        instance_betas: Optional dict mapping instance_key -> list of betas.
            When provided, uses per-instance beta values instead of global betas.
            Useful for Regime I testing where each instance needs different betas.
        n_workers: Number of parallel worker processes. Default 1 (sequential).
            When > 1, (k_fraction, seed) combinations are distributed across workers.

    Returns:
        List of EpsLocRunResult for all newly computed (instance, beta, k_fraction, seed) configs

    Raises:
        ValueError: If any instance key is not found in EPSLOC_INSTANCES.
    """
    # Validate instance keys
    unknown = set(instances) - set(EPSLOC_INSTANCES.keys())
    if unknown:
        raise ValueError(
            f"Unknown instance keys: {unknown}. "
            f"Available: {list(EPSLOC_INSTANCES.keys())}"
        )

    # Load completed configurations for deduplication
    completed_configs: set[tuple[str, float, float, int]] = set()
    if skip_completed:
        completed_configs = get_completed_configs(output_path)
        if completed_configs:
            print(f"Found {len(completed_configs)} already-completed configurations")

    configs = [EPSLOC_INSTANCES[k] for k in instances]

    # Compute total configs (considering per-instance betas)
    if instance_betas is not None:
        total_configs = sum(
            len(instance_betas.get(k, betas)) * len(k_fractions) * n_seeds
            for k in instances
        )
    else:
        total_configs = len(configs) * len(betas) * len(k_fractions) * n_seeds

    # Track cumulative progress (including previously completed configs)
    # 'completed' = total done (previous + this session), used for progress display
    # 'skipped' = configs skipped this session (subset of previous completions matching current params)
    completed = 0
    skipped = 0

    def log(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)
        else:
            print(msg)

    results: list[EpsLocRunResult] = []
    t_start = time.perf_counter()

    # Create output directory lazily on first write to preserve historical behavior
    jsonl_file = None

    def append_result(result: EpsLocRunResult) -> None:
        nonlocal jsonl_file
        if jsonl_file is None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            jsonl_file = open(output_path, "a", encoding="utf-8", buffering=1)
        jsonl_file.write(json.dumps(result.to_dict()) + "\n")
        # Flush to preserve incremental results on long runs / interrupts.
        jsonl_file.flush()

    # Create executor once for all iterations (Fix #1: hoist executor creation)
    # This avoids ~150ms overhead per (instance, beta) combination
    executor = None
    if n_workers > 1:
        mp_context = mp.get_context("fork")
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
                n_particles=1,  # Single chain for context collection
                device=device,
                **inst.params,
            )

            # Compute instance diagnostics
            delta_max = int(degrees.max().item()) if degrees.numel() > 0 else 0
            tau = get_tau(inst.domain, inst.n, **inst.params)
            B = model.compute_constraint_overlap_matrix()

            log(f"  delta_max={delta_max}, tau={tau:.4f}")

            # Use per-instance betas if provided, otherwise global betas
            inst_betas = (
                instance_betas.get(inst_key, betas)
                if instance_betas is not None
                else betas
            )

            # Pre-compute instance-level values (M1, M2 fixes: hoist before beta loop)
            allowed_vars = list(range(n_vars))
            degrees_list = degrees.cpu().tolist()
            throughput_by_k_frac = {
                k_frac: compute_theoretical_replica_multiplier(
                    degrees=degrees_list, k_fraction=k_frac
                )
                for k_frac in k_fractions
            }

            for beta in inst_betas:
                alpha_bar = compute_dobrushin_proxy(B, beta)
                log(f"\n  beta={beta:.6g}, alpha_bar={alpha_bar:.3f}")

                # Seed RNG before context collection for reproducibility
                # Use hashlib for deterministic seeding across Python sessions
                # (Python's built-in hash() is randomized by default)
                context_key = f"{inst.label}|{beta:.10f}"
                context_seed = int(hashlib.sha256(context_key.encode()).hexdigest()[:8], 16)
                torch.manual_seed(context_seed)
                np.random.seed(context_seed)

                # Collect reference contexts via exact Gibbs
                log(f"  Collecting {n_contexts} reference contexts...")
                contexts = collect_reference_contexts(
                    model=model,
                    init_state=init_state,  # Function clones internally (M2 fix)
                    beta=beta,
                    n_contexts=n_contexts,
                    n_burnin_sweeps=n_burnin_sweeps,
                    n_spacing_sweeps=n_spacing_sweeps,
                    n_vars=n_vars,
                    n_colors=n_colors,
                    one_hot=one_hot,
                    device=device,
                )
                log(f"  Collected {len(contexts)} contexts")

                # Build task list for non-completed (k_fraction, seed) combinations
                tasks: list[_EpsLocTask] = []
                for k_frac in k_fractions:
                    for seed_idx in range(n_seeds):
                        config_key = (
                            inst.label,
                            round(beta, 10),
                            round(k_frac, 6),
                            seed_idx,
                        )
                        if config_key in completed_configs:
                            skipped += 1
                            completed += 1  # Count toward progress (was done in previous run)
                            continue

                        # Use deterministic seed based on task identity (counter-based for backwards compatibility)
                        run_seed = _compute_deterministic_seed(seed_idx, beta)
                        throughput = throughput_by_k_frac[k_frac]

                        tasks.append(
                            _EpsLocTask(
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
                            )
                        )

                if not tasks:
                    log(f"  All {len(k_fractions) * n_seeds} configs already completed")
                    continue

                log(f"  Processing {len(tasks)} tasks ({skipped} skipped)")

                # Execute tasks (parallel or sequential)
                if executor is not None:
                    # Serialize contexts once for all workers
                    contexts_cpu = [c.cpu() for c in contexts]
                    buffer = io.BytesIO()
                    torch.save(contexts_cpu, buffer)
                    contexts_bytes = buffer.getvalue()

                    # Parallel execution using hoisted executor
                    # NOTE: Results are written as they complete for crash-safety (partial
                    # results preserved on interrupt). File order may differ from sequential
                    # mode, but values are deterministic. Analysis code should sort by
                    # (k_fraction, seed) columns if order matters.
                    futures = {
                        executor.submit(
                            _eps_loc_worker, task, contexts_bytes, device
                        ): task
                        for task in tasks
                    }
                    for future in as_completed(futures):
                        task = futures[future]
                        try:
                            result = future.result()
                            _append_result_locked(result, output_path)
                            results.append(result)
                            completed += 1
                            _print_progress(
                                completed,
                                total_configs,
                                task.instance_label,
                                task.beta,
                                task.k_fraction,
                                task.seed_idx,
                                result.eps_loc_mean,
                                t_start,
                            )
                        except Exception as e:
                            log(
                                f"ERROR: Task {task.instance_label} "
                                f"k={task.k_fraction} seed={task.seed_idx}: {e}"
                            )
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
                        )

                        # Save to JSONL (use locked version for consistency)
                        append_result(result)
                        results.append(result)

                        completed += 1
                        _print_progress(
                            completed,
                            total_configs,
                            task.instance_label,
                            task.beta,
                            task.k_fraction,
                            task.seed_idx,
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
        if jsonl_file is not None:
            jsonl_file.close()

    return results


def collect_reference_contexts(
    model: Any,
    init_state: torch.Tensor,
    beta: float,
    n_contexts: int,
    n_burnin_sweeps: int,
    n_spacing_sweeps: int,
    n_vars: int,
    n_colors: int,
    one_hot: bool,
    device: str,
) -> list[torch.Tensor]:
    """Run exact Gibbs chain to collect decorrelated reference contexts.

    Uses exact sampling (k=delta always) to get states from π_β.
    After burn-in, collects one state every n_spacing_sweeps sweeps.

    Parameters:
        model: Constraint model
        init_state: Initial state tensor [1, state_dim]
        beta: Inverse temperature
        n_contexts: Number of contexts to collect
        n_burnin_sweeps: Burn-in sweeps before collecting
        n_spacing_sweeps: Sweeps between context samples
        n_vars: Number of Potts variables
        n_colors: Domain size per variable
        one_hot: Whether state is one-hot encoded
        device: PyTorch device

    Returns:
        List of state tensors, each of shape [1, state_dim]
    """
    state = init_state.clone()
    contexts: list[torch.Tensor] = []

    # Pre-allocate tensors used in inner loop (C3 fix)
    device_obj = torch.device(device)
    batch_indices = torch.arange(init_state.size(0), device=device_obj)

    # Ensure exact evaluation mode
    model.reset_sampling()

    # First context collected at sweep (n_burnin_sweeps + n_spacing_sweeps),
    # then every n_spacing_sweeps thereafter. This ensures proper spacing
    # between burn-in and first context.
    # +1 because we collect at the END of spacing periods (at the sweep number itself)
    total_sweeps = n_burnin_sweeps + n_contexts * n_spacing_sweeps + 1

    for sweep in range(total_sweeps):
        # Run one Gibbs sweep with exact evaluation
        perm = torch.randperm(n_vars, device="cpu").numpy()

        for var_idx in perm:
            # Always exact: reset_sampling keeps model in exact mode
            local_e = model.compute_local_energy(state, var_idx)

            if one_hot:
                _gibbs_sample_onehot(local_e, beta, state, var_idx, n_colors, batch_indices)
            else:
                _gibbs_sample_binary(local_e, beta, state, var_idx)

        # Collect after burn-in + initial spacing, then every n_spacing_sweeps
        # This ensures spacing before the first context, not just between contexts
        if sweep >= n_burnin_sweeps + n_spacing_sweeps:
            sweeps_since_start = sweep - n_burnin_sweeps - n_spacing_sweeps
            if sweeps_since_start % n_spacing_sweeps == 0:
                contexts.append(state.clone())
                if len(contexts) >= n_contexts:
                    break

    return contexts


def _gibbs_sample_onehot(
    local_e: torch.Tensor,
    beta: float,
    state: torch.Tensor,
    var_idx: int,
    n_colors: int,
    batch_indices: torch.Tensor,
) -> None:
    """Gibbs sample for one-hot encoded variables."""
    start = var_idx * n_colors
    probs = torch.softmax(-beta * local_e, dim=1)
    # Clamp for numerical stability at high beta (prevents NaN from underflow)
    probs = probs.clamp(min=1e-10)
    # Note: softmax guarantees sum=1, multinomial auto-normalizes (M6 fix)
    sampled = torch.multinomial(probs, 1).squeeze(-1)

    # Reset one-hot block and set new value
    state[:, start : start + n_colors] = 0.0
    state[batch_indices, start + sampled] = 1.0


def _gibbs_sample_binary(
    local_e: torch.Tensor,
    beta: float,
    state: torch.Tensor,
    var_idx: int,
) -> None:
    """Gibbs sample for binary variables."""
    probs = torch.softmax(-beta * local_e, dim=1)
    # Clamp for numerical stability at high beta (prevents NaN from underflow)
    probs = probs.clamp(min=1e-10)
    # Note: softmax guarantees sum=1, multinomial auto-normalizes (M6 fix)
    sampled = torch.multinomial(probs, 1).squeeze(-1)
    state[:, var_idx] = sampled.float()


def compute_eps_loc_for_config(
    model: Any,
    contexts: list[torch.Tensor],
    beta: float,
    k_fraction: float,
    n_minibatches: int,
    n_vars_per_context: int,
    allowed_vars: list[int],
    degrees_list: list[float],
    seed: int = 42,
    with_replacement: bool = False,
    minibatch_sharing: str = "shared",
) -> dict[str, float]:
    """Compute epsilon_loc statistics for a (beta, k_fraction) configuration.

    For each (context, sampled_var):
        delta_i = degrees_list[var]
        k = max(1, int(k_fraction * delta_i))
        eps = compute_integrated_conditional_distortion(...)
    Returns aggregated statistics.

    Parameters:
        model: Constraint model
        contexts: List of reference state tensors
        beta: Inverse temperature
        k_fraction: k/Δ ratio (0 < k_fraction <= 1)
        n_minibatches: R - Monte Carlo samples for P̃_i
        n_vars_per_context: Variables to sample per context
        allowed_vars: List of valid variable indices
        degrees_list: Variable degrees as list
        seed: Random seed
        with_replacement: If True, sample minibatches with replacement (matches theory).
            If False (default), sample without replacement (often tighter variance).
        minibatch_sharing: "shared" (default) uses one minibatch for all candidates,
            "per_candidate" samples fresh minibatch per candidate (more expensive).

    Returns:
        Dict with eps_loc_mean, eps_loc_std, eps_loc_p95, eps_loc_max,
        sigma_i2_mean, sigma_i2_max
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    eps_values: list[torch.Tensor] = []
    sigma_values: list[torch.Tensor] = []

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

            # Compute epsilon_loc
            tv, sigma_i_sq = compute_integrated_conditional_distortion_tensors(
                model=model,
                state=context,
                vertex_idx=var_idx,
                beta=beta,
                k=k,
                with_replacement=with_replacement,
                n_minibatches=n_minibatches,
                minibatch_sharing=minibatch_sharing,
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


def _eps_loc_worker(
    task: _EpsLocTask,
    contexts_bytes: bytes,
    device: str,
) -> EpsLocRunResult:
    """Worker function for parallel execution.

    Each worker creates its own model instance to avoid shared state issues.
    Contexts are deserialized from bytes (torch.save format).
    """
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

    # Compute eps_loc for this task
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
    )


def _append_result_locked(result: EpsLocRunResult, path: Path) -> None:
    """Append result to JSONL with file locking for multi-process safety.

    Uses fcntl.flock() for advisory locking (POSIX systems).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(json.dumps(result.to_dict()) + "\n")
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _append_jsonl(result: EpsLocRunResult, path: Path) -> None:
    """Append result to JSONL file (streaming writes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_dict()) + "\n")


def load_eps_loc_results(filepath: Path) -> list[EpsLocRunResult]:
    """Load all results from JSONL file.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    results = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                results.append(EpsLocRunResult(**d))
    return results


def _print_progress(
    current: int,
    total: int,
    instance_label: str,
    beta: float,
    k_fraction: float,
    seed: int,
    eps_mean: float,
    start_time: float,
) -> None:
    """Display formatted progress update."""
    pct = 100 * current / total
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
        f"{instance_label} β={beta:.6g} k/Δ={k_fraction:.2f} seed={seed} | "
        f"ε_loc={eps_mean:.4f} | "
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


def print_eps_loc_summary(results: list[EpsLocRunResult]) -> None:
    """Print summary statistics for epsilon_loc results.

    Aggregates over seeds for each (instance, beta, k_fraction) combination.
    """
    if not results:
        print("No results to summarize.")
        return

    print("\n" + "=" * 80)
    print("EPSILON_LOC EXPERIMENT SUMMARY (H1/H2 Validation)")
    print("=" * 80)

    # Aggregate results by (instance, beta, k_fraction) - averaging over seeds
    aggregated: dict[tuple[str, float, float], list[EpsLocRunResult]] = {}
    for r in results:
        key = (r.instance_label, r.beta, r.k_fraction)
        if key not in aggregated:
            aggregated[key] = []
        aggregated[key].append(r)

    # Header
    n_seeds = len(next(iter(aggregated.values()))) if aggregated else 1
    print(f"Aggregated over {n_seeds} seeds per configuration\n")
    print(
        f"{'Instance':<12} {'Beta':>6} {'k/Δ':>6} "
        f"{'ε_mean':>8} {'ε_std':>8} {'ε_p95':>8} "
        f"{'σ²_mean':>8} {'α_bar':>8}"
    )
    print("-" * 80)

    for key in sorted(aggregated.keys()):
        runs = aggregated[key]
        # Aggregate eps_loc_mean across seeds
        eps_means = [r.eps_loc_mean for r in runs]
        eps_mean_avg = np.mean(eps_means)
        eps_mean_std = np.std(eps_means)
        eps_p95_avg = np.mean([r.eps_loc_p95 for r in runs])
        sigma_mean_avg = np.mean([r.sigma_i2_mean for r in runs])
        alpha_bar = runs[0].alpha_bar  # Same for all seeds

        inst_label, beta, k_frac = key
        print(
            f"{inst_label:<12} {beta:>6.1f} {k_frac:>6.2f} "
            f"{eps_mean_avg:>8.4f} {eps_mean_std:>8.4f} {eps_p95_avg:>8.4f} "
            f"{sigma_mean_avg:>8.4f} {alpha_bar:>8.3f}"
        )

    # H1/H2 analysis using aggregated results
    print("\n" + "=" * 80)
    print("H1 ANALYSIS: ᾱ(β) < 1 → bounded ε_loc")
    print("=" * 80)

    instances = sorted(set(r.instance_label for r in results))
    betas = sorted(set(r.beta for r in results))

    for inst in instances:
        print(f"\n{inst}:")
        for beta in betas:
            key_at_01 = (inst, beta, 0.1)
            # Find closest k_fraction to 0.1
            matching_keys = [k for k in aggregated.keys() if k[0] == inst and k[1] == beta]
            if matching_keys:
                runs = aggregated[matching_keys[0]]
                alpha_bar = runs[0].alpha_bar
                status = "✓ contractive" if alpha_bar < 1.0 else "✗ non-contractive"
                # Get eps_loc at k/Δ = 0.1 if available
                eps_at_01_keys = [k for k in matching_keys if abs(k[2] - 0.1) < 0.02]
                if eps_at_01_keys:
                    eps_runs = aggregated[eps_at_01_keys[0]]
                    eps_val = np.mean([r.eps_loc_mean for r in eps_runs])
                    eps_std = np.std([r.eps_loc_mean for r in eps_runs])
                    print(f"  β={beta:.0f}: ᾱ={alpha_bar:.3f} {status}, ε_loc(k/Δ=0.1)={eps_val:.4f}±{eps_std:.4f}")
                else:
                    print(f"  β={beta:.0f}: ᾱ={alpha_bar:.3f} {status}")

    print("\n" + "=" * 80)
    print("H2 ANALYSIS: ε_loc decreases with k/Δ (aggregated over seeds)")
    print("=" * 80)

    for inst in instances:
        print(f"\n{inst}:")
        for beta in betas:
            matching_keys = sorted(
                [k for k in aggregated.keys() if k[0] == inst and k[1] == beta],
                key=lambda x: x[2],  # Sort by k_fraction
            )
            if len(matching_keys) >= 2:
                # Get aggregated eps_loc_mean for each k_fraction
                eps_means_agg = []
                for key in matching_keys:
                    runs = aggregated[key]
                    eps_means_agg.append(np.mean([r.eps_loc_mean for r in runs]))
                # Check if monotonically decreasing (allowing small tolerance)
                decreasing = all(
                    eps_means_agg[i] >= eps_means_agg[i + 1] - 0.01
                    for i in range(len(eps_means_agg) - 1)
                )
                status = "✓" if decreasing else "~"
                eps_str = " → ".join(f"{e:.3f}" for e in eps_means_agg)
                print(f"  β={beta:.0f}: {status} ε_loc = [{eps_str}]")

    # Throughput analysis
    print("\n" + "=" * 80)
    print("THROUGHPUT ANALYSIS: Theoretical parallel replica multiplier")
    print("=" * 80)
    print("\nAt fixed compute budget, SCS enables running more replicas:")
    print(
        f"{'Instance':<12} {'k/Δ':>6} {'Multiplier':>10} {'Savings':>10} {'Gain %':>10}"
    )
    print("-" * 52)

    for inst in instances:
        # Group by k_fraction (throughput same for all betas at same k_fraction)
        k_fracs_seen: set[float] = set()
        for key in sorted(aggregated.keys(), key=lambda x: x[2]):
            if key[0] == inst and key[2] not in k_fracs_seen:
                k_fracs_seen.add(key[2])
                r = aggregated[key][0]  # Throughput same for all seeds
                print(
                    f"{r.instance_label:<12} {r.k_fraction:>6.2f} "
                    f"{r.replica_multiplier:>10.2f}x "
                    f"{r.constraint_savings_ratio:>9.1%} "
                    f"{r.throughput_gain_percent:>9.0f}%"
                )

    print("\nInterpretation: At k/Δ=0.1, a 10× multiplier means you could run")
    print("10 parallel chains for the same constraint-check budget as 1 exact chain.")
